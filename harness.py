
import json
import pickle
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression


# ---------------------------------------------------------------------
# 1. SPLITS
# ---------------------------------------------------------------------

def build_splits(stills, ratios=(0.70, 0.15, 0.15), seed=1337):
    """
    Split at FILM level, never at still level.

    This is the whole leakage fix. If two stills from the same film land on
    opposite sides of the boundary, the model has effectively seen the answer:
    same actors, same sets, same grade. Recall goes up, generalization does not.
    Grouping by film makes every test query a film the model never trained on.

    Returns {"train": [...], "val": [...], "test": [...]}
    """
    assert abs(sum(ratios) - 1.0) < 1e-6, "ratios must sum to 1"

    by_film = defaultdict(list)
    for s in stills:
        by_film[s["film_id"]].append(s)

    # Deterministic shuffle: hash the film id rather than relying on dict order so the same film always lands in the same split across machines and reruns.
    def film_sort_key(fid):
        h = hashlib.sha256(f"{seed}:{fid}".encode()).hexdigest()
        return int(h[:16], 16)

    films = sorted(by_film.keys(), key=film_sort_key)

    n = len(films)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])

    bounds = {
        "train": films[:n_train],
        "val": films[n_train:n_train + n_val],
        "test": films[n_train + n_val:],
    }

    splits = {k: [s for f in fl for s in by_film[f]] for k, fl in bounds.items()}

    assert not (set(bounds["train"]) & set(bounds["test"])), "film leaked train->test"
    assert not (set(bounds["val"]) & set(bounds["test"])), "film leaked val->test"

    return splits


def assert_no_near_dupes(splits, embeddings, threshold=0.98):
    """
    Second line of defence. Film-level grouping stops the obvious leak, but the
    same still can exist twice in your corpus under different filenames -- rehosted,
    recompressed, slightly recropped. Those slip past a film-id check if the
    duplicate was scraped under a different film_id (mislabelled data happens).

    Cheap check: max cosine similarity between any train and any test embedding.
    Anything at/above `threshold` is almost certainly the same image.
    """
    tr = np.array([embeddings[s["path"]] for s in splits["train"]])
    te = np.array([embeddings[s["path"]] for s in splits["test"]])
    tr = tr / np.linalg.norm(tr, axis=1, keepdims=True)
    te = te / np.linalg.norm(te, axis=1, keepdims=True)

    sims = te @ tr.T
    worst = float(sims.max())
    n_bad = int((sims >= threshold).sum())

    return {"max_train_test_sim": worst, "n_near_dupe_pairs": n_bad,
            "clean": n_bad == 0}


#EVALUATE


def evaluate(query_embs, query_films, gallery_embs, gallery_films, ks=(1, 5, 10)):
    """
    Retrieval eval. Returns (metrics, log).

    `log` is the important half. Every row carries the top-1 score, the top-2
    score, and whether the prediction was right -- which is exactly the training
    data the calibrator needs. You get it free by writing the eval loop once.
    """
    q = query_embs / np.linalg.norm(query_embs, axis=1, keepdims=True)
    g = gallery_embs / np.linalg.norm(gallery_embs, axis=1, keepdims=True)
    gallery_films = np.asarray(gallery_films)

    sims = q @ g.T                       # (n_queries, n_gallery)
    order = np.argsort(-sims, axis=1)

    log = []
    hits = {k: 0 for k in ks}

    for i, true_film in enumerate(query_films):
        ranked_films = gallery_films[order[i]]
        ranked_scores = sims[i][order[i]]

        # Collapse to unique films, keeping each film's best-scoring still.
        seen, film_rank, film_scores = set(), [], []
        for f, sc in zip(ranked_films, ranked_scores):
            if f not in seen:
                seen.add(f)
                film_rank.append(f)
                film_scores.append(sc)

        for k in ks:
            if true_film in film_rank[:k]:
                hits[k] += 1

        s1 = float(film_scores[0])
        s2 = float(film_scores[1]) if len(film_scores) > 1 else 0.0

        log.append({
            "true_film": true_film,
            "pred_film": film_rank[0],
            "correct": bool(film_rank[0] == true_film),
            "s1": s1,
            "s2": s2,
            "margin": s1 - s2,
        })

    n = len(query_films)
    metrics = {f"recall@{k}": hits[k] / n for k in ks}
    metrics["n_queries"] = n
    return metrics, log


def per_film_breakdown(log):
    """
    Error analysis. The single most useful output in this file.

    Aggregate accuracy tells you nothing actionable. This tells you WHICH films
    fail, and the pattern in the failures is where the next improvement comes from.
    Sort the output ascending and read the bottom 20.
    """
    agg = defaultdict(lambda: {"n": 0, "correct": 0, "confused_with": defaultdict(int)})
    for r in log:
        a = agg[r["true_film"]]
        a["n"] += 1
        a["correct"] += int(r["correct"])
        if not r["correct"]:
            a["confused_with"][r["pred_film"]] += 1

    out = []
    for film, a in agg.items():
        out.append({
            "film_id": film,
            "n_queries": a["n"],
            "accuracy": a["correct"] / a["n"],
            # who does this film get mistaken for? often more informative
            # than the accuracy number itself.
            "top_confusion": max(a["confused_with"].items(), key=lambda x: x[1])[0]
                             if a["confused_with"] else None,
        })
    return sorted(out, key=lambda x: x["accuracy"])


# ---------------------------------------------------------------------
# 3. CALIBRATOR
# ---------------------------------------------------------------------

def fit_calibrator(val_log):
    """
    Platt scaling with two features: top-1 score and margin.

    Raw cosine similarity is a RANKING signal, not a probability. 0.87 does not
    mean 87% likely correct -- it might mean 40%. This learns the mapping from
    your own validation data.

    Two features beat one: a high s1 can mean "great match" OR "this query is
    generic and everything scores high." The margin separates those cases.

    MUST be fit on val, never test. If you fit here and also report your headline
    numbers here, the confidence you report is optimistic. Same leakage bug as
    the split, one level up.
    """
    X = np.array([[r["s1"], r["margin"]] for r in val_log])
    y = np.array([r["correct"] for r in val_log], dtype=int)

    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("val set is all-correct or all-wrong; calibrator needs both")

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    return clf


def calibrated_prob(clf, s1, s2):
    return float(clf.predict_proba([[s1, s1 - s2]])[0][1])


def reliability_curve(clf, log, n_bins=10):
    """
    Data for the reliability diagram.

    Bucket by predicted confidence, compare predicted vs actual accuracy.
    Perfect calibration = the diagonal. Where the curve sags BELOW the diagonal,
    the model is overconfident -- that is the "where does it lack it" view.

    Also returns ECE (expected calibration error), the single-number summary.
    """
    probs = np.array([calibrated_prob(clf, r["s1"], r["s2"]) for r in log])
    correct = np.array([r["correct"] for r in log], dtype=float)

    edges = np.linspace(0, 1, n_bins + 1)
    bins, ece = [], 0.0

    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs >= lo) & (probs < hi)
        if m.sum() == 0:
            bins.append({"bin_lo": lo, "bin_hi": hi, "n": 0,
                         "predicted": None, "actual": None})
            continue
        pred, act = float(probs[m].mean()), float(correct[m].mean())
        ece += (m.sum() / len(probs)) * abs(pred - act)
        bins.append({"bin_lo": float(lo), "bin_hi": float(hi), "n": int(m.sum()),
                     "predicted": pred, "actual": act})

    return {"bins": bins, "ece": float(ece)}


def suggest_threshold(clf, log, target_precision=0.90):
    """
    Lowest confidence cutoff that still hits your target precision.
    Below it, return 'no match found' instead of a guess.

    A film ID system that names the wrong movie confidently is worse than one
    that admits uncertainty. This is the number that buys you that behaviour.
    """
    probs = np.array([calibrated_prob(clf, r["s1"], r["s2"]) for r in log])
    correct = np.array([r["correct"] for r in log], dtype=float)

    best = None
    for t in np.linspace(0.05, 0.95, 91):
        m = probs >= t
        if m.sum() < 10:
            continue
        prec, cov = correct[m].mean(), m.mean()
        if prec >= target_precision:
            best = {"threshold": float(t), "precision": float(prec),
                    "coverage": float(cov)}
            break
    return best


# ---------------------------------------------------------------------
# 4. RUN ARTIFACTS
# ---------------------------------------------------------------------

def save_run(out_dir, run_name, config, metrics, log, breakdown,
             reliability=None, threshold=None, calibrator=None):
    """
    Versioned run artifact. The dashboard reads these; diffing two runs is how
    you tell whether a change actually helped.

    `config` should pin EVERYTHING that could move the number: backbone name,
    checkpoint hash, loss, lr, batch size, split seed, gallery version. A run
    you can't reproduce is a run you can't learn from.
    """
    d = Path(out_dir) / run_name
    d.mkdir(parents=True, exist_ok=True)

    payload = {
        "run_name": run_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "metrics": metrics,
        "reliability": reliability,
        "threshold": threshold,
        "per_film": breakdown,
    }
    (d / "run.json").write_text(json.dumps(payload, indent=2))
    (d / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in log))

    if calibrator is not None:
        with open(d / "calibrator.pkl", "wb") as f:
            pickle.dump(calibrator, f)

    return d