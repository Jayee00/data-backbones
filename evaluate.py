"""
evaluate.py — score every encoded gallery with the SAME split, print the table.

Run after at least one encode:  python evaluate.py
"""

import json
from pathlib import Path
from collections import defaultdict

import numpy as np

from harness import build_splits, evaluate

GALLERY_N = 12   # stills per film into the searchable gallery; rest become queries


def gallery_query_split(rows):
    by_film = defaultdict(list)
    for r in rows:
        by_film[r["film_id"]].append(r)
    gal, qry = [], []
    for ss in by_film.values():
        gal.extend(ss[:GALLERY_N])
        qry.extend(ss[GALLERY_N:])
    return gal, qry


def load_meta():
    films = json.loads(Path("films.json").read_text())
    return {f["tmdb_id"]: f["decade"] for f in films}


def eval_model(name, splits, all_stills, decade_of):
    d = Path("artifacts") / name
    gallery = np.load(d / "gallery.npy")
    film_ids = json.loads((d / "film_ids.json").read_text())
    diag = json.loads((d / "diagnostics.json").read_text())

    idx = {}   # (film_id, position) -> row in gallery
    counter = defaultdict(int)
    for row, fid in enumerate(film_ids):
        idx[(fid, counter[fid])] = row
        counter[fid] += 1

    def rows_to_arrays(rows):
        rs = [idx[(r["film_id"], r["pos"])] for r in rows]
        return gallery[rs], [r["film_id"] for r in rows]

    # production-shaped gallery: EVERY film's first N stills, all splits
    global_gal, _ = gallery_query_split(all_stills)
    g_embs, g_films = rows_to_arrays(global_gal)

    # queries: test split's held-out stills only
    _, test_qry = gallery_query_split(splits["test"])
    q_embs, q_films = rows_to_arrays(test_qry)

    metrics, log = evaluate(q_embs, q_films, g_embs, g_films)

    margins = [r["margin"] for r in log]
    correct_m = [r["margin"] for r in log if r["correct"]]
    wrong_m = [r["margin"] for r in log if not r["correct"]]

    by_decade = defaultdict(lambda: [0, 0])
    for r in log:
        dec = decade_of.get(r["true_film"], "?")
        by_decade[dec][0] += int(r["correct"])
        by_decade[dec][1] += 1

    return {
        "name": name,
        "r1": metrics["recall@1"], "r5": metrics["recall@5"],
        "r10": metrics.get("recall@10", 0),
        "n_queries": metrics["n_queries"],
        "mean_margin": float(np.mean(margins)),
        # separation: do correct answers come with bigger margins than wrong ones?
        # this gap is what the calibrator will feed on — bigger = better thresholds
        "margin_sep": float(np.mean(correct_m) - np.mean(wrong_m)) if wrong_m else 0.0,
        "per_decade": {k: v[0] / v[1] for k, v in sorted(by_decade.items())},
        "diag": diag,
    }


def main():
    decade_of = load_meta()

    all_stills = []
    for fdir in sorted(Path("stills").iterdir()):
        if not fdir.is_dir():
            continue
        n = len(list(fdir.glob("*.jpg")))
        for pos in range(n):
            all_stills.append({"path": f"{fdir.name}/{pos}", "film_id": fdir.name,
                               "pos": pos, "cluster": 0})

    splits = build_splits(all_stills)

    results = []
    for d in sorted(Path("artifacts").iterdir()):
        if (d / "gallery.npy").exists():
            try:
                results.append(eval_model(d.name, splits, all_stills, decade_of))
            except Exception as e:
                print(f"{d.name}: FAILED — {e}")

    results.sort(key=lambda r: -r["r1"])

    print(f"\n{'model':<10} {'R@1':>6} {'R@5':>6} {'R@10':>6} {'margin':>7} "
          f"{'sep':>6} {'rank':>9} {'img/s':>6}")
    print("-" * 62)
    for r in results:
        print(f"{r['name']:<10} {r['r1']:>6.3f} {r['r5']:>6.3f} {r['r10']:>6.3f} "
              f"{r['mean_margin']:>7.3f} {r['margin_sep']:>6.3f} "
              f"{r['diag']['effective_rank_95']:>4}/{r['diag']['dim']:<4} "
              f"{r['diag']['imgs_per_sec']:>6}")

    print(f"\nper-decade R@1  ({results[0]['n_queries']} test queries)")
    decades = sorted({d for r in results for d in r["per_decade"]})
    print(f"{'model':<10}" + "".join(f"{d:>8}" for d in decades))
    for r in results:
        print(f"{r['name']:<10}" + "".join(
            f"{r['per_decade'].get(d, 0):>8.3f}" for d in decades))

    Path("bakeoff_results.json").write_text(json.dumps(results, indent=2))
    print("\nsaved → bakeoff_results.json")


if __name__ == "__main__":
    main()