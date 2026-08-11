"""
encode.py — encode all stills with one backbone.

Usage:  python encode.py dinov2
Models: clip | dinov2 | dinov3 | siglip2

Output: artifacts/{model}/gallery.npy, film_ids.json, diagnostics.json
"""

import sys, json, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

MODELS = {
    "clip":    "openai/clip-vit-base-patch16",
    "dinov2":  "facebook/dinov2-base",
    "dinov3":  "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "siglip2": "google/siglip2-base-patch16-224",
}

BATCH = 32
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(name):
    from transformers import AutoModel, AutoImageProcessor
    hf_id = MODELS[name]
    processor = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id).to(DEVICE).eval()
    return model, processor


def embed_batch(name, model, processor, images):
    inputs = processor(images=images, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        # CLIP/SigLIP have a trained projection head — that IS their image
        # embedding. pooler_output on those would be pre-projection features.
        if name in ("clip", "siglip2"):
            out = model.get_image_features(**inputs)
        else:
            out = model(**inputs).pooler_output
    return out.float().cpu().numpy()


def diagnostics(gallery, encode_secs, n_images):
    """Raw numbers beyond recall: is the model actually using its space?"""
    norms = np.linalg.norm(gallery, axis=1)
    g = gallery / norms[:, None]

    # effective rank: PCA dims needed for 95% of variance.
    # low = representations collapsing toward each other = bad fine-tune prospect
    centered = g - g.mean(axis=0)
    sv = np.linalg.svd(centered, compute_uv=False)
    var = sv**2 / (sv**2).sum()
    eff_rank = int(np.searchsorted(np.cumsum(var), 0.95) + 1)

    near_zero = int((np.abs(gallery).mean(axis=0) < 1e-3).sum())

    return {
        "dim": int(gallery.shape[1]),
        "effective_rank_95": eff_rank,
        "near_zero_dims": near_zero,
        "mean_norm": float(norms.mean()),
        "std_norm": float(norms.std()),
        "imgs_per_sec": round(n_images / encode_secs, 1),
        "encode_secs": round(encode_secs, 1),
        "device": DEVICE,
    }


def main(name):
    assert name in MODELS, f"pick one of {list(MODELS)}"
    out_dir = Path("artifacts") / name
    if (out_dir / "gallery.npy").exists():
        print(f"{name}: already encoded, skipping (delete {out_dir} to redo)")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    model, processor = load_model(name)

    paths, film_ids = [], []
    for fdir in sorted(Path("stills").iterdir()):
        if not fdir.is_dir():
            continue
        for img in sorted(fdir.glob("*.jpg")):
            paths.append(img)
            film_ids.append(fdir.name)

    vecs = []
    t0 = time.time()
    for i in tqdm(range(0, len(paths), BATCH), desc=f"{name} encoding", unit="batch"):
        batch = [Image.open(p).convert("RGB") for p in paths[i:i+BATCH]]
        vecs.append(embed_batch(name, model, processor, batch))
    gallery = np.concatenate(vecs)
    secs = time.time() - t0

    np.save(out_dir / "gallery.npy", gallery)
    (out_dir / "film_ids.json").write_text(json.dumps(film_ids))
    diag = diagnostics(gallery, secs, len(paths))
    (out_dir / "diagnostics.json").write_text(json.dumps(diag, indent=2))
    print(f"{name}: {gallery.shape} → {out_dir}  |  {diag['imgs_per_sec']} img/s, "
          f"eff.rank {diag['effective_rank_95']}/{diag['dim']}")


if __name__ == "__main__":
    main(sys.argv[1])