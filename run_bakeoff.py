"""
run_bakeoff.py — the unattended path. Start it, walk away, come back to a table.

  python run_bakeoff.py

Each stage checkpoints: already-fetched films and already-encoded models are
skipped, so a crash resumes where it died. A model failing (e.g. dinov3 gated
on HF) doesn't stop the others — it's reported at the end.
"""

import subprocess, sys
from pathlib import Path

MODELS = ["clip", "dinov2", "dinov3", "siglip2"]


def run(cmd):
    print(f"\n=== {' '.join(cmd)} ===")
    return subprocess.run([sys.executable] + cmd).returncode == 0


def main():
    if not Path("films.json").exists():
        if not run(["fetch_tmdb.py"]):
            sys.exit("fetch failed — check TMDB_KEY in .env")
    else:
        print("films.json exists — skipping fetch")

    failed = []
    for m in MODELS:
        if not run(["encode.py", m]):
            failed.append(m)
            print(f"!! {m} failed — continuing with the rest")

    run(["evaluate.py"])

    if failed:
        print(f"\nfailed models: {failed}")
        if "dinov3" in failed:
            print("dinov3 is gated: accept terms at "
                  "huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m "
                  "then `huggingface-cli login` and rerun.")


if __name__ == "__main__":
    main()