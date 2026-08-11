"""
fetch_tmdb.py — pull ~200 films (40/decade, 1970s-2010s), download backdrops.

Run once:  python fetch_tmdb.py
Resumable: films already downloaded are skipped.

Output:
  stills/{tmdb_id}/001.jpg ...
  stills/{tmdb_id}/meta.json
  films.json  (manifest of everything fetched)
"""

import os, json, time
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SESSION = requests.Session()
SESSION.mount("https://", HTTPAdapter(max_retries=Retry(
    total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))

load_dotenv()
HEADERS = {"Authorization": f"Bearer {os.environ['TMDB_KEY']}"}
BASE = "https://api.themoviedb.org/3"
IMG_BASE = "https://image.tmdb.org/t/p/w780"   # 780px wide — plenty for 224-256px models

DECADES = [(1970, 1979), (1980, 1989), (1990, 1999), (2000, 2009), (2010, 2019)]
FILMS_PER_DECADE = 40
MIN_BACKDROPS = 8
MAX_BACKDROPS = 20

STILLS = Path("stills")
STILLS.mkdir(exist_ok=True)


def get(url, **params):
    r = requests.get(url, headers=HEADERS, params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def discover_decade(start, end):
    """Top-rated films with enough votes that TMDB will actually have backdrops."""
    films = []
    page = 1
    while len(films) < FILMS_PER_DECADE * 2 and page <= 10:  # overfetch; some get skipped
        data = get(f"{BASE}/discover/movie",
                   sort_by="vote_average.desc",
                   page=page,
                   **{"vote_count.gte": 300,
                      "primary_release_date.gte": f"{start}-01-01",
                      "primary_release_date.lte": f"{end}-12-31"})
        films.extend(data["results"])
        page += 1
    return films


def fetch_film(film):
    fid = str(film["id"])
    fdir = STILLS / fid
    if (fdir / "meta.json").exists():
        return "cached"

    imgs = get(f"{BASE}/movie/{fid}/images", include_image_language="null")
    backdrops = imgs.get("backdrops", [])[:MAX_BACKDROPS]
    if len(backdrops) < MIN_BACKDROPS:
        return "too_few"

    fdir.mkdir(exist_ok=True)
    for i, bd in enumerate(backdrops):
        out = fdir / f"{i:03d}.jpg"
        if out.exists():
            continue
        try:
            img = SESSION.get(IMG_BASE + bd["file_path"], timeout=(10, 60))
            img.raise_for_status()
        except requests.RequestException:
            continue
        out.write_bytes(img.content)
        time.sleep(0.05)

    (fdir / "meta.json").write_text(json.dumps({
        "tmdb_id": fid,
        "title": film["title"],
        "year": film.get("release_date", "")[:4],
        "n_stills": len(backdrops),
    }))
    return "ok"

def main():
    manifest = []
    for start, end in DECADES:
        candidates = discover_decade(start, end)
        kept = 0
        for film in tqdm(candidates, desc=f"{start}s", unit="film"):
            if kept >= FILMS_PER_DECADE:
                break
            status = fetch_film(film)
            if status in ("ok", "cached"):
                kept += 1
                manifest.append({"tmdb_id": str(film["id"]),
                                 "title": film["title"],
                                 "decade": f"{start}s"})
    Path("films.json").write_text(json.dumps(manifest, indent=2))
    print(f"\ndone: {len(manifest)} films in stills/")


if __name__ == "__main__":
    main()