"""Turns the collected responses into the shipped files in 01_Data/01_Raw/02_Steam_store_collection:

  storepages.csv.gz          one row per store page: status, user tags (vote order), AI disclosure (extracted only)
  appdetails_new_games.csv.gz  appdetails of games released from new_games_since on (publisher history, broad definition)
  review_histograms.csv.gz   monthly positive / negative reviews per game (one empty row for games without reviews)

Each source = the parsed part files written by 01_scrape.py plus a parse of every cached raw response not
covered by a part file (earlier test and pilot requests). Parts come first; duplicates keep the first row.
No requests are made.

Usage:  python 02_export.py [--parts DIR] [--cache DIR]   (defaults: [paths] scrape_parts / raw_cache)
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import steam  # noqa: E402
from settings import CFG, path  # noqa: E402

OUT = path("store_collection")
STOREPAGE_COLS = ["appid", "page_status", "has_ai_disclosure", "ai_disclosure_text", "ai_live_service",
                  "page_developer", "page_publisher", "user_tags"]
APPDETAILS_COLS = ["appid", "success", "type", "name", "developers", "publishers", "coming_soon", "release_date",
                   "genres", "is_free", "price_usd"]
HIST_COLS = ["appid", "date", "up", "down", "rollup_type"]


def parts(folder, kind):
    files = sorted(folder.glob(f"{kind}_*/part_*.csv"))
    return pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True) if files else pd.DataFrame()


def cached_storepages(raw, skip):
    rows = []
    for f in sorted((raw / "storepage").glob("*.html*")):
        if f.name.endswith(".err"):
            continue
        a = int(f.name.split(".")[0])
        if a not in skip:
            html = gzip.decompress(f.read_bytes()).decode("utf-8") if f.suffix == ".gz" else f.read_text()
            rows.append(steam.parse_storepage(a, html))
    return pd.DataFrame(rows)


def cached_appdetails(raw, skip):
    rows = []
    for f in sorted((raw / "appdetails").glob("*.json")):
        stem = f.name.split(".")[0]
        if stem.isdigit() and int(stem) not in skip:
            try:
                rows.append(steam.parse_appdetails(int(stem), json.loads(f.read_text())))
            except (json.JSONDecodeError, AttributeError):
                continue
    return pd.DataFrame(rows)


def cached_histograms(raw, skip):
    rows = []
    for f in sorted((raw / "reviews").glob("hist_*.json")):
        a = int(f.name[5:].split(".")[0])
        if a not in skip:
            rows += steam.histogram_rows(a, json.loads(f.read_text()).get("results") or {})
    return pd.DataFrame(rows, columns=["appid", "date", "n", "up", "down", "rollup_type"])


def load(kind, folder, raw):
    p = parts(folder, kind)
    skip = set(p.appid) if len(p) else set()
    extra = {"storepage": cached_storepages, "appdetails": cached_appdetails, "histogram": cached_histograms}[kind](raw, skip)
    df = pd.concat([p, extra], ignore_index=True)
    if kind == "histogram":
        df["date"] = pd.to_datetime(df["date"])
        return df
    if kind == "storepage":
        df = df[df.page_status != "fetch_error"]
    return df.drop_duplicates("appid", keep="first")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=Path, default=path("scrape_parts"))
    ap.add_argument("--cache", type=Path, default=path("raw_cache"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    sp = load("storepage", a.parts, a.cache)[STOREPAGE_COLS]
    sp.to_csv(OUT / "storepages.csv.gz", index=False)
    print(f"store pages: {len(sp)} ({sp.page_status.value_counts().to_dict()})")

    ad = load("appdetails", a.parts, a.cache)
    ad = ad[ad.success == True].copy()  # noqa: E712
    rel = pd.to_datetime(ad.release_date, format="mixed", errors="coerce")
    ad = ad[(ad.type == "game") & (ad.coming_soon != True) & (rel >= pd.Timestamp(CFG["dates"]["new_games_since"]))]  # noqa: E712
    ad[APPDETAILS_COLS].to_csv(OUT / "appdetails_new_games.csv.gz", index=False)
    print(f"appdetails, games released from {CFG['dates']['new_games_since']}: {len(ad)}")

    h = load("histogram", a.parts, a.cache)
    assert (h.n == h.up + h.down).all()
    h[HIST_COLS].to_csv(OUT / "review_histograms.csv.gz", index=False, date_format="%Y-%m-%d")
    print(f"review histograms: {h.appid.nunique()} games, {len(h)} monthly rows")


if __name__ == "__main__":
    main()
