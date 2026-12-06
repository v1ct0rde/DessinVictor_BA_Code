"""Data collection from the Steam store (run 5-7 November 2026). Tasks in this order:

  1 storepage_2024_25   store pages, base-dataset releases 2024-2025
  2 newgames_search     store search (newest first) down to new_games_since (1 Mar 2026)
  3 appdetails_new      appdetails for those candidates -> confirmed released games
  4 storepage_new       store pages of the confirmed new games
  5 storepage_2023      store pages, releases 2023
  6 histogram_main      review histograms, releases 2018-2026
  7 histogram_pre2018   review histograms of pre-2018 games by developers active from 2018 on
  8 storepage_2018_22   store pages, releases 2018-2022

Politeness: one process, sequential requests, minimum spacing per endpoint (config [collection]),
exponential backoff on 429/5xx, every raw response cached (http_client.CachedClient).
Resume: each task's id list is frozen in <task>/ids.csv on first start; parsed rows are written in chunks
of 500 to <task>/part_NNNNN.csv and finished chunks are skipped; cached responses are re-read from disk.
Circuit breaker: 20 failed items in a row -> their error markers are removed, pause 30 min, retry;
after 3 trips in a row the run stops (state kept; a restart resumes).
The original run used two parallel lanes (store search + appdetails in a second process); this
version runs all tasks in one sequential lane, with the same endpoints, parsers and rate limits.

Usage:  python 01_scrape.py            (full run; takes about two days)
        python 01_scrape.py --test 20  (20 random ids per task, separate work folder)
"""
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import http_client  # noqa: E402
import steam  # noqa: E402
from base_dataset import load_games  # noqa: E402
from names import is_playtest, primary_dev_key  # noqa: E402
from settings import CFG, path  # noqa: E402

C = CFG["collection"]
NEW_SINCE = pd.Timestamp(CFG["dates"]["new_games_since"])
TASKS = ["storepage_2024_25", "newgames_search", "appdetails_new", "storepage_new", "storepage_2023",
         "histogram_main", "histogram_pre2018", "storepage_2018_22"]
WORK = path("scrape_parts")
TEST_N = None


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with open(WORK / "scrape.log", "a") as f:
        f.write(line + "\n")


# --- clients --------------------------------------------------------------------------------------
CLIENTS = {}
SOURCE = {"storepage": "storepage", "appdetails": "appdetails", "histogram": "reviews", "applist": "applist"}


class Client(http_client.CachedClient):
    """CachedClient that slows an endpoint down for good after its first HTTP 429."""

    def _log(self, **row):
        super()._log(**row)
        if str(row.get("status")) == "429" and self.min_interval < C["min_interval_fallback"]:
            log(f"HTTP 429 on {self.source}: interval {self.min_interval} s -> {C['min_interval_fallback']} s")
            self.min_interval = C["min_interval_fallback"]


def client(kind):
    if kind not in CLIENTS:
        kw = {"cookies": steam.AGE_COOKIES, "compress": True} if kind == "storepage" else {}
        CLIENTS[kind] = Client(SOURCE[kind], min_interval=C.get(f"min_interval_{kind}", C["min_interval"]), **kw)
    return CLIENTS[kind]


def fetch_storepage(appid):
    html = client("storepage").get(steam.STOREPAGE_URL.format(appid=appid), appid, params=steam.STOREPAGE_PARAMS,
                                   ext="html", is_throttled=steam.storepage_throttled)
    return [steam.parse_storepage(appid, html)]


def fetch_appdetails(appid):
    payload = client("appdetails").get_json(steam.APPDETAILS_URL, appid, is_throttled=steam.appdetails_throttled,
                                            params={"appids": appid, "l": "english", "cc": "us"})
    return [steam.parse_appdetails(appid, payload)]


def fetch_histogram(appid):
    d = client("histogram").get_json(steam.HISTOGRAM_URL.format(appid=appid), f"hist_{appid}",
                                     params=steam.HISTOGRAM_PARAMS)
    return steam.histogram_rows(appid, d.get("results") or {})


FETCH = {"storepage": fetch_storepage, "appdetails": fetch_appdetails, "histogram": fetch_histogram}
CACHE_KEY = {"storepage": ("{}", "html"), "appdetails": ("{}", "json"), "histogram": ("hist_{}", "json")}


def error_marker(kind, appid):
    key, ext = CACHE_KEY[kind]
    p = client(kind).cache_path(key.format(appid), ext)
    return p.with_suffix(p.suffix + ".err")


def is_cached(kind, appid):
    key, ext = CACHE_KEY[kind]
    p = client(kind).cache_path(key.format(appid), ext)
    return any(x.exists() for x in (p, p.with_suffix(p.suffix + ".gz"), p.with_suffix(p.suffix + ".err")))


# --- id lists -------------------------------------------------------------------------------------
def games():
    g = load_games()
    g = g[~g.Name.map(is_playtest)].copy()
    g["dev_key"] = g.Developers.map(primary_dev_key)
    return g


def ids_by_year(lo, hi):
    g = games()
    return sorted(g.loc[g.year.between(lo, hi), "AppID"].astype(int))


def confirmed_new():
    f = WORK / "appdetails_new" / "confirmed.csv"
    return sorted(pd.read_csv(f).appid) if f.exists() else []


def id_list(task):
    if task == "storepage_2024_25":
        return ids_by_year(2024, 2025)
    if task == "appdetails_new":
        return sorted(pd.read_csv(WORK / "newgames_search" / "candidates.csv").appid)
    if task == "storepage_new":
        return confirmed_new()
    if task == "storepage_2023":
        return ids_by_year(2023, 2023)
    if task == "histogram_main":
        return sorted(set(ids_by_year(2018, 2025)) | set(confirmed_new()))
    if task == "histogram_pre2018":
        g = games()
        active = set(g.loc[g.year.between(2018, 2025), "dev_key"])
        f = WORK / "appdetails_new" / "confirmed.csv"
        if f.exists():
            active |= set(pd.read_csv(f).developers.fillna("").str.replace("|", ",").map(primary_dev_key))
        active.discard("")
        return sorted(g.loc[(g.year < 2018) & g.dev_key.isin(active), "AppID"].astype(int))
    if task == "storepage_2018_22":
        return ids_by_year(2018, 2022)
    raise ValueError(task)


def frozen_ids(task):
    d = WORK / task
    d.mkdir(parents=True, exist_ok=True)
    f = d / "ids.csv"
    if not f.exists():
        ids = id_list(task)
        if TEST_N:
            ids = random.Random(105).sample(ids, min(TEST_N, len(ids)))
        pd.DataFrame({"appid": ids}).to_csv(f, index=False)
    return pd.read_csv(f).appid.tolist()


# --- tasks ----------------------------------------------------------------------------------------
def run_items(task):
    kind, ids, n = task.split("_")[0], frozen_ids(task), C["chunk_size"]
    trips_in_row, errors = 0, 0
    for c0 in range(0, len(ids), n):
        part = WORK / task / f"part_{c0 // n:05d}.csv"
        if part.exists():
            continue
        chunk, rows, j, streak, streak_err = ids[c0:c0 + n], [], 0, 0, []
        while j < len(chunk):
            appid, cached = chunk[j], is_cached(kind, chunk[j])
            try:
                rows += FETCH[kind](appid)
                failed = False
            except (http_client.FetchError, json.JSONDecodeError) as e:
                msg = str(e)[:200]
                rows.append({"appid": appid, "page_status": "fetch_error", "success": False, "error": msg})
                failed, errors = not cached, errors + 1     # an old cached error is not a new failure
                if failed:
                    streak_err.append(error_marker(kind, appid))
            if failed:
                streak += 1
            elif not cached:
                streak, streak_err, trips_in_row = 0, [], 0
            if streak >= C["breaker_streak"]:
                trips_in_row += 1
                for p in streak_err:
                    p.unlink(missing_ok=True)
                rows, errors = rows[:-streak], errors - streak   # every failed item wrote exactly one row
                log(f"BREAKER {task}: {streak} failures in a row ({msg}); trip {trips_in_row}/{C['breaker_max_trips']}")
                if trips_in_row >= C["breaker_max_trips"]:
                    log("stopping after repeated breaker trips; a restart resumes")
                    sys.exit(2)
                time.sleep(C["breaker_pause_min"] * 60)
                j, streak, streak_err = j + 1 - streak, 0, []
                continue
            j += 1
        tmp = part.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(part)   # a chunk file only appears once complete
        log(f"  {task} {min(c0 + n, len(ids))}/{len(ids)}  item errors {errors}")
    return {"items": len(ids), "item_errors": errors}


def run_search():
    """Newest-first store search until several pages in a row lie entirely before new_games_since."""
    d = WORK / "newgames_search"
    d.mkdir(parents=True, exist_ok=True)
    rows, old_pages, start = [], 0, 0
    max_pages = 3 if TEST_N else 400
    while old_pages < C["search_old_pages_stop"] and start < max_pages * steam.PAGE_SIZE:
        js = client("applist").get_json(steam.SEARCH_URL, f"261105_search_Released_DESC_{start}", params=steam.search_params(start),
                                        is_throttled=steam.search_throttled)
        page = steam.parse_search_page(js.get("results_html", ""))
        if not page:
            break
        rel = pd.to_datetime(pd.Series([r["released"] for r in page]), format="mixed", errors="coerce")
        rows += page
        old_pages = old_pages + 1 if rel.notna().any() and (rel.dropna() < NEW_SINCE).all() else 0
        start += steam.PAGE_SIZE
    s = pd.DataFrame(rows).drop_duplicates("appid")
    s["released_dt"] = pd.to_datetime(s.released, format="mixed", errors="coerce")
    known = set(load_games(columns=["AppID", "Release date"]).AppID)
    cand = s[(s.released_dt >= NEW_SINCE) & (s.released_dt <= pd.Timestamp.now()) & ~s.appid.isin(known)]
    cand.to_csv(d / "candidates.csv", index=False)
    log(f"search: {len(s)} rows; {len(cand)} new candidates since {NEW_SINCE.date()}")
    return {"rows": len(s), "candidates": len(cand)}


def confirm_new():
    """Released games with an appdetails record dated on/after new_games_since (no playtests)."""
    p = pd.concat([pd.read_csv(f) for f in sorted((WORK / "appdetails_new").glob("part_*.csv"))])
    p["rel"] = pd.to_datetime(p.release_date, format="mixed", errors="coerce")
    ok = p[(p.success == True) & (p.type == "game") & (p.coming_soon != True) & (p.rel >= NEW_SINCE)  # noqa: E712
           & ~p.name.fillna("").map(is_playtest)]
    ok.to_csv(WORK / "appdetails_new" / "confirmed.csv", index=False)
    return len(ok)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    for t in TASKS:
        done = WORK / t / "done.json"
        if done.exists():
            continue
        log(f"start {t}")
        t0 = time.time()
        summary = run_search() if t == "newgames_search" else run_items(t)
        if t == "appdetails_new":
            summary["confirmed_new_games"] = confirm_new()
        summary["hours"] = round((time.time() - t0) / 3600, 2)
        done.write_text(json.dumps({"finished": datetime.now().isoformat(timespec="seconds"), "summary": summary}, indent=2))
        log(f"done {t}: {summary}")


if __name__ == "__main__":
    if "--test" in sys.argv:
        TEST_N = int(sys.argv[sys.argv.index("--test") + 1])
        WORK = WORK.parent / (WORK.name + "_test")
        http_client.LOG_CSV = WORK / "request_log.csv"
    main()
