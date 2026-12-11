"""Builds the analysis table (one row per game) -> 01_Data/02_Analysis_table/analysis_table.csv.gz

Universe: every base-dataset game (all years; earlier years serve as developer and publisher history) plus
the games released from new_games_since on that appdetails confirms. Inputs (read only):
  games.csv                   developer, publisher, release date, genres, price, languages
  storepages.csv.gz           user tags and AI disclosure
  appdetails_new_games.csv.gz games released after the base dataset (publisher history)
  review_histograms.csv.gz    first-year reviews
Only the variables used in the thesis are built. Definitions: config.toml.
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rules as R  # noqa: E402
from base_dataset import COLUMNS, load_games  # noqa: E402
from names import is_playtest, keys, name_list, primary_dev_key  # noqa: E402
from settings import CFG, path  # noqa: E402

D = CFG["dates"]
SRC = path("store_collection")


def n_languages(s):
    try:
        v = ast.literal_eval(s) if isinstance(s, str) and s.startswith("[") else []
    except (ValueError, SyntaxError):
        return np.nan
    return len(v) if v else np.nan


def bar(s):
    """Steam lists are '|'-separated; the base dataset uses commas."""
    return s.fillna("").astype(str).str.replace("|", ",", regex=False)


def universe():
    g = load_games(columns=COLUMNS + ["Supported languages"])
    csv = pd.DataFrame({
        "appid": g.AppID.astype(int), "name": g.Name, "release_date": g.release, "developer": g.Developers,
        "publisher": g.Publishers, "genres": g.Genres, "tags_csv": g.Tags, "price_usd": g.Price.astype(float),
        "n_languages": g["Supported languages"].map(n_languages), "source": "games_csv"})
    ad = pd.read_csv(SRC / "appdetails_new_games.csv.gz", low_memory=False)
    ad = ad[ad.success == True].copy()  # noqa: E712
    ad["rel"] = pd.to_datetime(ad.release_date, format="mixed", errors="coerce")
    new = ad[~ad.appid.isin(csv.appid) & (ad.type == "game") & (ad.coming_soon != True)  # noqa: E712
             & (ad.rel >= pd.Timestamp(D["new_games_since"]))]
    new = pd.DataFrame({
        "appid": new.appid.astype(int), "name": new["name"], "release_date": new.rel,
        "developer": bar(new.developers), "publisher": bar(new.publishers), "genres": bar(new.genres),
        "tags_csv": "", "price_usd": np.where(new.is_free == True, 0.0, new.price_usd),  # noqa: E712
        "n_languages": np.nan, "source": "steam_new"})
    u = pd.concat([csv, new], ignore_index=True)
    print(f"universe: {len(csv)} base-dataset games + {len(new)} games released from {D['new_games_since']} = {len(u)}")
    assert u.appid.is_unique
    return u


def add_storepage(t):
    sp = pd.read_csv(SRC / "storepages.csv.gz", low_memory=False).set_index("appid").reindex(t.appid)
    t["page_status"] = sp.page_status.to_numpy()
    ok = t.page_status == "ok"
    t["ai_checked"] = ok
    t["ai_disclosed"] = sp.has_ai_disclosure.to_numpy().astype(object)
    t.loc[~ok, "ai_disclosed"] = np.nan
    t["ai_text"] = np.where(ok & (t.ai_disclosed == True), sp.ai_disclosure_text.to_numpy(), np.nan)  # noqa: E712
    flags = pd.DataFrame([R.ai_flags(x, d) for x, d in zip(t.ai_text, t.ai_disclosed)])
    for c in flags:
        t[c] = flags[c].to_numpy()
    t["ai_dev_side"] = [R.ai_dev_side(f, d) for f, d in zip(flags.to_dict("records"), t.ai_disclosed)]
    page_tags = bar(pd.Series(sp.user_tags.to_numpy()))
    # user tags from the store page (November 2026); base dataset tags if no page
    t["tags"] = np.where(ok & (page_tags != ""), page_tags, t.tags_csv.fillna(""))
    t["early_access"] = t.genres.fillna("").str.contains("Early Access")


def add_publishing(t):
    hist = ~t.is_playtest
    t["pub_class_strict"] = [R.pub_class_strict(d, p) for d, p in zip(t.developer, t.publisher)]
    broad = R.own_labels_broad(t.developer[hist], t.publisher[hist])
    t["pub_class_broad"] = [R.apply_own_label(s, p, broad) for s, p in zip(t.pub_class_strict, t.publisher)]
    at = R.own_labels_at_release(t.developer.tolist(), t.publisher.tolist(), t.release_date.tolist(), hist.tolist())
    t["pub_class_main"] = [R.apply_own_label(s, p, e) for s, p, e in zip(t.pub_class_strict, t.publisher, at)]
    for v in ("strict", "main", "broad"):
        t[f"self_pub_{v}"] = t[f"pub_class_{v}"].map(R.is_self)
    t["co_published_main"] = (t.pub_class_main == "co_published").astype(float).where(t.self_pub_main.notna())
    # same publishing group: publisher among the largest 5% of publishers with a third-party game, 2018-2025
    w = t[hist & t.release_date.dt.year.between(2018, 2025)]
    counts = R.publisher_counts(w.publisher)
    third = {k for p, c in zip(w.publisher, w.pub_class_main) if c == "third_party" for k in keys(p)}
    thr = R.large_threshold({k: counts[k] for k in third}, CFG["publishing"]["large_publisher_top_share"])
    t["publisher_size"] = [R.publisher_size(p, counts) for p in t.publisher]
    t["in_house_group"] = [R.in_house_group(c, s, thr) for c, s in zip(t.pub_class_main, t.publisher_size)]
    print(f"large publisher: >= {thr} releases 2018-2025")


def add_developer(t):
    hist = ~t.is_playtest
    t["dev_key"] = t.developer.map(primary_dev_key)
    t["dev_n_prior_games"] = R.prior_counts(t.dev_key, t.release_date, hist)
    t["dev_experienced"] = (t.dev_n_prior_games >= 1).where(t.dev_n_prior_games.notna())
    h = t[hist]
    per_year = h.groupby([h.dev_key, h.release_date.dt.year]).size()
    n_year = pd.Series(list(zip(t.dev_key, t.release_date.dt.year))).map(per_year).fillna(0).to_numpy()
    t["prolific_dev"] = (n_year > CFG["checks"]["prolific_per_year"]) & (t.dev_key != "")
    t["n_developers"] = t.developer.map(lambda d: len(name_list(d)))


def add_reviews(t):
    """Reviews in the first 12 months (counted from one month before release)."""
    h0 = pd.read_csv(SRC / "review_histograms.csv.gz", parse_dates=["date"])
    h0["n"] = h0.up + h0.down
    fetched = set(h0.appid)
    h = h0.dropna(subset=["date"]).merge(t[["appid", "release_date"]], on="appid")
    w = h[(h.date >= h.release_date - pd.DateOffset(months=1)) & (h.date < h.release_date + pd.DateOffset(years=1))]
    agg = w.astype({"n": float, "up": float}).groupby("appid").agg(n12=("n", "sum"), up12=("up", "sum"))
    t["hist_fetched"] = t.appid.isin(fetched)
    t["reviews_12m"] = t.appid.map(agg.n12).where(t.hist_fetched).fillna(0).where(t.hist_fetched)
    up12 = pd.to_numeric(t.appid.map(agg.up12), errors="coerce").astype(float)
    n12 = pd.to_numeric(t.reviews_12m, errors="coerce").astype(float)
    t["positive_12m_share"] = (up12 / n12.where(n12 > 0)).where(n12 > 0)
    t["reviews_window_complete"] = t.release_date + pd.DateOffset(years=1) <= pd.Timestamp(D["data_collection_end"])


def validation_report(t):
    """Printed plausibility checks on the finished table (read only; nothing in the table is changed)."""
    sample = t[~t.is_playtest & t.release_year.between(2018, 2025)]
    print("validation (releases 2018-2025, no playtests):", len(sample), "games")
    for c in ["developer", "publisher", "release_date", "price_usd", "primary_tag", "self_pub_main", "dev_key"]:
        missing = sample[c].isna() | (sample[c].astype(str).str.strip() == "")
        print(f"  missing {c:15s} {missing.mean():6.2%}")
    assert sample.release_date.between(D["sample_start"], D["sample_end"]).all()
    late = t[t.release_date > pd.Timestamp(D["data_collection_end"])]
    # a base-dataset entry can carry a planned (future) date; such games are outside the sample and come
    # after every sample game, so they never act as an earlier release
    print(f"  release dates {t.release_date.min().date()} to {t.release_date.max().date()}; missing "
          f"{t.release_date.isna().sum()}; after data collection end: {len(late)} {late.appid.tolist()}")
    shares = sample.pub_class_main.value_counts(normalize=True)
    print("  publishing classes (main):", ", ".join(f"{k} {v:.1%}" for k, v in shares.items()))
    print(f"  self-published share: strict {sample.self_pub_strict.mean():.1%}, main {sample.self_pub_main.mean():.1%}, "
          f"broad {sample.self_pub_broad.mean():.1%}; in-house group {sample.in_house_group.mean():.1%}")
    assert sample.self_pub_main.dropna().between(0, 1).all() and (sample.price_usd.dropna() >= 0).all()


def main():
    t = universe()
    t["is_playtest"] = t.name.map(is_playtest)
    t["release_date"] = pd.to_datetime(t.release_date)
    t["release_year"] = t.release_date.dt.year
    t["release_quarter"] = t.release_date.map(R.quarter)
    t["is_free"] = (t.price_usd == 0).where(t.price_usd.notna())
    t["price_bin"] = t.price_usd.map(R.price_bin)
    add_storepage(t)
    add_publishing(t)
    add_developer(t)
    add_reviews(t)
    t["primary_genre"] = [R.primary_genre(g, tg) for g, tg in zip(t.genres, t.tags)]
    t["primary_tag"] = t.tags.map(R.primary_tag)
    win = t[~t.is_playtest & t.release_year.between(2018, 2025)]
    top = R.top_tags(win.primary_tag, CFG["categories"]["n_tags"])
    t["tag_category"] = t.primary_tag.where(t.primary_tag.isin(top) | t.primary_tag.isna(), "Other")
    t = t.drop(columns=["tags_csv"])

    assert t.appid.is_unique
    s = t.dropna(subset=["self_pub_strict"])   # self-publishing can only grow from strict to main / broad
    assert (s.self_pub_main >= s.self_pub_strict).all() and (s.self_pub_broad >= s.self_pub_strict).all()
    validation_report(t)
    out = path("analysis_table")
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False, date_format="%Y-%m-%d")
    print(f"analysis table: {len(t)} rows, {t.shape[1]} columns -> {out.relative_to(path('analysis_table').parents[2])}")


if __name__ == "__main__":
    main()
