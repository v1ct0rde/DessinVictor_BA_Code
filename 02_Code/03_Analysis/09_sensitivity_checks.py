"""Additional sensitivity and validation checks (not reported in the thesis tables; no definition or default changes).
Each check recomputes one classification step with an alternative rule, rebuilds the DiD sample exactly as in
common.build and reruns the main DiD without controls (A, Table 8 col. 1) and with controls (B, Table 8 col. 3).

  own label    alternative: every earlier release of the publisher shares >= 1 developer with the current game
               (main rule: the developers common to ALL earlier releases include one of the current game's)
  in-house     publisher counts and large-publisher threshold from releases 2018-2022 only (main: 2018-2025)
  prefix rule  same_studio() without the common-beginning rule (main: shorter normalized name >= 5 characters
               and a prefix of the other -> 100)
  multi-dev    without games with more than one listed developer / whose previous game had more than one
  reviews      coverage of the first-year review window (monthly bins) and truncation at data_collection_end

Outputs (03_Results/): 01_Tables/Table_robust_inhouse_pre2023.csv, Table_robust_no_prefix_rule.csv,
Table_robust_multidev.csv, Table_robust_own_label_alt.csv; validation_prefix_matches.csv;
03_Robustness_and_checks/sensitivity_checks_report.txt (all counts printed below).
"""
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from common import CFG, build, did_ab, load_table, path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_Preparation"))
import rules as R  # noqa: E402
from names import keys  # noqa: E402

D = CFG["dates"]
TABLES, RESULTS = path("tables"), path("results")
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def did_row(label, d):
    r = did_ab(d)
    return {"specification": label, "coef_no_controls": r["A_coef"], "se_no_controls": r["A_se"],
            "coef_controls": r["B_coef"], "se_controls": r["B_se"], "n": r["n"], "developers": r["developers"]}


def own_labels_each_earlier(devs, pubs, releases, history):
    """Alternative own-label rule: publishers without earlier releases, or each of whose strictly earlier
    releases shares at least one developer with this game (same-day releases do not judge each other)."""
    rows = defaultdict(list)
    for i, (d, p, r, h) in enumerate(zip(devs, pubs, releases, history)):
        dk = keys(d)
        if pd.isna(r) or not dk:
            continue
        for pk in keys(p):
            rows[pk].append((r, i, dk, h))
    result = [set() for _ in range(len(devs))]
    for pk, games in rows.items():
        games.sort(key=lambda x: x[0])
        earlier, j = [], 0
        while j < len(games):
            same = [g for g in games[j:] if g[0] == games[j][0]]
            for _, i, dk, _ in same:
                if all(e & dk for e in earlier):
                    result[i].add(pk)
            earlier += [dk for _, _, dk, h in same if h]
            j += len(same)
    return result


def publishing(t, strict=None, own=None, window=(2018, 2025)):
    """Replicates 01_build_analysis_table.add_publishing with optional alternative inputs.
    Returns pub_class_main, self_pub_main, in_house_group, publisher_size, threshold."""
    hist = ~t.is_playtest
    strict = t.pub_class_strict if strict is None else strict
    if own is None:
        own = R.own_labels_at_release(t.developer.tolist(), t.publisher.tolist(), t.release_date.tolist(), hist.tolist())
    cls = pd.Series([R.apply_own_label(s, p, e) for s, p, e in zip(strict, t.publisher, own)], index=t.index)
    w_mask = hist & t.release_date.dt.year.between(*window)
    counts = R.publisher_counts(t.publisher[w_mask])
    third = {k for p, c in zip(t.publisher[w_mask], cls[w_mask]) if c == "third_party" for k in keys(p)}
    thr = R.large_threshold({k: counts[k] for k in third}, CFG["publishing"]["large_publisher_top_share"])
    size = pd.Series([R.publisher_size(p, counts) for p in t.publisher], index=t.index)
    inh = pd.Series([R.in_house_group(c, s, thr) for c, s in zip(cls, size)], index=t.index)
    return cls, cls.map(R.is_self), inh, size, thr


def variant(t, cls, selfp, inh):
    v = t.copy()
    v["pub_class_main"], v["self_pub_main"], v["in_house_group"] = cls, selfp, inh
    return v


t = load_table()
# names such as "None" / "N/A" are publisher names in the build (pandas would read them as missing)
raw = pd.read_csv(path("analysis_table"), usecols=["appid", "developer", "publisher"], keep_default_na=False, dtype=str)
assert (raw.appid.astype(int).to_numpy() == t.appid.to_numpy()).all()
t["developer"], t["publisher"] = raw.developer.to_numpy(), raw.publisher.to_numpy()
base = build(t)
BASE = did_row("Baseline (thesis definition)", base)
say(f"baseline DiD sample: {BASE['n']} releases, {BASE['developers']} developers; "
    f"A = {BASE['coef_no_controls']:.4f} ({BASE['se_no_controls']:.4f}), B = {BASE['coef_controls']:.4f} ({BASE['se_controls']:.4f})")

# replication check: the recomputation reproduces the shipped classification exactly
cls0, self0, inh0, size0, thr0 = publishing(t)
assert (cls0.fillna("") == t.pub_class_main.fillna("")).all()
assert (inh0 == t.in_house_group).all() and (size0 == t.publisher_size).all()
say(f"recomputed pub_class_main / in_house_group identical to the analysis table (threshold {thr0})")
in_base = t.appid.isin(base.appid)

# --- 2. own-label rule ----------------------------------------------------------------------------------
say("\n[own label] alternative: each earlier release shares >= 1 developer with the current game")
own_alt = own_labels_each_earlier(t.developer.tolist(), t.publisher.tolist(), t.release_date.tolist(),
                                  (~t.is_playtest).tolist())
cls1, self1, inh1, _, thr1 = publishing(t, own=own_alt)
diff = (cls1.fillna("") != cls0.fillna(""))
say(f"games classified differently: {int(diff.sum())} (all years); self-published changes: "
    f"{int((self1.fillna(-1) != self0.fillna(-1)).sum())}; threshold {thr1}")
say(f"  of these in the baseline DiD sample (34,330): {int((diff & in_base).sum())}")
say("  class transitions:", dict(pd.crosstab(cls0[diff], cls1[diff]).stack().loc[lambda x: x > 0]))
alt = build(variant(t, cls1, self1, inh1))
own_rows = [BASE, did_row("Own label: each earlier release shares a developer", alt)]
say(f"  alt DiD sample {len(alt)} releases; entering {int((~alt.appid.isin(base.appid)).sum())}, "
    f"leaving {int((~base.appid.isin(alt.appid)).sum())}, y changed for "
    f"{int((alt.set_index('appid').y != base.set_index('appid').y.reindex(alt.appid)).sum())}")
pd.DataFrame(own_rows).to_csv(TABLES / "Table_robust_own_label_alt.csv", index=False)

# --- 3. in-house exclusion with publisher counts before 2023 ------------------------------------------------
say("\n[in-house] publisher counts and large-publisher threshold from releases 2018-2022")
cls2, self2, inh2, _, thr2 = publishing(t, window=(2018, 2022))
ch = inh2 != inh0
say(f"threshold: {thr0} releases (2018-2025) -> {thr2} releases (2018-2022)")
win = t.release_date.between(D["sample_start"], D["sample_end"]) & ~t.is_playtest & t.self_pub_main.notna()
say(f"in_house_group changes (all games): {int(ch.sum())}; in the 2018-2025 main-sample universe: "
    f"{int((ch & win).sum())} games ({int((~inh0 & inh2 & win).sum())} newly excluded, "
    f"{int((inh0 & ~inh2 & win).sum())} newly included), {t[ch & win].dev_key.nunique()} developers")
alt = build(variant(t, cls2, self2, inh2))
moved = set(alt.appid) ^ set(base.appid)
say(f"DiD sample: {len(base)} -> {len(alt)} releases; {len(moved)} releases change status, "
    f"{t[t.appid.isin(moved)].dev_key.nunique()} developers")
pd.DataFrame([BASE, did_row("In-house group: publisher counts 2018-2022", alt)]).to_csv(
    TABLES / "Table_robust_inhouse_pre2023.csv", index=False)

# --- 4. prefix rule ---------------------------------------------------------------------------------------
say("\n[prefix rule] same_studio() without the common-beginning rule")
same_studio_main = R.same_studio


def same_studio_no_prefix(d, p):
    if not d or not p:
        return 0.0
    return max(R.fuzz.ratio(d, p), R.fuzz.token_set_ratio(d, p) if min(len(d), len(p)) >= R.P["prefix_min_chars"] else 0)


R.same_studio = same_studio_no_prefix
strict3 = pd.Series([R.pub_class_strict(d, p) for d, p in zip(t.developer, t.publisher)], index=t.index)
R.same_studio = same_studio_main
cls3, self3, inh3, _, thr3 = publishing(t, strict=strict3)
sch = strict3.fillna("") != t.pub_class_strict.fillna("")
only_prefix = (t.self_pub_main == 1) & (self3 == 0)
say(f"name-matching class changes without prefix rule: {int(sch.sum())} games "
    f"({dict(pd.crosstab(t.pub_class_strict[sch], strict3[sch]).stack().loc[lambda x: x > 0])})")
say(f"self-published only because of the prefix rule (main definition): {int(only_prefix.sum())} games, "
    f"{int((only_prefix & win).sum())} in 2018-2025, {int((only_prefix & in_base).sum())} in the DiD sample; "
    f"(threshold without prefix rule: {thr3})")
pairs = t[sch].assign(pairs=[[(d, p) for p in R.split_names(pp) for d in R.split_names(dd)
                              if same_studio_main(R.norm(d), R.norm(p)) == 100
                              and same_studio_no_prefix(R.norm(d), R.norm(p)) < R.P["fuzzy_threshold"]]
                             for dd, pp in zip(t.developer[sch], t.publisher[sch])]).explode("pairs").dropna(subset=["pairs"])
pairs["dev"], pairs["pub"] = pairs.pairs.str[0], pairs.pairs.str[1]
pairs["self_only_prefix"] = pairs.appid.isin(t.appid[only_prefix])
pairs["in_did"] = pairs.appid.isin(base.appid)
vp = (pairs.groupby(["dev", "pub"]).agg(n_games=("appid", "nunique"), n_self_only_prefix=("self_only_prefix", "sum"),
                                       n_in_did_sample=("in_did", "sum"))
      .reset_index().rename(columns={"dev": "developer", "pub": "publisher"}).sort_values("n_games", ascending=False))
vp.to_csv(path("results").parent / "validation_prefix_matches.csv", index=False)
say(f"developer-publisher pairs matched only by the prefix rule: {len(vp)} pairs, {pairs.appid.nunique()} games")
alt = build(variant(t, cls3, self3, inh3))
say(f"DiD sample without prefix rule: {len(alt)} releases")
pd.DataFrame([BASE, did_row("Without prefix rule in name matching", alt)]).to_csv(
    TABLES / "Table_robust_no_prefix_rule.csv", index=False)

# --- 5. multiple developers ---------------------------------------------------------------------------------
say("\n[multi-developer]")
h = t[~t.is_playtest & t.dev_key.notna() & t.self_pub_main.notna()].sort_values(["dev_key", "release_date", "appid"])
prev_ndev = pd.Series(h.groupby("dev_key").n_developers.shift().to_numpy(), index=h.appid)
b = base.copy()
b["prev_ndev"] = b.appid.map(prev_ndev)
md = [BASE, did_row("Only games with one listed developer", b[b.n_developers <= 1]),
      did_row("Only games whose previous game had one listed developer", b[b.prev_ndev <= 1]),
      did_row("Both (game and previous game one developer)", b[(b.n_developers <= 1) & (b.prev_ndev <= 1)])]
for r in md[1:]:
    say(f"  {r['specification']}: n = {r['n']}")
say(f"  multi-developer games in DiD sample: {int((b.n_developers > 1).sum())}; previous game multi-developer: "
    f"{int((b.prev_ndev > 1).sum())}")
pd.DataFrame(md).to_csv(TABLES / "Table_robust_multidev.csv", index=False)
# identity splitting: developer keys that lead some games but appear only in non-first position in others
nf = t[~t.is_playtest & (t.n_developers > 1)].developer.map(lambda d: [k for k in list(dict.fromkeys(
    R.split_names(d)))[1:]]).explode().dropna().map(lambda x: next(iter(keys(x)), None)).dropna()
lead = set(t.dev_key.dropna())
nf_lead = nf[nf.isin(lead)]
did_keys = set(base.dev_key)
say(f"  non-first developer mentions: {len(nf)} ({nf.nunique()} keys); keys that are also a first-listed developer "
    f"elsewhere: {nf_lead.nunique()} keys, {len(nf_lead)} mentions; of these keys in the DiD sample: "
    f"{len(set(nf_lead) & did_keys)} of {len(did_keys)} developers")

# --- 6. review window ---------------------------------------------------------------------------------------
say("\n[reviews] window: histogram bins dated from release - 1 month to < release + 12 months")
hist_rev = pd.read_csv(path("store_collection") / "review_histograms.csv.gz", parse_dates=["date"])
rollup = hist_rev.groupby("appid").rollup_type.agg(lambda x: "/".join(sorted(set(x))))
say(f"  histogram rows {len(hist_rev)}; games {len(rollup)}; rollup per game {rollup.value_counts().to_dict()} "
    f"(no game mixes monthly and weekly bins, so no double counting); last bin {hist_rev.date.max().date()}")
merged = hist_rev.dropna(subset=["date"]).merge(t[["appid", "release_date"]], on="appid")
in_window = merged[(merged.date >= merged.release_date - pd.DateOffset(months=1))
                   & (merged.date < merged.release_date + pd.DateOffset(years=1))]
bins_per_game = in_window.groupby("appid").size()
universe = t[win & t.hist_fetched].copy()
universe["bins"] = universe.appid.map(bins_per_game).fillna(0).astype(int)
universe["rollup"] = universe.appid.map(rollup).fillna("none")
for kind, g in universe.groupby("rollup"):
    q = g.bins.quantile([0, .25, .5, .75, 1]).astype(int).tolist()
    say(f"  {kind}: {len(g)} games; bins in window min/p25/median/p75/max {q}; zero bins {int((g.bins == 0).sum())}")
# Steam returns only bins with reviews, so few bins mostly means few reviews, not missing data.
# Monthly bins are dated on the 1st: the first bin counted is the first month start >= release - 1 month
# (usually the release month), the last one is the month of release + 12 months, which can add up to one
# month of reviews after the 12-month mark; weekly bins overshoot by at most one week.
trunc = universe[~universe.reviews_window_complete]
say(f"  games with window not complete at {D['data_collection_end']}: {len(trunc)} "
    f"(release dates {trunc.release_date.min().date()} to {trunc.release_date.max().date()})")
treated = base[base.pp == 1]
say(f"  DiD treated games with incomplete window: {int((~treated.reviews_window_complete).sum())}; Table D2 keeps only "
    f"reviews_window_complete & hist_fetched -> {int((treated.reviews_window_complete & treated.hist_fetched).sum())} "
    f"games before the previous-game filter; incomplete games in Table D2: 0 by construction")

(RESULTS / "sensitivity_checks_report.txt").write_text("\n".join(LOG) + "\n")
print("wrote sensitivity tables and report")
