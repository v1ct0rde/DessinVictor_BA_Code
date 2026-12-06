"""Formats the thesis tables from the results of 02_Code/03_Analysis -> 03_Results/01_Tables/Table_XX.csv
(layout and rounding as printed in the thesis; SEs in parentheses). Tables 1 and A3 are conceptual (no data)."""
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import path  # noqa: E402

R, OUT = path("results"), path("tables")
MINUS = "−"


def rd(x, d=1):
    """Round half up (as in the thesis) and format with thousands separators; '' for missing."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    v = Decimal(str(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    s = f"{v:,.{d}f}"
    return s.replace("-", MINUS)


def sg(x, d=1):
    """Signed: +1.4 / −0.1."""
    s = rd(x, d)
    return s if s.startswith(MINUS) or s == "" else "+" + s


def se(x, d=3):
    return f"({rd(x, d)})" if pd.notna(x) else ""


def pct(x, d=1):
    return rd(100 * x, d) + "%"


def read(name, **kw):
    return pd.read_csv(R / f"{name}.csv", **kw)


def write(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    print("wrote", name)


# Table 2: sample construction
t = read("table_02")
t["Step"] = [s + (f" ({rd(-d, 0)})" if i > 1 and i != 6 else (f" ({rd(-d, 0)} first releases)" if i == 6 else ""))
             for i, (s, d) in enumerate(zip(t.step, t.dropped))]
t["Step"] = [s.replace(" (−", " (−") for s in t.Step]
write(pd.DataFrame({"Step": t.Step, "Games": t.games.map(lambda v: rd(v, 0)), "Developers": t.developers.map(lambda v: rd(v, 0))}), "Table_02")

# Table 3: descriptive statistics
t = read("table_03")
dec = {"SelfPub": 3, "PrevPub": 3, "Post": 3, "Price (USD)": 2, "Prior releases": 2, "Days since previous release": 0}
rows = []
for panel, g in t.groupby("panel"):
    n = g.n.iloc[0]
    rows.append({"Variable": f"Panel {panel}: {'All releases' if panel == 'A' else 'Repeat releases'} (N = {rd(n, 0)})"})
    for _, r in g.iterrows():
        d = dec[r.variable]
        f = (lambda v: rd(v, 2) if v % 1 else rd(v, 0)) if r.variable == "Price (USD)" else (lambda v: rd(v, 0))
        rows.append({"Variable": r.variable, "Mean": rd(r["mean"], d), "SD": rd(r.sd, d), "Min": f(r["min"]),
                     "Median": f(r["median"]), "Max": f(r["max"]),
                     "Mean, PrevPub = 1": "" if r.variable == "PrevPub" else rd(r.mean_pp1, d),
                     "Mean, PrevPub = 0": "" if r.variable == "PrevPub" else rd(r.mean_pp0, d)})
write(pd.DataFrame(rows).fillna(""), "Table_03")

# Table 4: correlations
c = read("table_04", index_col=0)
rows = []
for i, v in enumerate(c.index):
    rows.append({"": f"{i + 1} {v}", **{str(j + 1): rd(c.iloc[i, j], 2) for j in range(i)}})
write(pd.DataFrame(rows).reindex(columns=["", "1", "2", "3", "4", "5"]).fillna(""), "Table_04")

# Table 5: self-published games by type of release
t = read("table_05", index_col=0)
labels = {"first": "First release of a developer", "after_self": "Repeat release, previous game self-published",
          "after_pub": "Repeat release, previous game publisher-backed", "all": "All releases"}
rows = []
for k, r in t.iterrows():
    share = lambda v, n: f"100% (N = {rd(n, 0)})" if k == "all" else pct(v)  # noqa: E731
    rows.append({"Type of release": labels[k], "Share of releases 2018–2022": share(r.share_pre, r.n_pre),
                 "Self-published 2018–2022": pct(r.selfpub_pre), "Share of releases 2024–2025": share(r.share_post, r.n_post),
                 "Self-published 2024–2025": pct(r.selfpub_post), "Change (pp)": sg(r.change_pp)})
rows.append({"Type of release": f"Mix: {rd(t.mix_pp.iloc[0])} pp; within: {rd(t.within_pp.iloc[0])} pp"})
write(pd.DataFrame(rows).fillna(""), "Table_05")

# Table 6: H0
t = read("table_06")
cols = list(t.column)
tab = {"": ["Post", "", "Category FE", "Price controls", "OR (Post)", "Observations", "Developer clusters",
            "R² / Pseudo R²", "Pre-period mean"]}
for i, r in t.iterrows():
    tab[r.column] = [rd(r.coef, 3), se(r.se), "Yes" if i >= 2 else "No", "Yes" if i >= 2 else "No",
                     rd(r.odds_ratio, 2) if i == 3 else "", rd(r.n, 0), rd(r.clusters, 0), rd(r.r2, 3), rd(r.pre_mean, 3)]
write(pd.DataFrame(tab), "Table_06")

# Table 7: releases, developers and self-publishing share (H1)
t = read("table_07").set_index("group")
lab = {"treated": "Treated (previous game publisher-backed)", "control": "Control (previous game self-published)", "total": "Total"}
rows = [{"": "Panel A: Releases / developers", "Pre (2018–Q3 2022)": "", "Post (2023–2025)": "", "Total": ""}]
for g in ["treated", "control", "total"]:
    r = t.loc[g]
    rows.append({"": lab[g], **{h: f"{rd(r[f'{p}_releases'], 0)} / {rd(r[f'{p}_developers'], 0)}"
                                for h, p in [("Pre (2018–Q3 2022)", "pre"), ("Post (2023–2025)", "post"), ("Total", "total")]}})
rows.append({"": "Panel B: Self-publishing share", "Pre (2018–Q3 2022)": "Pre", "Post (2023–2025)": "Post", "Total": "Difference"})
for g, l in [("treated", "Treated"), ("control", "Control")]:
    r = t.loc[g]
    rows.append({"": l, "Pre (2018–Q3 2022)": pct(r.pre_selfpub), "Post (2023–2025)": pct(r.post_selfpub), "Total": sg(r.change_pp) + " pp"})
rows.append({"": "DiD", "Total": sg(t.loc["total", "did_pp"]) + " pp"})
write(pd.DataFrame(rows).fillna(""), "Table_07")

# Table 8: H1 DiD
t = read("table_08")
tab = {"": ["PrevPub × Post", "", "PrevPub", "", "Post", "", "Quarter FE", "Category FE", "Controls (price, prior releases)",
            "OR (PrevPub × Post)", "Observations", "Developer clusters", "R² / Pseudo R²", "Pre-period mean, treated"]}
for i, r in t.iterrows():
    tab[r.column] = [rd(r.treat, 3), se(r.treat_se), rd(r.pp, 3), se(r.pp_se), rd(r.post, 3), se(r.post_se),
                     "No" if i == 0 else "Yes", "No" if i == 0 else "Yes", "Yes" if i >= 2 else "No",
                     rd(r.odds_ratio, 2) if i == 3 else "", rd(r.n, 0), rd(r.clusters, 0), rd(r.r2, 3), rd(r.pre_mean_treated, 3)]
write(pd.DataFrame(tab), "Table_08")

# Table 9: robustness
t = read("table_09")
panels = {"A": "Panel A: Samples", "B": "Panel B: Definition of self-publishing", "C": "Panel C: Period and trends"}
rows, seen = [], set()
for _, r in t.iterrows():
    p = r.panel if isinstance(r.panel, str) else ""
    if p and p not in seen:
        seen.add(p)
        rows.append({"": panels[p]})
    rows.append({"": r.check, "(1) Without controls": f"{rd(r.A_coef, 3)} {se(r.A_se)}",
                 "(2) With controls": f"{rd(r.B_coef, 3)} {se(r.B_se)}" if pd.notna(r.B_coef) else "–",
                 "Releases": rd(r.n, 0), "Developers": rd(r.developers, 0)})
write(pd.DataFrame(rows).fillna(""), "Table_09")

# Table 10: publisher-side checks
t = read("table_10")
heads = {"A": "Panel A: Publishers on Steam, 2018–2022 vs. 2024–2025", "B": "Panel B: Next game after a publisher-backed game (%)",
         "C": "Panel C: Self-published next game by success of the previous game (%)"}
dec = {"Games per publisher and year": 2, "Developers per publisher and year": 2, "Developer studios per publisher-backed game": 2}
rows, seen = [], set()
for _, r in t.iterrows():
    if r.panel not in seen:
        seen.add(r.panel)
        rows.append({"": heads[r.panel]})
    d = dec.get(r.check, 0 if "per year" in r.check else 1)
    rows.append({"": r.check, "Before": rd(r.pre, d), "After": rd(r.post, d),
                 "Difference": sg(r["diff"], d), "t": rd(r.t, 2) if pd.notna(r.t) else "–"})
write(pd.DataFrame(rows).fillna(""), "Table_10")

# Table 11: games 2018-2022 vs 2024-2025
t = read("table_11")
rows = [{"": "Panel A: Game characteristics"}]
for _, r in t.iterrows():
    if r.panel == "B" and rows[-1].get("") != "Panel B: Primary genre (%)" and not any(x.get("") == "Panel B: Primary genre (%)" for x in rows):
        rows.append({"": "Panel B: Primary genre (%)"})
    d = 2 if r.variable in ("Price (USD)", "Supported languages") else 1
    rows.append({"": r.variable, "2018–22": rd(r.pre, d), "2024–25": rd(r.post, d), "Difference": sg(r["diff"], d), "t": rd(r.t, 1)})
write(pd.DataFrame(rows).fillna(""), "Table_11")

# Table 12: AI disclosure and first-year outcomes
t = read("table_12")
a, b = t[t.regressor == "aid"].reset_index(), t[t.regressor == "ai"].reset_index()
names = ["(1) log(1 + reviews)", "(2) At least 10 reviews", "(3) Share of positive reviews"]
tab = {"": ["AI disclosure (development)", "", "Any AI disclosure (separate regression)", "", "Price classes", "Category FE",
            "Quarter FE", "Observations", "Category clusters", "R²", "Share of games with AI disclosure (development)",
            "Mean without AI disclosure"]}
for i, nm in enumerate(names):
    tab[nm] = [rd(a.coef[i], 3), se(a.se[i]), rd(b.coef[i], 3), se(b.se[i]), "Yes", "Yes", "Yes", rd(a.n[i], 0),
               rd(a.clusters[i], 0), rd(a.r2[i], 3), rd(a.share_disclosure[i], 3), rd(a.mean_without[i], 3)]
write(pd.DataFrame(tab), "Table_12")

# Table A1: classification of self-publishing
t = read("table_A1", index_col=0)
lab = {"exact_self": "Developer listed as publisher", "self_empty_publisher": "No publisher listed",
       "normalized_self": "Same name, written differently", "fuzzy_self": "Similar name", "exclusive_label": "Own label",
       "co_published": "Co-published", "third_party": "Third-party publisher", "definition_main": "Main definition",
       "definition_strict": "Strict definition", "definition_broad": "Broad definition"}
write(pd.DataFrame({"Case": [lab[k] for k in t.index], "Releases": t.releases.map(lambda v: rd(v, 0)),
                    "%": t.share.map(lambda v: rd(100 * v, 1))}), "Table_A1")

# Table A2: categories
t = read("table_A2")
for c in t.columns[1:]:
    t[c] = t[c].map(lambda v: rd(v, 0))
write(t.rename(columns={"category": "Category (primary tag)", "releases_tagged": "Releases with a primary tag",
                        "repeat_releases": "Repeat releases", "prevpub1": "of which PrevPub = 1"}), "Table_A2")

# Table B1: event-study coefficients
t = read("table_B1")
tests = read("table_B1_tests").set_index("column")
cols = ["(1) ref 2022", "(2) ref 2022, controls", "(3) ref 2021", "(4) ref 2018-2022", "(5) net of pre-trend"]
heads = ["(1) Ref. 2022", "(2) Ref. 2022, controls", "(3) Ref. 2021", "(4) Ref. 2018–2022", "(5) Net of pre-trend"]
rows = []
for y in range(2018, 2026):
    r = {"Release year": y}
    for c, h in zip(cols, heads):
        z = t[(t.column == c) & (t.year.astype(str) == str(y))]
        if len(z):
            r[h] = f"{rd(100 * z.coef.iloc[0], 2)} ({rd(100 * z.se.iloc[0], 2)})"
        else:
            r[h] = "Ref." if (c.startswith("(4)") or (c[:3] in ("(1)", "(2)") and y == 2022) or (c.startswith("(3)") and y == 2021)) else "–"
    rows.append(r)
rows.append({"Release year": "Joint test 2018–2021 (p)", heads[0]: rd(tests.loc[cols[0], "joint_p_2018_2021"], 2),
             heads[1]: rd(tests.loc[cols[1], "joint_p_2018_2021"], 2)})
tr = t[(t.column == cols[4]) & (t.year == "trend per year")].iloc[0]
rows.append({"Release year": "Pre-trend per year", heads[4]: f"{rd(100 * tr.coef, 2)} ({rd(100 * tr.se, 2)})"})
rows.append({"Release year": "Control variables", **dict(zip(heads, ["No", "Yes", "No", "No", "No"]))})
rows.append({"Release year": "Observations", **{h: rd(tests.loc[c, "n"], 0) for c, h in zip(cols, heads)}})
rows.append({"Release year": "Developer clusters", **{h: rd(tests.loc[c, "clusters"], 0) for c, h in zip(cols, heads)}})
write(pd.DataFrame(rows).fillna(""), "Table_B1")

# Table B2: balance and composition
t = read("table_B2")
rows = []
for _, r in t.iterrows():
    v = r.variable
    if v in ("Free game", "Early Access"):
        f = lambda x: rd(100 * x, 1)  # noqa: E731
        ch = f"{rd(100 * r.change, 1)} ({rd(100 * r.change_se, 1)})"
        v = v + " (%)"
    else:
        d = 3 if v.startswith("log") else (1 if v.startswith("Days") else 2)
        f = lambda x, d=d: rd(x, d)  # noqa: E731
        ch = f"{rd(r.change, d)} ({rd(r.change_se, d)})"
    rows.append({"Variable": v, "PrevPub = 1": f(r.treated_pre), "PrevPub = 0": f(r.control_pre),
                 "Normalized difference": rd(r.normalized_difference, 2), "Change after 2022": ch})
write(pd.DataFrame(rows), "Table_B2")

# Table B3: control variables of Table 8, column (3)
t = read("table_B3")
lab = {"free": "Free", "lt5": "Below USD 5", "5to10": "USD 5 to below 10", "10to20": "USD 10 to below 20", "ge20": "USD 20 and above",
       "0": "0 (released on the same day as the previous game)", "1": "1", "2": "2", "3-5": "3–5", "6-10": "6–10", ">10": "More than 10"}
rows = []
for var, head in [("price_bin", "Price class (reference: below USD 5, {} releases)"), ("nb", "Prior releases (reference: 1, {} releases)")]:
    g = t[t.variable == var]
    ref = g[g.coef.isna()]
    rows.append({"Variable": head.format(rd(ref.releases.iloc[0], 0))})
    rows += [{"Variable": lab[r["class"]], "Coefficient": rd(r.coef, 3), "Standard error": rd(r.se, 3), "Releases": rd(r.releases, 0)}
             for _, r in g[g.coef.notna()].iterrows()]
rows += [{"Variable": "Quarter fixed effects", "Coefficient": rd(t[t.variable == "quarter_fe"].releases.iloc[0], 0)},
         {"Variable": "Category fixed effects", "Coefficient": rd(t[t.variable == "category_fe"].releases.iloc[0], 0)}]
write(pd.DataFrame(rows).fillna(""), "Table_B3")

# Table C1 (printed as "Table C"): publishers and publishing ties by year
t = read("table_C").set_index("year")
spec = [("Panel A: Publishers", None, None), ("Active publishers", "active_publishers", 0), ("Games per publisher", "games_per_publisher", 3),
        ("Games by the ten largest publishers (%)", "top10_share", "p"), ("Publisher-backed games", "publisher_backed_games", 0),
        ("of which first releases", "of_which_first_releases", 0), ("Developer studios per publisher-backed game", "studios_per_publisher_backed_game", 3),
        ("Panel B: Next game after a publisher-backed game (%)", None, None), ("Same publisher", "next_same_publisher", "p"),
        ("Different publisher", "next_different_publisher", "p"), ("Self-published", "next_self_published", "p")]
rows = []
for lab_, col, d in spec:
    r = {"": lab_}
    if col:
        r.update({str(y): rd(100 * v, 1) if d == "p" else rd(v, d) for y, v in t[col].items()})
    rows.append(r)
write(pd.DataFrame(rows).fillna(""), "Table_C1")

# Table D1: by publishing mode and first releases
t = read("table_D1", index_col=0)
cols = [("self", "Self-published"), ("publisher", "Publisher-backed"), ("first", "First releases")]
spec = [("Panel A: Game characteristics", None, None), ("Games", "games", 0), ("Price (USD)", "price_mean", 2),
        ("Free games (%)", "free_pct", 1), ("Early Access (%)", "early_access_pct", 1), ("Supported languages, mean", "languages_mean", 2),
        ("Supported languages, median", "languages_median", 0), ("Panel B: Primary genre (%)", None, None)] + \
       [(g, f"genre_{g}_pct", 1) for g in ["Action", "Casual", "Adventure", "Strategy", "RPG", "Simulation"]] + \
       [("Panel C: First-year reviews", None, None), ("Games with a complete first year", "reviews_games", 0),
        ("Median reviews", "reviews_median", 0), ("At least 10 reviews (%)", "ge10_pct", 1), ("No reviews (%)", "zero_pct", 1),
        ("Positive reviews, games with at least 10 reviews (%)", "positive_ge10_pct", 1),
        ("Positive reviews, games with at least 1 review (%)", "positive_any_pct", 1)]
rows = []
for lab_, key, d in spec:
    r = {"": lab_}
    if key:
        for g, gl in cols:
            for p, pl in [("pre", "2018–22"), ("post", "2024–25")]:
                r[f"{gl} {pl}"] = rd(t.loc[key, f"{g}_{p}"], d)
    rows.append(r)
write(pd.DataFrame(rows).fillna(""), "Table_D1")

# Table D2: next game after a publisher-backed game
t = read("table_D2")
groups = [("same_publisher", "Same publisher"), ("different_publisher", "Different publisher"),
          ("with_publisher", "All with a publisher"), ("self_published", "Self-published")]
rows = []
for p, head in [(0.0, "Panel A: Next game released before 2023"), (1.0, "Panel B: Next game released 2023–2025")]:
    z = t[t.post == p].set_index("group")
    rows.append({"": head})
    for lab_, f in [("Releases", lambda r: rd(r.releases, 0)), ("Median reviews, next game", lambda r: rd(r.median_next, 1 if r.median_next % 1 else 0)),
                    ("Median reviews, previous game", lambda r: rd(r.median_prev, 1 if r.median_prev % 1 else 0)),
                    ("Change in log(1 + reviews)", lambda r: f"{rd(r.mean_dlog, 2)} ({rd(r.se_dlog, 2)})"),
                    ("Positive reviews, at least 10 reviews (%)", lambda r: rd(r.positive_ge10_pct, 1))]:
        rows.append({"": lab_, **{gl: f(z.loc[g]) for g, gl in groups}})
    rows.append({"": "t (positive reviews, self-published vs. all with a publisher)", "Self-published": rd(z.loc["t_positive_self_vs_publisher", "mean_dlog"], 2)})
write(pd.DataFrame(rows).fillna(""), "Table_D2")

# Table D3: AI disclosure
t = read("table_D3").set_index("group")
lab = {"2024": "Released in 2024", "2025": "Released in 2025", "self_published": "Self-published", "publisher_backed": "Publisher-backed",
       "all": "All", "after_pub_self_published": "Self-published", "after_pub_with_publisher": "Again with a publisher"}
rows = [{"": "Panel A: By year and publishing mode"}]
rows += [{"": lab[g], "Games checked": rd(t.loc[g, "games_checked"], 0), "Any AI disclosure (%)": rd(t.loc[g, "any_pct"], 1),
          "Development (%)": rd(t.loc[g, "dev_pct"], 1)} for g in ["2024", "2025", "self_published", "publisher_backed", "all"]]
rows.append({"": "Panel B: Next game after a publisher-backed game"})
rows += [{"": lab[g], "Games checked": rd(t.loc[g, "games_checked"], 0), "Any AI disclosure (%)": rd(t.loc[g, "any_pct"], 1),
          "Development (%)": rd(t.loc[g, "dev_pct"], 1)} for g in ["after_pub_self_published", "after_pub_with_publisher"]]
for g, l in [("difference", "Difference (pp)"), ("difference_with_controls", "Difference with controls (pp)")]:
    r = t.loc[g]
    rows.append({"": l, "Any AI disclosure (%)": f"{rd(r.any_pct, 2)} ({rd(r.any_se, 2)})", "Development (%)": f"{rd(r.dev_pct, 2)} ({rd(r.dev_se, 2)})"})
rows.append({"": "Supported languages: with / without any AI disclosure",
             "Any AI disclosure (%)": f"{rd(t.loc['with_disclosure', 'languages_mean'], 2)} / {rd(t.loc['without_disclosure', 'languages_mean'], 2)}"})
write(pd.DataFrame(rows).fillna(""), "Table_D3")
