"""Numbers in the thesis text that are not shown in a table or figure -> 03_Results/01_Tables/Text_numbers.csv
(section, description, value). Run after 01-07 (some numbers are read from their results)."""
import numpy as np
import pandas as pd
from scipy import stats

from common import CFG, D, did_sample, es_sample, feols, load_table, main_sample, path, tagged, tobool

R = path("results")
t = load_table()
m = main_sample(t)
s_es = es_sample(m)
s = did_sample(s_es)
pre, post = m[m.period == "pre"], m[m.period == "post"]
rows = []


def add(section, description, value, decimals=1):
    rows.append({"section": section, "description": description, "value": round(float(value), decimals)})


# 4.1 / 4.2 data
for yr in (2024, 2025):
    a = m[(m.yr == yr) & m.ai_checked]
    add("4.1", f"Games released in {yr} with an AI disclosure (% of retrieved store pages)", 100 * tobool(a.ai_disclosed).mean())
add("4.2", "Store page retrieved (% of main sample)", 100 * m.ai_checked.mean())
untagged = m[~m.index.isin(tagged(m).index)]
add("4.2", "Self-published, games without a primary tag (%)", 100 * untagged.y.mean())
add("4.2", "Self-published, games with a primary tag (%)", 100 * tagged(m).y.mean())
add("4.2", "Developers with exactly one release 2018-2025 (%)", 100 * (m.groupby("dev_key").size() == 1).mean(), 0)
add("4.2", "DiD sample: releases per developer", len(s) / s.dev_key.nunique())
add("4.2", "DiD sample: releases by prolific developers (>10 releases in a year, %)", 100 * s.prolific_dev.mean(), 0)
# 4.3 variables
add("4.3", "Releases on the same day as the developer's previous game (DiD sample, ordered by appid)", (s.gap == 0).sum(), 0)
a1 = pd.read_csv(R / "table_A1.csv", index_col=0)
add("4.3", "Developer listed as publisher or no publisher listed (%)", 100 * a1.loc[["exact_self", "self_empty_publisher"], "share"].sum())
add("4.3", "Same firm, written differently (normalized or similar name, %)", 100 * a1.loc[["normalized_self", "fuzzy_self"], "share"].sum())
# 4.4 descriptives and Figure 1
add("4.4", "Median price (USD), main sample", m.price_usd.median(), 2)
add("4.4", "First releases (% of main sample)", 100 * m.prev_y.isna().mean(), 0)
q = pd.read_csv(R / "figure_1_data.csv")
qp = q[q.quarter < "2023"]
add("4.4", "Quarterly self-published share 2018-2022: minimum (%)", 100 * qp.self_pub_share.min())
add("4.4", "Quarterly self-published share 2018-2022: maximum (%)", 100 * qp.self_pub_share.max())
add("4.4", "Quarterly self-published share 2024-2025: minimum (%)", 100 * q[q.quarter >= "2024"].self_pub_share.min())
add("4.4", "Quarterly self-published share 2024-2025: maximum (%)", 100 * q[q.quarter >= "2024"].self_pub_share.max())
d = m[m.period != "transition"].copy()
d["p"] = (d.period == "post").astype(float)
f = feols("y ~ p", d)
add("4.4", "Self-published share 2024-2025 minus 2018-2022 (pp)", 100 * f.coef()["p"])
add("4.4", "  SE, clustered by developer (pp)", 100 * f.se()["p"])
n = m.groupby("yr").size()
add("4.4", "Releases in 2018", n[2018], 0)
add("4.4", "Releases in 2025", n[2025], 0)
add("4.4", "Releases 2024-2025 by developers whose first game was released in 2023 or later (%)",
    100 * (post.dev_first_release >= D["post_start"]).mean(), 0)
g = pd.read_csv(R / "figure_2_data.csv")
for pp, lab in [(0, "after a self-published game"), (1, "after a publisher-backed game")]:
    z = g[(g.pp == pp) & (g.year <= 2022)] if pp else g[g.pp == pp]
    add("4.4", f"Figure 2: yearly self-published share {lab}, {'2018-2022' if pp else '2018-2025'}: minimum (%)", 100 * z.self_pub_share.min())
    add("4.4", f"Figure 2: yearly self-published share {lab}, {'2018-2022' if pp else '2018-2025'}: maximum (%)", 100 * z.self_pub_share.max())
for yr in (2023, 2024, 2025):
    add("4.4", f"Figure 2: self-published share after a publisher-backed game, {yr} (%)", 100 * g[(g.pp == 1) & (g.year == yr)].self_pub_share.iloc[0])
# 5.1 / 5.3
tp = s[(s.pp == 1) & (s.post == 1)]
add("5.3", "Treated post-period games whose previous game was released in 2023 or later (%)", 100 * (tp.prev_date >= D["post_start"]).mean(), 0)
add("5.2", "Comparison group, self-published share before 2023 (%)", 100 * s[(s.pp == 0) & (s.post == 0)].y.mean())
b1 = pd.read_csv(R / "table_B1.csv")
tests = pd.read_csv(R / "table_B1_tests.csv")
pre_es = b1[(b1.column == "(1) ref 2022") & (b1.year.astype(str) < "2022")]
add("5.3", "Event study, 2018-2021 coefficients: minimum (pp)", 100 * pre_es.coef.min())
add("5.3", "Event study, 2018-2021 coefficients: maximum (pp)", 100 * pre_es.coef.max())
add("5.3", "Joint test 2018-2021, without controls (p)", tests.joint_p_2018_2021[0], 2)
add("5.3", "Joint test 2018-2021, with controls (p)", tests.joint_p_2018_2021[1], 2)
es12 = b1[b1.column.isin(["(1) ref 2022", "(2) ref 2022, controls"])]
add("5.3", "Event study SEs: minimum (pp)", 100 * es12.se.min())
add("5.3", "Event study SEs: maximum (pp)", 100 * es12.se.max())
# 6.1 entry
ent = post.dev_first_release >= D["post_start"]
add("6.1", "Self-published share of games 2024-2025 by developers who entered in 2023 or later (%)", 100 * post[ent].y.mean())
both = set(pre.dev_key.dropna()) & set(post.dev_key.dropna())
bb = d[d.dev_key.isin(both)]
add("6.1", "Developers with releases in both periods (identified by developer key)", len(both), 0)
add("6.1", "  their self-published share 2018-2022 (%)", 100 * bb[bb.p == 0].y.mean())
add("6.1", "  their self-published share 2024-2025 (%)", 100 * bb[bb.p == 1].y.mean())
# 6.2 / 6.3
t8 = pd.read_csv(R / "table_08.csv")
add("6.2", "Table 8 (1): 95% CI lower bound (pp)", 100 * t8.ci_low[0])
add("6.2", "Table 8 (1): 95% CI upper bound (pp)", 100 * t8.ci_high[0])
add("6.2", "Table 8 (4): odds ratio, 95% CI lower bound", t8.ci_low[3], 2)
add("6.2", "Table 8 (4): odds ratio, 95% CI upper bound", t8.ci_high[3], 2)
for yr in (2023, 2024, 2025):
    r = b1[(b1.column == "(1) ref 2022") & (b1.year.astype(str) == str(yr))].iloc[0]
    add("6.3", f"Event study {yr}: 95% CI lower bound (pp)", 100 * r.ci_low)
    add("6.3", f"Event study {yr}: 95% CI upper bound (pp)", 100 * r.ci_high)
# 6.4.2 publishers
c = pd.read_csv(R / "table_C.csv").set_index("year")
add("6.4.2", "Third-party publishers active in 2018", c.active_publishers[2018], 0)
add("6.4.2", "Third-party publishers active in 2022", c.active_publishers[2022], 0)
add("6.4.2", "Third-party publishers active in 2025", c.active_publishers[2025], 0)
add("6.4.2", "Publisher-backed games in 2022", c.publisher_backed_games[2022], 0)
add("6.4.2", "Publisher-backed games in 2025", c.publisher_backed_games[2025], 0)
# 7 exploratory
add("7", "Games 2024-2025 with a complete first year (%)", 100 * post.reviews_window_complete.mean())
pt = {p: x.primary_tag for p, x in [("pre", pre), ("post", post)]}
for p in ("pre", "post"):
    add("7.1", f"Primary tag Horror, {p} (% of games with a primary tag)", 100 * (pt[p] == "Horror")[pt[p].notna()].mean())
    tc = (pre if p == "pre" else post).tag_category
    add("7.1", f"Primary tag outside the 50 largest categories, {p} (%)", 100 * (tc == "Other")[tc.notna()].mean())
d1 = pd.read_csv(R / "table_D1.csv", index_col=0)
add("7.1", "First releases: supported languages 2018-2022", d1.loc["languages_mean", "first_pre"])
add("7.1", "First releases: supported languages 2024-2025", d1.loc["languages_mean", "first_post"])
cp, cq = [x[x.reviews_window_complete & x.hist_fetched & x.reviews_12m.notna()] for x in (pre, post)]
MIN_R = CFG["checks"]["min_reviews_rating"]
a, b = cp[cp.reviews_12m >= MIN_R].positive_12m_share, cq[cq.reviews_12m >= MIN_R].positive_12m_share
add("7.2", "Positive reviews, games with at least 10 reviews: t (2024-2025 vs 2018-2022)", stats.ttest_ind(b, a, equal_var=False).statistic)
d3 = pd.read_csv(R / "table_D3.csv").set_index("group")
add("7.3", "Supported languages, games with an AI disclosure", d3.loc["with_disclosure", "languages_mean"])
add("7.3", "Supported languages, games without an AI disclosure", d3.loc["without_disclosure", "languages_mean"])
t12 = pd.read_csv(R / "table_12.csv")
add("7.3", "AI disclosure (development) and first-year reviews: exp(coef) - 1 (%)", 100 * (np.exp(t12.coef[0]) - 1), 0)
d2 = pd.read_csv(R / "table_D2.csv").set_index(["post", "group"])
sp0, sp1 = d2.loc[(0.0, "self_published")], d2.loc[(1.0, "self_published")]
add("7.4", "Self-published after a publisher-backed game: change in log reviews, 2023-2025 minus before (thesis: -0.27)", sp1.mean_dlog - sp0.mean_dlog, 2)
add("7.4", "  SE (independent periods)", np.hypot(sp1.se_dlog, sp0.se_dlog), 2)
add("7.4", "Self-published after a publisher-backed game 2023-2025: exp(mean change) - 1 (%)", 100 * (np.exp(sp1.mean_dlog) - 1), 0)

out = pd.DataFrame(rows)
out.to_csv(path("tables") / "Text_numbers.csv", index=False)
print(out.to_string(index=False))
