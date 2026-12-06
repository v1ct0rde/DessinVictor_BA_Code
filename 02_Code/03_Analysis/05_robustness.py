"""Section 6.4.1 and Appendix B2: robustness of the H1 estimate (Table 9) and balance / composition (Table B2).
Each check without controls (A) and with the controls of Table 8, column (3) (B)."""
import numpy as np
import pandas as pd

from common import (CFG, build, did_sample, es_sample, feols, load_table, main_sample, previous_publisher_active,
                    save, did_ab)

t = load_table()
s_es = es_sample(main_sample(t))
m = did_sample(s_es)
C = CFG["checks"]

rows = []


def check(panel, label, d, **kw):
    rows.append({"panel": panel, "check": label, **did_ab(d, **kw)})


check("", "Main estimate", m)
# Panel A: samples
check("A", "Without prolific developers", m[~m.prolific_dev])
check("A", "Without releases on the same day as the previous game", m[m.gap > 0])
check("A", "Next game within two years of the previous game", m[m.gap <= C["next_game_within_days"]])
check("A", "Developers with a first release before 2023", m[m.dev_first_release < CFG["dates"]["post_start"]])
check("A", "Previous game released before 2023", m[m.prev_date < CFG["dates"]["post_start"]])
tr = m[m.pp == 1]
active = previous_publisher_active(tr, t)
check("A", "Previous publisher still active", pd.concat([tr[active], m[m.pp == 0]]))
check("A", "Including games without a primary tag", build(t, with_tag=False), only_a=True)
# Panel B: definition of self-publishing
check("B", "Strict definition (name match only)", build(t, "self_pub_strict"))
check("B", "Broad definition (own labels from all releases)", build(t, "self_pub_broad"))
m["y_name"] = m.pub_class_main.isin(["exact_self", "normalized_self", "fuzzy_self", "self_empty_publisher"]).astype(float)
m["y_label"] = (m.pub_class_main == "exclusive_label").astype(float)
check("B", "Outcome part 1: developer listed as publisher", m, y="y_name")
check("B", "Outcome part 2: own label", m, y="y_label")
# Panel C: period and trends
x = s_es[s_es.yr != CFG["dates"]["transition_year"]].copy()
x["post"] = (x.yr >= CFG["dates"]["post_years"][0]).astype(float)
check("C", "2024–2025 vs. 2018–2022 (2023 excluded)", x)
check("C", "Group-specific linear trend, 2018–2025", m, trend=True)
save(pd.DataFrame(rows), "table_09.csv")

# Table B2: balance before 2023 and change in composition (PrevPub x Post with the characteristic as outcome)
m["log_price"], m["log_prior"], m["log_gap"] = np.log1p(m.price_usd), np.log1p(m.dev_n_prior_games), np.log1p(m.gap)
m["is_free"] = (m.price_usd == 0).astype(float)
m["early_access_f"] = m.early_access.astype(float)
rows = []
for v, lab in [("price_usd", "Price (USD)"), ("log_price", "log(1 + price)"), ("dev_n_prior_games", "Prior releases"),
               ("log_prior", "log(1 + prior releases)"), ("gap", "Days since previous release"), ("log_gap", "log(1 + days)"),
               ("n_languages", "Supported languages"), ("is_free", "Free game"), ("early_access_f", "Early Access")]:
    z = m[m[v].notna()].copy()
    z["v"], z["treat"] = z[v].astype(float), z.pp * z.post
    a, c = z[(z.post == 0) & (z.pp == 1)].v, z[(z.post == 0) & (z.pp == 0)].v
    f = feols("v ~ treat + pp + post", z)
    rows.append({"variable": lab, "treated_pre": a.mean(), "control_pre": c.mean(),
                 "normalized_difference": (a.mean() - c.mean()) / np.sqrt((a.var() + c.var()) / 2),
                 "change": f.coef()["treat"], "change_se": f.se()["treat"], "n": len(z)})
save(pd.DataFrame(rows), "table_B2.csv")
