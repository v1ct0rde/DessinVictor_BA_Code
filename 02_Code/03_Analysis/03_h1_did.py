"""Section 6.2 (H1): previous publisher and self-publishing after AI diffusion. Tables 7, 8 and B3.
DiD sample: tagged repeat releases 2018-2025 without 2022 Q4 (34,330). Post = release from 2023 Q1."""
import numpy as np
import pandas as pd
import pyfixest as pf

from common import CFG, CONTROLS, FE, did_sample, es_sample, feols, load_table, main_sample, mcfadden_r2, save

s = did_sample(es_sample(main_sample(load_table())))
s["treat"] = s.pp * s.post

# Table 7: releases / developers and self-publishing share by group and period
rows = []
for pp, gl in [(1.0, "treated"), (0.0, "control"), (None, "total")]:
    g = s if pp is None else s[s.pp == pp]
    r = {"group": gl}
    for po, pl in [(0.0, "pre"), (1.0, "post"), (None, "total")]:
        z = g if po is None else g[g.post == po]
        r.update({f"{pl}_releases": len(z), f"{pl}_developers": z.dev_key.nunique(), f"{pl}_selfpub": z.y.mean()})
    rows.append(r)
t7 = pd.DataFrame(rows)
t7["change_pp"] = 100 * (t7.post_selfpub - t7.pre_selfpub)
t7.loc[t7.group == "total", "did_pp"] = t7.change_pp[0] - t7.change_pp[1]
save(t7, "table_07.csv")

# Table 8: (1) no controls; (2) quarter and category FE; (3) + price and prior-release classes; (4) logit of (3)
specs = [("(1) LPM", "y ~ treat + pp + post"), ("(2) LPM", f"y ~ treat + pp | {FE}"),
         ("(3) LPM", f"y ~ treat + pp + {CONTROLS} | {FE}")]
rows = []
for col, fml in specs:
    f = feols(fml, s)
    ci = f.confint().loc["treat"]
    rows.append({"column": col, "treat": f.coef()["treat"], "treat_se": f.se()["treat"], "pp": f.coef()["pp"],
                 "pp_se": f.se()["pp"], "post": f.coef().get("post", np.nan), "post_se": f.se().get("post", np.nan),
                 "ci_low": ci.iloc[0], "ci_high": ci.iloc[1], "n": f._N, "clusters": s.cl.nunique(), "r2": f._r2})
f = pf.feglm(f"y ~ treat + pp + {CONTROLS} | {FE}", data=s, family="logit", vcov={"CRV1": "cl"})
b, se = f.coef()["treat"], f.se()["treat"]
rows.append({"column": "(4) Logit", "treat": b, "treat_se": se, "pp": f.coef()["pp"], "pp_se": f.se()["pp"],
             "n": f._N, "clusters": s.cl.nunique(), "r2": mcfadden_r2(f, s.y), "odds_ratio": np.exp(b),
             "ci_low": np.exp(b - 1.96 * se), "ci_high": np.exp(b + 1.96 * se)})   # logit CI: odds ratio
t8 = pd.DataFrame(rows)
t8["pre_mean_treated"] = s[(s.pp == 1) & (s.post == 0)].y.mean()
save(t8, "table_08.csv")

# Table B3: control variables of Table 8, column (3), with the thesis reference classes
pc, nc = CFG["price_bins"], CFG["prior_bins"]
fml = (f"y ~ treat + pp + C(price_bin, contr.treatment(base='{pc['reference']}'))"
       f" + C(nb, contr.treatment(base='{nc['reference']}')) | {FE}")
td = feols(fml, s).tidy()
rows = []
for var, levels in [("price_bin", pc["labels"]), ("nb", nc["labels"])]:
    for lv in levels:
        name = [i for i in td.index if i.startswith(f"C({var}") and i.endswith(f"[T.{lv}]")]
        rows.append({"variable": var, "class": lv, "releases": int((s[var] == lv).sum()),
                     "coef": td.loc[name[0], "Estimate"] if name else np.nan,
                     "se": td.loc[name[0], "Std. Error"] if name else np.nan})
b3 = pd.DataFrame(rows)
b3 = pd.concat([b3, pd.DataFrame([{"variable": "quarter_fe", "releases": s.q.nunique()},
                                  {"variable": "category_fe", "releases": s.tag_category.nunique()}])])
save(b3, "table_B3.csv")
