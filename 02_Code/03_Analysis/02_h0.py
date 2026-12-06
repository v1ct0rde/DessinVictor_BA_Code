"""Section 6.1 (H0): self-publishing before (2018-2022) and after (2024-2025) AI diffusion. Table 6.
(1) all releases of both periods; (2) with a primary tag; (3) + category FE and price classes; (4) logit of (3).
Column (4) was estimated on the games that also have a price class and a known number of prior releases
(78,393 instead of 78,400); kept as printed in the thesis."""
import numpy as np
import pandas as pd
import pyfixest as pf

from common import load_table, main_sample, mcfadden_r2, save, tagged

m = main_sample(load_table())
d = m[m.period != "transition"].copy()
d["post"] = (d.period == "post").astype(float)
tg = d[d.tag_category.notna()]   # columns (2)-(3): games with a primary tag
tg4 = tagged(d)                 # column (4): also price and prior releases known (as estimated for the thesis)

rows = []
for col, data, fml in [("(1) LPM", d, "y ~ post"), ("(2) LPM", tg, "y ~ post"),
                       ("(3) LPM", tg, "y ~ post + C(price_bin) | tag_category")]:
    f = pf.feols(fml, data=data, vcov={"CRV1": "cl"})
    rows.append({"column": col, "coef": f.coef()["post"], "se": f.se()["post"], "n": f._N,
                 "clusters": data.cl.nunique(), "r2": f._r2, "pre_mean": data[data.post == 0].y.mean()})
f = pf.feglm("y ~ post + C(price_bin) | tag_category", data=tg4, family="logit", vcov={"CRV1": "cl"})
rows.append({"column": "(4) Logit", "coef": f.coef()["post"], "se": f.se()["post"], "n": f._N,
             "clusters": tg4.cl.nunique(), "r2": mcfadden_r2(f, tg4.y), "pre_mean": tg4[tg4.post == 0].y.mean(),
             "odds_ratio": np.exp(f.coef()["post"])})
save(pd.DataFrame(rows), "table_06.csv")
