"""Section 6.3 and Appendix B1: event study of H1 on all tagged repeat releases (35,471, incl. 2022 Q4).
  (1) reference year 2022, year FE (Figure 4, without controls)
  (2) reference year 2022, quarter and category FE, price and prior-release classes (Figure 4, with controls)
  (3) reference year 2021; (4) reference = mean of 2018-2022; (5) net of a group-specific linear pre-trend
Joint F-test that the coefficients for 2018-2021 are zero (columns 1 and 2)."""
import numpy as np
import pandas as pd
from scipy import stats

from common import CONTROLS, FE, es_sample, feols, load_table, main_sample, save

s = es_sample(main_sample(load_table()))
G = s.cl.nunique()


def year_coefs(f, label):
    td = f.tidy()
    e = td[td.index.str.contains("yr::")].copy()
    e["year"] = [int(n.split("::")[1].split(":")[0]) for n in e.index]
    return pd.DataFrame({"column": label, "year": e.year, "coef": e.Estimate, "se": e["Std. Error"],
                         "ci_low": e["2.5%"], "ci_high": e["97.5%"]})


def joint_pre_test(f, ref=2022):
    """F-test that all coefficients before the reference year are zero (clustered vcov, G - 1 df)."""
    names = list(f._coefnames)
    idx = [names.index(n) for n in names if "yr::" in n and int(n.split("::")[1].split(":")[0]) < ref]
    R = np.eye(len(names))[idx]
    d = R @ f._beta_hat
    F = float(d @ np.linalg.pinv(R @ f._vcov @ R.T) @ d) / len(idx)
    return stats.f.sf(F, len(idx), G - 1)


out, tests = [], []
for label, fml in [("(1) ref 2022", "y ~ pp + i(yr, pp, ref=2022) | yr"),
                   ("(2) ref 2022, controls", f"y ~ pp + i(yr, pp, ref=2022) + {CONTROLS} | {FE}"),
                   ("(3) ref 2021", "y ~ pp + i(yr, pp, ref=2021) | yr")]:
    f = feols(fml, s)
    out.append(year_coefs(f, label))
    tests.append({"column": label, "joint_p_2018_2021": joint_pre_test(f) if "2022" in label else np.nan,
                  "n": f._N, "clusters": G})

# (4) reference = mean of 2018-2022 and (5) net of a linear pre-trend estimated on 2018-2022
for k in (2023, 2024, 2025):
    s[f"d{k}"] = s.pp * (s.yr == k)
s["ppt"] = s.pp * (s.yr - 2022)
for label, fml in [("(4) ref 2018-2022", "y ~ pp + d2023 + d2024 + d2025 | yr"),
                   ("(5) net of pre-trend", "y ~ pp + ppt + d2023 + d2024 + d2025 | yr")]:
    f = feols(fml, s)
    td = f.tidy()
    rows = [{"column": label, "year": k, "coef": td.loc[f"d{k}", "Estimate"], "se": td.loc[f"d{k}", "Std. Error"],
             "ci_low": td.loc[f"d{k}", "2.5%"], "ci_high": td.loc[f"d{k}", "97.5%"]} for k in (2023, 2024, 2025)]
    if "trend" in label:
        rows.append({"column": label, "year": "trend per year", "coef": td.loc["ppt", "Estimate"], "se": td.loc["ppt", "Std. Error"]})
    out.append(pd.DataFrame(rows))
    tests.append({"column": label, "n": f._N, "clusters": G})

save(pd.concat(out, ignore_index=True), "table_B1.csv")
save(pd.DataFrame(tests), "table_B1_tests.csv")
