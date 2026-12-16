"""Appendix B (HonestDiD): exports the coefficients and clustered covariance of the unconditional event study
(Table B1 col. 1, Figure 4: y ~ pp + i(yr, pp, ref=2022) | yr, SE clustered by developer) for 11_honestdid.R.
Order: 2018, 2019, 2020, 2021 (pre), 2023, 2024, 2025 (post); reference year 2022."""
import numpy as np
import pandas as pd

from common import es_sample, feols, load_table, main_sample, save

YEARS = [2018, 2019, 2020, 2021, 2023, 2024, 2025]

s = es_sample(main_sample(load_table()))
f = feols("y ~ pp + i(yr, pp, ref=2022) | yr", s)
names = list(f._coefnames)
idx = [next(i for i, n in enumerate(names) if n.startswith(f"yr::{y}")) for y in YEARS]
beta = np.asarray(f._beta_hat)[idx]
vcov = np.asarray(f._vcov)[np.ix_(idx, idx)]
save(pd.DataFrame({"year": YEARS, "beta": beta}), "honestdid_es_beta.csv")
save(pd.DataFrame(vcov, index=YEARS, columns=YEARS).reset_index(names="year"), "honestdid_es_vcov.csv")
