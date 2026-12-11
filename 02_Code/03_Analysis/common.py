"""Samples and estimators shared by the analysis scripts. All analyses start from the analysis table.

  main sample     releases 2018-2025, no playtests, developer listed, not published within the same group (97,093)
  tagged          + primary tag, price and prior-release count known (90,534)
  previous game   the developer's preceding non-playtest release over its full history (incl. before 2018),
                  sorted by developer, release date and appid
  event-study     tagged repeat releases (35,471); DiD sample: without 2022 Q4 (34,330)
SEs are clustered by developer (cl = dev_key id) unless stated otherwise.

Short column names used in the samples (kept short because they appear in formulas and result files):
  y      self-published (0/1) under the chosen definition     pp    PrevPub: previous game publisher-backed (1 - prev_y)
  post   release from 2023 Q1 (0/1)                           t     linear time in years, 0 = mid-2022
  q      release quarter (fixed effect)                       yr    release year
  nb     prior-release class (0 | 1 | 2 | 3-5 | 6-10 | >10)   cl    developer cluster id
  m      main sample, s = event-study / DiD sample (in the scripts)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from names import keys  # noqa: E402
from settings import CFG, path  # noqa: E402,F401

# Only warning seen in a full run (pandas 3.1 / pyfixest 0.60): pyfixest internally calls reset_index / drop /
# rename with inplace=True, which pandas 3.1 marks as deprecated (PDEP-8). It is a notice about a future pandas
# version, raised inside pyfixest, and does not affect any estimate. All other warnings stay visible.
warnings.filterwarnings("ignore", category=pd.errors.Pandas4Warning, module=r"pyfixest\.",
                        message=r"The inplace keyword in (DataFrame|Series)\.\w+ is deprecated")
D = CFG["dates"]
PRE, POST = D["pre_years"], D["post_years"]
POST_Q = pd.Timestamp(D["post_start"]).to_period("Q").strftime("%YQ%q")   # "2023Q1"
FLAGS = ["is_playtest", "in_house_group", "prolific_dev", "ai_checked", "hist_fetched", "reviews_window_complete",
         "early_access"]


def tobool(s):
    """'True'/'False'/NaN -> 1.0/0.0/NaN."""
    return s.map(lambda v: np.nan if pd.isna(v) else (1.0 if str(v).strip().lower() in ("true", "1", "1.0") else 0.0))


def load_table():
    t = pd.read_csv(path("analysis_table"), low_memory=False, parse_dates=["release_date"])
    for c in FLAGS:
        t[c] = t[c].astype(str).str.lower().isin(["true", "1", "1.0"])
    return t


def history(t, col="self_pub_main"):
    """Previous game of each release under the definition `col` (full history, non-playtest)."""
    h = t[~t.is_playtest & t.dev_key.notna() & t[col].notna()][
        ["appid", "dev_key", "release_date", col, "publisher", "reviews_12m"]].sort_values(["dev_key", "release_date", "appid"])
    g = h.groupby("dev_key")
    h["prev_y"], h["prev_date"], h["prev_pub"], h["prev_r12"] = g[col].shift(), g.release_date.shift(), g.publisher.shift(), g.reviews_12m.shift()
    h["gap"] = (h.release_date - h.prev_date).dt.days
    h["dev_first_release"] = h.dev_key.map(g.release_date.min())
    return h[["appid", "prev_y", "prev_date", "prev_pub", "prev_r12", "gap", "dev_first_release"]]


def main_sample(t, col="self_pub_main"):
    m = t[t.release_date.between(D["sample_start"], D["sample_end"]) & ~t.is_playtest & t.self_pub_main.notna()
          & ~t.in_house_group].copy()
    m = m.merge(history(t, col), on="appid", how="left")
    m["yr"] = m.release_year.astype(int)
    m["q"] = m.release_quarter
    m["y"] = m[col].astype(float)
    m["cl"] = pd.factorize(m.dev_key)[0]   # developer cluster id (the few games without a developer key share one id)
    m["period"] = np.where(m.yr <= PRE[1], "pre", np.where(m.yr >= POST[0], "post", "transition"))
    m["post"] = (m.q >= POST_Q).astype(float)
    m["nb"] = pd.cut(m.dev_n_prior_games, CFG["prior_bins"]["edges"], labels=CFG["prior_bins"]["labels"]).astype(str)
    return m


def tagged(m):
    return m[m.tag_category.notna() & m.price_bin.notna() & m.dev_experienced.notna()]


def es_sample(m):
    """Tagged repeat releases, all quarters (event study, Figures 2-4)."""
    s = tagged(m)
    s = s[s.prev_y.notna()].copy()
    s["pp"] = 1.0 - s.prev_y
    s["t"] = s.release_date.dt.year + (s.release_date.dt.quarter - 1) / 4 - 2022.5   # linear time, quarters
    return s


def did_sample(s):
    """Pooled DiD sample: the event-study sample without the quarter of AI diffusion (2022 Q4)."""
    return s[s.q != D["ai_diffusion_quarter"]].copy()


def build(t, col="self_pub_main", with_tag=True):
    """DiD sample under another definition of self-publishing or without the primary-tag requirement."""
    m = main_sample(t, col)
    s = tagged(m) if with_tag else m
    s = s[s.prev_y.notna()].copy()
    s["pp"] = 1.0 - s.prev_y
    s["t"] = s.release_date.dt.year + (s.release_date.dt.quarter - 1) / 4 - 2022.5
    return did_sample(s)


CONTROLS = "C(price_bin) + C(nb)"
FE = "q + tag_category"


def feols(fml, d, cluster="cl"):
    return pf.feols(fml, data=d, vcov={"CRV1": cluster})


def coef(fit, name):
    r = fit.tidy().loc[name]
    return {"coef": r["Estimate"], "se": r["Std. Error"], "t": r["t value"], "p": r["Pr(>|t|)"],
            "ci_low": r["2.5%"], "ci_high": r["97.5%"]}


def did_ab(d, y="y", trend=False, only_a=False):
    """PrevPub x Post without controls (A) and with quarter and category FE, price and prior-release classes (B)."""
    d = d.copy()
    d["Y"], d["treat"], d["ppt"] = d[y].astype(float), d.pp * d.post, d.pp * d.t
    out = {"n": len(d), "developers": d.dev_key.nunique()}
    fa = "Y ~ treat + pp + ppt | q" if trend else "Y ~ treat + pp + post"
    a = coef(feols(fa, d), "treat")
    out.update(A_coef=a["coef"], A_se=a["se"])
    if not only_a:
        b = coef(feols(f"Y ~ treat + pp{' + ppt' if trend else ''} + {CONTROLS} | {FE}", d), "treat")
        out.update(B_coef=b["coef"], B_se=b["se"])
    return out


def mcfadden_r2(fit, y):
    """McFadden pseudo R2 of a pyfixest logit: 1 - deviance / null deviance (intercept only, same rows)."""
    y = np.asarray(y, float)
    assert len(y) == fit._N
    p = y.mean()
    null_dev = -2 * (y * np.log(p) + (1 - y) * np.log(1 - p)).sum()
    return 1 - fit.deviance / null_dev


def cluster_mean(x, cl):
    """Mean and SE clustered by `cl` (intercept-only regression)."""
    x, cl = np.asarray(x, float), np.asarray(cl)
    n = len(x)
    u = pd.Series(x - x.mean())
    G = pd.Series(cl).nunique()
    se = np.sqrt((u.groupby(cl).sum() ** 2).sum()) / n * np.sqrt(G / (G - 1))
    return x.mean(), se


def save(df, name, index=False):
    df.to_csv(path("results") / name, index=index)
    print("wrote", name)


# --- previous publisher ----------------------------------------------------------------------------------
def next_game_mode(tr):
    """For games after a publisher-backed game: self_published / same_publisher (a publisher of the next game also
    published the previous one) / different_publisher. Developer names are not counted as publishers."""
    dk, ck, pk = tr.developer.map(keys), tr.publisher.map(keys), tr.prev_pub.map(keys)
    same = [len((c - d) & (p - d)) > 0 for c, d, p in zip(ck, dk, pk)]
    return np.where(tr.y == 1, "self_published", np.where(same, "same_publisher", "different_publisher"))


def previous_publisher_active(tr, t):
    """True if a publisher of the previous game released a game by another developer in the
    publisher_active_days before the next game's release."""
    days = CFG["checks"]["publisher_active_days"]
    allg = t[~t.is_playtest & t.release_date.notna()][["release_date", "publisher", "dev_key"]].copy()
    allg["pk"] = allg.publisher.map(keys)
    ex = allg.explode("pk")
    ex = ex[ex.pk.notna()].sort_values("release_date", kind="stable")
    idx = {k: (v.release_date.values.astype("datetime64[D]"), v.dev_key.values) for k, v in ex.groupby("pk")}
    prev_keys = [p - d for p, d in zip(tr.prev_pub.map(keys), tr.developer.map(keys))]

    def active(rel, dev, pks):
        d = np.datetime64(rel, "D")
        for k in pks:
            if k in idx:
                dates, devs = idx[k]
                a, b = np.searchsorted(dates, d - np.timedelta64(days, "D"), "left"), np.searchsorted(dates, d, "right")
                if np.any(devs[a:b] != dev):
                    return True
        return False

    return np.array([active(r, d, p) for r, d, p in zip(tr.release_date, tr.dev_key, prev_keys)])


# --- OLS with explicit dummies (Tables 12 and D3) ----------------------------------------------------------
def dummies(d, cols):
    """Dummy matrix (first level of each column as reference)."""
    out = [pd.get_dummies(d[c].astype(str), drop_first=True).to_numpy(float) for c in cols]
    return np.column_stack(out) if out else np.zeros((len(d), 0))


def ols_cl(y, X, cl):
    """OLS with SEs clustered by `cl` (CR1: G/(G-1) * (n-1)/(n-k), k counts every dummy). Returns b, se, n, G, R2."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    codes, _ = pd.factorize(np.asarray(cl))
    G, (n, k) = codes.max() + 1, X.shape
    S = np.zeros((G, k))
    np.add.at(S, codes, X * u[:, None])
    V = XtXi @ (S.T @ S) @ XtXi * (G / (G - 1)) * ((n - 1) / (n - k))
    r2 = 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))
    return b, np.sqrt(np.diag(V)), n, G, r2
