"""Chapter 7 and Appendix D (descriptive): Tables 11, 12, D1, D2, D3; data of Figures 5 and 6.
2018-2022 vs 2024-2025 (2023 excluded). First-year reviews only for games whose first twelve months had passed."""
import numpy as np
import pandas as pd
from scipy import stats

from common import (CFG, cluster_mean, did_sample, dummies, es_sample, load_table, main_sample, next_game_mode,
                    ols_cl, save, tobool)

m = main_sample(load_table())
pre, post = m[m.period == "pre"], m[m.period == "post"]
MIN_R = CFG["checks"]["min_reviews_rating"]
GENRES = ["Action", "Casual", "Adventure", "Strategy", "RPG", "Simulation", "Indie only", "Racing", "Sports",
          "Massively Multiplayer", "Other"]


def complete(x):
    return x[x.reviews_window_complete & x.hist_fetched & x.reviews_12m.notna()]


# Table 11: games released in 2018-2022 and 2024-2025 (Welch two-sample t-tests)
rows = []


def ttest(panel, label, a, b, scale=1.0):
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    r = stats.ttest_ind(b, a, equal_var=False)
    rows.append({"panel": panel, "variable": label, "pre": scale * a.mean(), "post": scale * b.mean(),
                 "diff": scale * (b.mean() - a.mean()), "t": r.statistic, "n_pre": len(a), "n_post": len(b)})


ttest("A", "Price (USD)", pre.price_usd, post.price_usd)
ttest("A", "Free games (%)", pre.price_usd == 0, post.price_usd == 0, 100)
ttest("A", "Early Access (%)", pre.early_access, post.early_access, 100)
ttest("A", "Supported languages", pre.n_languages, post.n_languages)
ttest("A", "Self-published (%)", pre.y, post.y, 100)
ttest("A", "Co-published (%)", pre.co_published_main, post.co_published_main, 100)
for g in GENRES:
    ttest("B", g, (pre.primary_genre == g)[pre.primary_genre.notna()], (post.primary_genre == g)[post.primary_genre.notna()], 100)
save(pd.DataFrame(rows), "table_11.csv")

# Table D1: by publishing mode and for first releases
def group_stats(x):
    c = complete(x)
    r = {"games": len(x), "price_mean": x.price_usd.mean(), "free_pct": 100 * (x.price_usd == 0).mean(),
         "early_access_pct": 100 * x.early_access.mean(), "languages_mean": x.n_languages.mean(),
         "languages_median": x.n_languages.median()}
    gg = x.primary_genre.dropna().value_counts(normalize=True)
    r.update({f"genre_{g}_pct": 100 * gg.get(g, 0) for g in GENRES[:6]})
    r.update({"reviews_games": len(c), "reviews_median": c.reviews_12m.median(),
              "ge10_pct": 100 * (c.reviews_12m >= MIN_R).mean(), "zero_pct": 100 * (c.reviews_12m == 0).mean(),
              "positive_ge10_pct": 100 * c[c.reviews_12m >= MIN_R].positive_12m_share.mean(),
              "positive_any_pct": 100 * c[c.reviews_12m > 0].positive_12m_share.mean()})
    return r


groups = {"all": m.y.notna(), "self": m.y == 1, "publisher": m.y == 0, "first": m.prev_y.isna()}
d1 = pd.DataFrame({f"{g}_{p}": group_stats(m[mask & (m.period == p)]) for g, mask in groups.items() for p in ["pre", "post"]})
save(d1.rename_axis("statistic"), "table_D1.csv", index=True)

# Figure 5: median first-year reviews by release year and publishing mode
c = complete(m).copy()
c["mode"] = np.where(c.y == 1, "self-published", "publisher-backed")
f5 = c.groupby(["yr", "mode"]).reviews_12m.agg(median="median", n="size").reset_index().rename(columns={"yr": "year"})
f5 = f5.join((c.groupby("yr").size() / m.groupby("yr").size()).rename("complete_share"), on="year")
save(f5, "figure_5_data.csv")

# Table D2 / Figure 6: next game after a publisher-backed game (DiD sample)
s = did_sample(es_sample(m))
tr = s[s.pp == 1].copy()
tr["mode"] = next_game_mode(tr)
y = complete(tr)
y = y[y.prev_r12.notna()].copy()
y["dl"] = np.log1p(y.reviews_12m) - np.log1p(y.prev_r12)
rows = []
for p in (0.0, 1.0):
    for lab, mask in [("same_publisher", y["mode"] == "same_publisher"), ("different_publisher", y["mode"] == "different_publisher"),
                      ("with_publisher", y["mode"] != "self_published"), ("self_published", y["mode"] == "self_published")]:
        z = y[(y.post == p) & mask]
        mean, se = cluster_mean(z.dl, z.dev_key)
        pos = z[z.reviews_12m >= MIN_R].positive_12m_share
        rows.append({"post": p, "group": lab, "releases": len(z), "median_next": z.reviews_12m.median(),
                     "median_prev": z.prev_r12.median(), "mean_dlog": mean, "se_dlog": se,
                     "ci_low": mean - 1.96 * se, "ci_high": mean + 1.96 * se,
                     "positive_ge10_pct": 100 * pos.mean(), "positive_n": len(pos)})
    a = y[(y.post == p) & (y["mode"] != "self_published") & (y.reviews_12m >= MIN_R)].positive_12m_share
    b = y[(y.post == p) & (y["mode"] == "self_published") & (y.reviews_12m >= MIN_R)].positive_12m_share
    rows.append({"post": p, "group": "t_positive_self_vs_publisher", "mean_dlog": stats.ttest_ind(b, a, equal_var=False).statistic})
d2 = pd.DataFrame(rows)
save(d2, "table_D2.csv")
save(d2[d2.group.isin(["same_publisher", "different_publisher", "self_published"])], "figure_6_data.csv")

# Table D3: AI disclosure, games released in 2024 and 2025 with a retrieved store page
a = m[(m.period == "post") & m.ai_checked].copy()
a["ai"], a["aid"] = tobool(a.ai_disclosed), tobool(a.ai_dev_side)
rows = [{"group": lab, "games_checked": len(z), "any_pct": 100 * z.ai.mean(), "dev_pct": 100 * z.aid.mean()}
        for lab, z in [("2024", a[a.yr == 2024]), ("2025", a[a.yr == 2025]), ("self_published", a[a.y == 1]),
                       ("publisher_backed", a[a.y == 0]), ("all", a)]]
rows += [{"group": lab, "games_checked": int(z.n_languages.notna().sum()), "languages_mean": z.n_languages.mean()}
         for lab, z in [("with_disclosure", a[a.ai == 1]), ("without_disclosure", a[a.ai == 0])]]
tq = tr[(tr.yr >= CFG["dates"]["post_years"][0]) & tr.ai_checked].copy()
tq["ai"], tq["aid"] = tobool(tq.ai_disclosed), tobool(tq.ai_dev_side)
rows += [{"group": lab, "games_checked": len(z), "any_pct": 100 * z.ai.mean(), "dev_pct": 100 * z.aid.mean()}
         for lab, z in [("after_pub_self_published", tq[tq.y == 1]), ("after_pub_with_publisher", tq[tq.y == 0])]]
X0 = np.column_stack([np.ones(len(tq)), tq.y.to_numpy(float)])
Xc = np.column_stack([X0, dummies(tq, ["price_bin", "tag_category", "release_quarter"])])
for lab, X in [("difference", X0), ("difference_with_controls", Xc)]:
    r = {"group": lab, "games_checked": len(tq)}
    for col, nm in [("ai", "any"), ("aid", "dev")]:
        b, se, *_ = ols_cl(tq[col], X, tq.dev_key)
        r.update({f"{nm}_pct": 100 * b[1], f"{nm}_se": 100 * se[1]})
    rows.append(r)
save(pd.DataFrame(rows), "table_D3.csv")

# Table 12: AI disclosure and first-year outcomes, 2024-2025 (price classes, category and quarter FE; SEs by category)
q = complete(m[(m.period == "post") & m.ai_checked & m.tag_category.notna() & m.price_bin.notna()]).copy()
q["aid"], q["ai"] = tobool(q.ai_dev_side), tobool(q.ai_disclosed)
q = q[q.aid.notna()]
q["lr"], q["ge10"] = np.log1p(q.reviews_12m), (q.reviews_12m >= MIN_R).astype(float)
q["pos"] = np.where(q.reviews_12m >= MIN_R, q.positive_12m_share, np.nan)
rows = []
for reg in ["aid", "ai"]:
    for yv in ["lr", "ge10", "pos"]:
        z = q[q[yv].notna()]
        X = np.column_stack([np.ones(len(z)), z[reg].to_numpy(float), dummies(z, ["price_bin", "tag_category", "release_quarter"])])
        b, se, n, G, r2 = ols_cl(z[yv], X, z.tag_category)
        rows.append({"regressor": reg, "outcome": yv, "coef": b[1], "se": se[1], "n": n, "clusters": G, "r2": r2,
                     "share_disclosure": z[reg].mean(), "mean_without": z.loc[z[reg] == 0, yv].mean()})
save(pd.DataFrame(rows), "table_12.csv")
