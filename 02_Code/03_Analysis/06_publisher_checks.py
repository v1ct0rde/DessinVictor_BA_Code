"""Section 6.4.2 and Appendix C: publisher-side checks (Table 10) and publishers and ties by year (Table C).
Panel A: third-party publishers on Steam, 2018-2022 vs 2024-2025 (Welch tests).
Panels B and C: next game after a publisher-backed game (DiD sample), 2018-Q3 2022 vs 2023-2025 (SEs clustered by developer)."""
import numpy as np
import pandas as pd
from scipy import stats

from common import (CFG, did_sample, es_sample, feols, keys, load_table, main_sample, next_game_mode,
                    previous_publisher_active, save)

t = load_table()
m = main_sample(t)
PRE, POST = CFG["dates"]["pre_years"], CFG["dates"]["post_years"]
pre_y, post_y = m.yr <= PRE[1], m.yr >= POST[0]
rows = []


def welch(label, a, b, scale=1.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = stats.ttest_ind(b, a, equal_var=False)
    rows.append({"panel": "A", "check": label, "pre": scale * a.mean(), "post": scale * b.mean(),
                 "diff": scale * (b.mean() - a.mean()), "t": r.statistic})


# Panel A: third-party publishers per year
tp = m[m.pub_class_main == "third_party"][["appid", "yr", "publisher", "dev_key"]].copy()
# publisher names that pandas reads as missing ("None", "N/A", "NA", "null") count as one publisher, as in the thesis
tp["pk"] = tp.publisher.fillna("nan").map(keys)
py = tp.explode("pk").groupby(["pk", "yr"]).agg(games=("appid", "nunique"), devs=("dev_key", "nunique")).reset_index()
Y = py.groupby("yr").agg(active_publishers=("pk", "size"), games_per_publisher=("games", "mean"))
Y["top10_share"] = (py.sort_values("games", ascending=False).groupby("yr").head(10).groupby("yr").games.sum()
                    / py.groupby("yr").games.sum())
pb = m[m.self_pub_main == 0]
Y["publisher_backed_games"] = pb.groupby("yr").size()
Y["of_which_first_releases"] = pb[pb.prev_y.isna()].groupby("yr").size()
Y["studios_per_publisher_backed_game"] = pb.groupby("yr").n_developers.mean()
for lab, col in [("Active publishers per year", "active_publishers"), ("Publisher-backed games per year", "publisher_backed_games")]:
    a, b = Y.loc[PRE[0]:PRE[1], col].mean(), Y.loc[POST[0]:POST[1], col].mean()
    rows.append({"panel": "A", "check": lab, "pre": a, "post": b, "diff": b - a})
welch("Games per publisher and year", py[py.yr <= PRE[1]].games, py[py.yr >= POST[0]].games)
welch("Developers per publisher and year", py[py.yr <= PRE[1]].devs, py[py.yr >= POST[0]].devs)
welch("Developer studios per publisher-backed game", pb[pb.yr <= PRE[1]].n_developers, pb[pb.yr >= POST[0]].n_developers)
first = pb.prev_y.isna().astype(float)
welch("Publisher-backed games that are first releases (%)", first[pb.yr <= PRE[1]], first[pb.yr >= POST[0]], 100)

# Panel B: next game after a publisher-backed game, before (2018-Q3 2022) and after (2023-2025)
s = did_sample(es_sample(m))
tr = s[s.pp == 1].copy()
tr["mode"] = next_game_mode(tr)
tr["prevpub_active"] = previous_publisher_active(tr, t)


def clustered(label, d, ycol, panel="B", xcol="post"):
    """Shares before and after; t from a regression on Post with SEs clustered by developer."""
    d = d.copy()
    d["Y"], d["X"] = d[ycol].astype(float), d[xcol].astype(float)
    f = feols("Y ~ X", d)
    rows.append({"panel": panel, "check": label, "pre": 100 * d[d.X == 0].Y.mean(), "post": 100 * d[d.X == 1].Y.mean(),
                 "diff": 100 * f.coef()["X"], "se": 100 * f.se()["X"], "t": f.tidy().loc["X", "t value"],
                 "n_pre": int((d.X == 0).sum()), "n_post": int((d.X == 1).sum())})


for c, lab in [("same_publisher", "Same publisher"), ("different_publisher", "Different publisher"),
               ("self_published", "Self-published")]:
    tr[c] = (tr["mode"] == c).astype(float)
    clustered(lab, tr, c)
clustered("Previous publisher still active (% of self-published next games)", tr[tr.y == 1], "prevpub_active")

# Panel C: self-published next game by success of the previous game (first-year reviews)
thr = CFG["checks"]["success_reviews"]
x = tr[tr.prev_r12.notna()].copy()
x["su"] = (x.prev_r12 >= thr).astype(float)
clustered(f"Previous game with fewer than {thr} first-year reviews", x[x.su == 0], "y", "C")
clustered(f"Previous game with at least {thr} first-year reviews", x[x.su == 1], "y", "C")
x["post_su"] = x.post * x.su
f = feols("y ~ post + su + post_su", x)
rows.append({"panel": "C", "check": "Difference in the change", "diff": 100 * f.coef()["post_su"],
             "se": 100 * f.se()["post_su"], "t": f.tidy().loc["post_su", "t value"]})
save(pd.DataFrame(rows), "table_10.csv")

# Table C, Panel B: next game after a publisher-backed game by year
ny = pd.crosstab(tr.yr, tr["mode"], normalize="index")
Y = Y.join(ny.rename(columns=lambda c: f"next_{c}"))
save(Y.reset_index().rename(columns={"yr": "year"}), "table_C.csv")
