"""Chapter 4 and Appendix A: sample construction, descriptive statistics, model-free evidence.
Tables 2, 3, 4, 5, A1, A2; data of Figures 1 and 2."""
import numpy as np
import pandas as pd

from common import D, did_sample, es_sample, load_table, main_sample, save, tagged

t = load_table()
m = main_sample(t)
s_es = es_sample(m)
s = did_sample(s_es)
ndev = lambda x: x.dev_key.nunique()  # noqa: E731

# Table 2: sample construction
r = t[t.release_date.between(D["sample_start"], D["sample_end"])]
r1 = r[~r.is_playtest]
r2 = r1[r1.self_pub_main.notna()]
tg = tagged(m)
steps = [("Games in the base dataset", (t.source == "games_csv").sum(), np.nan),
         ("Released between January 2018 and December 2025", len(r), ndev(r)),
         ("Without playtest entries", len(r1), ndev(r1)),
         ("Without games that list no developer", len(r2), ndev(r2)),
         ("Without games published within the same publishing group", len(m), ndev(m)),
         ("With a primary tag", len(tg), ndev(tg)),
         ("Repeat releases only", len(s_es), ndev(s_es)),
         ("Without releases in Q4 2022", len(s), ndev(s))]
t2 = pd.DataFrame(steps, columns=["step", "games", "developers"])
t2["dropped"] = -t2.games.diff()
save(t2, "table_02.csv")

# Table 3: descriptive statistics
def desc(x, by=None):
    r = {"mean": x.mean(), "sd": x.std(), "min": x.min(), "median": x.median(), "max": x.max()}
    if by is not None:
        r.update(mean_pp1=x[by == 1].mean(), mean_pp0=x[by == 0].mean())
    return r


rows = [{"panel": "A", "variable": v, **desc(m[c].astype(float))}
        for v, c in [("SelfPub", "y"), ("Post", "post"), ("Price (USD)", "price_usd"), ("Prior releases", "dev_n_prior_games")]]
rows += [{"panel": "B", "variable": v, **desc(s[c].astype(float), s.pp)}
         for v, c in [("SelfPub", "y"), ("PrevPub", "pp"), ("Post", "post"), ("Price (USD)", "price_usd"),
                      ("Prior releases", "dev_n_prior_games"), ("Days since previous release", "gap")]]
t3 = pd.DataFrame(rows)
t3["n"] = np.where(t3.panel == "A", len(m), len(s))
t3["n_pp1"], t3["n_pp0"] = int(s.pp.sum()), int((s.pp == 0).sum())
save(t3, "table_03.csv")

# Table 4: correlations, repeat releases
cols = {"y": "SelfPub", "pp": "PrevPub", "post": "Post", "price_usd": "Price (USD)",
        "dev_n_prior_games": "Prior releases", "gap": "Days since previous release"}
save(s[list(cols)].astype(float).corr().rename(index=cols, columns=cols), "table_04.csv", index=True)

# Table 5: self-published games by type of release, 2018-2022 vs 2024-2025 (incl. games without a primary tag)
m["type"] = np.where(m.prev_y.isna(), "first", np.where(m.prev_y == 1, "after_self", "after_pub"))
pre, post = m[m.period == "pre"], m[m.period == "post"]
sa, sb = pre.type.value_counts(normalize=True), post.type.value_counts(normalize=True)
ya, yb = pre.groupby("type").y.mean(), post.groupby("type").y.mean()
t5 = pd.DataFrame({"share_pre": sa, "selfpub_pre": ya, "share_post": sb, "selfpub_post": yb}).loc[["first", "after_self", "after_pub"]]
t5.loc["all"] = [1.0, pre.y.mean(), 1.0, post.y.mean()]
t5["change_pp"] = 100 * (t5.selfpub_post - t5.selfpub_pre)
t5["n_pre"], t5["n_post"] = len(pre), len(post)
t5["mix_pp"] = 100 * ((sb - sa) * (ya + yb) / 2).sum()
t5["within_pp"] = 100 * ((yb - ya) * (sa + sb) / 2).sum()
save(t5.rename_axis("type"), "table_05.csv", index=True)

# Table A1: classification of self-publishing (main sample)
classes = ["exact_self", "self_empty_publisher", "normalized_self", "fuzzy_self", "exclusive_label", "co_published", "third_party"]
a1 = m.pub_class_main.value_counts().reindex(classes).rename("releases").to_frame()
for c in ["main", "strict", "broad"]:
    a1.loc[f"definition_{c}", "releases"] = m[f"self_pub_{c}"].sum()
a1["share"] = a1.releases / len(m)
save(a1.rename_axis("case"), "table_A1.csv", index=True)

# Table A2: categories
a2 = pd.DataFrame({"releases_tagged": tg.tag_category.value_counts(), "repeat_releases": s.tag_category.value_counts(),
                   "prevpub1": s[s.pp == 1].tag_category.value_counts()}).fillna(0).astype(int)
a2 = pd.concat([a2.drop("Other").sort_values(["releases_tagged", "repeat_releases"], ascending=False), a2.loc[["Other"]]])
a2.loc["Total"] = a2.sum()
save(a2.rename_axis("category"), "table_A2.csv", index=True)

# Figure 1: share of self-published games per quarter (main sample)
q = m.groupby("q").y.agg(["mean", "size"]).reset_index()
q.columns = ["quarter", "self_pub_share", "n"]
save(q, "figure_1_data.csv")

# Figure 2 (and 3): yearly share of self-published next games by publishing mode of the previous game
g = s_es.groupby(["yr", "pp"]).y.agg(["mean", "size"]).reset_index()
g.columns = ["year", "pp", "self_pub_share", "n"]
g["se"] = np.sqrt(g.self_pub_share * (1 - g.self_pub_share) / g.n)
g["ci_low"], g["ci_high"] = g.self_pub_share - 1.96 * g.se, g.self_pub_share + 1.96 * g.se
save(g, "figure_2_data.csv")
