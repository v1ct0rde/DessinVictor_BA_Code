"""Thesis Figures 1-6 from the results of 02_Code/03_Analysis -> 03_Results/02_Figures/Figure_N.{svg,pdf,png}
Style: Times, 15 x 7 cm, light horizontal grid, error bars with caps, blue = main series, grey = comparison series;
dashed vertical line = start of AI diffusion, light band = transition year 2023."""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, ticker  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import CFG, path  # noqa: E402

R, OUT = path("results"), path("figures")
F = CFG["figures"]
FONT = next((f for f in F["font"] if any(f == x.name for x in font_manager.fontManager.ttflist)), "serif")
plt.rcParams.update({"font.family": FONT, "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10,
                     "ytick.labelsize": 10, "legend.fontsize": 9.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "svg.fonttype": "path", "pdf.fonttype": 42, "legend.frameon": False})
BLUE, GREY, BAND = "#2b5c9e", "#9a9a9a", "#f0f0f0"
SIZE = (F["width_cm"] / 2.54, F["height_cm"] / 2.54)
MINUS = "−"
pct = ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")
signed = ticker.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.0f}".replace("-", MINUS))


def axes(ax, years=True):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    if years:
        ax.set_xticks(range(2018, 2026))
        ax.set_xlim(2017.5, 2025.5)


def events(ax, line=2022.5, band=(2022.5, 2023.5)):
    ax.axvspan(*band, color=BAND, lw=0, zorder=0)
    ax.axvline(line, color="black", ls=(0, (4, 3)), lw=0.7, zorder=1)


def eb(ax, x, y, lo, hi, col, mk="o", label=None, line=False, ms=5):
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=mk + ("-" if line else ""), color=col, ms=ms, lw=1.1 if line else 0,
                elinewidth=1.2, capsize=4, capthick=1.2, label=label, zorder=3)


def save(fig, name):
    fig.tight_layout()
    for e in ["svg", "pdf", "png"]:
        fig.savefig(OUT / f"{name}.{e}", dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# Figure 1: share of self-published games per quarter
q = pd.read_csv(R / "figure_1_data.csv")
q["x"] = q.quarter.str[:4].astype(int) + (q.quarter.str[-1].astype(int) - 1) / 4 + 0.125
fig, ax = plt.subplots(figsize=SIZE)
axes(ax, years=False)
events(ax, line=2023.0, band=(2023.0, 2024.0))
for a, b, x0, x1 in [(2018, 2022, 2018.0, 2023.0), (2024, 2025, 2024.0, 2026.0)]:
    g = q[(q.x >= a) & (q.x < b + 1)]
    ax.hlines(100 * (g.self_pub_share * g.n).sum() / g.n.sum(), x0, x1, colors=GREY, lw=1.0, ls=(0, (2, 2)),
              label="Period mean" if a == 2018 else None)
ax.plot(q.x, 100 * q.self_pub_share, color=BLUE, lw=1.1, marker="o", ms=3.5, label="Quarterly share", zorder=3)
ax.set_xticks(range(2018, 2027))
ax.set_xlim(2017.9, 2026.1)
ax.set_ylim(83, 89.5)
ax.yaxis.set_major_formatter(pct)
ax.set_ylabel("Self-published games")
ax.set_xlabel("Release quarter")
h, lab = ax.get_legend_handles_labels()
ax.legend(h[::-1], lab[::-1], loc="upper left", ncol=2)
save(fig, "Figure_1")

# Figure 2: share of self-published next games by publishing mode of the previous game
d = pd.read_csv(R / "figure_2_data.csv")
fig, axs = plt.subplots(1, 2, figsize=SIZE)
for ax, (pp, title, ylim, col) in zip(axs, [(1, "(a) Previous game publisher-backed", (8, 32), BLUE),
                                            (0, "(b) Previous game self-published", (76, 100), GREY)]):
    g = d[d.pp == pp].sort_values("year")
    axes(ax)
    events(ax)
    for lo, hi, x0, x1 in [(2018, 2022, 2017.7, 2022.4), (2024, 2025, 2023.6, 2025.4)]:
        s = g[g.year.between(lo, hi)]
        ax.hlines(100 * (s.self_pub_share * s.n).sum() / s.n.sum(), x0, x1, colors="black", lw=0.8, ls=(0, (2, 2)), zorder=2)
    eb(ax, g.year, 100 * g.self_pub_share, 100 * g.ci_low, 100 * g.ci_high, col, line=True, ms=4)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(4))
    ax.yaxis.set_major_formatter(pct)
    ax.set_xticks([2018, 2020, 2022, 2024])
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("Release year of the next game")
axs[0].set_ylabel("Next game self-published")
save(fig, "Figure_2")

# Figure 3: change relative to the 2018-2022 mean
fig, ax = plt.subplots(figsize=SIZE)
axes(ax)
events(ax)
ax.axhline(0, color="black", lw=0.7)
for pp, lab, col, mk, off in [(1, "Previous game publisher-backed", BLUE, "s", 0.1), (0, "Previous game self-published", GREY, "o", -0.1)]:
    g = d[d.pp == pp].sort_values("year")
    pre = g[g.year <= 2022]
    m = (pre.self_pub_share * pre.n).sum() / pre.n.sum()
    eb(ax, g.year + off, 100 * (g.self_pub_share - m), 100 * (g.ci_low - m), 100 * (g.ci_high - m), col, mk, lab)
ax.set_ylim(-4, 14)
ax.yaxis.set_major_locator(ticker.MultipleLocator(4))
ax.yaxis.set_major_formatter(signed)
ax.set_ylabel("Change vs. 2018–2022 mean (pp)")
ax.set_xlabel("Release year of the next game")
ax.legend(loc="upper left")
save(fig, "Figure_3")

# Figure 4: event study (Table B1, columns 1 and 2)
b1 = pd.read_csv(R / "table_B1.csv")
fig, ax = plt.subplots(figsize=SIZE)
axes(ax)
events(ax)
ax.axhline(0, color="black", lw=0.7)
for c, col, mk, off, lab in [("(1) ref 2022", BLUE, "s", -0.1, "Without controls"),
                             ("(2) ref 2022, controls", GREY, "o", 0.1, "With controls and fixed effects")]:
    r = b1[b1.column == c].assign(year=lambda x: x.year.astype(int))
    eb(ax, r.year + off, 100 * r.coef, 100 * r.ci_low, 100 * r.ci_high, col, mk, lab)
ax.plot(2022, 0, "o", color="black", ms=5, mfc="white", mew=1.0, zorder=4)
ax.set_ylim(-8, 17)
ax.yaxis.set_major_locator(ticker.MultipleLocator(4))
ax.yaxis.set_major_formatter(signed)
ax.set_ylabel("Effect on self-publishing (pp)")
ax.set_xlabel("Release year of the next game")
ax.legend(loc="upper left")
save(fig, "Figure_4")

# Figure 5: median first-year reviews by release year and publishing mode
r = pd.read_csv(R / "figure_5_data.csv")
fig, ax = plt.subplots(figsize=SIZE)
axes(ax)
events(ax)
for mode, col, mk, lab in [("publisher-backed", BLUE, "s", "Publisher-backed"), ("self-published", GREY, "o", "Self-published")]:
    g = r[r["mode"] == mode].sort_values("year")
    ax.plot(g.year, g["median"], color=col, marker=mk, ms=4.5, lw=1.1, label=lab, zorder=3)
ax.set_ylim(0, 70)
ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
ax.set_ylabel("Median first-year reviews")
ax.set_xlabel("Release year")
ax.legend(loc="upper left")
save(fig, "Figure_5")

# Figure 6: change in log first-year reviews, next vs. previous game (Table D2)
n = pd.read_csv(R / "figure_6_data.csv")
order = ["same_publisher", "different_publisher", "self_published"]
fig, ax = plt.subplots(figsize=SIZE)
axes(ax, years=False)
ax.axhline(0, color="black", lw=0.7)
for post, col, mk, off, lab in [(0.0, GREY, "o", -0.12, "2018–2022"), (1.0, BLUE, "s", 0.12, "2023–2025")]:
    g = n[n.post == post].set_index("group").loc[order]
    eb(ax, pd.Series([i + off for i in range(3)]), g.mean_dlog.values, g.ci_low.values, g.ci_high.values, col, mk, lab)
ax.set_xticks(range(3))
ax.set_xticklabels(["Same publisher", "Other publisher", "Self-published"])
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(-0.8, 0.7)
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.1f}".replace("-", MINUS)))
ax.set_ylabel("Change in log first-year reviews")
ax.set_xlabel("Next game after a publisher-backed game")
ax.legend(loc="upper right")
save(fig, "Figure_6")
