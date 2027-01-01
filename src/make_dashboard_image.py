"""Step 11: one high-resolution overview image of the six charts (charts/dashboard_overview.png)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

BLUE, ORANGE, AQUA, YELLOW, PURPLE, PINK = "#257de0", "#f47230", "#00b894", "#f2a600", "#8e6bd8", "#d94f8a"
INK, INK2, GRID, MUTED, BAD, PANEL, LINE = "#191919", "#5f5f5f", "#ececec", "#a8a8a8", "#d64545", "#ffffff", "#e3e3e3"
BG = "#f7f6f3"
SECT = {"Banks": BLUE, "Financial Services": ORANGE, "Industrials": AQUA, "Real Estate": YELLOW, "Consumer": PURPLE, "Telecom": PINK}
plt.rcParams.update({"font.family": "Inter", "font.size": 10, "axes.edgecolor": LINE, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.titlesize": 13, "axes.titleweight": "semibold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.titlepad": 26, "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.facecolor": PANEL})
from common import TABLEAU, CHARTS
T = str(TABLEAU) + "/"
risk = pd.read_csv(T + "1_return_vs_risk.csv"); growth = pd.read_csv(T + "2_growth_of_1000_kwd.csv")
banks = pd.read_csv(T + "3_bank_rank_shift.csv"); models = pd.read_csv(T + "4_model_accuracy.csv")
edge = pd.read_csv(T + "5_edge_by_year.csv"); costs = pd.read_csv(T + "6_cost_liquidity_sensitivity.csv")
pctf = lambda v, d=0: f"{v*100:.{d}f}%"

fig = plt.figure(figsize=(12, 15), facecolor=BG)
gs = GridSpec(4, 4, figure=fig, left=0.06, right=0.96, top=0.815, bottom=0.12,
              height_ratios=[0.5, 1, 1, 1], hspace=0.9, wspace=0.5)

# ---------- header
fig.text(0.06, 0.965, "BOURSA KUWAIT ANALYSIS  ·  36 STOCKS  ·  2012–2026", fontsize=10, color=INK2, fontweight="medium")
fig.text(0.06, 0.94, "Which Kuwaiti stocks and sectors gave the best return for their risk?", fontsize=21, color=INK, fontweight="semibold", va="top")
end = growth.iloc[-1]
beat = int((edge.beat_market.astype(str) == "True").sum()); yrs = len(edge)
def split(a, b):
    d = growth[(growth.year >= a) & (growth.year <= b)]
    return {c: 1000 * (1 + d[c]).prod() for c in ["rf_top_third_after_cost", "all_stocks_avg"]}
early, late = split(2016, 2021), split(2022, 2026)
from common import RESULTS
secr = pd.read_csv(RESULTS / "sector_ranking.csv")
sec_tr, sec_ho = (secr[(secr.period.str.startswith(p)) & (secr["rank"] == 1)].sector.iloc[0] for p in ("Train", "Hold"))
rho = pd.read_csv(RESULTS / "ranking_persistence.csv").rank_corr_train_vs_holdout.iloc[0]
best_line = (f"Best sector for return per risk: {sec_tr} in both periods. " if sec_tr == sec_ho
             else f"Best sector for return per risk: {sec_tr} in 2012–2021, {sec_ho} in 2022–2026. ")
best_line += f"Stock rankings did not carry over (rank correlation {rho:+.2f})."
fig.text(0.06, 0.905, (f"From {growth.quarter.iloc[0]} to {end.quarter}, the model's top third of 36 stocks turned 1,000 KWD into "
          f"{end.rf_top_third_after_cost_value_kwd:,.0f} KWD after a 0.25% cost per trade,\nagainst {end.all_stocks_avg_value_kwd:,.0f} KWD for an equal-weight basket. "
          f"The edge came in 2016–2021 ({early['rf_top_third_after_cost']:,.0f} vs {early['all_stocks_avg']:,.0f} KWD) and disappeared\nin 2022–2026 "
          f"({late['rf_top_third_after_cost']:,.0f} vs {late['all_stocks_avg']:,.0f} KWD).\n" + best_line),
         fontsize=11.5, color=INK, va="top", linespacing=1.5)

# ---------- KPI tiles
rf = costs[(costs.model == "RandomForest") & (costs.liquidity == "all_stocks")].set_index("cost_per_side")
gb = models.set_index("model")
tiles = [("1,000 KWD in the top third, after costs", f"{end.rf_top_third_after_cost_value_kwd:,.0f} KWD", f"Before costs {end.rf_top_third_value_kwd:,.0f}  ·  basket {end.all_stocks_avg_value_kwd:,.0f}"),
         ("Extra return per quarter, 0.25% cost", f"+{rf.loc[0.0025,'edge_per_quarter']*100:.1f}%", f"Before costs +{rf.loc[0.0,'edge_per_quarter']*100:.1f}%  ·  t-stat {rf.loc[0.0025,'t_stat']:.2f}"),
         ("Best accuracy on unseen years", pctf(gb.loc['GradientBoosting','mean_test_acc'], 1), f"Baseline {pctf(gb.loc['Baseline_Majority','mean_test_acc'],1)}: close, weak evidence"),
         ("Years it beat the basket", f"{beat} of {yrs}", f"Average yearly edge: +{edge.edge.mean()*100:.1f}%")]
for i, (lab, big, sub) in enumerate(tiles):
    pos = gs[0, 0].get_position(fig)
    wid = (0.96 - 0.06 - 3 * 0.02) / 4
    ax = fig.add_axes([0.06 + i * (wid + 0.02), pos.y0, wid, pos.height]); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.06", transform=ax.transAxes, fc=PANEL, ec=LINE, lw=1, clip_on=False))
    ax.text(0.08, 0.86, lab, fontsize=9, color=INK2, transform=ax.transAxes, va="top", wrap=True)
    ax.text(0.08, 0.44, big, fontsize=22, color=INK, transform=ax.transAxes, va="center", family="DejaVu Serif")
    ax.text(0.08, 0.14, sub, fontsize=8.2, color=INK2, transform=ax.transAxes, va="center")

def card(ax, title, sub):
    ax.set_title(title)
    ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=8.8, color=INK2, va="bottom")

# 1 return vs risk
ax = fig.add_subplot(gs[1, 0:2])
for _, r in risk.iterrows():
    c = SECT[r.sector]; train = r.period.startswith("Train")
    ax.scatter(r.ann_vol*100, r.ann_return*100, s=46, zorder=3, facecolor=PANEL if train else c, edgecolor=c if train else PANEL, linewidth=1.8 if train else 1.2)
ax.axhline(0, color=MUTED, lw=0.9)
ax.set_xlabel("Volatility per year (%)", fontsize=9); ax.set_ylabel("Return per year (%)", fontsize=9)
for k, (_, d) in enumerate(risk.nlargest(3, "return_per_risk").iterrows()):
    off = [(-12, 8), (12, 6), (-12, 8)][k]
    ax.annotate(d.ticker, (d.ann_vol*100, d.ann_return*100), xytext=off, textcoords="offset points", fontsize=8, color=INK,
                ha="left" if off[0] > 0 else "right", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
card(ax, "Return versus risk for each stock", "One dot per stock and period. Hollow = train 2012–2021, filled = hold-out 2022–2026.\nTop 3 by return per unit of risk are labelled.")
ax.set_title("Return versus risk for each stock", pad=38)
hs = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=6, label=s) for s, c in SECT.items()]
ax.legend(handles=hs, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=6, handletextpad=0.2, columnspacing=0.9)

# 2 growth
ax = fig.add_subplot(gs[1, 2:4])
idx = np.arange(len(growth) + 1)
for key, col, lab, lw in [("all_stocks_avg", MUTED, "Equal-weight basket", 2), ("rf_top_third_after_cost", ORANGE, "After 0.25% cost", 2), ("rf_top_third", BLUE, "Model top third", 2.6)]:
    v = np.r_[1000, growth[key + "_value_kwd"].values]
    ax.plot(idx, v, color=col, lw=lw, label=lab)
    ax.text(idx[-1] + 0.8, v[-1], f"{v[-1]:,.0f}", fontsize=8.5, color=INK, va="center")
ax.axhline(1000, color=MUTED, lw=0.8, ls=(0, (3, 3)))
yt = [i + 1 for i, q in enumerate(growth.quarter) if q.endswith("Q1")][::2]
ax.set_xticks(yt); ax.set_xticklabels([growth.quarter.iloc[i-1][:4] for i in yt])
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_xlim(0, idx[-1] + 5)
ax.legend(frameon=False, fontsize=8, loc="upper left")
card(ax, "Growth of 1,000 KWD", "Top third picked each quarter using only earlier data (walk-forward).\nValues in KWD, starting from 1,000 in early 2016.")
ax.set_title("Growth of 1,000 KWD", pad=38)

# 3 bank slope
ax = fig.add_subplot(gs[2, 0:2]); ax.grid(False); ax.set_xticks([]); ax.set_yticks([]); ax.spines["bottom"].set_visible(False)
n = len(banks)
for _, r in banks.iterrows():
    c = BLUE if r.holdout_rank < r.train_rank else ORANGE if r.holdout_rank > r.train_rank else MUTED
    ax.plot([0, 1], [r.train_rank, r.holdout_rank], color=c, lw=2.2, marker="o", markersize=6, markeredgecolor=PANEL)
    ax.text(-0.04, r.train_rank, f"{r.train_rank}. {r.ticker}  {r.train_ratio:.2f}", ha="right", va="center", fontsize=8.5, color=INK)
    ax.text(1.04, r.holdout_rank, f"{r.holdout_ratio:.2f}  {r.ticker}  {r.holdout_rank}", ha="left", va="center", fontsize=8.5, color=INK)
ax.text(0, 0.1, "Train 2012–2021", ha="center", fontsize=8.5, color=INK2); ax.text(1, 0.1, "Hold-out 2022–2026", ha="center", fontsize=8.5, color=INK2)
ax.set_ylim(n + 0.6, -0.3); ax.set_xlim(-0.75, 2.0)
card(ax, "Bank ranks did not hold up", "Nine banks ranked by return per unit of risk in each period.\nBlue rose in rank, orange fell. Label = rank, bank, return per risk.")
ax.set_title("Bank ranks did not hold up", pad=38)

# 4 models
ax = fig.add_subplot(gs[2, 2:4])
m = models.sort_values("mean_test_acc")
names = {"NeuralNet": "Neural net (MLP)", "KNN": "KNN", "Baseline_Majority": "Baseline", "Logistic": "Logistic", "RandomForest": "Random forest", "GradientBoosting": "Gradient boosting"}
y = np.arange(len(m))
base = float(models.loc[models.model == "Baseline_Majority", "mean_test_acc"].iloc[0])
ax.axvline(base*100, color=INK2, ls=(0, (4, 3)), lw=1)
for yi, (_, r) in zip(y, m.iterrows()):
    ax.plot([r.mean_test_acc*100, r.mean_train_acc*100], [yi, yi], color=MUTED, lw=2, zorder=2)
    ax.scatter(r.mean_train_acc*100, yi, s=44, facecolor=PANEL, edgecolor=BLUE, lw=1.8, zorder=3)
    ax.scatter(r.mean_test_acc*100, yi, s=60, color=MUTED if r.model == "Baseline_Majority" else BLUE, edgecolor=PANEL, zorder=4)
ax.set_yticks(y); ax.set_yticklabels([f"{names[k]}   {v*100:.1f}%" for k, v in zip(m.model, m.mean_test_acc)], fontsize=9); ax.tick_params(axis="y", length=0)
ax.set_xlim(44, 70); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")); ax.grid(axis="y", visible=False)
card(ax, "Model accuracy on unseen years", "Filled = test accuracy (number shown), hollow = training accuracy,\ndashed = majority-class baseline. A long gap means overfitting.")
ax.set_title("Model accuracy on unseen years", pad=38)

# 5 edge by year
ax = fig.add_subplot(gs[3, 0:2])
cols = [BLUE if e >= 0 else BAD for e in edge.edge]
ax.bar(edge.year.astype(str), edge.edge*100, color=cols, width=0.62, zorder=3)
for x_, e in zip(edge.year.astype(str), edge.edge):
    ax.text(x_, e*100 + (0.5 if e >= 0 else -0.5), f"{'+' if e > 0 else ''}{e*100:.1f}%", ha="center", va="bottom" if e >= 0 else "top", fontsize=7.8, color=INK)
ax.axhline(0, color=INK2, lw=0.9); ax.grid(axis="x", visible=False)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")); ax.set_ylim(edge.edge.min()*100 - 3, edge.edge.max()*100 + 3)
card(ax, "Edge over the basket, year by year", "Return of the top third after a 0.25% cost per trade, minus the\nequal-weight basket. Red years trailed the basket.")
ax.set_title("Edge over the basket, year by year", pad=38)

# 6 costs
gbr = costs[(costs.model == "GradientBoosting") & (costs.liquidity == "all_stocks")]["avg_share_of_picks_replaced"].iloc[0] * 100
ax = fig.add_subplot(gs[3, 2:4])
for (mod, liq), d in costs.groupby(["model", "liquidity"]):
    d = d.sort_values("cost_per_side"); col = BLUE if mod == "RandomForest" else ORANGE; dashed = liq != "all_stocks"
    ax.plot(d.cost_per_side*100, d.edge_per_quarter*100, color=col, lw=2, ls=(0, (5, 4)) if dashed else "-", marker="o", markersize=5,
            markerfacecolor=PANEL if dashed else col, markeredgecolor=col if dashed else PANEL,
            label=f"{names[mod]}, {'liquid stocks only' if dashed else 'all stocks'}")
ax.axhline(0, color=INK2, lw=0.9)
ax.set_xticks([0, 0.25, 0.5, 1]); ax.set_xticklabels(["0%", "0.25%", "0.5%", "1%"])
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}%"))
ax.set_xlabel("Cost per trade, each side", fontsize=9); ax.set_ylabel("Extra return per quarter", fontsize=9)
ax.legend(frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, columnspacing=1.2)
card(ax, "How trading costs eat the edge", f"The models replace about {rf.loc[0.0,'avg_share_of_picks_replaced']*100:.0f}% (RF) to {gbr:.0f}% (GB) of their picks each quarter.\nLiquid stocks = traded on at least 80% of days.")
ax.set_title("How trading costs eat the edge", pad=38)

fig.text(0.06, 0.03, "Source: daily prices and dividends from Yahoo Finance, 2012–2026, turned into quarterly total returns, clipped at the 1st/99th percentiles\n"
         "of each year's training data. Boursa Kuwait fees not verified, so costs are shown as a range. Educational project, not investment advice.", fontsize=8.5, color=INK2, va="bottom", linespacing=1.5)
fig.savefig(CHARTS / "dashboard_overview.png", dpi=200, facecolor=BG)
print("saved")
