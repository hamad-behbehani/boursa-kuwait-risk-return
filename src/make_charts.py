"""Step 10: the six charts (charts/*.png) and the matching Tableau-ready CSVs (tableau/*.csv)."""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import (PROCESSED, RESULTS, CHARTS, TABLEAU, WALK_FORWARD_YEARS, load_classification_panel,
                    traded_share, train_clip_limits, walk_forward_predictions)

warnings.filterwarnings("ignore")
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COST = 0.0025
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12,
                     "axes.titlecolor": INK, "axes.titlelocation": "left", "figure.dpi": 150})


def finish(fig, name, note):
    fig.text(0.01, 0.01, note, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(CHARTS / f"{name}.png", facecolor="white")
    plt.close(fig)


def return_vs_risk(q):
    def perf(df):
        r = df["ret"]
        return pd.Series({"ann_return": (1 + r).prod() ** (4 / len(r)) - 1, "ann_vol": r.std() * 2, "quarters": len(r)})
    rows = []
    for period, lo, hi in [("Train 2012-2021", "2012Q1", "2021Q4"), ("Hold-out 2022-2026", "2022Q1", "2026Q4")]:
        s = q[(q.quarter >= lo) & (q.quarter <= hi)].groupby(["ticker", "sector"]).apply(perf).reset_index()
        s = s[s.quarters >= 8]
        s["period"] = period
        rows.append(s)
    rr = pd.concat(rows)
    rr["return_per_risk"] = rr.ann_return / rr.ann_vol
    rr["ticker"] = rr.ticker.str.replace(".KW", "", regex=False)
    rr.round(4).to_csv(TABLEAU / "1_return_vs_risk.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    for ax, period in zip(axes, rr.period.unique()):
        d = rr[rr.period == period]
        for mask, col, lab in [(d.sector != "Banks", ORANGE, "Other sectors"), (d.sector == "Banks", BLUE, "Banks")]:
            x = d[mask]
            ax.scatter(x.ann_vol * 100, x.ann_return * 100, s=40, color=col, edgecolor="white", linewidth=1.5, label=lab, zorder=3)
        for k, (_, r) in enumerate(d.nlargest(3, "return_per_risk").iterrows()):
            off = [(6, 6), (-8, 8), (6, -12)][k]
            ax.annotate(r.ticker, (r.ann_vol * 100, r.ann_return * 100), xytext=off, textcoords="offset points", fontsize=8,
                        color=INK, ha="left" if off[0] > 0 else "right", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_title(period)
        ax.set_xlabel("Volatility (% per year)")
    axes[0].set_ylabel("Total return incl. dividends (% per year)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Higher risk did not reliably bring higher return on Boursa Kuwait", x=0.01, ha="left", fontweight="bold", color=INK)
    finish(fig, "1_return_vs_risk", "36 Kuwaiti stocks, quarterly total returns. Top 3 by return per unit of risk are labelled.")


def growth_and_edge(data, feats):
    limits = train_clip_limits(data)
    P = walk_forward_predictions(data, feats, "RandomForest")
    recs, prev = [], set()
    for qt, d in P.groupby("target_q"):
        lo, hi = limits[int(qt[:4])]
        top = d.nlargest(len(d) // 3, "p")
        picks = set(top.ticker)
        traded = traded_share(prev, picks)
        prev = picks
        t, a = top.target_ret.clip(lo, hi).mean(), d.target_ret.clip(lo, hi).mean()
        recs.append({"quarter": qt, "year": int(qt[:4]), "rf_top_third": t, "rf_top_third_after_cost": t - traded * COST, "all_stocks_avg": a})
    g = pd.DataFrame(recs)
    for c in ["rf_top_third", "rf_top_third_after_cost", "all_stocks_avg"]:
        g[c + "_value_kwd"] = 1000 * (1 + g[c]).cumprod()
    g.round(4).to_csv(TABLEAU / "2_growth_of_1000_kwd.csv", index=False)

    x = pd.PeriodIndex(g.quarter, freq="Q").end_time
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for col, c, ls, lab in [("rf_top_third_value_kwd", BLUE, "-", "RF top third, before costs"),
                            ("rf_top_third_after_cost_value_kwd", BLUE, "--", "RF top third, after 0.25% cost per trade"),
                            ("all_stocks_avg_value_kwd", GRAY, "-", "All stocks, equal weight")]:
        ax.plot(x, g[col], color=c, linestyle=ls, linewidth=2, label=lab)
        ax.annotate(f"{g[col].iloc[-1]:,.0f} KWD", (x[-1], g[col].iloc[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    ax.set_ylabel("Value of 1,000 KWD")
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(x[0], x[-1] + pd.Timedelta(days=420))
    ax.set_title("The top third pulled ahead of the market average until 2021, then stopped gaining on it")
    finish(fig, "2_growth_of_1000_kwd", "Walk-forward 2016-2026: each year picked by a model trained only on earlier years. Returns clipped at 1%/99% limits from each year's training data. Not investment advice.")

    yr = g.assign(edge=g.rf_top_third_after_cost - g.all_stocks_avg).groupby("year").edge.sum().reset_index()
    yr["beat_market"] = yr.edge > 0
    yr.round(4).to_csv(TABLEAU / "5_edge_by_year.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(yr.year, yr.edge * 100, color=[BLUE if v > 0 else ORANGE for v in yr.edge], width=0.6, edgecolor="white", linewidth=2)
    for xx, v in zip(yr.year, yr.edge * 100):
        ax.text(xx, v + (0.4 if v >= 0 else -0.4), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(yr.year)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Edge vs all-stock average (% points per year)")
    ax.set_title(f"The edge was positive in {int(yr.beat_market.sum())} of {len(yr)} years, not every year")
    finish(fig, "5_edge_by_year", "Random Forest top third after 0.25% cost per trade, minus equal-weight average of all stocks. Sum of quarterly differences.")
    return g, yr


def bank_rank_shift():
    b = pd.read_csv(RESULTS / "bank_metrics_train_holdout.csv")
    b["train_rank"] = b.train_ratio.rank(ascending=False, method="first").astype(int)
    b["holdout_rank"] = b.holdout_ratio.rank(ascending=False, method="first").astype(int)
    b[["ticker", "train_ratio", "holdout_ratio", "train_rank", "holdout_rank"]].to_csv(TABLEAU / "3_bank_rank_shift.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    for _, r in b.iterrows():
        c = BLUE if r.holdout_rank < r.train_rank else ORANGE if r.holdout_rank > r.train_rank else GRAY
        ax.plot([0, 1], [r.train_rank, r.holdout_rank], color=c, linewidth=2, marker="o", markersize=7, markeredgecolor="white")
        ax.text(-0.04, r.train_rank, r.ticker, ha="right", va="center", fontsize=9, color=INK)
        ax.text(1.04, r.holdout_rank, r.ticker, ha="left", va="center", fontsize=9, color=INK)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(len(b) + 0.6, 0.4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Train 2012-2021", "Hold-out 2022-2026"])
    ax.set_yticks(range(1, len(b) + 1))
    ax.set_ylabel("Rank by return per unit of risk (1 = best)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Past rankings of banks did not hold")
    finish(fig, "3_bank_rank_shift", "9 listed banks, weekly total returns. Blue rose in rank, orange fell.")


def model_accuracy():
    m = pd.read_csv(RESULTS / "classification_all_stocks_walkforward_summary.csv").sort_values("mean_test_acc")
    m[["model", "mean_test_acc", "mean_train_acc", "mean_auc", "years_beating_baseline"]].to_csv(TABLEAU / "4_model_accuracy.csv", index=False)
    base = m.loc[m.model == "Baseline_Majority", "mean_test_acc"].iloc[0]
    mm = m[m.model != "Baseline_Majority"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(mm.model, mm.mean_test_acc * 100, color=BLUE, height=0.55, edgecolor="white", linewidth=2)
    ax.axvline(base * 100, color=INK2, linestyle="--", linewidth=1.2)
    ax.text(base * 100 + 0.1, -0.55, f"Baseline {base:.1%}", fontsize=8, color=INK2)
    for i, v in enumerate(mm.mean_test_acc):
        ax.text(v * 100 + 0.1, i, f"{v:.1%}", va="center", fontsize=8, color=INK)
    ax.set_ylim(-0.8, len(mm) - 0.5)
    ax.set_xlim(45, 55)
    ax.set_xlabel("Average test accuracy, 11 yearly walk-forward tests (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("No model predicts much better than a coin toss")
    finish(fig, "4_model_accuracy", "Question: will the stock beat the median stock next quarter? 36 stocks, 2016-2026.")


def cost_sensitivity():
    c = pd.read_csv(RESULTS / "costs_liquidity.csv")
    c = c[c.liquidity.isin(["all_stocks", "max_20pct_no_trade"])]
    c.to_csv(TABLEAU / "6_cost_liquidity_sensitivity.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for (mod, liq), col in [(("RandomForest", "all_stocks"), BLUE), (("RandomForest", "max_20pct_no_trade"), AQUA),
                            (("GradientBoosting", "all_stocks"), ORANGE), (("GradientBoosting", "max_20pct_no_trade"), YELLOW)]:
        d = c[(c.model == mod) & (c.liquidity == liq)]
        ax.plot(d.cost_per_side * 100, d.edge_per_quarter * 100, color=col, linewidth=2, marker="o", markersize=7, markeredgecolor="white")
        lab = f"{'RF' if mod == 'RandomForest' else 'GB'}, {'all stocks' if liq == 'all_stocks' else 'liquid only'}"
        dy = {"RF, all stocks": 7, "RF, liquid only": -7}.get(lab, 0)
        ax.annotate(lab, (d.cost_per_side.iloc[-1] * 100, d.edge_per_quarter.iloc[-1] * 100), xytext=(8, dy),
                    textcoords="offset points", fontsize=8, color=INK, va="center")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xlim(-0.05, 1.45)
    ax.set_xticks([0, 0.25, 0.5, 1.0])
    ax.set_xlabel("Trading cost per buy or sell (%)")
    ax.set_ylabel("Edge vs all-stock average (% points per quarter)")
    ax.set_title("The edge shrinks fast as trading costs rise")
    finish(fig, "6_cost_liquidity_sensitivity", "Walk-forward 2016-2026. Liquid only = traded on at least 80% of days in the previous year. Cost levels are assumptions.")


if __name__ == "__main__":
    q = pd.read_csv(PROCESSED / "quarterly_features_all.csv")
    data, feats = load_classification_panel(PROCESSED / "quarterly_features_all.csv")
    return_vs_risk(q)
    g, yr = growth_and_edge(data, feats)
    bank_rank_shift()
    model_accuracy()
    cost_sensitivity()
    print("Growth of 1,000 KWD:", g[[c for c in g.columns if c.endswith("_value_kwd")]].iloc[-1].round(0).to_dict())
    print("Years beating the basket:", int(yr.beat_market.sum()), "of", len(yr))
