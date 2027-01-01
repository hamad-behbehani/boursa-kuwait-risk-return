"""Step 4: answer the title question directly.

Ranks stocks and sectors by return per unit of risk (yearly total return / yearly volatility)
in the training period (2012-2021) and the hold-out period (2022-2026), then checks whether
the ranking of the first period carried over to the second.
A sector's figure is an equal-weight basket of its stocks, rebalanced each quarter: each quarter's
sector return is the mean (not the median) of its stocks' returns. "stocks" = stocks with data in the period.
"""
import pandas as pd
from common import PROCESSED, RESULTS

PERIODS = [("Train 2012-2021", "2012Q1", "2021Q4"), ("Hold-out 2022-2026", "2022Q1", "2026Q4")]
MIN_QUARTERS = 8


def perf(r):
    ret = (1 + r).prod() ** (4 / len(r)) - 1
    vol = r.std() * 2   # quarterly volatility x sqrt(4)
    return pd.Series({"ann_return": ret, "ann_vol": vol, "return_per_risk": ret / vol, "quarters": len(r)})


def rank_table(q, key):
    rows = []
    for period, lo, hi in PERIODS:
        d = q[(q.quarter >= lo) & (q.quarter <= hi)]
        n_stocks = d.groupby("sector")["ticker"].nunique()
        if key == "sector":
            # mean (not median) of the sector's stock returns each quarter = equal-weight basket
            d = d.groupby(["sector", "quarter"], as_index=False)["ret"].mean()
        t = d.groupby(key)["ret"].apply(perf).unstack().reset_index()
        if key == "sector":
            t["stocks"] = t["sector"].map(n_stocks)
        t = t[t.quarters >= MIN_QUARTERS].sort_values("return_per_risk", ascending=False)
        t.insert(0, "rank", range(1, len(t) + 1))
        t.insert(0, "period", period)
        rows.append(t)
    return pd.concat(rows)


if __name__ == "__main__":
    q = pd.read_csv(PROCESSED / "quarterly_features_all.csv")
    stocks = rank_table(q, "ticker")
    stocks["ticker"] = stocks["ticker"].str.replace(".KW", "", regex=False)
    stocks = stocks.merge(q.assign(ticker=q.ticker.str.replace(".KW", "", regex=False))[["ticker", "sector"]].drop_duplicates(), on="ticker")
    sectors = rank_table(q, "sector")
    stocks.round(4).to_csv(RESULTS / "stock_ranking.csv", index=False)
    sectors.round(4).to_csv(RESULTS / "sector_ranking.csv", index=False)

    wide = stocks.pivot(index="ticker", columns="period", values="return_per_risk").dropna()
    rho = wide.rank().corr().iloc[0, 1]
    pd.DataFrame([{"stocks_in_both_periods": len(wide), "rank_corr_train_vs_holdout": round(rho, 3)}]).to_csv(
        RESULTS / "ranking_persistence.csv", index=False)
    for period, _, _ in PERIODS:
        print(period)
        print(sectors[sectors.period == period][["rank", "sector", "ann_return", "ann_vol", "return_per_risk"]].round(3).to_string(index=False))
        print(stocks[stocks.period == period].head(3)[["rank", "ticker", "sector", "return_per_risk"]].round(3).to_string(index=False))
    print(f"Rank correlation of stocks between the two periods: {rho:.2f} ({len(wide)} stocks)")
