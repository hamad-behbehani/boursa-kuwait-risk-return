"""Step 4: can simple past-performance rules pick the best banks?

Weekly total returns for the 9 listed banks. Rank banks on 2012-2021 (train) by a
Sharpe-like ratio, Sortino and Calmar, hold the top 3, and check 2022-2026 (hold-out).
Benchmark: all banks equally weighted (Yahoo has no history for the Boursa Kuwait indices).
"""
import numpy as np
import pandas as pd
from common import PROCESSED, RESULTS, daily_total_return, load_tickers

TRAIN_END = "2022-01-01"


def weekly_returns(prices):
    df = prices.sort_values(["ticker", "date"]).copy()
    df["ret"] = daily_total_return(df["close"], df["dividend"], df.groupby("ticker")["close"].shift(1))
    # Boursa Kuwait trades Sunday to Thursday, so weeks start on Sunday
    df["week"] = df["date"] - pd.to_timedelta((df["date"].dt.dayofweek + 1) % 7, unit="D")
    return df.dropna(subset=["ret"]).groupby(["ticker", "week"])["ret"].apply(lambda r: (1 + r).prod() - 1).unstack(0)


def metrics(x, bench=None):
    x = x.dropna()
    ret = (1 + x).prod() ** (52 / len(x)) - 1
    vol = x.std() * np.sqrt(52)
    down = np.sqrt((np.minimum(x, 0) ** 2).mean()) * np.sqrt(52)
    equity = (1 + x).cumprod()
    mdd = (equity / equity.cummax() - 1).min()
    out = {"return": ret, "vol": vol, "ratio": ret / vol, "sortino": ret / down, "max_dd": mdd, "calmar": ret / abs(mdd)}
    if bench is not None:
        b = bench.loc[x.index]
        out["beta"] = np.cov(x, b)[0, 1] / b.var()
    return out


if __name__ == "__main__":
    banks = load_tickers().query("sector == 'Banks'")["ticker"]
    prices = pd.read_csv(PROCESSED / "prices_clean.csv", parse_dates=["date"])
    prices = prices[prices["ticker"].isin(banks)]
    weekly = weekly_returns(prices)
    bench = weekly.mean(axis=1)
    is_train = weekly.index < TRAIN_END
    train = pd.DataFrame({t: metrics(weekly.loc[is_train, t], bench) for t in weekly}).T
    hold = pd.DataFrame({t: metrics(weekly.loc[~is_train, t], bench) for t in weekly}).T

    rows = []
    hw = weekly.loc[~is_train]
    for rule in ["ratio", "sortino", "calmar"]:
        top3 = train[rule].sort_values(ascending=False).index[:3].tolist()
        rho = train[rule].rank().corr(hold["ratio"].rank())
        p = metrics(hw[top3].mean(axis=1))
        rows.append({"rule": rule, "top3": " ".join(t.replace(".KW", "") for t in top3), "rank_corr_train_vs_holdout": rho,
                     "holdout_return": p["return"], "holdout_vol": p["vol"], "holdout_ratio": p["ratio"], "holdout_max_dd": p["max_dd"]})
    ew = metrics(hw.mean(axis=1))
    rows.append({"rule": "all banks equal weight", "holdout_return": ew["return"], "holdout_vol": ew["vol"],
                 "holdout_ratio": ew["ratio"], "holdout_max_dd": ew["max_dd"]})
    rules = pd.DataFrame(rows).round(4)
    rules.to_csv(RESULTS / "bank_selection_rules.csv", index=False)
    print(rules.to_string(index=False))

    nt = prices[prices["date"] < TRAIN_END].groupby("ticker")["no_trade"].mean()
    summary = pd.DataFrame({
        "ticker": [t.replace(".KW", "") for t in train.index],
        "train_return": train["return"].values, "train_vol": train["vol"].values, "train_ratio": train["ratio"].values,
        "train_max_dd": train["max_dd"].values, "holdout_return": hold["return"].values, "holdout_vol": hold["vol"].values,
        "holdout_ratio": hold["ratio"].values, "holdout_max_dd": hold["max_dd"].values, "holdout_beta": hold["beta"].values,
        "no_trade_days_train_pct": nt.reindex(train.index).values,
    }).round(4)
    summary.to_csv(RESULTS / "bank_metrics_train_holdout.csv", index=False)
