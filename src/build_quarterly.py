"""Step 3: turn clean daily prices into a quarterly panel.

Daily total return = (close + cash dividend) / previous close - 1.
Per stock and quarter: ret (compounded total return), vol (daily std x sqrt(250)),
div_yield (dividends / last close of the previous quarter), no_trade (share of zero-volume days).
Quarters with fewer than 20 trading days are dropped.
"""
import numpy as np
import pandas as pd
from common import RAW, PROCESSED, START_DATE, daily_total_return, load_tickers

MIN_DAYS = 20


def quarterly_panel(prices):
    df = prices.sort_values(["ticker", "date"]).copy()
    df["prev_close"] = df.groupby("ticker")["close"].shift(1)
    df["r"] = daily_total_return(df["close"], df["dividend"], df["prev_close"])
    df["quarter"] = df["date"].dt.to_period("Q").astype(str)
    df = df.dropna(subset=["r"])
    g = df.groupby(["ticker", "quarter"])
    q = pd.DataFrame({
        "ret": g["r"].apply(lambda r: (1 + r).prod() - 1),
        "vol": g["r"].std() * np.sqrt(250),
        "div_yield": g["dividend"].sum() / g["prev_close"].first(),
        "no_trade": g["no_trade"].mean(),
        "days": g.size(),
    }).reset_index()
    return q[q["days"] >= MIN_DAYS].drop(columns="days")


def oil_quarterly(oil):
    oil = oil[oil["date"] >= pd.Timestamp(START_DATE) - pd.DateOffset(months=3)].copy()
    oil["quarter"] = oil["date"].dt.to_period("Q").astype(str)
    last = oil.sort_values("date").groupby("quarter")["close"].last()
    out = last.pct_change().rename("oil_ret").reset_index()
    return out[out["quarter"] >= "2012Q1"]


if __name__ == "__main__":
    prices = pd.read_csv(PROCESSED / "prices_clean.csv", parse_dates=["date"])
    q = quarterly_panel(prices).merge(load_tickers()[["ticker", "sector"]], on="ticker")
    q = q[["ticker", "sector", "quarter", "ret", "vol", "div_yield", "no_trade"]].round(4)
    q.to_csv(PROCESSED / "quarterly_features_all.csv", index=False)
    q[q["sector"] == "Banks"].drop(columns="sector").to_csv(PROCESSED / "quarterly_features_banks.csv", index=False)
    print(f"{q['ticker'].nunique()} stocks, {len(q)} stock-quarters")
    oil_path = RAW / "oil_daily.csv"
    if oil_path.exists():
        oil_quarterly(pd.read_csv(oil_path, parse_dates=["date"])).round(4).to_csv(PROCESSED / "oil_quarterly.csv", index=False)
