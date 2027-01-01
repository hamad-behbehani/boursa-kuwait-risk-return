"""Step 2: clean daily prices.

Yahoo prices for Boursa Kuwait are in fils and already adjusted for bonus shares
(recorded as splits), but not for cash dividends, which are kept in their own column.
Every fix is written to data/processed/cleaning_log.csv.
"""
import pandas as pd
from common import RAW, PROCESSED, START_DATE


def clean_one(df, log):
    t = df["ticker"].iloc[0]
    df = df.reset_index(drop=True)

    # Days recorded in dinars instead of fils: price below 1% of the day before, and x1000 is close to it
    prev = df["close"].shift(1)
    in_kwd = (df["close"] < prev / 100) & ((df["close"] * 1000 / prev - 1).abs() < 0.2)
    for d in df.loc[in_kwd, "date"]:
        log.append({"ticker": t, "date": d, "fix": "dinar unit x1000"})
    df.loc[in_kwd, ["open", "high", "low", "close"]] *= 1000

    # Spike-and-revert ticks: a jump of more than 15% that reverses the next day to within 5%
    while True:
        up = df["close"] / df["close"].shift(1) - 1
        back = df["close"].shift(-1) / df["close"] - 1
        reverts = (df["close"].shift(-1) / df["close"].shift(1) - 1).abs() < 0.05
        spike = (up.abs() > 0.15) & (back.abs() > 0.15) & (up * back < 0) & reverts
        if not spike.any():
            break
        i = spike.idxmax()
        log.append({"ticker": t, "date": df.loc[i, "date"], "fix": "spike removed"})
        if i + 1 in df.index:   # keep any dividend paid on the dropped day
            df.loc[i + 1, "dividend"] += df.loc[i, "dividend"]
        df = df.drop(i).reset_index(drop=True)

    # First row far from the next one (more than 25%) is usually a bad start of the series
    if len(df) > 1 and abs(df.loc[1, "close"] / df.loc[0, "close"] - 1) > 0.25:
        log.append({"ticker": t, "date": df.loc[0, "date"], "fix": "bad first row removed"})
        df = df.drop(0).reset_index(drop=True)

    # High and low must contain open and close
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    # Days with zero volume are flagged as no-trade days (a liquidity measure)
    df["no_trade"] = (df["volume"].fillna(0) == 0).astype(int)
    return df


def clean(prices):
    prices = prices.dropna(subset=["close"])
    prices = prices[prices["close"] > 0]
    prices = prices[prices["date"] >= START_DATE]
    prices = prices.drop_duplicates(subset=["ticker", "date"]).sort_values(["ticker", "date"])
    prices["dividend"] = prices["dividend"].fillna(0)
    log = []
    out = pd.concat([clean_one(df, log) for _, df in prices.groupby("ticker")])
    return out, pd.DataFrame(log)


if __name__ == "__main__":
    raw = pd.read_csv(RAW / "prices_daily.csv", parse_dates=["date"])
    out, log = clean(raw)
    cols = ["ticker", "date", "open", "high", "low", "close", "volume", "dividend", "no_trade"]
    out[cols].to_csv(PROCESSED / "prices_clean.csv", index=False)
    log.to_csv(PROCESSED / "cleaning_log.csv", index=False)
    print(f"{len(raw)} raw rows -> {len(out)} clean rows, {len(log)} fixes")
    print(log["fix"].value_counts().to_string() if len(log) else "no fixes")
