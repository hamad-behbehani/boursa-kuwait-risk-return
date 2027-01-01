"""Step 1: download daily prices, dividends and bonus shares from Yahoo Finance (via yfinance).

Yahoo Finance data is for personal use under Yahoo's terms, so it is not included in this
repository. Run this script to rebuild data/raw/ on your own machine.
"""
import pandas as pd
import yfinance as yf
from common import RAW, load_tickers

OIL = "BZ=F"   # Brent crude futures


def download(symbol):
    df = yf.Ticker(symbol).history(period="max", auto_adjust=False, actions=True)
    if df.empty:
        print(f"{symbol}: no data returned")
        return None
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    df = df.rename(columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close",
                            "Volume": "volume", "Dividends": "dividend", "Stock Splits": "split"})
    df["ticker"] = symbol
    print(f"{symbol}: {len(df)} days, {df['date'].min().date()} to {df['date'].max().date()}")
    return df[["ticker", "date", "open", "high", "low", "close", "volume", "dividend", "split"]]


if __name__ == "__main__":
    frames = [download(t) for t in load_tickers()["ticker"]]
    prices = pd.concat([f for f in frames if f is not None])
    prices.to_csv(RAW / "prices_daily.csv", index=False)
    oil = download(OIL)
    if oil is not None:
        oil.to_csv(RAW / "oil_daily.csv", index=False)
    print("Saved to", RAW)
