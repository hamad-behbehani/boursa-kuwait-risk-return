# Data

| File | What it holds | Source | In a public repo? |
| --- | --- | --- | --- |
| `tickers.csv` | The 36 Yahoo Finance symbols, sector and first quarter with data | Yahoo Finance sector labels | Yes |
| `cbk_discount_rate.csv` | Central Bank of Kuwait discount rate and the date each change took effect | CBK circulars and press releases | Yes |
| `raw/prices_daily.csv` | Daily open, high, low, close (fils), volume, cash dividends and bonus shares | Yahoo Finance via `src/fetch_prices.py` | No |
| `raw/oil_daily.csv` | Daily Brent crude futures (BZ=F) | Yahoo Finance via `src/fetch_prices.py` | No |
| `processed/prices_clean.csv` | Cleaned daily prices from 2012 | `src/clean_prices.py` | No |
| `processed/cleaning_log.csv` | Every fix made while cleaning | `src/clean_prices.py` | No |
| `processed/quarterly_features_all.csv` | Quarterly return, volatility, dividend yield and no-trade share per stock | `src/build_quarterly.py` | No |
| `processed/quarterly_features_banks.csv` | The same for the 9 banks | `src/build_quarterly.py` | No |
| `processed/oil_quarterly.csv` | Quarterly Brent return | `src/build_quarterly.py` | No |

Yahoo Finance data is for personal use under Yahoo's terms of service, which do not allow
redistributing it. That is why `raw/` and `processed/` are listed in `.gitignore`.
Run steps 1 to 3 of the pipeline to rebuild them on your own machine.

## Quarterly feature definitions

- `ret`: compounded daily total return, where daily return = (close + cash dividend) / previous close - 1
- `vol`: standard deviation of daily returns x sqrt(250)
- `div_yield`: cash dividends in the quarter / last close of the previous quarter
- `no_trade`: share of trading days with zero volume
- Quarters with fewer than 20 trading days are dropped.
