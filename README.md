# Which Kuwaiti stocks give the best return for their risk?

An end-to-end analysis of 36 Boursa Kuwait stocks from 2012 to 2026: data collection, cleaning,
risk and return measures, forecasting models tested on unseen years, a trading-cost check, and a dashboard.

**[Open the interactive dashboard](https://hamad-behbehani.github.io/boursa-kuwait-risk-return/)**

![Dashboard overview](charts/dashboard_overview.png)

## Key findings

- **Past winners did not stay winners.** The three banks with the best return per unit of risk in 2012-2021
  returned 6.8% a year in 2022-2026, below the 8.2% of all nine banks held equally.
- **Stock returns were very hard to forecast.** No regression model beat the simple average on the hold-out
  period (hold-out R² ≤ 0 for every model).
- **Ranking worked slightly better than chance.** Asked whether a stock would beat the median stock next
  quarter, the best models were right 52-53% of the time against a 50.8% baseline, in a yearly walk-forward test.
- **A small edge, sensitive to costs.** Holding the Random Forest's top third each quarter beat the
  equal-weight average by 1.2% a quarter before costs (t = 2.46) and 1.0% after a 0.25% cost per trade (t = 2.04).
  At 1% per trade the edge almost disappears, because the model replaces 80-100% of its picks each quarter.
- 1,000 KWD in the model's top third grew to 5,295 KWD before costs and 4,857 KWD after costs (2016-2026),
  against 3,299 KWD for the equal-weight basket. The edge was positive in 9 of 11 years.

## Data

| Source | Used for |
| --- | --- |
| Yahoo Finance (via `yfinance`) | Daily prices, cash dividends and bonus shares for 36 stocks; Brent crude |
| Central Bank of Kuwait | Discount rate, from its circulars and press releases |

- 36 stocks in six sectors: Banks (9), Financial Services (9), Industrials (7), Real Estate (6), Consumer (3), Telecom (2).
- Prices are in fils. Yahoo adjusts them for bonus shares but not for cash dividends, so total returns add dividends back.
- The analysis starts in 2012 because dividend history is incomplete before then.
- Yahoo has only one day of history for the Boursa Kuwait indices, so the benchmark is an equal-weight basket.
- See [data/README.md](data/README.md) for every file and column.

## Method

1. **Cleaning** (`clean_prices.py`): fixed days recorded in dinars instead of fils, removed one-day spikes
   that reverse the next day, fixed high/low ranges, flagged zero-volume days. Every fix is logged.
2. **Quarterly panel** (`build_quarterly.py`): return, volatility, dividend yield and no-trade share per stock and quarter.
3. **Selection rules** (`bank_selection.py`): ranked the 9 banks by Sharpe-like ratio, Sortino and Calmar on
   2012-2021 and tested the top three on 2022-2026.
4. **Regression** (`regression_models.py`, `regression_robustness.py`): Ridge, Random Forest, Gradient Boosting,
   KNN, a small neural network and exponential smoothing, against two naive baselines.
5. **Classification** (`classification_walkforward.py`): target = beats the median stock next quarter.
   Features are ranked within each quarter; the central bank rate, oil returns and sector are added.
   Each year from 2016 to 2026 is tested by a model trained only on earlier years.
6. **Portfolio and costs** (`portfolio_check.py`, `costs_liquidity.py`): top third vs the equal-weight average,
   with returns clipped at the 1st/99th percentiles, four cost levels and a liquidity filter.

No future data is used: features come from the current quarter or earlier, and clipping limits
come from training data only.

## Results

**Walk-forward classification, 36 stocks, 2016-2026**

| Model | Test accuracy | Train accuracy | AUC | Years beating baseline |
| --- | --- | --- | --- | --- |
| Gradient Boosting | 52.6% | 67.6% | 0.529 | 6 of 11 |
| Random Forest | 52.3% | 64.9% | 0.525 | 6 of 11 |
| Logistic regression | 51.6% | 57.0% | 0.524 | 4 of 11 |
| Baseline (majority class) | 50.8% | 51.6% | 0.500 | - |
| KNN | 50.5% | 60.8% | 0.505 | 4 of 11 |
| Neural network | 49.2% | 48.4% | 0.494 | 0 of 11 |

The gap between training and test accuracy in the tree models shows overfitting.

**Edge of the Random Forest top third over the equal-weight average, per quarter (t-stat)**

| Cost per trade | All stocks | Liquid stocks only |
| --- | --- | --- |
| 0% | +1.20% (2.46) | +1.18% (1.91) |
| 0.25% | +1.00% (2.04) | +0.98% (1.57) |
| 0.5% | +0.79% (1.62) | +0.77% (1.24) |
| 1% | +0.39% (0.79) | +0.37% (0.59) |

Liquid stocks = traded on at least 80% of days in the previous year. Gradient Boosting's edge came mostly
from illiquid stocks and fell to about zero at 0.5% per trade once they were removed.

All result tables are in [results/](results/).

| | |
| --- | --- |
| ![](charts/2_growth_of_1000_kwd.png) | ![](charts/6_cost_liquidity_sensitivity.png) |
| ![](charts/3_bank_rank_shift.png) | ![](charts/4_model_accuracy.png) |

## Interactive dashboard

[docs/index.html](docs/index.html) is a self-contained web dashboard with the six views and filters for
sector, stock and period. It needs no server or internet connection: open the file in any browser.

To publish it with GitHub Pages: **Settings > Pages > Build and deployment**, choose **Deploy from a branch**,
then branch `main` and folder `/docs`. The live version is at
[https://hamad-behbehani.github.io/boursa-kuwait-risk-return/](https://hamad-behbehani.github.io/boursa-kuwait-risk-return/).

The page reads `docs/data.js`, which `src/build_site_data.py` builds from the Tableau CSVs.

## Tableau

[tableau/](tableau/) holds one CSV per chart, ready to load into Tableau. See [tableau/README.md](tableau/README.md)
for how each view is built.

## Limitations

- The edge is small and statistically weak once costs are included.
- Boursa Kuwait commission rates were not verified, so costs are shown as a range of assumptions.
- The sample is the 36 stocks available on Yahoo Finance; delisted stocks are missing (survivorship bias).
- No official index history, so the benchmark is an equal-weight basket.
- No company fundamentals: Yahoo only has them from 2022.
- The growth figures use returns clipped at the 1st/99th percentiles.

## How to run

```bash
pip install -r requirements.txt
cd src
python run_all.py                 # full pipeline: download, clean, models, charts
python run_all.py bank_selection.py   # start from a later step if data/processed/ already exists
```

Steps 1-3 download data from Yahoo Finance. Because Yahoo revises its data, a fresh download can give
results that differ slightly from the ones shown here.

```
├── data/          tickers, central bank rate, and (locally) raw and processed prices
├── src/           the pipeline, one script per step
├── results/       model and portfolio results (CSV)
├── charts/        the six charts and the overview image
├── docs/          the interactive dashboard (GitHub Pages)
└── tableau/       Tableau-ready CSVs
```

## Data terms and license

The code is under the MIT License. Market data comes from Yahoo Finance and is for personal use under
[Yahoo's terms of service](https://legal.yahoo.com/xw/en/yahoo/terms/otos/index.html), so raw and processed
price files are not published here; `src/fetch_prices.py` rebuilds them. The dashboard bundles
[D3.js](https://d3js.org) (ISC license, see `docs/vendor/LICENSE-d3.txt`). Files in `results/` and `tableau/`
are summary statistics computed from that data. `yfinance` is not affiliated with Yahoo.

This is an educational project, not investment advice.
