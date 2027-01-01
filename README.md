# Which Kuwaiti stocks give the best return for their risk?

An end-to-end analysis of 36 Boursa Kuwait stocks from 2012 to 2026: data collection, cleaning,
risk and return measures, forecasting models tested on unseen years, a trading-cost check, and a dashboard.

**[Open the interactive dashboard](https://hamad-behbehani.github.io/boursa-kuwait-risk-return/)**

![Dashboard overview](charts/dashboard_overview.png)

## The answer

Return per unit of risk = yearly total return (price plus cash dividends) divided by yearly volatility.
Sectors are ranked on an equal-weight basket of their stocks: each quarter, the sector's return is the
**mean** (not the median) of its stocks' returns, and the yearly return and volatility come from that series.
"Stocks" is the number of stocks with data in the period.

| Rank | Sectors, 2012-2021 | Stocks | Return per risk | Sectors, 2022-2026 | Stocks | Return per risk |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Real Estate | 6 | 0.92 | Real Estate | 6 | 0.80 |
| 2 | Financial Services | 9 | 0.77 | Consumer | 3 | 0.72 |
| 3 | Industrials | 7 | 0.74 | Banks | 9 | 0.65 |
| 4 | Consumer | 2 | 0.60 | Telecom | 2 | 0.50 |
| 5 | Banks | 9 | 0.30 | Financial Services | 9 | 0.43 |
| 6 | Telecom | 2 | 0.10 | Industrials | 7 | 0.24 |

Consumer and Telecom have only two or three stocks, so their figures depend heavily on single companies.

| Rank | Stocks, 2012-2021 | Return per risk | Stocks, 2022-2026 | Return per risk |
| --- | --- | --- | --- | --- |
| 1 | MKHZN (Industrials) | 0.87 | KRE (Real Estate) | 0.85 |
| 2 | SRE (Real Estate) | 0.84 | ALG (Consumer) | 0.80 |
| 3 | KFH (Banks) | 0.63 | WINSRE (Financial Services) | 0.75 |

- **Real Estate** gave the best return for its risk in both periods.
- **Past rankings did not predict the next period.** The rank correlation of the 34 stocks between the two
  periods was -0.02. The best stock of 2012-2021 (MKHZN) was the worst of 2022-2026, and SRE fell from 2nd to 32nd.
  Apart from Real Estate at the top, the sectors also changed places.
- Full tables: [results/sector_ranking.csv](results/sector_ranking.csv), [results/stock_ranking.csv](results/stock_ranking.csv).

## Key findings

- **Past winners did not stay winners.** The three banks with the best return per unit of risk in 2012-2021
  returned 6.8% a year in 2022-2026, below the 8.2% of all nine banks held equally.
- **Stock returns were very hard to forecast.** No regression model beat the simple average on the hold-out
  period (hold-out R² ≤ 0 for every model).
- **Ranking was only slightly better than chance.** Asked whether a stock would beat the median stock next quarter,
  the best model (Gradient Boosting) was right 52.6% of the time against a 50.8% baseline in a yearly walk-forward test.
  That is close to the baseline, so it is not strong evidence.
- **After a 0.25% cost per trade, 1,000 KWD in the Random Forest's top third grew to 5,098 KWD (2016-2026),
  against 3,382 KWD for the equal-weight basket** (5,557 KWD before costs). It beat the basket in 9 of 11 years, though in 2019 only by 0.02 points.
- **The edge was in 2016-2021 and disappeared in 2022-2026.** Starting each half with 1,000 KWD, after costs:
  3,384 vs 2,233 KWD in 2016-2021, but 1,507 vs 1,515 KWD in 2022-2026.
- **Costs matter.** The edge was 1.26% a quarter before costs (t = 2.54) and 1.05% after a 0.25% cost (t = 2.12).
  The Random Forest replaces about 40% of its picks each quarter and Gradient Boosting about 50%, so at 1% per
  trade the edge almost disappears. On liquid stocks only, the edge after a 0.25% cost was 0.98% a quarter with
  t = 1.58, which is not statistically significant.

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
3. **Ranking** (`ranking.py`): stocks and sectors ranked by return per unit of risk in each period.
   **Database** (`build_database.py`): the cleaned data in a local SQLite file, see [SQL](#sql).
4. **Selection rules** (`bank_selection.py`): ranked the 9 banks by Sharpe-like ratio, Sortino and Calmar on
   2012-2021 and tested the top three on 2022-2026.
5. **Regression** (`regression_models.py`, `regression_robustness.py`): Ridge, Random Forest, Gradient Boosting,
   KNN, a small neural network and exponential smoothing, against two naive baselines.
6. **Classification** (`classification_walkforward.py`): target = beats the median stock next quarter.
   Features are ranked within each quarter; the central bank rate, oil returns and sector are added.
   Each year from 2016 to 2026 is tested by a model trained only on earlier years.
7. **Portfolio and costs** (`portfolio_check.py`, `costs_liquidity.py`): top third vs the equal-weight average,
   four cost levels and a liquidity filter. Returns are clipped at the 1st/99th percentiles of each year's
   training data, so no future quarter sets the limits.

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

The gap between training and test accuracy in the tree models shows overfitting. The best test accuracy is
only 1.8 points above the baseline, so the models find at most a weak signal.

**Growth of 1,000 KWD, Random Forest top third after a 0.25% cost per trade vs the equal-weight basket**

| Period | Top third | Basket |
| --- | --- | --- |
| 2016-2026 | 5,098 | 3,382 |
| 2016-2021 | 3,384 | 2,233 |
| 2022-2026 | 1,507 | 1,515 |

**Edge of the Random Forest top third over the equal-weight average, per quarter (t-stat)**

| Cost per trade | All stocks | Liquid stocks only |
| --- | --- | --- |
| 0% | +1.26% (2.54) | +1.18% (1.91) |
| 0.25% | +1.05% (2.12) | +0.98% (1.58) |
| 0.5% | +0.85% (1.71) | +0.78% (1.25) |
| 1% | +0.45% (0.89) | +0.38% (0.60) |

Liquid stocks = traded on at least 80% of days in the previous year. A t-stat below about 2 means the
result could well be chance; none of the liquid-only results reaches that. Gradient Boosting's edge came mostly
from illiquid stocks and fell to about zero at 0.5% per trade once they were removed.

All result tables are in [results/](results/), including the bank selection rules in
[results/bank_selection_rules.csv](results/bank_selection_rules.csv).

| | |
| --- | --- |
| ![](charts/2_growth_of_1000_kwd.png) | ![](charts/6_cost_liquidity_sensitivity.png) |
| ![](charts/3_bank_rank_shift.png) | ![](charts/4_model_accuracy.png) |

## Interactive dashboard

[docs/index.html](docs/index.html) is a self-contained web dashboard with the ranking, six views and filters for
sector, stock and period. It needs no server or internet connection: open the file in any browser.

To publish it with GitHub Pages: **Settings > Pages > Build and deployment**, choose **Deploy from a branch**,
then branch `main` and folder `/docs`. The live version is at
[https://hamad-behbehani.github.io/boursa-kuwait-risk-return/](https://hamad-behbehani.github.io/boursa-kuwait-risk-return/).

The page reads `docs/data.js`, which `src/build_site_data.py` builds from the Tableau CSVs and the ranking tables.

## SQL

`src/build_database.py` loads the cleaned data into a local SQLite database, `data/processed/boursa.db`
(not published, see Data terms). The tables are defined in [sql/schema.sql](sql/schema.sql), and
[sql/queries.sql](sql/queries.sql) has five queries: return per risk by sector and period, the top stocks in
the hold-out period, the least liquid stocks, dividend yield by sector, and the worst quarters for the market.

```bash
cd src
python build_database.py --queries
```

## Tableau

[tableau/](tableau/) holds one CSV per chart, ready to load into Tableau. See [tableau/README.md](tableau/README.md)
for how each view is built.

## Limitations

- The edge is small, statistically weak once costs are included, and was not there in 2022-2026.
- Model accuracy is close to the baseline.
- Boursa Kuwait commission rates were not verified, so costs are shown as a range of assumptions.
- The sample is the 36 stocks available on Yahoo Finance; delisted stocks are missing (survivorship bias).
- No official index history, so the benchmark is an equal-weight basket.
- No company fundamentals: Yahoo only has them from 2022.
- The growth figures use clipped returns (limits from each year's training data).

## How to run

```bash
pip install -r requirements.txt
cd src
python run_all.py                 # full pipeline: download, clean, models, charts
python run_all.py ranking.py      # start from a later step if data/processed/ already exists
cd .. && pytest                   # checks of the return and cost calculations
```

Steps 1-3 download data from Yahoo Finance. Because Yahoo revises its data, a fresh download can give
results that differ slightly from the ones shown here.

```
├── data/          tickers, central bank rate, and (locally) raw and processed prices and boursa.db
├── src/           the pipeline, one script per step
├── sql/           database schema and five queries
├── tests/         checks of the return and cost calculations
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
