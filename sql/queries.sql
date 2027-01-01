-- Five questions asked of the local database (data/processed/boursa.db).
-- Run them all with: python src/build_database.py --queries
-- Periods: train = 2012Q1-2021Q4, hold-out = 2022Q1-2026Q4.

-- 1. Return per unit of risk by sector and period.
--    Each sector is an equal-weight basket of its stocks, rebalanced every quarter.
WITH basket AS (
    SELECT s.sector, q.quarter,
           CASE WHEN q.quarter < '2022Q1' THEN 'Train 2012-2021' ELSE 'Hold-out 2022-2026' END AS period,
           AVG(q.ret) AS ret
    FROM quarterly_returns q JOIN stocks s USING (ticker)
    GROUP BY s.sector, q.quarter
), summary AS (
    SELECT period, sector, COUNT(*) AS n,
           EXP(SUM(LN(1 + ret)) * 4.0 / COUNT(*)) - 1 AS ann_return,
           SQRT((AVG(ret * ret) - AVG(ret) * AVG(ret)) * COUNT(*) / (COUNT(*) - 1)) * 2 AS ann_vol
    FROM basket GROUP BY period, sector
)
SELECT period, sector, ROUND(ann_return, 4) AS ann_return, ROUND(ann_vol, 4) AS ann_vol,
       ROUND(ann_return / ann_vol, 3) AS return_per_risk
FROM summary
ORDER BY period DESC, return_per_risk DESC;

-- 2. Top 10 stocks by return per unit of risk in the hold-out period (at least 8 quarters).
WITH s AS (
    SELECT ticker, COUNT(*) AS n,
           EXP(SUM(LN(1 + ret)) * 4.0 / COUNT(*)) - 1 AS ann_return,
           SQRT((AVG(ret * ret) - AVG(ret) * AVG(ret)) * COUNT(*) / (COUNT(*) - 1)) * 2 AS ann_vol
    FROM quarterly_returns
    WHERE quarter BETWEEN '2022Q1' AND '2026Q4'
    GROUP BY ticker HAVING COUNT(*) >= 8
)
SELECT s.ticker, st.sector, s.n AS quarters, ROUND(ann_return, 4) AS ann_return, ROUND(ann_vol, 4) AS ann_vol,
       ROUND(ann_return / ann_vol, 3) AS return_per_risk
FROM s JOIN stocks st USING (ticker)
ORDER BY return_per_risk DESC
LIMIT 10;

-- 3. The ten least liquid stocks: average share of days with no trades, by period.
SELECT ticker,
       ROUND(AVG(CASE WHEN quarter < '2022Q1' THEN no_trade END), 3) AS no_trade_train,
       ROUND(AVG(CASE WHEN quarter >= '2022Q1' THEN no_trade END), 3) AS no_trade_holdout
FROM quarterly_returns
GROUP BY ticker
ORDER BY no_trade_holdout DESC
LIMIT 10;

-- 4. Average yearly dividend yield by sector, train vs hold-out (full years only).
WITH yearly AS (
    SELECT q.ticker, s.sector, SUBSTR(q.quarter, 1, 4) AS year, SUM(q.div_yield) AS div_yield
    FROM quarterly_returns q JOIN stocks s USING (ticker)
    GROUP BY q.ticker, year
    HAVING COUNT(*) = 4
)
SELECT sector,
       ROUND(AVG(CASE WHEN year < '2022' THEN div_yield END), 4) AS div_yield_train,
       ROUND(AVG(CASE WHEN year >= '2022' THEN div_yield END), 4) AS div_yield_holdout
FROM yearly
GROUP BY sector
ORDER BY div_yield_holdout DESC;

-- 5. The five worst quarters for an equal-weight basket of all stocks, with the oil move that quarter.
SELECT q.quarter, COUNT(*) AS stocks, ROUND(AVG(q.ret), 4) AS basket_return, ROUND(o.oil_ret, 4) AS oil_return
FROM quarterly_returns q LEFT JOIN oil_quarterly o USING (quarter)
GROUP BY q.quarter
ORDER BY basket_return
LIMIT 5;
