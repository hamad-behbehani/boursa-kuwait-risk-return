-- Local SQLite database of the cleaned data (built by src/build_database.py).
-- The database file lives in data/processed/ and is not published (Yahoo data terms).

CREATE TABLE IF NOT EXISTS stocks (
    ticker        TEXT PRIMARY KEY,      -- Yahoo symbol, e.g. NBK.KW
    sector        TEXT NOT NULL,
    first_quarter TEXT NOT NULL          -- first quarter with data, e.g. 2012Q1
);

CREATE TABLE IF NOT EXISTS daily_prices (  -- filled only when data/processed/prices_clean.csv exists
    ticker    TEXT NOT NULL REFERENCES stocks(ticker),
    date      TEXT NOT NULL,             -- YYYY-MM-DD
    open      REAL, high REAL, low REAL,
    close     REAL NOT NULL,             -- fils, adjusted for bonus shares
    volume    REAL,
    dividend  REAL NOT NULL DEFAULT 0,   -- cash dividend paid that day, fils per share
    no_trade  INTEGER NOT NULL,          -- 1 = zero volume that day
    PRIMARY KEY (ticker, date)
);

CREATE TABLE IF NOT EXISTS cleaning_log (  -- filled only when data/processed/cleaning_log.csv exists
    ticker TEXT NOT NULL,
    date   TEXT NOT NULL,
    fix    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quarterly_returns (
    ticker    TEXT NOT NULL REFERENCES stocks(ticker),
    quarter   TEXT NOT NULL,             -- e.g. 2022Q1
    ret       REAL NOT NULL,             -- total return incl. cash dividends
    vol       REAL NOT NULL,             -- daily volatility x sqrt(250)
    div_yield REAL NOT NULL,             -- dividends / close at the end of the previous quarter
    no_trade  REAL NOT NULL,             -- share of zero-volume days
    PRIMARY KEY (ticker, quarter)
);

CREATE TABLE IF NOT EXISTS oil_quarterly (
    quarter TEXT PRIMARY KEY,
    oil_ret REAL NOT NULL                -- Brent crude futures, quarterly change
);

CREATE TABLE IF NOT EXISTS cbk_discount_rate (
    date TEXT PRIMARY KEY,               -- date the rate took effect
    rate REAL NOT NULL                   -- percent
);

CREATE INDEX IF NOT EXISTS idx_quarterly_quarter ON quarterly_returns (quarter);
CREATE INDEX IF NOT EXISTS idx_daily_date ON daily_prices (date);
