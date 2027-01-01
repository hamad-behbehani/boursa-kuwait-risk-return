"""Step 3b: load the cleaned data into a local SQLite database (data/processed/boursa.db).

Tables follow sql/schema.sql. Daily prices and the cleaning log are loaded when they exist
locally (after steps 1-2); the quarterly tables are always loaded.
The database stays in data/processed/, which is not published.

    python build_database.py             # build the database
    python build_database.py --queries   # build it, then run the five queries in sql/queries.sql
"""
import re
import sqlite3
import sys
import pandas as pd
from common import ROOT, DATA, PROCESSED, load_tickers

DB = PROCESSED / "boursa.db"
SQL = ROOT / "sql"


def build():
    DB.unlink(missing_ok=True)
    con = sqlite3.connect(DB)
    con.executescript((SQL / "schema.sql").read_text())
    tables = {"stocks": load_tickers()}
    q = pd.read_csv(PROCESSED / "quarterly_features_all.csv")
    tables["quarterly_returns"] = q[["ticker", "quarter", "ret", "vol", "div_yield", "no_trade"]]
    oil = PROCESSED / "oil_quarterly.csv"
    if oil.exists():
        tables["oil_quarterly"] = pd.read_csv(oil)
    tables["cbk_discount_rate"] = pd.read_csv(DATA / "cbk_discount_rate.csv")
    prices = PROCESSED / "prices_clean.csv"
    if prices.exists():
        tables["daily_prices"] = pd.read_csv(prices)
    log = PROCESSED / "cleaning_log.csv"
    if log.exists():
        tables["cleaning_log"] = pd.read_csv(log)
    for name, df in tables.items():
        df.to_sql(name, con, if_exists="append", index=False)   # append keeps the schema's types and keys
        print(f"{name}: {len(df)} rows")
    con.commit()
    return con


def run_queries(con):
    """Run each statement in sql/queries.sql; its numbered comment ("-- 1. ...") is the title."""
    for chunk in (SQL / "queries.sql").read_text().split(";"):
        lines = chunk.strip().splitlines()
        titles = [l[3:] for l in lines if re.match(r"-- \d+\.", l)]
        query = "\n".join(l for l in lines if not l.lstrip().startswith("--")).strip()
        if query:
            print(f"\n{titles[0] if titles else 'Query'}")
            print(pd.read_sql_query(query, con).to_string(index=False))


if __name__ == "__main__":
    con = build()
    print("Saved", DB)
    if "--queries" in sys.argv:
        run_queries(con)
    con.close()
