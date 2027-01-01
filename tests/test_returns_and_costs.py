"""Small checks of the return and cost arithmetic. Run with: pytest"""
import numpy as np
import pandas as pd
import pytest

from common import daily_total_return, edge_after_cost, traded_share, train_clip_limits
from build_quarterly import quarterly_panel
from bank_selection import metrics, weekly_returns


def test_daily_total_return_adds_dividend():
    assert daily_total_return(105, 0, 100) == pytest.approx(0.05)
    # price falls 2 fils but a 3 fils dividend is paid: +1%
    assert daily_total_return(98, 3, 100) == pytest.approx(0.01)


def prices(closes, dividends=None, volumes=None, start="2024-01-01"):
    n = len(closes)
    return pd.DataFrame({
        "ticker": "TEST.KW",
        "date": pd.bdate_range(start, periods=n),
        "close": closes,
        "dividend": dividends if dividends is not None else [0.0] * n,
        "no_trade": [int(v == 0) for v in volumes] if volumes is not None else [0] * n,
    })


def test_quarterly_return_compounds_daily_returns():
    closes = [100 * 1.01 ** i for i in range(31)]          # +1% a day
    q = quarterly_panel(prices(closes))
    assert len(q) == 1
    assert q["ret"].iloc[0] == pytest.approx(1.01 ** 30 - 1)
    assert q["vol"].iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_quarterly_dividend_yield_and_no_trade_share():
    closes = [100.0] * 31
    divs = [0.0] * 31
    divs[10] = 5.0
    vols = [1000] * 31
    vols[3] = vols[4] = vols[5] = 0
    q = quarterly_panel(prices(closes, divs, vols))
    assert q["div_yield"].iloc[0] == pytest.approx(0.05)
    assert q["ret"].iloc[0] == pytest.approx(0.05)
    assert q["no_trade"].iloc[0] == pytest.approx(3 / 30)


def test_short_quarters_are_dropped():
    q = quarterly_panel(prices([100.0] * 10))
    assert q.empty


def test_weekly_returns_start_on_sunday():
    df = pd.DataFrame({
        "ticker": "TEST.KW",
        # Sun 7 Jan to Thu 11 Jan 2024, then Sun 14 Jan
        "date": pd.to_datetime(["2024-01-07", "2024-01-08", "2024-01-11", "2024-01-14"]),
        "close": [100.0, 110.0, 121.0, 121.0],
        "dividend": [0.0, 0.0, 0.0, 0.0],
    })
    w = weekly_returns(df)["TEST.KW"]
    assert list(w.index.strftime("%Y-%m-%d")) == ["2024-01-07", "2024-01-14"]
    assert w.iloc[0] == pytest.approx(0.21)
    assert w.iloc[1] == pytest.approx(0.0)


def test_metrics_annualise_weekly_returns():
    x = pd.Series([0.02, -0.01] * 26)
    m = metrics(x)
    assert m["return"] == pytest.approx((1.02 * 0.99) ** 26 - 1)
    assert m["max_dd"] == pytest.approx(-0.01)
    assert m["vol"] == pytest.approx(x.std() * np.sqrt(52))


def test_traded_share_counts_buys_and_sells():
    assert traded_share(set(), {"A", "B", "C"}) == 1.0
    assert traded_share({"A", "B", "C"}, {"A", "B", "C"}) == 0.0
    # one of three stocks replaced: one sell plus one buy = 2/3 of the portfolio traded
    assert traded_share({"A", "B", "C"}, {"A", "B", "D"}) == pytest.approx(2 / 3)
    assert traded_share({"A", "B", "C"}, {"D", "E", "F"}) == pytest.approx(2.0)


def test_edge_after_cost():
    # 3% top third, 1% average, 2/3 of the portfolio traded at 0.25% per side
    assert edge_after_cost(0.03, 0.01, 2 / 3, 0.0025) == pytest.approx(0.02 - 2 / 3 * 0.0025)
    assert edge_after_cost(0.03, 0.01, 1.0, 0.0) == pytest.approx(0.02)


def test_clip_limits_use_only_earlier_years():
    rng = np.random.default_rng(0)
    rows = [{"target_q": f"{y}Q{q}", "target_ret": r}
            for y in range(2012, 2027) for q in range(1, 5) for r in rng.normal(0, 0.05, 30)]
    data = pd.DataFrame(rows)
    before = train_clip_limits(data)
    data.loc[data["target_q"] == "2020Q2", "target_ret"] = 50.0    # a huge outlier in 2020
    after = train_clip_limits(data)
    for year in range(2016, 2021):
        assert before[year] == after[year]                          # years up to 2020 cannot see it
    assert after[2021][1] > before[2021][1]                          # later years can
