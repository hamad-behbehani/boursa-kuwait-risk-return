"""Shared paths, settings and the feature pipeline used by the model scripts."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"
TABLEAU = ROOT / "tableau"
for d in (RAW, PROCESSED, RESULTS, CHARTS, TABLEAU):
    d.mkdir(parents=True, exist_ok=True)

START_DATE = "2012-01-01"      # dividend history is incomplete before 2012
HOLDOUT_START = "2022Q1"       # train: 2012-2021, hold-out: 2022-2026
WALK_FORWARD_YEARS = range(2016, 2027)
SEED = 0


def daily_total_return(close, dividend, prev_close):
    """Price change plus any cash dividend paid that day, relative to the previous close."""
    return (close + dividend) / prev_close - 1


def traded_share(prev_picks, picks):
    """Share of the portfolio bought plus sold when moving from prev_picks to picks.

    Buys and sells both count, so replacing one stock in three gives 2/3, and the
    share of picks replaced is half of this number. The first quarter counts as a full buy.
    """
    if not prev_picks:
        return 1.0
    return (len(picks - prev_picks) + len(prev_picks - picks)) / max(len(picks), 1)


def edge_after_cost(top_ret, all_ret, traded, cost_per_side):
    """Top-third return minus trading costs minus the equal-weight average return."""
    return top_ret - traded * cost_per_side - all_ret


def load_tickers():
    return pd.read_csv(DATA / "tickers.csv")


def load_classification_panel(path, use_oil=True):
    """Quarterly panel -> model table.

    Target: 1 if the stock's next-quarter return beats the median stock that quarter.
    Features use information available at the end of the current quarter only.
    """
    q = pd.read_csv(path).sort_values(["ticker", "quarter"]).reset_index(drop=True)
    q["q_end"] = pd.PeriodIndex(q["quarter"], freq="Q").end_time.normalize()

    # Central Bank of Kuwait discount rate: last announced rate on or before quarter end
    cbk = pd.read_csv(DATA / "cbk_discount_rate.csv", parse_dates=["date"]).sort_values("date")
    q = pd.merge_asof(q.sort_values("q_end"), cbk.rename(columns={"date": "q_end"}), on="q_end")
    q = q.sort_values(["ticker", "quarter"]).reset_index(drop=True)
    q["rate_chg_4q"] = q.groupby("ticker")["rate"].diff(4)
    macro = ["rate", "rate_chg_4q"]

    oil_path = PROCESSED / "oil_quarterly.csv"
    if use_oil and oil_path.exists():
        oil = pd.read_csv(oil_path)
        oil["oil_ret_4q"] = (1 + oil["oil_ret"]).rolling(4).apply(np.prod, raw=True) - 1
        q = q.merge(oil, on="quarter", how="left")
        macro += ["oil_ret", "oil_ret_4q"]

    g = q.groupby("ticker")
    q["ret_4q"] = g["ret"].transform(lambda s: (1 + s).rolling(4).apply(np.prod, raw=True) - 1)
    q["vol_4q"] = g["vol"].transform(lambda s: s.rolling(4).mean())
    q["div_4q"] = g["div_yield"].transform(lambda s: s.rolling(4).sum())
    q["nt_4q"] = g["no_trade"].transform(lambda s: s.rolling(4).mean())
    q["target_ret"] = g["ret"].shift(-1)
    q["target_q"] = g["quarter"].shift(-1)

    # Stock features become percentile ranks within each quarter, so outliers can't dominate
    stock_feats = ["ret", "ret_4q", "vol", "vol_4q", "div_4q", "nt_4q"]
    for c in stock_feats:
        q[c + "_rk"] = q.groupby("quarter")[c].rank(pct=True)
    feats = [c + "_rk" for c in stock_feats] + macro
    if "sector" in q.columns and q["sector"].nunique() > 1:
        dummies = pd.get_dummies(q["sector"], prefix="sec", dtype=float)
        q = pd.concat([q, dummies], axis=1)
        feats += list(dummies.columns)

    data = q.dropna(subset=feats + ["target_ret"]).copy()
    median = data.groupby("target_q")["target_ret"].transform("median")
    data["target"] = (data["target_ret"] > median).astype(int)
    return data, feats


def make_classifiers():
    return {
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=20, random_state=SEED),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.03,
                                                       subsample=0.8, min_samples_leaf=20, random_state=SEED),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)),
        "NeuralNet": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(8,), alpha=1.0, max_iter=3000,
                                                                   early_stopping=True, random_state=SEED)),
    }


def train_clip_limits(data, q=(0.01, 0.99)):
    """Clip limits for each walk-forward year, taken only from returns before that year.

    Using the whole sample would let future extremes shape the limits, so each year
    gets the 1st/99th percentiles of next-quarter returns in its own training data.
    """
    return {year: tuple(data.loc[data["target_q"] < f"{year}Q1", "target_ret"].quantile(list(q)))
            for year in WALK_FORWARD_YEARS}


def year_split(data, year):
    train = data[data["target_q"] < f"{year}Q1"]
    test = data[(data["target_q"] >= f"{year}Q1") & (data["target_q"] <= f"{year}Q4")].copy()
    return train, test


def walk_forward_predictions(data, feats, model_name):
    """Yearly walk-forward: each year is predicted by a model trained only on earlier years."""
    parts = []
    for year in WALK_FORWARD_YEARS:
        train, test = year_split(data, year)
        if test.empty:
            continue
        model = make_classifiers()[model_name].fit(train[feats], train["target"])
        test["p"] = model.predict_proba(test[feats])[:, 1]
        parts.append(test)
    return pd.concat(parts)
