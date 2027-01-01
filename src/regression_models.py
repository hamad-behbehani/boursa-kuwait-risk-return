"""Step 5: forecast next-quarter bank returns with regression models.

Train: target quarters before 2022. Hold-out: 2022-2026, never used while fitting.
All features come from the current quarter or earlier. Outliers are clipped at the
train set's 1st and 99th percentiles.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import PROCESSED, RESULTS, HOLDOUT_START, SEED

warnings.filterwarnings("ignore")
FEATS = ["ret_1q", "ret_4q", "vol_1q", "vol_4q", "div_4q", "rel_4q", "no_trade_4q"]


def prepare(path=PROCESSED / "quarterly_features_banks.csv"):
    q = pd.read_csv(path).sort_values(["ticker", "quarter"])
    g = q.groupby("ticker")
    q["ret_1q"] = q["ret"]
    q["ret_4q"] = g["ret"].transform(lambda s: (1 + s).rolling(4).apply(np.prod, raw=True) - 1)
    q["vol_1q"] = q["vol"]
    q["vol_4q"] = g["vol"].transform(lambda s: s.rolling(4).mean())
    q["div_4q"] = g["div_yield"].transform(lambda s: s.rolling(4).sum())
    q["rel_4q"] = q["ret_4q"] - q.groupby("quarter")["ret_4q"].transform("mean")
    q["no_trade_4q"] = g["no_trade"].transform(lambda s: s.rolling(4).mean())
    q["ewm_ret"] = g["ret"].transform(lambda s: s.ewm(halflife=4).mean())     # exponential smoothing
    q["hist_mean"] = g["ret"].transform(lambda s: s.expanding().mean())
    q["target"] = g["ret"].shift(-1)
    q["target_q"] = g["quarter"].shift(-1)
    data = q.dropna(subset=FEATS + ["target"]).copy()
    train = data[data["target_q"] < HOLDOUT_START].copy()
    test = data[data["target_q"] >= HOLDOUT_START].copy()
    lims = {c: train[c].quantile([0.01, 0.99]).values for c in FEATS + ["target"]}
    for df in (train, test):
        for c in FEATS:
            df[c] = df[c].clip(*lims[c])
    y_train = train["target"].clip(*lims["target"])
    return train, test, y_train


def top3_portfolio(test, pred):
    """Each quarter, hold the 3 banks with the highest forecast, equally weighted."""
    r = test.assign(p=pred).groupby("target_q").apply(lambda d: d.nlargest(3, "p")["target"].mean())
    ann = (1 + r).prod() ** (4 / len(r)) - 1
    vol = r.std() * 2
    return ann, vol, ann / vol


if __name__ == "__main__":
    train, test, y_train = prepare()
    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "RandomForest": RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=20, random_state=SEED),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.03,
                                                      subsample=0.8, min_samples_leaf=20, random_state=SEED),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=25)),
        "NeuralNet": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(8,), alpha=1.0, max_iter=3000,
                                                                  early_stopping=True, random_state=SEED)),
    }
    preds = {"Baseline_TrainMean": np.full(len(test), y_train.mean()),
             "Baseline_BankMean": test["hist_mean"].values,
             "ExpSmoothing": test["ewm_ret"].values}
    train_fit = {}
    for name, m in models.items():
        m.fit(train[FEATS], y_train)
        preds[name] = m.predict(test[FEATS])
        train_fit[name] = m.predict(train[FEATS])

    base_mse = np.mean((test["target"] - y_train.mean()) ** 2)
    rows = []
    for name, p in preds.items():
        mse = np.mean((test["target"] - p) ** 2)
        ic = test.assign(p=p).groupby("target_q").apply(lambda d: spearmanr(d["p"], d["target"])[0]).mean()
        train_r2 = 1 - np.mean((y_train - train_fit[name]) ** 2) / y_train.var() if name in train_fit else np.nan
        ann, vol, ratio = top3_portfolio(test, p)
        rows.append({"model": name, "holdout_R2_vs_mean": 1 - mse / base_mse, "train_R2": train_r2, "rank_IC": ic,
                     "top3_return": ann, "top3_vol": vol, "top3_ratio": ratio})
    ew = test.groupby("target_q")["target"].mean()
    ew_ann = (1 + ew).prod() ** (4 / len(ew)) - 1
    rows.append({"model": "EqualWeight_AllBanks", "top3_return": ew_ann, "top3_vol": ew.std() * 2, "top3_ratio": ew_ann / (ew.std() * 2)})
    res = pd.DataFrame(rows).round(4)
    res.to_csv(RESULTS / "regression_model_results.csv", index=False)
    print(f"train rows={len(train)} test rows={len(test)}")
    print(res.to_string(index=False))
