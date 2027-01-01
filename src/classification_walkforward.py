"""Step 7: classification with a fixed split and a yearly walk-forward test.

Question: will the stock beat the median stock next quarter? (1 = yes, 0 = no)
Run twice: the 9 banks only, then all 36 stocks with oil and sector features added.
Baseline: always guess the class that was most common in the training data.
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from common import PROCESSED, RESULTS, HOLDOUT_START, WALK_FORWARD_YEARS, load_classification_panel, make_classifiers, year_split

warnings.filterwarnings("ignore")


def evaluate(train, test, feats):
    out = {}
    for name, m in make_classifiers().items():
        m.fit(train[feats], train["target"])
        p = m.predict_proba(test[feats])[:, 1]
        t = test.assign(p=p)
        top = t.groupby("target_q").apply(lambda d: d.nlargest(max(1, len(d) // 3), "p")["target_ret"].mean())
        out[name] = {"train_acc": accuracy_score(train["target"], m.predict(train[feats])),
                     "test_acc": accuracy_score(test["target"], (p > 0.5).astype(int)),
                     "test_auc": roc_auc_score(test["target"], p) if test["target"].nunique() > 1 else np.nan,
                     "top_third_ret_q": top.mean()}
    majority = int(train["target"].mean() > 0.5)
    out["Baseline_Majority"] = {"train_acc": (train["target"] == majority).mean(),
                                "test_acc": (test["target"] == majority).mean(), "test_auc": 0.5,
                                "top_third_ret_q": test.groupby("target_q")["target_ret"].mean().mean()}
    return out


def run(path, tag, use_oil):
    data, feats = load_classification_panel(path, use_oil=use_oil)
    print(f"\n=== {tag}: {data['ticker'].nunique()} stocks, {len(data)} rows, {len(feats)} features")

    train, test = data[data["target_q"] < HOLDOUT_START], data[data["target_q"] >= HOLDOUT_START]
    fixed = pd.DataFrame(evaluate(train, test, feats)).T
    print("Fixed split (train 2012-2021 / hold-out 2022-2026):\n" + fixed.round(3).to_string())

    folds = []
    for year in WALK_FORWARD_YEARS:
        tr, te = year_split(data, year)
        if te.empty:
            continue
        for name, v in evaluate(tr, te, feats).items():
            folds.append({"year": year, "model": name, **v, "n_test": len(te)})
    folds = pd.DataFrame(folds)
    base = folds[folds["model"] == "Baseline_Majority"].set_index("year")["test_acc"]
    folds["beats_baseline"] = folds["test_acc"] > folds["year"].map(base)
    summary = folds.groupby("model").agg(mean_test_acc=("test_acc", "mean"), min_acc=("test_acc", "min"),
                                         max_acc=("test_acc", "max"), mean_auc=("test_auc", "mean"),
                                         years_beating_baseline=("beats_baseline", "sum"),
                                         mean_train_acc=("train_acc", "mean"), top_third_ret_q=("top_third_ret_q", "mean"))
    print("Walk-forward 2016-2026:\n" + summary.round(3).to_string())

    fixed.round(4).to_csv(RESULTS / f"classification_{tag}_fixed_split.csv")
    folds.round(4).to_csv(RESULTS / f"classification_{tag}_walkforward_folds.csv", index=False)
    summary.round(4).to_csv(RESULTS / f"classification_{tag}_walkforward_summary.csv")


if __name__ == "__main__":
    run(PROCESSED / "quarterly_features_banks.csv", "banks", use_oil=False)
    run(PROCESSED / "quarterly_features_all.csv", "all_stocks", use_oil=True)
