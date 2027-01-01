"""Step 6: is the Ridge result stable, and is the neural net result luck?

Ridge is refit with alpha 1 to 1000, and the neural net with five random seeds.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import RESULTS
from regression_models import prepare, FEATS

warnings.filterwarnings("ignore")


def evaluate(test, pred):
    t = test.assign(p=pred)
    ics = t.groupby("target_q").apply(lambda d: spearmanr(d["p"], d["target"])[0])
    top = t.groupby("target_q").apply(lambda d: d.nlargest(3, "p")["target"].mean())
    ew = t.groupby("target_q")["target"].mean()
    return {"rank_IC": ics.mean(), "t_stat": ics.mean() / (ics.std() / np.sqrt(len(ics))),
            "top3_return": (1 + top).prod() ** (4 / len(top)) - 1, "share_quarters_beating_avg": (top > ew).mean()}


if __name__ == "__main__":
    train, test, y_train = prepare()
    rows = []
    for a in [1, 10, 100, 1000]:
        m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(train[FEATS], y_train)
        rows.append({"model": "Ridge", "setting": f"alpha={a}", **evaluate(test, m.predict(test[FEATS]))})
    for s in range(5):
        m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(8,), alpha=1.0, max_iter=3000,
                                                          early_stopping=True, random_state=s)).fit(train[FEATS], y_train)
        rows.append({"model": "NeuralNet", "setting": f"seed={s}", **evaluate(test, m.predict(test[FEATS]))})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RESULTS / "regression_robustness.csv", index=False)
    print(out.to_string(index=False))
    m = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(train[FEATS], y_train)
    print("Ridge (alpha=10) coefficients:", dict(zip(FEATS, np.round(m[-1].coef_, 4))))
