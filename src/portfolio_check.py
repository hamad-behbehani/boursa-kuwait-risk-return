"""Step 8: does holding the model's top third beat the average stock, and is it driven by outliers?

Walk-forward 2016-2026 on all 36 stocks. Compares mean, clipped and median returns.
Clip limits (1%/99%) come from each year's training data only, see common.train_clip_limits.
"""
import warnings
import pandas as pd
from common import PROCESSED, RESULTS, load_classification_panel, train_clip_limits, walk_forward_predictions

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    data, feats = load_classification_panel(PROCESSED / "quarterly_features_all.csv")
    limits = train_clip_limits(data)
    res = {}
    for name in ["RandomForest", "GradientBoosting", "Logistic"]:
        P = walk_forward_predictions(data, feats, name)
        rows = []
        for qt, d in P.groupby("target_q"):
            lo, hi = limits[int(qt[:4])]
            top = d.nlargest(len(d) // 3, "p")["target_ret"]
            rows.append({"top_mean": top.mean(), "top_clip": top.clip(lo, hi).mean(), "top_median": top.median(),
                         "all_mean": d["target_ret"].mean(), "all_clip": d["target_ret"].clip(lo, hi).mean(),
                         "all_median": d["target_ret"].median()})
        p = pd.DataFrame(rows)
        res[name] = {"quarters": len(p), "top_minus_all_mean": p.top_mean.mean() - p.all_mean.mean(),
                     "top_minus_all_clipped": p.top_clip.mean() - p.all_clip.mean(),
                     "top_minus_all_median": p.top_median.mean() - p.all_median.mean(),
                     "share_quarters_top_wins_clipped": (p.top_clip > p.all_clip).mean()}
    out = pd.DataFrame(res).T.round(4)
    out.to_csv(RESULTS / "portfolio_check.csv")
    print(out.to_string())
