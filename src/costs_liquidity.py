"""Step 9: does the top-third edge survive trading costs and illiquid stocks?

Cost per side (buy or sell) is an assumption covering commission and spread: 0%, 0.25%, 0.5%, 1%.
Cost each quarter = cost per side x share of the portfolio that changed.
Liquidity filter: drop stocks with too many zero-volume days over the previous four quarters.
"traded" counts buys plus sells, so replacing one pick in three gives traded = 2/3.
Returns are clipped at limits taken from each year's training data only.
"""
import warnings
import numpy as np
import pandas as pd
from common import (PROCESSED, RESULTS, edge_after_cost, load_classification_panel, traded_share,
                    train_clip_limits, walk_forward_predictions)

warnings.filterwarnings("ignore")
COSTS = [0.0, 0.0025, 0.005, 0.01]
LIQUIDITY = {"all_stocks": 1.01, "max_20pct_no_trade": 0.20, "max_10pct_no_trade": 0.10}

if __name__ == "__main__":
    data, feats = load_classification_panel(PROCESSED / "quarterly_features_all.csv")
    limits = train_clip_limits(data)
    rows = []
    for model in ["RandomForest", "GradientBoosting"]:
        P = walk_forward_predictions(data, feats, model)
        for liq, cap in LIQUIDITY.items():
            prev, recs = set(), []
            for qt, d in P.groupby("target_q"):
                lo, hi = limits[int(qt[:4])]
                d = d[d["nt_4q"] <= cap]
                top = d.nlargest(len(d) // 3, "p")
                picks = set(top["ticker"])
                traded = traded_share(prev, picks)
                prev = picks
                recs.append({"top": top["target_ret"].clip(lo, hi).mean(), "all": d["target_ret"].clip(lo, hi).mean(),
                             "traded": traded, "n_pool": len(d)})
            R = pd.DataFrame(recs)
            for c in COSTS:
                diff = edge_after_cost(R["top"], R["all"], R["traded"], c)
                rows.append({"model": model, "liquidity": liq, "cost_per_side": c, "quarters": len(R),
                             "avg_stocks_in_pool": round(R["n_pool"].mean(), 1),
                             "avg_traded_share_per_q": round(R["traded"].mean(), 3),
                             "avg_share_of_picks_replaced": round(R["traded"].mean() / 2, 3),
                             "edge_per_quarter": round(diff.mean(), 4),
                             "edge_per_year": round((1 + diff.mean()) ** 4 - 1, 4),
                             "share_quarters_winning": round((diff > 0).mean(), 3),
                             "t_stat": round(diff.mean() / (diff.std() / np.sqrt(len(diff))), 2)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "costs_liquidity.csv", index=False)
    print(out.to_string(index=False))
