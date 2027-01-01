# Building the dashboard in Tableau

Each CSV feeds one view. Connect to all six as separate data sources (Text file).

| File | View | Columns | Marks |
| --- | --- | --- | --- |
| `1_return_vs_risk.csv` | Return vs risk | `ann_vol` on Columns, `ann_return` on Rows | Circle; Color = `sector`; Shape = `period`; filters: `sector`, `period`, `ticker` |
| `2_growth_of_1000_kwd.csv` | Growth of 1,000 KWD | `quarter` on Columns; Measure Values of the three `*_value_kwd` columns on Rows | Line; Color = Measure Names |
| `3_bank_rank_shift.csv` | Bank rank shift | Pivot `train_rank` and `holdout_rank`; pivot names on Columns, rank on Rows (reversed) | Line; Detail = `ticker`; Label = `ticker` |
| `4_model_accuracy.csv` | Model accuracy | `mean_test_acc` and `mean_train_acc` on Columns, `model` on Rows | Circle (dual axis); reference line at the baseline row |
| `5_edge_by_year.csv` | Edge by year | `year` on Columns, `edge` on Rows | Bar; Color = `beat_market` |
| `6_cost_liquidity_sensitivity.csv` | Cost sensitivity | `cost_per_side` on Columns, `edge_per_quarter` on Rows | Line; Color = `model`; Line pattern or Detail = `liquidity` |

Format the return, volatility, accuracy and edge columns as percentages. Values are fractions (0.052 = 5.2%).
