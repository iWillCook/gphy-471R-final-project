"""
05c_model_compare.py
Fig 3: RMSE of the 4 models under the 3 validation tests: LOSO (03a), leave-one-year-out +
leave-the-Cottonwoods-out (03b).
In: data/processed/cv_metrics.csv, loyo_metrics.csv, cw_holdout_metrics.csv
Out: figures/fig3_model_compare.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import config as c
import plot_style as ps

tests = {"Unseen stations": "cv_metrics.csv",
         "Unseen winters": "loyo_metrics.csv",
         "Unseen Cottonwood stations": "cw_holdout_metrics.csv"}
names = {"elev_lr": "Elevation only\n(linear)", "mlr": "All predictors\n(linear)",
         "rf_noradar": "Random forest\n(no radar)", "rf_full": "Random forest\n(full)"}   # = bar order
colors = [ps.blue, ps.aqua, ps.orange]

rmse = pd.DataFrame({t: pd.read_csv(c.processed / f).set_index("model")["rmse"]
                     for t, f in tests.items()}).loc[list(names)]

fig, ax = plt.subplots(figsize=(6.5, 3.6))
x = np.arange(len(rmse))
width = 0.26
for i, (test, color) in enumerate(zip(rmse.columns, colors)):
    offset = (i - (len(tests) - 1) / 2) * width   # centre the group on each tick
    bars = ax.bar(x + offset, rmse[test], width, color=color, edgecolor="white", linewidth=1, label=test)
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7, color=ps.ink2)

ax.set_xticks(x, names.values())
ax.set_ylabel("RMSE (cm)")
ax.yaxis.grid(True)
ax.set_axisbelow(True)   # grid behind bars
ax.set_title("Prediction error by model and validation test", loc="left")
ax.legend(loc="upper right", fontsize=8)

ps.save(fig, "fig3_model_compare")