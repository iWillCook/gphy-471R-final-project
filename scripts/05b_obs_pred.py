"""
05b_obs_pred.py
Fig 2: observed vs predicted depth, rf_full LOSO. 1 point = 1 dry station-pass; Cottonwood stations
highlighted; dashed = 1:1.
In: data/processed/cv_predictions.csv, cv_metrics.csv
Out: figures/fig2_obs_pred.png
"""

import matplotlib.pyplot as plt
import pandas as pd
import config as c
import plot_style as ps

preds = pd.read_csv(c.processed / "cv_predictions.csv")
m = pd.read_csv(c.processed / "cv_metrics.csv").set_index("model").loc["rf_full"]
is_cw = preds["id"].isin(c.cw_stations)
top = preds[["depth_cm", "rf_full"]].max().max() * 1.05   # shared axis limit

fig, ax = plt.subplots(figsize=(4.6, 4.4))
ax.plot([0, top], [0, top], color=ps.gray, linestyle="--", linewidth=1, zorder=1)
ax.annotate("1:1", (top * 0.88, top * 0.95), ha="right", color=ps.ink2, fontsize=8)   # just above the line
for sel, color, alpha, label in [(~is_cw, ps.blue, 0.35, "Other stations"),
                                 (is_cw, ps.orange, 0.6, "Cottonwood stations")]:   # Cottonwoods drawn on top
    ax.scatter(preds.loc[sel, "depth_cm"], preds.loc[sel, "rf_full"], s=8, color=color,
               alpha=alpha, linewidth=0, label=label)

ax.text(0.04, 0.96,
        f"RMSE = {m['rmse']:.1f} cm\nMAE = {m['mae']:.1f} cm\nBias = {m['bias']:+.1f} cm\n"
        f"$R^2$ = {m['r2']:.2f}\nn = {len(preds):,}",
        transform=ax.transAxes, va="top", fontsize=8, color=ps.ink)

ax.set(xlim=(0, top), ylim=(0, top), aspect="equal",
       xlabel="Observed snow depth (cm)", ylabel="Predicted snow depth (cm)")
ax.set_title("Random forest, leave-one-station-out", loc="left")
ax.legend(loc="lower right", markerscale=2, fontsize=8)

ps.save(fig, "fig2_obs_pred")