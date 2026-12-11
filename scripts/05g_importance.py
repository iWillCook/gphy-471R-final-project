"""
05g_importance.py
Fig 9: permutation importance of rf_full (03c). Left: groups (radar/terrain/climate shuffled jointly).
Right: each predictor, colored by group. Bars = mean RMSE increase over 5 station folds, whiskers = std.
cum_prcp (~49 cm) runs off the right panel so the rest are readable; its value is printed on the bar.
In: data/processed/importance_groups.csv, importance_features.csv
Out: figures/fig9_importance.png
"""

import matplotlib.pyplot as plt
import pandas as pd
import config as c
import plot_style as ps

grp = pd.read_csv(c.processed / "importance_groups.csv", index_col=0).sort_values("mean")
feat = pd.read_csv(c.processed / "importance_features.csv", index_col=0).sort_values("mean")
colors = {"climate": ps.blue, "terrain": ps.aqua, "radar": ps.orange}
group_of = {f: g for g, fs in [("radar", c.radar_feats), ("terrain", c.terrain_feats),
                               ("climate", c.climate_feats)] for f in fs}
xmax = 4   # cm, right panel limit (cum_prcp clipped)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4), gridspec_kw={"width_ratios": [1, 1.6]},
                               layout="constrained")

# ---------------- Groups ----------------
ax1.barh(grp.index, grp["mean"], xerr=grp["std"], color=[colors[g] for g in grp.index], height=0.6,
         error_kw={"ecolor": ps.ink2, "elinewidth": 0.8, "capsize": 2})
ax1.bar_label(ax1.containers[1], labels=[f"{m:.1f}" for m in grp["mean"]], padding=4, fontsize=7.5,
              color=ps.ink2)
ax1.set_xlabel("RMSE increase (cm)")
ax1.set_title("By group", loc="left")

# ---------------- Predictors ----------------
ax2.barh(feat.index, feat["mean"].clip(upper=xmax), xerr=feat["std"].where(feat["mean"] < xmax),
         color=[colors[group_of[f]] for f in feat.index], height=0.65,
         error_kw={"ecolor": ps.ink2, "elinewidth": 0.8, "capsize": 2})
top = feat.index[-1]   # cum_prcp
ax2.text(xmax * 0.97, len(feat) - 1, f"{feat.loc[top, 'mean']:.1f} ± {feat.loc[top, 'std']:.1f} →",
         ha="right", va="center", fontsize=7.5, color="white", fontweight="bold")
ax2.axvline(0, color=ps.ink2, linewidth=0.8)
ax2.set_xlim(right=xmax)
ax2.set_xlabel("RMSE increase (cm)")
ax2.set_title("By predictor", loc="left")
ax2.tick_params(axis="y", labelsize=7.5)

for ax in (ax1, ax2):
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)   # grid behind bars
fig.suptitle("Permutation importance, random forest (held-out stations)", x=0.02, ha="left", fontsize=10)
ps.save(fig, "fig9_importance")