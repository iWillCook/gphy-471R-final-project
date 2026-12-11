"""
05i_residuals.py
Fig 11: residuals (predicted - observed), LOSO, rf_full vs mlr.
Left: residual vs observed depth, w/ median per 25 cm depth bin (bins w/ >= 10 obs) (shows RF underpredicting deep snow).
Right: residual by month (Dec-Mar) for both models.
In: data/processed/cv_predictions.csv
Out: figures/fig11_residuals.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import config as c
import plot_style as ps

preds = pd.read_csv(c.processed / "cv_predictions.csv", parse_dates=["date"])
models = {"rf_full": ("Random forest", ps.blue), "mlr": ("Linear regression", ps.orange)}
res = {k: preds[k] - preds["depth_cm"] for k in models}   # + = overpredicts
bins = np.arange(0, preds["depth_cm"].max() + 25, 25)
mid = (bins[:-1] + bins[1:]) / 2
months = [12, 1, 2, 3]
min_n = 10   # obs needed for a bin median

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.6), gridspec_kw={"width_ratios": [1.5, 1]},
                               layout="constrained")

# ---------------- Residual vs observed depth ----------------
for k, (name, color) in models.items():
    ax1.scatter(preds["depth_cm"], res[k], s=4, color=color, alpha=0.15, linewidth=0)
    g = res[k].groupby(pd.cut(preds["depth_cm"], bins, labels=mid), observed=True)
    med = g.median()[g.size() >= min_n]   # skip sparse deep bins
    ax1.plot(med.index.astype(float), med.values, color=color, linewidth=2, label=f"{name} (bin median)")
ax1.axhline(0, color=ps.ink2, linewidth=0.8)
ax1.set(xlabel="Observed snow depth (cm)", ylabel="Residual, predicted − observed (cm)")
ax1.set_title("Residual vs observed depth", loc="left")
ax1.legend(loc="lower left", fontsize=7.5)

# ---------------- Residual by month ----------------
month = preds["date"].dt.month
pos = np.arange(len(months))
for i, (k, (name, color)) in enumerate(models.items()):
    box = ax2.boxplot([res[k][month == mo] for mo in months], positions=pos + (i - 0.5) * 0.35, widths=0.3,
                      patch_artist=True, showfliers=False, medianprops={"color": ps.ink})
    for b in box["boxes"]:
        b.set(facecolor=color, alpha=0.7, edgecolor=ps.ink2)
ax2.axhline(0, color=ps.ink2, linewidth=0.8)
ax2.set_xticks(pos, ["Dec", "Jan", "Feb", "Mar"])
ax2.set_ylabel("Residual (cm)")
ax2.set_title("By month (outliers hidden)", loc="left")

for ax in (ax1, ax2):
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
ps.save(fig, "fig11_residuals")