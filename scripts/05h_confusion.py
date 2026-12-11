"""
05h_confusion.py
Fig 10: confusion matrix of the RF depth classifier (rf_full, LOSO, 03d). Cells: count + % of the observed class
(row %, = recall on the diagonal). Title: overall accuracy + Cohen's kappa.
In: data/processed/class_confusion.csv, class_metrics.csv
Out: figures/fig10_confusion.png
"""

import matplotlib.pyplot as plt
import pandas as pd
import config as c
import plot_style as ps

cm = pd.read_csv(c.processed / "class_confusion.csv", index_col=0)
m = pd.read_csv(c.processed / "class_metrics.csv", index_col="model").loc["rf_full"]
labels = [s.removeprefix("obs_").capitalize() for s in cm.index]
pct = cm.div(cm.sum(axis=1), axis=0) * 100   # row %

fig, ax = plt.subplots(figsize=(4.2, 3.8))
im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, f"{cm.iat[i, j]:,}\n{pct.iat[i, j]:.0f}%", ha="center", va="center", fontsize=8.5,
                color="white" if pct.iat[i, j] > 50 else ps.ink)   # white text on dark cells

ax.set_xticks(range(len(labels)), labels)
ax.set_yticks(range(len(labels)), labels)
ax.set(xlabel="Predicted class", ylabel="Observed class")
ax.tick_params(length=0)
ax.spines[:].set_visible(False)
fig.colorbar(im, ax=ax, shrink=0.8, label="% of observed class")
ax.set_title(f"Depth class, random forest (leave-one-station-out)\n"
             f"overall accuracy {m['overall_accuracy']:.1%}, kappa {m['kappa']:.2f}", loc="left", fontsize=9)
ps.save(fig, "fig10_confusion")