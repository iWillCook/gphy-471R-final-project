"""
05d_radar_gain.py
Fig 4: radar's RMSE gain for the RF (gain = RMSE no radar - RMSE w/ radar; + = radar helped).
Left: per station (LOSO) + Wilcoxon. Right: per WY, labelled w/ mean observed depth.
In: data/processed/radar_by_station.csv, radar_by_year.csv (03b), data/raw/snotel/stations.csv
Out: figures/fig4_radar_gain.png
"""

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon
import config as c
import plot_style as ps

names = pd.read_csv(c.snotel_dir / "stations.csv").set_index("id")["name"]
st = (pd.read_csv(c.processed / "radar_by_station.csv")
        .assign(name=lambda d: d["id"].map(names)).sort_values("gain"))
yr = pd.read_csv(c.processed / "radar_by_year.csv")   # WY2018-2025 (WY2017 dropped in 02b)
p = wilcoxon(st["gain"]).pvalue   # same test as 03b


def bar_colors(gain):
    """Blue where radar helped, gray where not. in: gains. out: color list"""
    return [ps.blue if g > 0 else ps.gray for g in gain]


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})

# ---------------- Left: per station ----------------
ax1.barh(st["name"], st["gain"], color=bar_colors(st["gain"]), height=0.7)
ax1.axvline(0, color=ps.ink2, linewidth=0.8)
for lab, sid in zip(ax1.get_yticklabels(), st["id"]):   # tick labels follow st order
    if sid in c.cw_stations:
        lab.set_color(ps.orange)                         # Cottonwood stations in orange
ax1.tick_params(axis="y", labelsize=7, length=0)
ax1.set_xlabel("RMSE gain from radar (cm)")
ax1.set_title("By station", loc="left")
ax1.text(0.02, 0.98, f"Radar helped at {(st['gain'] > 0).sum()} of {len(st)} stations\n"
                     f"median gain {st['gain'].median():+.2f} cm\nWilcoxon p = {p:.3f}",
         transform=ax1.transAxes, ha="left", va="top", fontsize=7.5, color=ps.ink)
ax1.xaxis.grid(True)

# ---------------- Right: per WY ----------------
bars = ax2.bar(yr["wy"].astype(str), yr["gain"], color=bar_colors(yr["gain"]), width=0.7)
ax2.bar_label(bars, labels=[f"{d:.0f} cm" for d in yr["mean_depth"]], padding=2, fontsize=6.5, color=ps.ink2)
ax2.axhline(0, color=ps.ink2, linewidth=0.8)
ax2.set_ylabel("RMSE gain from radar (cm)")
ax2.set_xlabel("Water year (label = mean observed depth)")
ax2.tick_params(axis="x", rotation=45, labelsize=7.5)
ax2.set_title("By water year", loc="left")
ax2.yaxis.grid(True)

for ax in (ax1, ax2):
    ax.set_axisbelow(True)   # grid behind bars
fig.tight_layout()
ps.save(fig, "fig4_radar_gain")