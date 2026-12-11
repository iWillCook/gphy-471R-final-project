"""
05f_maps_class.py
Fig 8: Cottonwood depth class map (RF classifier, 04d band 2), 1 panel per map date, over a hillshade.
Classes = depth terciles from 03d (cutoffs read from rf_class.joblib). Panel titles: share of predicted px per class.
Gray = flagged px (layover/shadow, wet snow, no radar); triangles = Cottonwood SNOTEL stations.
In: data/processed/maps/map_{date}.tif (04d), terrain_cw.tif, study_area.gpkg cw_area, stations.csv, rf_class.joblib
Out: figures/fig8_map_class.png
"""

import geopandas as gpd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.plot import plotting_extent
import config as c
import plot_style as ps

pad = 500                                         # m around cw_area
class_colors = ["#c6dbef", "#4292c6", "#08306b"]  # shallow -> deep, light -> dark blue

# ---------------- Base layers ----------------
with rasterio.open(c.processed / "terrain_cw.tif") as src:
    elev = src.read(src.descriptions.index("elev") + 1)
    extent = plotting_extent(src)
shade = LightSource(azdeg=315, altdeg=45).hillshade(elev, dx=c.res, dy=c.res)   # sun from NW

area = gpd.read_file(c.study_gpkg, layer="cw_area").to_crs(c.utm)
st = pd.read_csv(c.snotel_dir / "stations.csv").query("id in @c.cw_stations")
st = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st["lon"], st["lat"]), crs=c.geo).to_crs(c.utm)
x0, y0, x1, y1 = area.total_bounds

cuts = joblib.load(c.models_dir / "rf_class.joblib")["cuts_cm"]
names = [f"Shallow (≤ {cuts[0]:.0f} cm)", f"Moderate ({cuts[0]:.0f}–{cuts[1]:.0f} cm)", f"Deep (> {cuts[1]:.0f} cm)"]

# ---------------- Figure ----------------
fig, axes = plt.subplots(1, len(c.map_dates), figsize=(3.3 * len(c.map_dates), 3.4), layout="constrained")
for ax, date in zip(axes, c.map_dates):
    with rasterio.open(c.maps_dir / f"map_{date}.tif") as src:
        cls, flag = src.read([2, 3])
    share = [100 * np.mean(cls[np.isfinite(cls)] == k) for k in range(3)]   # % of predicted px

    ax.imshow(shade, cmap="gray", extent=extent)
    ax.imshow(cls, cmap=ListedColormap(class_colors), vmin=-0.5, vmax=2.5, extent=extent,
              alpha=0.9, interpolation="nearest")
    ax.imshow(np.where(flag > 0, 1.0, np.nan), cmap=ListedColormap([ps.gray]), extent=extent,
              alpha=0.85, interpolation="nearest")
    area.boundary.plot(ax=ax, color=ps.ink, linewidth=0.7)
    ax.scatter(st.geometry.x, st.geometry.y, marker="^", s=30, color=ps.orange,
               edgecolor="white", linewidth=0.6, zorder=5)
    ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad), xticks=[], yticks=[], xlabel="", ylabel="")
    ax.spines[:].set_visible(True)   # frame (style hides top/right)
    ax.set_title(f"{pd.to_datetime(date):%b %d, %Y}\n"
                 f"S {share[0]:.0f}% · M {share[1]:.0f}% · D {share[2]:.0f}%", fontsize=9)

# Scale bar (5 km) + north arrow, 1st panel
ax = axes[0]
ax.plot([x0, x0 + 5000], [y0 + 200] * 2, color=ps.ink, linewidth=2.5)
ax.text(x0 + 2500, y0 + 900, "5 km", ha="center", fontsize=7.5, color=ps.ink,
        bbox={"fc": "white", "ec": "none", "alpha": 0.7, "pad": 1})   # readable over dark relief
ax.annotate("N", xy=(x1, y1), xytext=(x1, y1 - 2500), ha="center", fontsize=9, fontweight="bold",
            arrowprops={"arrowstyle": "-|>", "color": ps.ink})

handles = [Patch(color=col, label=name) for col, name in zip(class_colors, names)]
handles += [Patch(color=ps.gray, label="Masked (layover/shadow, wet snow, no radar)"),
            Line2D([], [], marker="^", color=ps.orange, markeredgecolor="white", linestyle="",
                   markersize=7, label="SNOTEL station")]
fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=7.5)
fig.suptitle("Random forest snow depth class, Little and Big Cottonwood Canyons (WY2023)",
             x=0.02, ha="left", fontsize=10)
ps.save(fig, "fig8_map_class")