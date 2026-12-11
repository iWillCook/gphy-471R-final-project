"""
05e_maps_regression.py
Figs 5-7: Cottonwood snow depth maps, 1 panel per map date, over a hillshade.
  fig5_map_rf   RF depth (04d band 1)
  fig6_map_mlr  MLR depth (04d band 4)
  fig7_map_diff RF - MLR (+ = RF deeper)
RF + MLR share 1 color scale, 0 to the deepest prediction of either (no cap, shows MLR's full range).
Gray = flagged px (layover/shadow, wet snow, no radar); triangles = Cottonwood SNOTEL stations.
In: data/processed/maps/map_{date}.tif (04d), terrain_cw.tif, study_area.gpkg cw_area, stations.csv
Out: figures/fig5_map_rf.png, fig6_map_mlr.png, fig7_map_diff.png
"""

import geopandas as gpd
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

pad = 500   # m around cw_area

# ---------------- Base layers ----------------
with rasterio.open(c.processed / "terrain_cw.tif") as src:
    elev = src.read(src.descriptions.index("elev") + 1)
    extent = plotting_extent(src)
shade = LightSource(azdeg=315, altdeg=45).hillshade(elev, dx=c.res, dy=c.res)   # sun from NW

area = gpd.read_file(c.study_gpkg, layer="cw_area").to_crs(c.utm)
st = pd.read_csv(c.snotel_dir / "stations.csv").query("id in @c.cw_stations")
st = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st["lon"], st["lat"]), crs=c.geo).to_crs(c.utm)
x0, y0, x1, y1 = area.total_bounds

# ---------------- Maps: {date: {rf, mlr, diff, masked}} ----------------
maps = {}
for date in c.map_dates:
    with rasterio.open(c.maps_dir / f"map_{date}.tif") as src:
        rf, flag, mlr = src.read([1, 3, 4])
    maps[date] = {"rf": rf, "mlr": mlr, "diff": rf - mlr, "masked": np.where(flag > 0, 1.0, np.nan)}

stack = {k: np.stack([m[k] for m in maps.values()]) for k in ["rf", "mlr", "diff"]}
depth_top = np.ceil(np.nanmax([stack["rf"], stack["mlr"]]) / 50) * 50          # deepest pred, up to next 50 cm
diff_lim = np.ceil(np.nanpercentile(np.abs(stack["diff"]), 98) / 25) * 25     # symmetric; top 2% shown as arrows


def draw(key, cmap, vmin, vmax, label, fname, title, extend="neither"):
    """1-row map figure, 1 panel per date. in: maps key, colormap, limits, colorbar label,
    output name, figure title, colorbar extend"""
    fig, axes = plt.subplots(1, len(maps), figsize=(3.3 * len(maps), 3.4), layout="constrained")
    fmt = "+.0f" if key == "diff" else ".0f"   # sign on differences
    for ax, (date, m) in zip(axes, maps.items()):
        ax.imshow(shade, cmap="gray", extent=extent)
        im = ax.imshow(m[key], cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, alpha=0.85)
        ax.imshow(m["masked"], cmap=ListedColormap([ps.gray]), extent=extent, alpha=0.85, interpolation="nearest")
        area.boundary.plot(ax=ax, color=ps.ink, linewidth=0.7)
        ax.scatter(st.geometry.x, st.geometry.y, marker="^", s=30, color=ps.orange,
                   edgecolor="white", linewidth=0.6, zorder=5)
        ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad), xticks=[], yticks=[], xlabel="", ylabel="")
        ax.spines[:].set_visible(True)   # frame (style hides top/right)
        ax.set_title(f"{pd.to_datetime(date):%b %d, %Y}\nmean {np.nanmean(m[key]):{fmt}} cm", fontsize=9)

    # Scale bar (5 km) + north arrow, 1st panel
    ax = axes[0]
    ax.plot([x0, x0 + 5000], [y0 + 200] * 2, color=ps.ink, linewidth=2.5)
    ax.text(x0 + 2500, y0 + 900, "5 km", ha="center", fontsize=7.5, color=ps.ink,
            bbox={"fc": "white", "ec": "none", "alpha": 0.7, "pad": 1})   # readable over dark relief
    ax.annotate("N", xy=(x1, y1), xytext=(x1, y1 - 2500), ha="center", fontsize=9, fontweight="bold",
                arrowprops={"arrowstyle": "-|>", "color": ps.ink})

    fig.colorbar(im, ax=axes, shrink=0.8, label=label, extend=extend)
    fig.legend(handles=[Patch(color=ps.gray, label="Masked (layover/shadow, wet snow, no radar)"),
                        Line2D([], [], marker="^", color=ps.orange, markeredgecolor="white", linestyle="",
                               markersize=7, label="SNOTEL station")],
               loc="outside lower center", ncol=2, fontsize=7.5)
    fig.suptitle(title, x=0.02, ha="left", fontsize=10)
    ps.save(fig, fname)


draw("rf", "Blues", 0, depth_top, "Snow depth (cm)", "fig5_map_rf",
     "Random forest snow depth, Little and Big Cottonwood Canyons (WY2023)")
draw("mlr", "Blues", 0, depth_top, "Snow depth (cm)", "fig6_map_mlr",
     "Multiple linear regression snow depth (WY2023)")
draw("diff", "RdBu", -diff_lim, diff_lim, "RF − MLR (cm)\n(blue = RF deeper)", "fig7_map_diff",
     "Random forest minus linear regression (WY2023)", extend="both")