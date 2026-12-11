"""
05a_study_area.py
Fig 1, study area. Left: 4 HUC-8 basins + SNOTEL stations used in the model (Cottonwood ones highlighted).
Right: Cottonwood map area over elevation, Cottonwood stations labelled.
Out: figures/fig1_study_area.png
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import rasterio
from matplotlib.ticker import FuncFormatter
from rasterio.plot import plotting_extent
import config as c
import plot_style as ps

# ---------------- Data (UTM 12N) ----------------
basins = gpd.read_file(c.study_gpkg, layer="basins").to_crs(c.utm)
area = gpd.read_file(c.study_gpkg, layer="cw_area").to_crs(c.utm)

used = pd.read_csv(c.processed / "model_table.csv", usecols=["id"])["id"].unique()   # 28 modelled stations
st = pd.read_csv(c.snotel_dir / "stations.csv").query("id in @used")
pts = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st["lon"], st["lat"]), crs=c.geo).to_crs(c.utm)
is_cw = pts["id"].isin(c.cw_stations)
cw = pts[is_cw]

with rasterio.open(c.processed / "terrain_cw.tif") as src:
    elev = src.read(src.descriptions.index("elev") + 1, masked=True)
    extent = plotting_extent(src)

km = FuncFormatter(lambda v, _: f"{v / 1000:.0f}")   # m -> km tick labels
tri = {"marker": "^", "edgecolor": "white"}          # station marker style

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})

# ---------------- Left: basins + stations ----------------
basins.plot(ax=ax1, facecolor="#f2f2f2", edgecolor=ps.ink2, linewidth=0.6)
for _, b in basins.iterrows():
    p = b.geometry.representative_point()   # always inside the polygon
    ax1.annotate(c.hucs[b["huc8"]], (p.x, p.y), ha="center", fontsize=8, color=ps.ink2)
area.plot(ax=ax1, facecolor="none", edgecolor=ps.orange, linewidth=1.2)
ax1.scatter(pts[~is_cw].geometry.x, pts[~is_cw].geometry.y, s=22, color=ps.blue, linewidth=0.5,
            label=f"SNOTEL station (n = {(~is_cw).sum()})", **tri)
ax1.scatter(cw.geometry.x, cw.geometry.y, s=30, color=ps.orange, linewidth=0.5,
            label=f"Cottonwood station (n = {len(cw)})", **tri)
ax1.plot([], [], color=ps.orange, linewidth=1.2, label="Cottonwood map area")   # legend entry only
ax1.legend(loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=7.5)
ax1.set_title("Weber, Provo and Jordan basins", loc="left")
ax1.set_ylabel("Northing (km, UTM 12N)")

# ---------------- Right: Cottonwoods over elevation ----------------
im = ax2.imshow(elev, extent=extent, cmap="Greys", vmin=1300, vmax=3600)
area.plot(ax=ax2, facecolor="none", edgecolor=ps.orange, linewidth=1.2)
ax2.scatter(cw.geometry.x, cw.geometry.y, s=40, color=ps.orange, linewidth=0.6, zorder=3, **tri)
for _, s in cw.iterrows():
    ax2.annotate(s["name"], (s.geometry.x, s.geometry.y), xytext=(5, 4), textcoords="offset points",
                 fontsize=7.5, color=ps.ink,
                 bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})
xmin, ymin, xmax, ymax = area.total_bounds
pad = 1500   # m
ax2.set_xlim(xmin - pad, xmax + pad)
ax2.set_ylim(ymin - pad, ymax + pad)
cb = fig.colorbar(im, ax=ax2, orientation="horizontal", shrink=0.8, pad=0.2, label="Elevation (m)")
cb.outline.set_visible(False)
ax2.set_title("Cottonwood Canyons", loc="left")
ax2.set_ylabel("")   # geopandas adds "Northing [metre]"

for ax in (ax1, ax2):
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(km)
    ax.yaxis.set_major_formatter(km)
    ax.set_xlabel("Easting (km, UTM 12N)")

ps.save(fig, "fig1_study_area")