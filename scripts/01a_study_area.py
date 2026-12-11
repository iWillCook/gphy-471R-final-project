"""
01a_study_area.py
Get watershed boundaries (USGS WBD via pygeohydro) for training region + Cottonwood map area.
Out: data/raw/study_area/study_area.gpkg (layers: basins, region, cw_units, cw_area)
"""

from pygeohydro import WBD
import config as c

c.make_dirs()

# ---------------- Training basins (HUC-8) ----------------
basins = WBD("huc8").byids("huc8", list(c.hucs)).to_crs(c.geo)
region = basins.dissolve()[["geometry"]]   # 1 polygon, used to pick SNOTEL stations

basins.to_file(c.study_gpkg, layer="basins")
region.to_file(c.study_gpkg, layer="region")

area = basins.to_crs(c.utm).area.sum() / 1e6   # km², needs meters -> UTM
print(basins[["huc8", "name"]])
print(f"Training region: {area:,.0f} km²")

# ---------------- Cottonwood canyons (HUC-12) ----------------
# Headwaters units only; "Outlet" units = valley floor, left out on purpose
cw = WBD("huc12").byids("huc12", c.cw_ids).to_crs(c.geo)

cw.to_file(c.study_gpkg, layer="cw_units")
cw.dissolve()[["geometry"]].to_file(c.study_gpkg, layer="cw_area")
print(cw[["huc12", "name", "areasqkm"]])