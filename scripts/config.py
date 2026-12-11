"""
config.py
Shared settings for all scripts: paths, dates, study area, data sources, predictors.
"""

from pathlib import Path
import datetime as dt

# ---------------- Paths ----------------
root = Path(__file__).resolve().parents[1]   # repo folder
raw = root / "data" / "raw"
processed = root / "data" / "processed"
models_dir = root / "models"
figs_dir = root / "figures"
maps_dir = processed / "maps"

study_dir = raw / "study_area"
study_gpkg = study_dir / "study_area.gpkg"
snotel_dir = raw / "snotel"
dem_dir = raw / "dem"
canopy_dir = raw / "canopy"
s1_dir = raw / "sentinel1"
daymet_dir = raw / "daymet"

# ---------------- Time period ----------------
wys = list(range(2017, 2026))   # WY2017 downloaded but dropped in 02b (too few fall passes for snow-free ref)


def windows(wy):
    """Date windows for one WY. in: wy. out: {snow_free: (start, end), accum: (start, end)}"""
    return {
        "snow_free": (dt.date(wy - 1, 10, 1), dt.date(wy - 1, 11, 10)),
        "accum": (dt.date(wy - 1, 12, 1), dt.date(wy, 3, 31)),
    }


def date_span():
    """First + last date needed across all WYs. out: (start, end)"""
    return dt.date(min(wys) - 1, 10, 1), dt.date(max(wys), 3, 31)


# ---------------- Study area ----------------
hucs = {   # HUC-8 training basins
    "16020101": "Upper Weber",
    "16020102": "Lower Weber",
    "16020203": "Provo",
    "16020204": "Jordan",
}
cw_huc = "16020204"                         # Jordan, holds the Cottonwoods
cw_ids = ["160202040201", "160202040202"]   # Big + Little Cottonwood headwaters HUC-12s
cw_stations = ["766:UT:SNTL", "366:UT:SNTL", "628:UT:SNTL", "1308:UT:SNTL"]   # Snowbird, Brighton, Mill-D N, Atwater

geo = "EPSG:4326"    # lat/lon
utm = "EPSG:32612"   # UTM 12N (m)
res = 30             # pixel size (m)

min_winters = 3   # usable winters needed to keep a station

# Map scenes: WY2023, descending track 100, 3 dry dates
map_wy = 2023
map_track = 100
map_dates = ["2022-12-17", "2023-01-22", "2023-03-11"]

# ---------------- Data sources ----------------
tcc_url = ("https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/docs/"
           "v2023-5/nlcd_tcc_CONUS_2023_v2023-5_wgs84.zip")
s1_name = "OPERA_L2_RTC-S1_V1"
s1_half = 2   # chip half-width (px): 2 -> 5x5 chip around station
daymet_url = "https://daymet.ornl.gov/single-pixel/api/data"
daymet_vars = ["prcp", "tmax", "tmin"]

# ---------------- Predictors ----------------
radar_feats = ["vv_db", "vh_db", "ratio_db", "dvv", "dvh", "dratio"]
terrain_feats = ["slope", "elev", "northness", "eastness", "tpi", "canopy"]
climate_feats = ["cum_prcp", "prcp_7d", "pdd"]
features = radar_feats + terrain_feats + climate_feats   # order matters: saved models expect it


# ---------------- Helpers ----------------
def bbox(layer="region", buf=0.02):
    """Lon/lat bbox of a study-area layer + buffer. in: gpkg layer, buf (deg). out: (minx, miny, maxx, maxy)"""
    import geopandas as gpd   # here so scripts w/o geopandas can still import config
    minx, miny, maxx, maxy = gpd.read_file(study_gpkg, layer=layer).to_crs(geo).total_bounds
    return minx - buf, miny - buf, maxx + buf, maxy + buf


def make_dirs():
    """Create output folders if missing."""
    for d in [study_dir, snotel_dir, dem_dir, canopy_dir, s1_dir, daymet_dir,
              processed, maps_dir, models_dir, figs_dir]:
        d.mkdir(parents=True, exist_ok=True)