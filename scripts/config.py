"""
config.py
Shared settings for all project scripts (paths, study area, dates).
"""

from pathlib import Path
import datetime as dt

# ---------------- Paths ----------------
root = Path(__file__).resolve().parents[1]   # repo folder
raw = root / "data" / "raw"
processed = root / "data" / "processed"

study_dir = raw / "study_area"
snotel_dir = raw / "snotel"
study_gpkg = study_dir / "study_area.gpkg"
dem_dir = raw / "dem"
canopy_dir = raw / "canopy"
s1_dir = raw / "sentinel1"
daymet_dir = raw / "daymet"
models_dir = root / "models"

# ---------------- Time period ----------------
wys = list(range(2017, 2026))   # WY2017 is downloaded but dropped in 02b: fall 2016 has too
                                     # few passes (18 granules) to build a snow-free reference


def windows(wy):
    """Snow-free and accumulation date windows for one water year."""
    return {
        "snow_free": (dt.date(wy - 1, 10, 1), dt.date(wy - 1, 11, 10)),
        "accum": (dt.date(wy - 1, 12, 1), dt.date(wy, 3, 31)),
    }


def date_span():
    """First and last date needed across all water years."""
    return dt.date(min(wys) - 1, 10, 1), dt.date(max(wys), 3, 31)


# ---------------- Study area ----------------
hucs = {   # HUC-8 training basins
    "16020101": "Upper Weber",
    "16020102": "Lower Weber",
    "16020203": "Provo",
    "16020204": "Jordan",
}
cw_huc = "16020204"   # Jordan basin, which contains the Cottonwood canyons
cw_ids = ["160202040201", "160202040202"]   # Big & Little Cottonwood headwaters (canyons only)
cw_stations = ["766:UT:SNTL", "366:UT:SNTL", "628:UT:SNTL", "1308:UT:SNTL"]   # Snowbird, Brighton, Mill-D North, Atwater

geo = "EPSG:4326"     # lat/lon
utm = "EPSG:32612"    # UTM zone 12N, meters
res = 30   # analysis pixel size (m)

min_winters = 3   # usable winters a station needs **set to 3 once all water years are downloaded**     # NEW

# ---------------- Data Sources ----------------
tcc_url = ("https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/docs/"
           "v2023-5/nlcd_tcc_CONUS_2023_v2023-5_wgs84.zip")
s1_name = "OPERA_L2_RTC-S1_V1"
s1_half = 2
daymet_url = "https://daymet.ornl.gov/single-pixel/api/data"
daymet_vars = ["prcp", "tmax", "tmin"]
# Model Predictors, grouped by data source      #
radar_feats = ["vv_db", "vh_db", "ratio_db", "dvv", "dvh", "dratio"]
terrain_feats = ["slope", "elev", "northness", "eastness", "tpi", "canopy"]
climate_feats = ["cum_prcp", "prcp_7d", "pdd"]
features = radar_feats + terrain_feats + climate_feats

# ---------------- Helpers ----------------
def bbox(layer="region", buf=0.02):
    """Lon/lat bounding box of a study area layer, plus a small buffer (degrees)."""
    import geopandas as gpd
    minx, miny, maxx, maxy = gpd.read_file(study_gpkg, layer=layer).to_crs(geo).total_bounds
    return (minx - buf, miny - buf, maxx + buf, maxy + buf)


def make_dirs():
    """Create the data folders if they don't exist yet."""
    for d in [study_dir, snotel_dir, dem_dir, canopy_dir, s1_dir, daymet_dir, processed, models_dir]:
        d.mkdir(parents=True, exist_ok=True)