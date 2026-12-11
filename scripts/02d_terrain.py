"""
02d_terrain.py
Terrain + canopy predictors on the DEM's 30 m UTM grid (elev, slope, northness, eastness, TPI, canopy),
sampled at stations + clipped over the Cottonwoods for mapping.
Out: data/processed/terrain_stations.csv, data/processed/terrain_cw.tif (1 band per predictor)
"""

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import rowcol
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds, transform as win_transform
from scipy.ndimage import uniform_filter
import config as c

c.make_dirs()
tpi_size = 21   # TPI window (px): 21 x 30 m = 630 m
flat = 1        # deg; below this aspect is meaningless -> northness/eastness = 0


def slope_aspect(dem, res):
    """Slope + aspect from a north-up DEM. in: elev array (m), px size (m).
    out: slope (deg), aspect (deg clockwise from N, direction slope faces)"""
    d_row, d_col = np.gradient(dem, res)   # m/m down rows, across cols
    dz_east, dz_north = d_col, -d_row      # rows increase southward -> flip
    slope = np.degrees(np.arctan(np.hypot(dz_east, dz_north)))
    aspect = np.degrees(np.arctan2(-dz_east, -dz_north)) % 360
    return slope, aspect


# ---------------- DEM + derivatives ----------------
with rasterio.open(c.dem_dir / "dem.tif") as src:
    dem = src.read(1).astype("float32")
    crs, tf = src.crs, src.transform

slope, aspect = slope_aspect(dem, c.res)
is_flat = slope < flat
northness = np.where(is_flat, 0, np.cos(np.radians(aspect)))   # +1 N-facing, -1 S-facing
eastness = np.where(is_flat, 0, np.sin(np.radians(aspect)))    # +1 E-facing, -1 W-facing

# TPI = elev - mean elev around it; + ridge/exposed, - valley/sheltered
filled = np.where(np.isnan(dem), np.nanmean(dem), dem)   # filter can't take NaN
tpi = dem - uniform_filter(filled, size=tpi_size, mode="nearest")

# ---------------- Canopy -> DEM grid ----------------
with rasterio.open(c.canopy_dir / "canopy_2023.tif") as src:
    cc = src.read(1)
    codes, counts = np.unique(cc[cc > 100], return_counts=True)
    print("Canopy values > 100 (-> NaN):", dict(zip(codes.tolist(), counts.tolist())))
    cc = np.where(cc > 100, np.nan, cc).astype("float32")   # 0-100 = %, >100 = codes
    canopy = np.full(dem.shape, np.nan, dtype="float32")
    reproject(cc, canopy, src_transform=src.transform, src_crs=src.crs,
              dst_transform=tf, dst_crs=crs, src_nodata=np.nan, dst_nodata=np.nan,
              resampling=Resampling.bilinear)

layers = {"elev": dem, "slope": slope, "northness": northness,
          "eastness": eastness, "tpi": tpi, "canopy": canopy}   # = band order in terrain_cw.tif

# ---------------- Sample at stations ----------------
st = pd.read_csv(c.snotel_dir / "stations.csv")
x, y = Transformer.from_crs(c.geo, crs, always_xy=True).transform(st["lon"].values, st["lat"].values)
rows, cols = map(np.array, rowcol(tf, x, y))
for name, arr in layers.items():
    st[name] = arr[rows, cols]
st["dem_minus_station_m"] = st["elev"] - st["elev_ft"] * 0.3048   # + in forest: DEM = treetops

out = c.processed / "terrain_stations.csv"
st.drop(columns=["lon", "lat", "elev_ft"]).round(3).to_csv(out, index=False)
print(f"\nSaved terrain at {len(st)} stations to {out.name}")
print(st[list(layers) + ["dem_minus_station_m"]].describe().round(2))

# ---------------- Cottonwood clip ----------------
bounds = transform_bounds(c.geo, crs, *c.bbox("cw_area", buf=0.01))
win = from_bounds(*bounds, transform=tf).round_offsets().round_lengths()
rs, cs = win.toslices()

profile = {"driver": "GTiff", "dtype": "float32", "nodata": np.nan, "count": len(layers),
           "width": win.width, "height": win.height, "crs": crs,
           "transform": win_transform(win, tf), "compress": "deflate"}
out = c.processed / "terrain_cw.tif"
with rasterio.open(out, "w", **profile) as dst:
    for i, (name, arr) in enumerate(layers.items(), start=1):
        dst.write(arr[rs, cs].astype("float32"), i)
        dst.set_band_description(i, name)
print(f"Saved Cottonwood clip ({win.height} x {win.width} px, {len(layers)} bands) to {out.name}")