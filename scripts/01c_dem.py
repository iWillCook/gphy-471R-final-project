"""
01c_dem.py
Download Copernicus GLO-30 DEM for training region (Planetary Computer), 30 m UTM 12N.
Out: data/raw/dem/dem.tif (git-ignored, regenerate w/ this script)
"""

import numpy as np
import odc.stac
import planetary_computer
import pystac_client
import rioxarray
import config as c

c.make_dirs()
bbox = c.bbox("region")

# ---------------- Search ----------------
catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,   # signs file links
)
items = list(catalog.search(collections=["cop-dem-glo-30"], bbox=bbox).items())
print(f"Found {len(items)} DEM tiles")

# ---------------- Load + mosaic ----------------
ds = odc.stac.load(
    items, bands=["data"], bbox=bbox,
    crs=c.utm, resolution=c.res,     # straight to 30 m UTM
    resampling="bilinear",           # smooth, suits elevation
    dtype="float32", nodata=np.nan,
    chunks={"x": 2048, "y": 2048},   # load in pieces, saves memory
)
dem = ds["data"].max(dim="time").compute()   # tiles -> 1 layer

# ---------------- Save ----------------
out = c.dem_dir / "dem.tif"
dem.rio.write_crs(c.utm).rio.write_nodata(np.nan).rio.to_raster(out, compress="deflate", tiled=True)
print(f"DEM: {dem.shape[0]} x {dem.shape[1]} px, {float(dem.min()):.0f}–{float(dem.max()):.0f} m")
print(f"Saved {out}")