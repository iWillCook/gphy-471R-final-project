"""
01d_canopy.py
Download 2023 NLCD Tree Canopy Cover (USFS v2023-5, CONUS, 3.68 GB zip) + clip to training region.
Out: data/raw/canopy/canopy_2023.tif (zip git-ignored; ~2 h download from slow USFS server)
Code written w/ guidance from Claude (Anthropic, 2026).
"""

import zipfile
import rasterio
import requests
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
import config as c

c.make_dirs()
zip_path = c.canopy_dir / c.tcc_url.split("/")[-1]   # keep original name

# ---------------- Download (skip if done) ----------------
if zip_path.exists() and zipfile.is_zipfile(zip_path):
    print(f"Already downloaded {zip_path.name}")
else:
    print(f"Downloading {c.tcc_url}")
    tmp = zip_path.with_suffix(".part")   # partial file, renamed when complete
    with requests.get(c.tcc_url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or 1   # avoid /0 if size unknown
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):   # 8 MB chunks
                f.write(chunk)
                done += len(chunk)
                print(f"\r  {done / 1e9:.2f} / {total / 1e9:.2f} GB", end="")
    print()
    tmp.rename(zip_path)

# ---------------- Raster inside zip ----------------
with zipfile.ZipFile(zip_path) as z:
    rasters = [i for i in z.infolist() if i.filename.lower().endswith((".tif", ".img"))]
member = max(rasters, key=lambda i: i.file_size).filename   # biggest = main layer
print(f"Raster in zip: {member}")

# ---------------- Windowed read (study area only) ----------------
out = c.canopy_dir / "canopy_2023.tif"
with rasterio.open(f"/vsizip/{zip_path.as_posix()}/{member}") as src:
    print(f"Full raster: {src.width} x {src.height} px, {src.crs}")
    bounds = transform_bounds(c.geo, src.crs, *c.bbox("region"), densify_pts=21)   # lon/lat -> raster CRS
    window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
    data = src.read(1, window=window)
    profile = src.profile | {   # copy + update
        "driver": "GTiff", "width": window.width, "height": window.height,
        "transform": src.window_transform(window), "compress": "deflate", "tiled": True,
    }

with rasterio.open(out, "w", **profile) as dst:
    dst.write(data, 1)

print(f"Clipped: {data.shape}, values {data.min()}–{data.max()}, nodata = {profile.get('nodata')}")
print(f"Saved {out}")