"""
04b_map_scenes.py
Get OPERA RTC-S1 scenes over the Cottonwoods on map_track: the 3 map dates + every fall snow-free pass.
Each date's bursts mosaicked onto the terrain_cw.tif grid (30 m UTM 12N, nearest neighbour).
Out: data/raw/sentinel1/maps/s1_{date}.tif (bands vv, vh, mask), scenes.csv (date, period, n_bursts)
Login: same Earthdata cookie login as 01e (~/.netrc). Done dates skipped.
"""

import re
from pathlib import Path

import earthaccess
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
import config as c

out_dir = c.s1_dir / "maps"
pols = ["VV", "VH", "mask"]
pat = re.compile(r"T(?P<track>\d{3})-(?P<burst>\d{6})-(?P<swath>IW\d)_"
                 r"(?P<acq>\d{8}T\d{6})Z_(?P<prod>\d{8}T\d{6})Z_(?P<sat>S1[A-D])")   # same as 01e


def fix_link(url):
    """Datapool link -> cumulus (GDAL gets 403 on datapool; same as 01e). in: url. out: url"""
    if "datapool.asf.alaska.edu" in url:
        file = url.split("/")[-1]
        granule = file.rsplit("_", 1)[0]   # name minus "_VV.tif" etc.
        url = f"https://cumulus.asf.earthdatacloud.nasa.gov/OPERA/OPERA_L2_RTC-S1/{granule}/{file}"
    return url


def find_granules(start, end, box):
    """Search OPERA RTC-S1 on map_track. in: start/end dates, bbox (w, s, e, n).
    out: df, 1 row per burst per local date (newest version), w/ VV/VH/mask urls"""
    # No +1 day on end (unlike 01e): keeps fall window ending Nov 10 (next pass Nov 11 stays out)
    results = earthaccess.search_data(short_name=c.s1_name, bounding_box=box,
                                      temporal=(str(start), str(end)))
    rows = []
    for g in results:
        name = g["meta"]["native-id"]
        m = pat.search(name)
        if m is None:
            continue
        links = [fix_link(u) for u in g.data_links()]
        rows.append({"granule": name, "track": int(m["track"]), "burst": m["burst"],
                     "swath": m["swath"], "acq": m["acq"], "prod": m["prod"],
                     **{p: next((u for u in links if u.endswith(f"_{p}.tif")), None) for p in pols}})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df["track"] == c.map_track].copy()
    df["time"] = pd.to_datetime(df["acq"], format="%Y%m%dT%H%M%S")
    df["date"] = (df["time"] - pd.to_timedelta(7, unit="h")).dt.strftime("%Y-%m-%d")   # UTC -> MST (as 02b)
    # burst #s repeat across swaths -> dedupe on burst + swath + date, keep newest
    df = df.sort_values("prod").drop_duplicates(["burst", "swath", "date"], keep="last")
    return df.dropna(subset=pols)


def read_on_grid(url, grid):
    """1 OPERA file onto the terrain_cw grid (nearest). in: url/path, grid profile. out: 2-D float32"""
    with rasterio.open(url) as src, WarpedVRT(
            src, crs=grid["crs"], transform=grid["transform"], width=grid["width"],
            height=grid["height"], resampling=Resampling.nearest, src_nodata=src.nodata,
            nodata=np.nan if src.dtypes[0].startswith("float") else 255) as vrt:   # mask = uint8, 255 nodata
        return vrt.read(1).astype("float32")


def mosaic_date(rows, grid):
    """All bursts for 1 date -> grid; a burst fills only px w/ valid VV not filled yet.
    in: granule rows for 1 date, grid profile. out: (3, rows, cols) array vv, vh, mask"""
    out = np.full((3, grid["height"], grid["width"]), np.nan, dtype="float32")
    for _, r in rows.iterrows():
        vv, vh, mk = (read_on_grid(r[p], grid) for p in pols)
        fill = np.isnan(out[0]) & (vv > 0)   # vv > 0 is False for NaN
        out[:, fill] = np.stack([vv, vh, mk])[:, fill]
    return out


def save(arr, path, grid):
    """Write 3-band float32 GeoTIFF (vv, vh, mask). in: array, path, grid profile"""
    with rasterio.open(path, "w", **(grid | {"count": 3, "dtype": "float32", "nodata": np.nan,
                                             "compress": "deflate"})) as dst:
        dst.write(arr)
        dst.descriptions = ("vv", "vh", "mask")


def main():
    c.make_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    earthaccess.login(persist=True)

    with rasterio.open(c.processed / "terrain_cw.tif") as src:
        grid = src.profile | {"count": 1}

    box = c.bbox("cw_area")
    fall = find_granules(*c.windows(c.map_wy)["snow_free"], box).assign(period="snow_free")
    winter = find_granules(min(c.map_dates), max(c.map_dates), box)
    winter = winter[winter["date"].isin(c.map_dates)].assign(period="map")
    gran = pd.concat([fall, winter])
    print(f"{gran['date'].nunique()} dates, {len(gran)} bursts on track {c.map_track}")

    # Cookie login as 01e (1 thread -> 1 jar)
    jar = str(Path.home() / ".urs_cookies")
    env = dict(GDAL_HTTP_COOKIEFILE=jar, GDAL_HTTP_COOKIEJAR=jar,
               GDAL_HTTP_NETRC="YES", GDAL_HTTP_NETRC_FILE=str(Path.home() / ".netrc"),
               GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2")

    scenes = []
    with rasterio.Env(**env):
        for (date, period), rows in gran.groupby(["date", "period"]):
            path = out_dir / f"s1_{date}.tif"
            if not path.exists():
                try:
                    save(mosaic_date(rows, grid), path, grid)
                except Exception as err:
                    print(f"{date}: failed ({err})")
                    continue
            scenes.append({"date": date, "period": period, "n_bursts": len(rows)})
            print(f"{date} {period}: {len(rows)} bursts")

    pd.DataFrame(scenes).to_csv(out_dir / "scenes.csv", index=False)


if __name__ == "__main__":
    main()