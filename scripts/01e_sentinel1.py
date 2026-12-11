"""
01e_sentinel1.py
Read OPERA RTC-S1 VV, VH + layover/shadow mask in a 5x5 chip around each SNOTEL station (earthaccess + GDAL).
Out: data/raw/sentinel1/chips_wy{wy}.parquet (git-ignored; ~1.5-2 h for all WYs; done WYs skipped)

Setup: Earthdata acct must authorize ASF (urs.earthdata.nasa.gov > Applications > Authorized Apps >
Approve More Applications > "Alaska Satellite Facility Data Access", accept EULA). Without it reads fail
w/ 403 or "not recognized as being in a supported file format".
"""

import datetime as dt
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import earthaccess
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window
from shapely import contains_xy
from shapely.geometry import Polygon
import config as c

c.make_dirs()
earthaccess.login(strategy="all", persist=True)   # 1st run asks for login, saves to ~/.netrc

stations = pd.read_csv(c.snotel_dir / "stations.csv")
bbox = (stations.lon.min() - 0.05, stations.lat.min() - 0.05,
        stations.lon.max() + 0.05, stations.lat.max() + 0.05)   # search box: all stations + margin

# OPERA name parts: track, burst, swath, acq time, processing time, satellite
pattern = re.compile(
    r"T(?P<track>\d{3})-(?P<burst>\d{6})-(?P<swath>IW\d)_"
    r"(?P<acq>\d{8}T\d{6})Z_(?P<prod>\d{8}T\d{6})Z_(?P<sat>S1[A-D])"
)
h = c.s1_half
n = 2 * h + 1
dr, dc = (a.ravel() for a in np.mgrid[-h:h + 1, -h:h + 1])   # pixel offsets from station, row-major


def footprint(g):
    """Granule outline. in: earthaccess granule. out: lon/lat Polygon"""
    pts = g["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"][0]["Boundary"]["Points"]
    return Polygon([(p["Longitude"], p["Latitude"]) for p in pts])


def fix_link(url, name):
    """Datapool link -> cumulus (datapool gives 403 in GDAL; Apr 2025 granules list only datapool).
    in: url, granule name. out: url"""
    if "datapool.asf.alaska.edu" in url:
        return f"https://cumulus.asf.earthdatacloud.nasa.gov/OPERA/OPERA_L2_RTC-S1/{name}/{url.split('/')[-1]}"
    return url


def search(start, end):
    """Search OPERA RTC-S1. in: start, end dates. out: df, 1 row per burst acquisition (newest version)"""
    results = earthaccess.search_data(
        short_name=c.s1_name, bounding_box=bbox,
        temporal=(str(start), str(end + dt.timedelta(days=1))),   # +1 day -> end date included
    )
    rows = []
    for g in results:
        name = g["umm"]["GranuleUR"]
        m = pattern.search(name)
        if m is None:
            continue
        links = g.data_links()
        urls = {}
        for layer in ["VV", "VH", "mask"]:
            hits = [u for u in links if u.endswith(f"_{layer}.tif")]
            if hits:
                urls[layer] = fix_link(hits[0], name)
        if len(urls) < 3:   # missing a layer
            continue
        t = dt.datetime.strptime(m["acq"], "%Y%m%dT%H%M%S")
        rows.append({
            "granule": name, "track": int(m["track"]),
            "burst": f"{m['track']}-{m['burst']}-{m['swath']}",   # swath needed: burst #s repeat across IW1-3
            "sat": m["sat"], "time": t,
            "prod": dt.datetime.strptime(m["prod"], "%Y%m%dT%H%M%S"),
            "orbit": "asc" if t.hour < 6 or t.hour > 20 else "desc",   # Utah overpass times (UTC)
            "vv": urls["VV"], "vh": urls["VH"], "mask": urls["mask"],
            "footprint": footprint(g),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Reprocessed bursts: times differ by secs; burst imaged max 1x/day -> match burst + date, keep newest
    df["date"] = df["time"].dt.date
    n0 = len(df)
    df = df.sort_values("prod").drop_duplicates(["burst", "date"], keep="last")
    print(f"  removed {n0 - len(df)} older duplicate versions")
    return df.sort_values("time").reset_index(drop=True)


def gdal_env():
    """GDAL settings for Earthdata reads via ~/.netrc. 1 cookie jar per thread (shared jar -> random fails).
    out: rasterio.Env"""
    home = Path.home()
    jar = str(home / f".urs_cookies_{threading.get_ident()}")
    return rasterio.Env(
        GDAL_HTTP_NETRC="YES", GDAL_HTTP_NETRC_FILE=str(home / ".netrc"),
        GDAL_HTTP_COOKIEFILE=jar, GDAL_HTTP_COOKIEJAR=jar,
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",   # skip slow remote folder listing
        GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="3",
    )


def stations_in(fp):
    """Stations inside a footprint. in: Polygon. out: stations df subset"""
    return stations[contains_xy(fp, stations.lon, stations.lat)]


def read_chips(g, sts):
    """Read 5x5 VV/VH/mask chip at each station. in: search() row, stations in it.
    out: list of dfs, 1 row per pixel"""
    out = []
    with gdal_env(), rasterio.open(g["vv"]) as vv, rasterio.open(g["vh"]) as vh, \
            rasterio.open(g["mask"]) as mk:
        to_utm = Transformer.from_crs(c.geo, vv.crs, always_xy=True)
        for st in sts.itertuples():
            row, col = vv.index(*to_utm.transform(st.lon, st.lat))
            if row - h < 0 or col - h < 0 or row + h >= vv.height or col + h >= vv.width:
                continue   # chip hangs off burst edge
            win = Window(col - h, row - h, n, n)
            a_mk = mk.read(1, window=win)
            if np.all(a_mk == 255):   # burst no-data area
                continue
            out.append(pd.DataFrame({
                "id": st.id, "granule": g["granule"], "time": g["time"],
                "track": g["track"], "orbit": g["orbit"], "burst": g["burst"],
                "period": g["period"], "wy": g["wy"], "dr": dr, "dc": dc,
                "vv": vv.read(1, window=win).ravel().astype("float64"),
                "vh": vh.read(1, window=win).ravel().astype("float64"),
                "mask": a_mk.ravel().astype("int64"),
            }))
    return out


# ---------------- Chips per WY ----------------
for wy in c.wys:
    out_file = c.s1_dir / f"chips_wy{wy}.parquet"   # parquet: faster + smaller than csv
    if out_file.exists():
        print(f"WY{wy}: already done ({out_file.name})")
        continue

    tables = [search(start, end).assign(period=period, wy=wy)
              for period, (start, end) in c.windows(wy).items()]
    granules = pd.concat(tables, ignore_index=True)
    if granules.empty:
        print(f"WY{wy}: no granules, skipping")
        continue

    jobs = [(g, sts) for _, g in granules.iterrows() if len(sts := stations_in(g["footprint"]))]
    print(f"WY{wy}: reading {len(jobs)} of {len(granules)} granules")

    # 8 granules at once (wait is mostly server)
    frames, failed = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(read_chips, g, sts): (g, sts) for g, sts in jobs}
        for k, fut in enumerate(as_completed(futures), start=1):
            try:
                frames.extend(fut.result())
            except Exception:
                failed.append(futures[fut])   # retry below
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)} done, {len(failed)} failed so far")

    if failed:   # retry 1 at a time
        print(f"  retrying {len(failed)} failed granules...")
        for g, sts in failed:
            try:
                frames.extend(read_chips(g, sts))
            except Exception as err:
                print(f"  ! {g['granule']}: {err}")

    if not frames:
        print(f"WY{wy}: no chips read, nothing saved")
        continue
    chips = pd.concat(frames, ignore_index=True)
    chips.to_parquet(out_file, index=False)
    print(f"Saved {len(chips):,} pixel rows to {out_file.name}")