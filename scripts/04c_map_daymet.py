"""
04c_map_daymet.py
Daymet V4 R1 daily prcp, tmax, tmin for every 1 km Daymet cell over the Cottonwoods (+1.5 km buffer),
Oct 1 of map WY to last map date.
ORNL THREDDS grid-subset server shut down Aug 2025 -> same single-pixel API as 01f, 1 call per cell;
points laid out on Daymet's own 1 km LCC grid so each lands in a different cell.
Out: data/raw/daymet/daymet_grid_wy{map_wy}.csv (cell, date, prcp, tmax, tmin, x, y, lon, lat)
"""

import io
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from shapely import contains_xy
import config as c

daymet_crs = ("+proj=lcc +lat_0=42.5 +lon_0=-100 +lat_1=25 +lat_2=60 "
              "+x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs")   # Daymet LCC (m)
out_path = c.daymet_dir / f"daymet_grid_wy{c.map_wy}.csv"


def cell_points(buf_m=1500):
    """1 point per Daymet cell over cw_area + buffer. in: buffer (m). out: df cell, x, y, lon, lat"""
    shape = gpd.read_file(c.study_gpkg, layer="cw_area").to_crs(daymet_crs).union_all().buffer(buf_m)
    w, s, e, n = shape.bounds
    # Daymet cell centres: x = ...250/...750, y = ...500
    xx, yy = np.meshgrid(np.arange(np.floor(w / 1000) * 1000 - 250, e + 1000, 1000),
                         np.arange(np.floor(s / 1000) * 1000 + 500, n + 1000, 1000))
    pts = pd.DataFrame({"x": xx.ravel(), "y": yy.ravel()})
    pts = pts[contains_xy(shape, pts["x"], pts["y"])].copy()
    pts["lon"], pts["lat"] = (Transformer.from_crs(daymet_crs, c.geo, always_xy=True)
                              .transform(pts["x"].values, pts["y"].values))
    pts.insert(0, "cell", pts["x"].astype(int).astype(str) + "_" + pts["y"].astype(int).astype(str))
    return pts


def get_cell(row, start, end):
    """Daily Daymet for 1 cell (3 tries). in: cell_points row, start/end dates.
    out: df cell, date, prcp, tmax, tmin"""
    params = {"lat": round(row.lat, 5), "lon": round(row.lon, 5),
              "vars": ",".join(c.daymet_vars), "start": str(start), "end": str(end)}
    for attempt in range(3):
        try:
            r = requests.get(c.daymet_url, params=params, timeout=120)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(5)
    df = pd.read_csv(io.StringIO(r.text[r.text.index("year,yday"):]))   # skip metadata lines
    df.columns = [col.split(" ")[0] for col in df.columns]            # "prcp (mm/day)" -> "prcp"
    df["date"] = pd.to_datetime(df["year"] * 1000 + df["yday"], format="%Y%j")
    df["cell"] = row.cell
    return df[["cell", "date"] + c.daymet_vars]


def main():
    c.make_dirs()
    start = c.windows(c.map_wy)["snow_free"][0]   # Oct 1
    end = max(c.map_dates)                        # last map date
    pts = cell_points()
    print(f"{len(pts)} Daymet cells")

    with ThreadPoolExecutor(4) as pool:   # 4 at a time, polite to server
        parts = list(pool.map(lambda r: get_cell(r, start, end), pts.itertuples(index=False)))

    out = pd.concat(parts).merge(pts, on="cell")
    out.to_csv(out_path, index=False)
    print(out.groupby("cell").size().describe())


if __name__ == "__main__":
    main()