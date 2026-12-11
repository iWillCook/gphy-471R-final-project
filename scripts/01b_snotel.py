"""
01b_snotel.py
Download daily SNOTEL depth, SWE + air temp for every station in the training region (metloom).
Out: data/raw/snotel/stations.csv, data/raw/snotel/daily.csv
"""

import datetime as dt
import geopandas as gpd
import pandas as pd
from metloom.pointdata import SnotelPointData
import config as c

c.make_dirs()

v = SnotelPointData.ALLOWED_VARIABLES
variables = [v.SNOWDEPTH, v.SWE, v.TEMPMAX, v.TEMPMIN, v.TEMPAVG]

# ---------------- Stations ----------------
region = gpd.read_file(c.study_gpkg, layer="region")
points = SnotelPointData.points_from_geometry(region, [v.SNOWDEPTH], snow_courses=False)
points = [p for p in points if p.id.endswith(":SNTL")]   # SNOTEL only, drop other networks

# metadata point: x = lon, y = lat, z = elev (ft)
stations = pd.DataFrame([
    {"id": p.id, "name": p.name, "lon": p.metadata.x, "lat": p.metadata.y, "elev_ft": p.metadata.z}
    for p in points
]).sort_values("elev_ft")
stations.to_csv(c.snotel_dir / "stations.csv", index=False)
print(stations.to_string(index=False))
print(f"{len(stations)} SNOTEL stations")

# ---------------- Daily data ----------------
start, end = (dt.datetime.combine(d, dt.time()) for d in c.date_span())
print(f"\nDownloading {start:%Y-%m-%d} to {end:%Y-%m-%d}")

frames = []
for p in points:
    try:
        df = p.get_daily_data(start, end, variables)
    except Exception as err:   # 1 bad station shouldn't stop the run
        print(f"  ! {p.name}: {err}")
        continue
    if df is None:
        print(f"  - {p.name}: no data")
        continue
    df = df.reset_index().drop(columns="geometry")
    n = df["SNOWDEPTH"].notna().sum() if "SNOWDEPTH" in df else 0
    print(f"  + {p.name}: {len(df)} days, {n} w/ depth")
    frames.append(df)

daily = pd.concat(frames, ignore_index=True).rename(columns={"site": "id"})

# UTC -> MST so each value lands on its local date
ts = pd.to_datetime(daily["datetime"])
if ts.dt.tz is not None:
    ts = ts.dt.tz_convert("Etc/GMT+7")
daily["date"] = ts.dt.date

daily.to_csv(c.snotel_dir / "daily.csv", index=False)
print(f"Saved {len(daily):,} station-days")