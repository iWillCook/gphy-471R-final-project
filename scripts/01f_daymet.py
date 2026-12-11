"""
01f_daymet.py
Download Daymet V4 daily prcp, tmax, tmin (1 km cell) at each SNOTEL station (single-pixel API, no login).
Out: data/raw/daymet/daymet_stations.csv
"""

import io
import time
import numpy as np
import pandas as pd
import requests
import config as c

c.make_dirs()


def get_point(lat, lon, start, end):
    """Daily Daymet series for the 1 km cell holding a point.
    in: lat, lon (deg), start, end (date). out: df date, prcp (mm/day), tmax, tmin (°C), elev_m (cell elev)"""
    params = {"lat": lat, "lon": lon, "vars": ",".join(c.daymet_vars),
              "start": str(start), "end": str(end)}
    for attempt in range(3):   # 3 tries, 5 s apart
        try:
            r = requests.get(c.daymet_url, params=params, timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(5)

    # Response = metadata lines, csv from "year,yday"
    text = r.text
    header = text.find("year,yday")
    meta = text[:header].lower().splitlines()
    elev = next((float(l.split(":")[1].split()[0]) for l in meta if l.startswith("elevation")), np.nan)

    df = pd.read_csv(io.StringIO(text[header:]))
    df.columns = [col.split(" ")[0] for col in df.columns]   # "prcp (mm/day)" -> "prcp"
    df["date"] = pd.to_datetime(df["year"] * 1000 + df["yday"], format="%Y%j").dt.date
    df["elev_m"] = elev
    return df.drop(columns=["year", "yday"])


# ---------------- All stations ----------------
stations = pd.read_csv(c.snotel_dir / "stations.csv")
start, end = c.date_span()
print(f"Daymet for {len(stations)} stations, {start} to {end}")

frames = []
for st in stations.itertuples():
    try:
        df = get_point(st.lat, st.lon, start, end)
    except Exception as err:
        print(f"  ! {st.name}: {err}")
        continue
    df.insert(0, "id", st.id)
    frames.append(df)
    print(f"  + {st.name}: {len(df)} days, cell {df['elev_m'].iloc[0]:.0f} m vs station {st.elev_ft * 0.3048:.0f} m")
    time.sleep(0.5)

out = c.daymet_dir / "daymet_stations.csv"
daymet = pd.concat(frames, ignore_index=True)
daymet.to_csv(out, index=False)
print(f"Saved {len(daymet):,} station-days to {out}")