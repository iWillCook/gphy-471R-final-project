"""
04a_map_dates.py
Candidate S1 passes for the Cottonwood maps: WY passes w/ >= 3 of 4 Cottonwood stations dry
(model_table = dry passes only).
In: data/processed/model_table.csv
Out: printed table (date, track, orbit, n_dry, depth_cm) -> pick map_track + map_dates in config.
  Track 27 tried first (4/4 dry every date) but its IW3 bursts covered only ~49% of the area;
  final = track 100 (desc), dates 2022-12-17, 2023-01-22, 2023-03-11.
"""

import pandas as pd
import config as c

df = pd.read_csv(c.processed / "model_table.csv", parse_dates=["date"])
cw = df[(df["wy"] == c.map_wy) & df["id"].isin(c.cw_stations)]

passes = (cw.groupby(["date", "track", "orbit"])
            .agg(n_dry=("id", "nunique"), depth_cm=("depth_cm", "mean"))   # dry stations, their mean depth
            .reset_index()
            .query("n_dry >= 3"))
print(passes.to_string(index=False))