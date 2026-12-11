"""
02a_snotel_clean.py
Clean raw SNOTEL: convert units, flag bad depths, keep stations w/ enough usable winters.
Out: data/processed/snotel_clean.csv
"""

import pandas as pd
import config as c

c.make_dirs()

# QC thresholds
max_depth = 600              # cm, above any Wasatch SNOTEL record
max_rise = 50                # cm/day; bigger rise w/o SWE gain = sensor spike
min_swe_rise = 10            # mm; real storms add >= this
dens_range = (0.04, 0.60)    # plausible density (g/cm3)
min_dens_depth = 15          # cm; density unreliable below this
min_frac = 0.8               # usable winter = good depth on >= 80% of Dec-Mar days


def f_to_c(f):
    """°F -> °C. in: series. out: series"""
    return (f - 32) * 5 / 9


# ---------------- Load + units ----------------
raw = pd.read_csv(c.snotel_dir / "daily.csv", parse_dates=["date"])
df = pd.DataFrame({
    "id": raw["id"], "date": raw["date"],
    "depth_cm": raw["SNOWDEPTH"] * 2.54,   # in -> cm
    "swe_mm": raw["SWE"] * 25.4,           # in -> mm
    "tmax_c": f_to_c(raw["MAX AIR TEMP"]),
    "tmin_c": f_to_c(raw["MIN AIR TEMP"]),
    "tavg_c": f_to_c(raw["AVG AIR TEMP"]),
}).sort_values(["id", "date"], ignore_index=True)
df["wy"] = df["date"].dt.year + (df["date"].dt.month >= 10)   # Oct-Dec -> next WY

# ---------------- Flags ----------------
# Later rules overwrite earlier: density > spike > range > missing
by_st = df.groupby("id")
rise = by_st["depth_cm"].diff()      # day-to-day change per station
swe_rise = by_st["swe_mm"].diff()
dens = df["swe_mm"] / (df["depth_cm"] * 10)   # mm / (cm*10) = g/cm3

df["flag"] = ""
df.loc[df["depth_cm"].isna(), "flag"] = "missing"
df.loc[(df["depth_cm"] < 0) | (df["depth_cm"] > max_depth), "flag"] = "range"
df.loc[(rise > max_rise) & (swe_rise < min_swe_rise), "flag"] = "spike"
df.loc[(df["depth_cm"] > min_dens_depth) &
       ((dens < dens_range[0]) | (dens > dens_range[1])), "flag"] = "density"
df["good"] = df["flag"] == ""
print("Flagged values:")
print(df["flag"].replace("", "ok").value_counts())

# ---------------- Stations w/ enough usable winters ----------------
accum = df[df["date"].dt.month.isin([12, 1, 2, 3])]
usable = (accum.groupby(["id", "wy"])["good"].mean() >= min_frac).groupby("id").sum()
keep = usable[usable >= c.min_winters].index
print(f"\nStations kept: {len(keep)}, dropped (< {c.min_winters} usable winters): "
      f"{sorted(set(df['id']) - set(keep))}")
df = df[df["id"].isin(keep)]

# ---------------- Save ----------------
out = c.processed / "snotel_clean.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df):,} station-days ({df['good'].sum():,} good) to {out.name}")