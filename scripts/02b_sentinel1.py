"""
02b_sentinel1.py
S1 pixel chips -> 1 radar obs per station per pass: mask bad px, 3x3 mean (linear), merge burst
overlaps, dB, VH/VV, change from snow-free ref on same track.
WY2017 drops out here: fall 2016 has too few passes for a ref (< min_ref).
Out: data/processed/s1_station.csv
"""

import numpy as np
import pandas as pd
import config as c

c.make_dirs()
min_pix = 5   # valid px needed of the 9 in the 3x3
min_ref = 2   # snow-free passes needed for a ref


def db(x):
    """Linear power -> dB. in: array/series. out: same"""
    return 10 * np.log10(x)


# ---------------- Load ----------------
chips = pd.concat([pd.read_parquet(c.s1_dir / f"chips_wy{wy}.parquet") for wy in c.wys],
                  ignore_index=True)
print(f"Loaded {len(chips):,} pixel rows")

# ---------------- Mask ----------------
# mask: 0 valid, 1 shadow, 2 layover, 3 both, 255 no data; backscatter must be > 0 for dB
bad = (chips["mask"] != 0) | ~(chips["vv"] > 0) | ~(chips["vh"] > 0)   # ~(x > 0) also catches NaN
chips.loc[bad, ["vv", "vh"]] = np.nan

# ---------------- 3x3 mean (linear) ----------------
win = chips[(chips["dr"].abs() <= 1) & (chips["dc"].abs() <= 1)]   # inner 3x3 of the 5x5
obs = win.groupby(["id", "granule", "time", "track", "orbit", "period", "wy"]).agg(
    vv=("vv", "mean"), vh=("vh", "mean"),
    n_pix=("vv", "count"),   # count skips NaN = valid px
).reset_index()
obs = obs[obs["n_pix"] >= min_pix]

# UTC -> MST date (asc passes ~01 UTC fall on previous local day); matches SNOTEL/Daymet
obs["date"] = (obs["time"] - pd.to_timedelta(7, unit="h")).dt.floor("D")

# ---------------- Merge burst overlaps (same station, track, day) ----------------
n0 = len(obs)
obs = obs.groupby(["id", "track", "date"]).agg(
    orbit=("orbit", "first"), period=("period", "first"), wy=("wy", "first"),
    vv=("vv", "mean"), vh=("vh", "mean"), n_pix=("n_pix", "sum"),
).reset_index()
print(f"Station passes: {n0:,} -> {len(obs):,} after merging burst overlaps")

obs["vv_db"] = db(obs["vv"])
obs["vh_db"] = db(obs["vh"])
obs["ratio_db"] = obs["vh_db"] - obs["vv_db"]

# ---------------- Snow-free ref (station + track + WY), mean in linear then dB ----------------
ref = (obs[obs["period"] == "snow_free"]
       .groupby(["id", "track", "wy"])
       .agg(ref_vv=("vv", "mean"), ref_vh=("vh", "mean"), n_ref=("vv", "count"))
       .reset_index())
ref = ref[ref["n_ref"] >= min_ref]
ref["ref_vv_db"] = db(ref["ref_vv"])
ref["ref_vh_db"] = db(ref["ref_vh"])
ref["ref_ratio_db"] = ref["ref_vh_db"] - ref["ref_vv_db"]

# ---------------- Change from ref (winter passes) ----------------
acc = obs[obs["period"] == "accum"].merge(
    ref[["id", "track", "wy", "n_ref", "ref_vv_db", "ref_vh_db", "ref_ratio_db"]],
    on=["id", "track", "wy"], how="inner")   # inner = drop passes w/o a ref
print(f"Winter passes: {(obs['period'] == 'accum').sum():,}, "
      f"w/o snow-free ref (dropped): {(obs['period'] == 'accum').sum() - len(acc)}")

acc["n_ref"] = acc["n_ref"].astype(int)
acc["dvv"] = acc["vv_db"] - acc["ref_vv_db"]            # dB
acc["dvh"] = acc["vh_db"] - acc["ref_vh_db"]
acc["dratio"] = acc["ratio_db"] - acc["ref_ratio_db"]

# ---------------- Save ----------------
feats = ["vv_db", "vh_db", "ratio_db", "dvv", "dvh", "dratio"]
out = c.processed / "s1_station.csv"
acc[["id", "date", "wy", "track", "orbit", "n_pix", "n_ref"] + feats].round(3).to_csv(out, index=False)
print(f"Saved {len(acc):,} station passes from {acc['id'].nunique()} stations to {out.name}")
print(acc[feats].describe().round(2))