"""
02e_merge.py
Join radar, SNOTEL depth, Daymet + terrain -> 1 row per station per S1 pass; drop wet snow;
Spearman of each predictor vs depth.
Out: data/processed/model_table.csv
"""

import pandas as pd
from scipy.stats import spearmanr
import config as c

c.make_dirs()
wet_db = -2.0   # VV drop vs snow-free ref (dB) = wet snow (Lievens et al., 2022)

# ---------------- Load ----------------
s1 = pd.read_csv(c.processed / "s1_station.csv", parse_dates=["date"])
snotel = pd.read_csv(c.processed / "snotel_clean.csv", parse_dates=["date"])
daymet = pd.read_csv(c.processed / "daymet_features.csv", parse_dates=["date"])
terrain = pd.read_csv(c.processed / "terrain_stations.csv")

# ---------------- Radar + depth (same day, good depth only) ----------------
df = s1.merge(snotel.loc[snotel["good"], ["id", "date", "depth_cm", "swe_mm", "tmax_c", "tmin_c"]],
              on=["id", "date"])
print(f"Radar passes: {len(s1):,} -> {len(df):,} w/ good SNOTEL depth "
      f"({s1['id'].nunique()} -> {df['id'].nunique()} stations)")

# ---------------- Wet-snow filter ----------------
# 1. Temp at station, by pass time: desc (~06:30) wet if Tmin > 0 (no refreeze); asc (~18:30) wet if Tmax > 0
temp = df["tmin_c"].where(df["orbit"] == "desc", df["tmax_c"])
wet_temp = temp > 0              # NaN temp -> False (radar rule still applies)
# 2. Radar: wet snow absorbs signal -> VV drops below ref
wet_radar = df["dvv"] < wet_db
wet = wet_temp | wet_radar

print(f"\nWet-snow filter ({len(df):,} passes):")
print(f"  temperature rule: {wet_temp.sum():,}")
print(f"  radar rule:       {wet_radar.sum():,}")
print(f"  both:             {(wet_temp & wet_radar).sum():,}")
print(f"  removed (either): {wet.sum():,} ({wet.mean():.0%})")
print(f"  missing temperature (radar rule only): {temp.isna().sum()}")

rho_all = spearmanr(df["dratio"], df["depth_cm"])[0]   # before filter, for comparison
df = df[~wet]

# ---------------- Climate + terrain ----------------
df = (df.merge(daymet[["id", "date"] + c.climate_feats], on=["id", "date"], how="left")
        .merge(terrain[["id", "name"] + c.terrain_feats], on="id", how="left"))
missing = df[c.features].isna().any(axis=1)
print(f"\nRows w/ a missing predictor (dropped): {missing.sum()}")
df = df[~missing].reset_index(drop=True)

# ---------------- Spearman vs depth ----------------
rows = [(f, *spearmanr(df[f], df["depth_cm"])) for f in c.features]
corr = pd.DataFrame(rows, columns=["feature", "rho", "p"]).sort_values("rho", key=abs, ascending=False)
print("\nSpearman correlation with snow depth (dry passes):")
print(corr.round(3).to_string(index=False))
print(f"\ndratio vs depth: rho = {rho_all:.3f} all passes -> "
      f"{spearmanr(df['dratio'], df['depth_cm'])[0]:.3f} dry passes")

# ---------------- Save ----------------
cols = ["id", "name", "date", "wy", "track", "orbit", "depth_cm", "swe_mm"] + c.features
out = c.processed / "model_table.csv"
df[cols].round({k: 3 for k in ["depth_cm", "swe_mm"] + c.features}).to_csv(out, index=False)
print(f"\nSaved {len(df):,} rows from {df['id'].nunique()} stations to {out.name}")