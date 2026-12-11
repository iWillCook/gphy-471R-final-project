"""
03b_validation.py
More checks on 03a:
  1. Radar effect per station (rf_noradar vs rf_full RMSE, Wilcoxon signed-rank) + per WY
  2. Leave-one-year-out: predict an unseen winter
  3. Leave-the-Cottonwoods-out: train on other stations, predict the 4 Cottonwood stations
  4. Error vs canopy + slope (Spearman, 1 value per station)
In:  data/processed/model_table.csv, cv_predictions.csv (03a)
Out: data/processed/radar_by_station.csv, radar_by_year.csv, loyo_metrics.csv, cw_holdout_metrics.csv
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
import config as c
from model_utils import get_models, score

c.make_dirs()


def rmse_by(df, group, cols):
    """RMSE per group. in: preds df, group col (id/wy), pred cols. out: df, 1 row per group"""
    sq = df[cols].sub(df["depth_cm"], axis=0) ** 2
    return np.sqrt(sq.groupby(df[group]).mean())


def radar_gain(t):
    """Add gain col (+ = radar helped). in/out: df w/ rf_noradar, rf_full"""
    return t.assign(gain=t["rf_noradar"] - t["rf_full"])


df = pd.read_csv(c.processed / "model_table.csv", parse_dates=["date"])
preds = pd.read_csv(c.processed / "cv_predictions.csv", parse_dates=["date"])
preds["wy"] = preds["date"].dt.year + (preds["date"].dt.month >= 10)
y = df["depth_cm"]
models = get_models()
pair = ["rf_noradar", "rf_full"]

# ---------------- 1. Radar effect ----------------
by_station = radar_gain(rmse_by(preds, "id", pair))
p = wilcoxon(by_station["gain"]).pvalue
print(f"Radar helped at {(by_station['gain'] > 0).sum()} of {len(by_station)} stations "
      f"(median gain {by_station['gain'].median():+.2f} cm; Wilcoxon p = {p:.3f})")

by_year = radar_gain(rmse_by(preds, "wy", pair))
by_year["mean_depth"] = preds.groupby("wy")["depth_cm"].mean()
print("\nRadar effect by water year (RMSE, cm):")
print(by_year.round(2).to_string())

by_station.round(3).to_csv(c.processed / "radar_by_station.csv")
by_year.round(3).to_csv(c.processed / "radar_by_year.csv")

# ---------------- 2. Leave-one-year-out ----------------
loyo = pd.DataFrame([
    {"model": name, **score(y, cross_val_predict(model, df[cols], y, groups=df["wy"], cv=LeaveOneGroupOut()))}
    for name, (model, cols) in models.items()
])
print("\nLeave-one-year-out (cm):")
print(loyo.round(2).to_string(index=False))
loyo.round(3).to_csv(c.processed / "loyo_metrics.csv", index=False)

# ---------------- 3. Cottonwood hold-out ----------------
is_cw = df["id"].isin(c.cw_stations)
train, test = df[~is_cw], df[is_cw]
print(f"\nCottonwood hold-out: train on {train['id'].nunique()} stations, "
      f"predict {test['id'].nunique()} Cottonwood stations ({len(test)} obs)")
cw = pd.DataFrame([
    {"model": name, **score(test["depth_cm"], model.fit(train[cols], train["depth_cm"]).predict(test[cols]))}
    for name, (model, cols) in models.items()
])
print(cw.round(2).to_string(index=False))
cw.round(3).to_csv(c.processed / "cw_holdout_metrics.csv", index=False)

# ---------------- 4. Error vs terrain ----------------
station = ((preds["rf_full"] - preds["depth_cm"]).abs().groupby(preds["id"]).mean().to_frame("mae")
           .join(df.groupby("id")[["canopy", "slope"]].first()))
print(f"\nStation error vs terrain (Spearman, n = {len(station)} stations):")
for col in ["canopy", "slope"]:
    rho, p = spearmanr(station[col], station["mae"])
    print(f"  MAE vs {col}: rho = {rho:+.2f}, p = {p:.3f}")