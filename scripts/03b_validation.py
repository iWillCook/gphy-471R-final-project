"""
03b_validation.py
Check the regression results from 03a in more detail:
  1. Per-station comparison of rf_full vs rf_noradar with a Wilcoxon signed-rank
     test, plus a per-water-year breakdown.
  2. Leave-one-year-out: how well do the models predict a winter they never saw?
  3. Leave-the-Cottonwoods-out: train on all other stations, predict the
     Cottonwood stations.
  4. Does error grow with canopy cover or slope?  (Spearman, one value per station)

Inputs:  data/processed/model_table.csv, data/processed/cv_predictions.csv (from 03a)
Outputs: data/processed/radar_by_station.csv, radar_by_year.csv,
         loyo_metrics.csv, cw_holdout_metrics.csv
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
import config as c
from model_utils import get_models, score

c.make_dirs()


def rmse_by(df, group, cols):
    """RMSE of each prediction column within each group (station or year)."""
    return df.groupby(group).apply(
        lambda g: pd.Series({col: np.sqrt(((g[col] - g["depth_cm"]) ** 2).mean()) for col in cols}),
        include_groups=False,
    )


df = pd.read_csv(c.processed / "model_table.csv", parse_dates=["date"])
preds = pd.read_csv(c.processed / "cv_predictions.csv", parse_dates=["date"])
preds["wy"] = preds["date"].dt.year + (preds["date"].dt.month >= 10)
models = get_models()

# ---------------- 1. ----------------
pair = ["rf_noradar", "rf_full"]
by_station = rmse_by(preds, "id", pair)
by_station["gain"] = by_station["rf_noradar"] - by_station["rf_full"]   # + = radar helped
stat, p = wilcoxon(by_station["gain"])
n_better = (by_station["gain"] > 0).sum()
print(f"Radar helped at {n_better} of {len(by_station)} stations "
      f"(median gain {by_station['gain'].median():+.2f} cm; Wilcoxon p = {p:.3f})")

by_year = rmse_by(preds, "wy", pair)
by_year["gain"] = by_year["rf_noradar"] - by_year["rf_full"]
by_year["mean_depth"] = preds.groupby("wy")["depth_cm"].mean()
print("\nRadar effect by water year (RMSE, cm):")
print(by_year.round(2).to_string())

by_station.round(3).to_csv(c.processed / "radar_by_station.csv")
by_year.round(3).to_csv(c.processed / "radar_by_year.csv")

# ---------------- 2. ----------------
y = df["depth_cm"]
loyo = []
for name, (model, cols) in models.items():
    pred = cross_val_predict(model, df[cols], y, groups=df["wy"], cv=LeaveOneGroupOut())
    loyo.append({"model": name, **score(y, pred)})
loyo = pd.DataFrame(loyo)
print("\nLeave-one-year-out (cm):")
print(loyo.round(2).to_string(index=False))
loyo.round(3).to_csv(c.processed / "loyo_metrics.csv", index=False)

# ---------------- 3. ----------------
is_cw = df["id"].isin(c.cw_stations)
train, test = df[~is_cw], df[is_cw]
print(f"\nCottonwood hold-out: train on {train['id'].nunique()} stations, "
      f"predict {test['id'].nunique()} Cottonwood stations ({len(test)} obs)")
cw = []
for name, (model, cols) in models.items():
    model.fit(train[cols], train["depth_cm"])
    cw.append({"model": name, **score(test["depth_cm"], model.predict(test[cols]))})
cw = pd.DataFrame(cw)
print(cw.round(2).to_string(index=False))
cw.round(3).to_csv(c.processed / "cw_holdout_metrics.csv", index=False)

# ---------------- 4. ----------------
# One value per station (mean absolute error of rf_full vs the station's terrain)
preds["abs_err"] = (preds["rf_full"] - preds["depth_cm"]).abs()
station = preds.groupby("id")["abs_err"].mean().to_frame("mae")
station = station.join(df.groupby("id")[["canopy", "slope"]].first())
print("\nStation error vs terrain (Spearman, n = %d stations):" % len(station))
for col in ["canopy", "slope"]:
    rho, p = spearmanr(station[col], station["mae"])
    print(f"  MAE vs {col}: rho = {rho:+.2f}, p = {p:.3f}")