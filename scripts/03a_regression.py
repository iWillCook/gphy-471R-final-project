"""
03a_regression.py
Leave-one-station-out CV: each station predicted by models trained only on the other stations.
Models (model_utils.py): elev_lr (elev only), mlr (all feats), rf_noradar (terrain + climate), rf_full (all, main).
Out: data/processed/cv_predictions.csv (out-of-station preds, every model)
     data/processed/cv_metrics.csv     (RMSE, MAE, bias, R2 per model)
     models/rf_depth.joblib, models/mlr_depth.joblib (fit on all stations, for maps)
"""

import joblib
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
import config as c
from model_utils import get_models, score

c.make_dirs()

# ---------------- Data ----------------
df = pd.read_csv(c.processed / "model_table.csv", parse_dates=["date"])
y, groups = df["depth_cm"], df["id"]   # groups: leave out 1 station at a time
print(f"{len(df)} observations from {groups.nunique()} stations")
models = get_models()

# ---------------- LOSO CV ----------------
preds = df[["id", "name", "date", "depth_cm"]].copy()
results = []
for name, (model, cols) in models.items():
    preds[name] = cross_val_predict(model, df[cols], y, groups=groups, cv=LeaveOneGroupOut())
    results.append({"model": name, "n_features": len(cols), **score(y, preds[name])})
    print(f"  {name} done")

metrics = pd.DataFrame(results)
print("\nLeave-one-station-out results (cm):")
print(metrics.round(2).to_string(index=False))
rmse = metrics.set_index("model")["rmse"]
print(f"\nRadar effect: RMSE {rmse['rf_noradar']:.1f} -> {rmse['rf_full']:.1f} cm "
      f"({rmse['rf_noradar'] - rmse['rf_full']:+.1f} cm)")

preds.round({k: 2 for k in ["depth_cm"] + list(models)}).to_csv(c.processed / "cv_predictions.csv", index=False)
metrics.round(3).to_csv(c.processed / "cv_metrics.csv", index=False)

# ---------------- Final models for maps (all stations) ----------------
for name, file in [("rf_full", "rf_depth.joblib"), ("mlr", "mlr_depth.joblib")]:
    model, cols = models[name]
    joblib.dump({"model": model.fit(df[cols], y), "features": cols}, c.models_dir / file)
    print(f"Saved {name} to models/{file}")