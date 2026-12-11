"""
03d_classifier.py
RF classifier of depth terciles (shallow / moderate / deep), LOSO CV: confusion matrix, overall
accuracy, Cohen's kappa; no-radar version for comparison.
Out: data/processed/class_metrics.csv, class_confusion.csv (rows obs, cols pred), class_predictions.csv
     models/rf_class.joblib (full classifier + class cutoffs, for maps)
"""

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
import config as c
from model_utils import make_rfc

c.make_dirs()
labels = ["shallow", "moderate", "deep"]
df = pd.read_csv(c.processed / "model_table.csv", parse_dates=["date"])

# ---------------- Classes = depth terciles ----------------
cuts = df["depth_cm"].quantile([1 / 3, 2 / 3]).values
df["cls"] = pd.cut(df["depth_cm"], bins=[-1, *cuts, float("inf")], labels=labels)
print(f"Class limits: shallow <= {cuts[0]:.0f} cm < moderate <= {cuts[1]:.0f} cm < deep")
print(df["cls"].value_counts().reindex(labels).to_string())   # unequal: depths in whole inches -> ties at cuts

# ---------------- LOSO classification ----------------
models = {"rf_noradar": c.terrain_feats + c.climate_feats, "rf_full": c.features}
preds = df[["id", "name", "date", "depth_cm", "cls"]].copy()
for name, cols in models.items():
    preds[name] = cross_val_predict(make_rfc(), df[cols], df["cls"], groups=df["id"], cv=LeaveOneGroupOut())
metrics = pd.DataFrame([{"model": m, "overall_accuracy": accuracy_score(preds["cls"], preds[m]),
                         "kappa": cohen_kappa_score(preds["cls"], preds[m])} for m in models])
print("\nLeave-one-station-out classification:")
print(metrics.round(3).to_string(index=False))

cm = pd.DataFrame(confusion_matrix(preds["cls"], preds["rf_full"], labels=labels),
                  index=[f"obs_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
print("\nConfusion matrix, rf_full (rows = observed, columns = predicted):")
print(cm.to_string())
recall = pd.Series(cm.values.diagonal() / cm.sum(axis=1).values, index=labels)
print("\nShare of each observed class predicted correctly:")
print(recall.round(3).to_string())

metrics.round(3).to_csv(c.processed / "class_metrics.csv", index=False)
cm.to_csv(c.processed / "class_confusion.csv")
preds.to_csv(c.processed / "class_predictions.csv", index=False)

# ---------------- Final classifier for maps (all stations) ----------------
final = make_rfc().fit(df[c.features], df["cls"])
joblib.dump({"model": final, "features": c.features, "cuts_cm": cuts, "labels": labels},
            c.models_dir / "rf_class.joblib")
print("\nSaved final classifier to models/rf_class.joblib")