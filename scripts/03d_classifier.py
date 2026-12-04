"""
03d_classifier.py
Supervised classification of snow depth into three classes (terciles:
shallow / moderate / deep) with a random forest classifier, evaluated with
leave-one-station-out cross-validation: confusion matrix, overall accuracy,
and Cohen's kappa. A no-radar classifier is run too for comparison.

Outputs: data/processed/class_metrics.csv
         data/processed/class_confusion.csv   (rows = observed, columns = predicted)
         data/processed/class_predictions.csv
         models/rf_class.joblib               (full classifier + class thresholds, for mapping)
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
import config as c

c.make_dirs()
labels = ["shallow", "moderate", "deep"]


def make_rfc():
    """Random forest classifier with the same settings as the regressor."""
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                  random_state=42, n_jobs=-1)


df = pd.read_csv(c.processed / "model_table.csv", parse_dates=["date"])

# ---------------- Classes from depth terciles ----------------
# Each class holds one third of the observations
cuts = df["depth_cm"].quantile([1 / 3, 2 / 3]).values
df["cls"] = pd.cut(df["depth_cm"], bins=[-1, cuts[0], cuts[1], float("inf")], labels=labels)
print(f"Class limits: shallow <= {cuts[0]:.0f} cm < moderate <= {cuts[1]:.0f} cm < deep")
print(df["cls"].value_counts().reindex(labels).to_string())

# ---------------- Leave-one-station-out classification ----------------
models = {"rf_noradar": c.terrain_feats + c.climate_feats, "rf_full": c.features}
cv = LeaveOneGroupOut()
preds = df[["id", "name", "date", "depth_cm", "cls"]].copy()
rows = []
for name, cols in models.items():
    preds[name] = cross_val_predict(make_rfc(), df[cols], df["cls"], groups=df["id"], cv=cv)
    rows.append({"model": name,
                 "overall_accuracy": accuracy_score(preds["cls"], preds[name]),
                 "kappa": cohen_kappa_score(preds["cls"], preds[name])})
metrics = pd.DataFrame(rows)
print("\nLeave-one-station-out classification:")
print(metrics.round(3).to_string(index=False))

# Confusion matrix and per-class accuracy for the full model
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

# ---------------- Final classifier for mapping ----------------
final = make_rfc().fit(df[c.features], df["cls"])
joblib.dump({"model": final, "features": c.features, "cuts_cm": cuts, "labels": labels},
            c.models_dir / "rf_class.joblib")
print("\nSaved final classifier to models/rf_class.joblib")