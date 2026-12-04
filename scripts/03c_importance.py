"""
03c_importance.py
Which predictors does the random forest rely on?  Permutation importance:
shuffle one predictor (or a whole group) in held-out data and measure how
much the error grows. A big increase = the model depends on that predictor.

Computed on held-out stations (5-fold, grouped by station) so it reflects
skill at unseen locations. Groups (radar / terrain / climate) are shuffled
together because predictors within a group are correlated, and shuffling
one at a time can hide a group's importance (Strobl et al., 2008).

Outputs: data/processed/importance_features.csv
         data/processed/importance_groups.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold
import config as c
from model_utils import make_rf

c.make_dirs()
n_repeats = 10   # shuffles per predictor per fold


def rmse(model, X, y):
    """RMSE of a fitted model on X, y (cm)."""
    return np.sqrt(mean_squared_error(y, model.predict(X)))


def permutation_gain(model, X, y, cols, rng):
    """Mean increase in RMSE (cm) when the columns in `cols` are shuffled together.

    model: fitted model;  X, y: held-out data;  cols: one or more column names
    """
    base = rmse(model, X, y)
    gains = []
    for _ in range(n_repeats):
        Xp = X.copy()
        order = rng.permutation(len(X))
        Xp[cols] = X[cols].values[order]   # same shuffle for every column in the group
        gains.append(rmse(model, Xp, y) - base)
    return np.mean(gains)


df = pd.read_csv(c.processed / "model_table.csv")
X, y = df[c.features], df["depth_cm"]
groups = {"radar": c.radar_feats, "terrain": c.terrain_feats, "climate": c.climate_feats}
rng = np.random.default_rng(42)

feat_rows, group_rows = [], []
for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups=df["id"]), start=1):
    model = make_rf().fit(X.iloc[tr], y.iloc[tr])
    X_te, y_te = X.iloc[te], y.iloc[te]
    for f in c.features:
        feat_rows.append({"fold": fold, "feature": f,
                          "gain": permutation_gain(model, X_te, y_te, [f], rng)})
    for g, cols in groups.items():
        group_rows.append({"fold": fold, "group": g,
                           "gain": permutation_gain(model, X_te, y_te, cols, rng)})
    print(f"  fold {fold} done")

# Average over folds (std shows how stable the ranking is)
feat = (pd.DataFrame(feat_rows).groupby("feature")["gain"]
        .agg(["mean", "std"]).sort_values("mean", ascending=False))
grp = (pd.DataFrame(group_rows).groupby("group")["gain"]
       .agg(["mean", "std"]).sort_values("mean", ascending=False))

print("\nPermutation importance by group (RMSE increase, cm):")
print(grp.round(2).to_string())
print("\nPermutation importance by predictor (RMSE increase, cm):")
print(feat.round(2).to_string())

feat.round(3).to_csv(c.processed / "importance_features.csv")
grp.round(3).to_csv(c.processed / "importance_groups.csv")