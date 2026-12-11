"""
03c_importance.py
Permutation importance of rf_full: shuffle a predictor (or whole group) in held-out data, measure RMSE increase.
Held-out = 5-fold GroupKFold by station -> skill at unseen locations.
Groups (radar/terrain/climate) also shuffled jointly: correlated predictors hide each other when
shuffled alone (Strobl et al., 2008).
Out: data/processed/importance_features.csv, importance_groups.csv (mean + std over folds, cm)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold
import config as c
from model_utils import make_rf

c.make_dirs()
n_repeats = 10   # shuffles per predictor per fold
groups = {"radar": c.radar_feats, "terrain": c.terrain_feats, "climate": c.climate_feats}


def perm_gain(model, x, y, cols, rng):
    """Mean RMSE increase (cm) when cols shuffled together (same row order for all).
    in: fitted model, held-out x, y, col list, rng. out: float"""
    base = root_mean_squared_error(y, model.predict(x))
    xp = x.copy()   # 1 copy; shuffled cols overwritten each repeat
    gains = []
    for _ in range(n_repeats):
        xp[cols] = x[cols].values[rng.permutation(len(x))]
        gains.append(root_mean_squared_error(y, model.predict(xp)) - base)
    return np.mean(gains)


df = pd.read_csv(c.processed / "model_table.csv")
x, y = df[c.features], df["depth_cm"]
rng = np.random.default_rng(42)

rows = []
for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(x, y, groups=df["id"]), start=1):
    model = make_rf().fit(x.iloc[tr], y.iloc[tr])
    x_te, y_te = x.iloc[te], y.iloc[te]
    tests = [("feature", f, [f]) for f in c.features] + [("group", g, cols) for g, cols in groups.items()]
    rows += [{"kind": kind, "name": name, "gain": perm_gain(model, x_te, y_te, cols, rng)}
             for kind, name, cols in tests]   # order matters: same rng sequence as before
    print(f"  fold {fold} done")

res = pd.DataFrame(rows)
summary = {k: (res[res["kind"] == k].groupby("name")["gain"].agg(["mean", "std"])
               .sort_values("mean", ascending=False).rename_axis(k))
           for k in ["feature", "group"]}   # std over folds = ranking stability

print("\nPermutation importance by group (RMSE increase, cm):")
print(summary["group"].round(2).to_string())
print("\nPermutation importance by predictor (RMSE increase, cm):")
print(summary["feature"].round(2).to_string())
summary["feature"].round(3).to_csv(c.processed / "importance_features.csv")
summary["group"].round(3).to_csv(c.processed / "importance_groups.csv")