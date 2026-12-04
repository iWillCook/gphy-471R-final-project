"""
model_utils.py
Model settings and scoring shared by the 03 scripts - every script
builds and scores the models the same way.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import config as c


def make_rf():
    """Random forest settings shared by both RF models."""
    return RandomForestRegressor(
        n_estimators=500,       # number of trees
        min_samples_leaf=5,     # each leaf averages at least 5 observations (limits overfitting)
        random_state=42,        # same result every run
        n_jobs=-1,              # use all CPU cores
    )


def get_models():
    """The four regression models: name -> (model, feature list)."""
    return {
        "elev_lr": (LinearRegression(), ["elev"]),
        "mlr": (LinearRegression(), c.features),
        "rf_noradar": (make_rf(), c.terrain_feats + c.climate_feats),
        "rf_full": (make_rf(), c.features),
    }


def score(obs, pred):
    """Error metrics for a set of predictions (cm, except R2)."""
    return {
        "rmse": np.sqrt(mean_squared_error(obs, pred)),
        "mae": mean_absolute_error(obs, pred),
        "bias": np.mean(pred - obs),    # + = overpredicts, - = underpredicts
        "r2": r2_score(obs, pred),
    }