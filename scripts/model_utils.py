"""
model_utils.py
Shared model settings + scoring for the 03 scripts (helper module, not run directly).
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import config as c

rf_settings = {
    "n_estimators": 500,     # trees
    "min_samples_leaf": 5,   # >= 5 obs per leaf, limits overfitting
    "random_state": 42,      # reproducible
    "n_jobs": -1,            # all cores
}


def make_rf():
    """RF regressor w/ shared settings. out: unfitted RandomForestRegressor"""
    return RandomForestRegressor(**rf_settings)


def make_rfc():
    """RF classifier w/ same settings as regressor. out: unfitted RandomForestClassifier"""
    return RandomForestClassifier(**rf_settings)


def get_models():
    """The 4 regression models. out: {name: (unfitted model, feature list)}"""
    return {
        "elev_lr": (LinearRegression(), ["elev"]),
        "mlr": (LinearRegression(), c.features),
        "rf_noradar": (make_rf(), c.terrain_feats + c.climate_feats),
        "rf_full": (make_rf(), c.features),
    }


def score(obs, pred):
    """Error metrics. in: observed, predicted (cm). out: {rmse, mae, bias, r2} (cm except r2)"""
    return {
        "rmse": np.sqrt(mean_squared_error(obs, pred)),
        "mae": mean_absolute_error(obs, pred),
        "bias": np.mean(pred - obs),   # + overpredicts, - underpredicts
        "r2": r2_score(obs, pred),
    }