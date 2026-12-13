"""Shared explanatory ladder, borough autoregressions and boosting candidates."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import all_features, feature_sets, weather_features

CALENDAR = "C(dow) + C(month) + trend + moving_day"
WEATHER = "snow_7c + snow_8_14 + snow_1 + rain_1 + temp_7"
M1 = "log_tows ~ C(borough) + " + CALENDAR
M2 = M1 + " + " + WEATHER
M3 = M2 + " + C(borough):snow_7c"
RAW = "Raw autoregression"
LOG = "Log autoregression"
STATIC = "Weather and calendar (M3)"
YESTERDAY = "Yesterday"
LAST = "Last week"
BOOST = "Boosted correction"
NO_WEATHER = "Boosting without weather"
AR = {
    RAW: "tows ~ tow_lag1 + tow_lag2 + tow_lag7 + city_lag1",
    LOG: "log_tows ~ log_lag1 + log_lag2 + log_lag7 + log_city_lag1",
}


def predict_ols(formula, train, test):
    model = smf.ols(formula, data=train, missing="raise").fit()
    pred = model.predict(test)
    if formula.startswith("log_tows"):
        pred = np.expm1(pred)
    return model, pred


def autoregressions(train, test, name):
    result = pd.Series(index=test.index, dtype=float)
    residuals = []
    formula = AR[name] + " + " + WEATHER + " + " + CALENDAR
    for b, tr in train.dropna(subset=["tow_lag7"]).groupby("borough"):
        subset = test[test.borough == b]
        model, pred = predict_ols(formula, tr, subset)
        result.loc[subset.index] = pred
        residuals.append(tr[["date", "borough"]].assign(resid=model.resid))
    return result, pd.concat(residuals)


# Same complexity grid for count models and corrections to yesterday.
configs = []
for label, features, target in [
    ("weather", "weather", "count"),
    ("own_lags", "own_lags", "count"),
    ("city_lags", "city_lags", "count"),
    ("naive correction", "city_lags", "delta"),
]:
    for size, leaves, iters, minleaf in [
        ("small", 15, 180, 70),
        ("medium", 31, 260, 45),
    ]:
        configs.append(
            {
                "name": f"Boost {label} {size}",
                "features": features,
                "leaves": leaves,
                "iterations": iters,
                "min_leaf": minleaf,
                "target": target,
            }
        )


def boosted(config, training, evaluation, scales, without_weather=False):
    cols = feature_sets[config["features"]]
    if without_weather:
        cols = [c for c in cols if c not in weather_features]
    tr = training.dropna(subset=all_features)
    categorical = [c for c in ["borough_id", "dow", "month"] if c in cols]
    fit = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.07,
        max_iter=config["iterations"],
        max_leaf_nodes=config["leaves"],
        min_samples_leaf=config["min_leaf"],
        l2_regularization=1.0,
        categorical_features=categorical,
        early_stopping=False,
        random_state=20261123,
    )
    target = tr.tows - tr.tow_lag1 if config["target"] == "delta" else tr.tows
    weights = 1.0 / tr.borough.map(scales)
    fit.fit(tr[cols], target, sample_weight=weights)
    pred = fit.predict(evaluation[cols])
    if config["target"] == "delta":
        pred = pred + evaluation.tow_lag1.to_numpy()
    return pd.Series(pred, index=evaluation.index)
