"""Chronological scoring. Each model is fitted once per evaluation year."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import BUSY, WINTER, YEARS, table
from .models import (
    BOOST,
    LAST,
    LOG,
    M1,
    M2,
    M3,
    NO_WEATHER,
    RAW,
    STATIC,
    YESTERDAY,
    autoregressions,
    boosted,
    configs,
    predict_ols,
)


@dataclass
class Fold:
    train: pd.DataFrame
    test: pd.DataFrame
    scales: pd.Series


def split(data, year):
    y = int(year[:4])
    train = data[data.date < f"{y}-07-01"]
    test = data[data.date.between(f"{y}-07-01", f"{y + 1}-06-30")]
    scales = (train.tows - train.tow_lag7).abs().groupby(train.borough).mean()
    assert scales.gt(0).all() and len(test) == test.date.nunique() * len(scales)
    return Fold(train, test, scales)


def score(fold, pred):
    test = fold.test
    assert pred.index.equals(test.index) and np.isfinite(pred).all()
    err = (test.tows - pred.clip(lower=0)).abs()
    scaled = err / test.borough.map(fold.scales)
    winter = test.month.isin(WINTER)
    return {
        "MASE": scaled.mean(),
        "winter": scaled[winter].mean(),
        "other": scaled[~winter].mean(),
        "MAE": err.mean(),
        "RMSE": np.sqrt((err**2).mean()),
        "negative_pct": 100 * (pred < 0).mean(),
    }


def base_predictions(fold):
    tr, te = fold.train, fold.test
    model, static = predict_ols(M3, tr, te)
    predictions = {LAST: te.tow_lag7, YESTERDAY: te.tow_lag1, STATIC: static}
    residuals = {STATIC: tr[["date", "borough"]].assign(resid=model.resid)}
    for name in (RAW, LOG):
        predictions[name], residuals[name] = autoregressions(tr, te, name)
    return predictions, residuals, model


@threadpool_limits.wrap(limits=1)
def select(data):
    """Include the original extension's benchmarks in the earlier-year ranking."""
    rows = {}
    for year in YEARS[:-1]:
        fold = split(data, year)
        tr, te = fold.train, fold.test
        predictions, _, _ = base_predictions(fold)
        predictions["Past 7 days mean"] = te.tow_mean7
        _, predictions["Pooled lag OLS"] = predict_ols(
            M3 + " + log_lag1 + log_lag7 + log_city_lag1",
            tr.dropna(subset=["tow_lag7"]),
            te,
        )
        for cfg in configs:
            predictions[cfg["name"]] = boosted(cfg, tr, te, fold.scales)
        rows[year] = {k: score(fold, p)["MASE"] for k, p in predictions.items()}
    ranking = pd.DataFrame(rows)
    ranking["mean"] = ranking.mean(axis=1)
    ranking = table("validation", ranking.sort_values("mean"))
    winner = ranking.index[0]
    if winner not in [cfg["name"] for cfg in configs]:
        raise ValueError(
            f"{winner} won validation. Review the report before running the boosting comparison."
        )
    return ranking, next(cfg for cfg in configs if cfg["name"] == winner)


@threadpool_limits.wrap(limits=1)
def evaluate(data, ranking, winner):
    fold = split(data, YEARS[-1])
    tr, te = fold.train, fold.test
    forecasts, residuals, model = base_predictions(fold)
    ladder = []
    for name, formula in [("M1", M1), ("M2", M2), ("M3", M3)]:
        fit, p = (
            (model, forecasts[STATIC]) if name == "M3" else predict_ols(formula, tr, te)
        )
        ladder.append(dict(model=name, training_R2=fit.rsquared, **score(fold, p)))
    forecasts[BOOST] = boosted(winner, tr, te, fold.scales)
    forecasts[NO_WEATHER] = boosted(winner, tr, te, fold.scales, without_weather=True)
    scores = table(
        "A6_accuracy", pd.DataFrame({k: score(fold, p) for k, p in forecasts.items()}).T
    )
    rolling = (
        ranking.rename(index={winner["name"]: BOOST})
        .loc[scores.index.drop(NO_WEATHER), YEARS[:-1]]
        .copy()
    )
    rolling[YEARS[-1]] = scores.MASE
    table("A7_rolling", rolling)
    predictions = pd.DataFrame(forecasts).clip(lower=0)
    table("predictions", te[["date", "borough", "tows"]].join(predictions))
    return (
        fold,
        model,
        table("model_ladder", pd.DataFrame(ladder).set_index("model")),
        scores,
        rolling,
        predictions,
        residuals,
    )


def alerts(data, fold, predictions, scores):
    actual = data.groupby("date").tows.sum()
    city = predictions.groupby(fold.test.date).sum()
    busy = actual.ge(BUSY).loc[city.index]
    starts = busy & actual.shift().rolling(3).max().lt(BUSY).loc[city.index]
    flags = city.ge(BUSY)
    counts = pd.DataFrame(
        {
            "alerts": flags.sum(),
            "caught": flags.loc[busy].sum(),
            "false_alarms": flags.loc[~busy].sum(),
            "starts": flags.loc[starts].sum(),
        }
    )
    city["observed"] = actual
    city["start"] = starts
    table("city_day", city)
    print(
        f"{busy.sum()} busy days, {starts.sum()} starts, {city.observed.sum():,} tows, {city.loc[busy, 'observed'].sum() / city.observed.sum():.1%} on busy days."
    )
    main = scores.join(counts).loc[
        [YESTERDAY, STATIC, RAW, LOG, BOOST], ["MASE", "MAE", "caught", "false_alarms"]
    ]
    return table("2_forecasts", main), table("A8_alerts", counts)


def gains(fold, predictions):
    test, scales = fold.test, fold.scales
    errors = (
        predictions.sub(test.tows, axis=0).abs().div(test.borough.map(scales), axis=0)
    )
    by_area = table("borough_MASE", errors.groupby(test.borough).mean())
    print(
        "Boroughs beating yesterday",
        by_area.lt(by_area[YESTERDAY], axis=0).sum().to_dict(),
    )
    high = test.tows >= 50
    print(
        "Median on 50+ days",
        test.loc[high, "tows"].median(),
        predictions.loc[high, LOG].median(),
    )
    daily = errors.groupby(test.date).mean()
    winner_name = BOOST
    selected_loss = daily[BOOST]
    rng = np.random.default_rng(20261123)
    N = len(selected_loss)
    B = 1200
    block = 14
    starts = rng.integers(0, N, size=(B, int(np.ceil(N / block))))
    ix = (starts[:, :, None] + np.arange(block)[None, None, :]) % N
    ix = ix.reshape(B, -1)[:, :N]
    comparisons = []
    for baseline in [YESTERDAY, LAST, STATIC]:
        bl = daily[baseline].to_numpy()
        sl = selected_loss.to_numpy()
        gain = 100 * (1 - sl.mean() / bl.mean())
        draws = 100 * (1 - sl[ix].mean(axis=1) / bl[ix].mean(axis=1))
        low, high = np.quantile(draws, [0.025, 0.975])
        comparisons.append(
            {
                "selected_model": winner_name,
                "baseline": baseline,
                "mase_reduction_pct": gain,
                "block14_low_pct": low,
                "block14_high_pct": high,
            }
        )
    comparisons = pd.DataFrame(comparisons)

    return table("bootstrap", comparisons.set_index("baseline"))
