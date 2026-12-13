"""Descriptive citywide summaries and the February 2025 extrapolation check."""

import pandas as pd

from . import BUSY, table
from .models import M3, predict_ols


def explore(data):
    city = data.groupby("date").agg(
        tows=("tows", "sum"),
        **{k: (k, "first") for k in ["snow_today", "snow_1", "snow_7", "snow_8_14"]},
    )
    import numpy as np

    winter = city[city.index.month.isin([11, 12, 1, 2, 3, 4])]
    corr = (
        winter.drop(columns="tows")
        .corrwith(np.log1p(winter.tows))
        .rename("correlation")
    )
    busy = city.tows >= BUSY
    print(
        f"{busy.mean():.1%} of days account for {city.tows[busy].sum() / city.tows.sum():.1%} of tows."
    )
    bins = [-1, 0, 5, 10, 15, 20, 30, np.inf]
    labels = ["0", "0–5", "5–10", "10–15", "15–20", "20–30", "30+"]
    means = pd.DataFrame(
        {
            k: city.groupby(
                pd.cut(city[k], bins, labels=labels), observed=False
            ).tows.mean()
            for k in ["snow_today", "snow_7"]
        }
    )
    return city, table("snow_correlations", corr), table("A2_snow_bins", means)


def cap_check(data):
    train = data[data.date < "2024-07-01"]
    feb = data[data.date.between("2025-02-01", "2025-02-28")]
    actual = feb.groupby("date").tows.sum()
    rows = {}
    squared = M3.replace("snow_7c", "(snow_7 + I(snow_7 ** 2))")

    for name, formula in [("Capped at 30 cm", M3), ("Squared snow term", squared)]:
        # Reproduce the exploratory check before forecast clipping.
        _, pred = predict_ols(formula, train, feb)
        total = pred.groupby(feb.date).sum()
        rows[name] = {
            "actual_max": actual.max(),
            "predicted_max": total.max(),
            "MAE": (total - actual).abs().mean(),
        }
    return table("A3_cap", pd.DataFrame(rows).T)


def storm_days(data):
    # History uses zero on the first day after a snowfall of at least 5 cm.
    return table(
        "storm_days",
        data.groupby("date")
        .agg(tows=("tows", "sum"), day=("days_since_snow5", "first"))
        .assign(day=lambda x: x.day + 1)
        .groupby("day")
        .tows.agg(["mean", "size"])
        .head(8),
    )
