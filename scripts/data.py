"""Verify the supplied panel and construct all history once."""

import numpy as np
import pandas as pd

from . import ROOT, TABLES, table


def prepare():
    data = (
        pd.read_csv(ROOT / "data/processed/tow_risk_clean.csv", parse_dates=["date"])
        .sort_values(["date", "borough"])
        .reset_index(drop=True)
    )
    expected_dates = pd.date_range("2021-01-01", "2026-06-30")
    boroughs = sorted(data.borough.unique())
    assert data.shape == (34119, 12)
    assert len(boroughs) == 17
    assert not data.isna().any().any()
    assert not data.duplicated(["date", "borough"]).any()
    assert (data.groupby("date").size() == 17).all()
    assert pd.DatetimeIndex(data.date.unique()).equals(expected_dates)
    assert (data.groupby("borough").size() == len(expected_dates)).all()
    assert data.tows.ge(0).all() and np.allclose(data.tows, np.round(data.tows))
    assert data.snow_7c.between(0, 30).all()
    assert (data.dow == data.date.dt.dayofweek).all()
    assert (data.month == data.date.dt.month).all()
    assert (
        data.moving_day
        == ((data.date.dt.month == 7) & (data.date.dt.day == 1)).astype(int)
    ).all()
    assert np.allclose(
        data.trend, (data.date - pd.Timestamp("2021-01-01")).dt.days / 365.25
    )
    weather_cols = ["snow_7c", "snow_8_14", "snow_1", "rain_1", "temp_7"]
    assert (data.groupby("date")[weather_cols].nunique() == 1).all().all()
    yearly = (
        data.groupby(data.date.dt.year)
        .tows.agg(["sum", "size"])
        .rename(columns={"sum": "tows", "size": "borough_days"})
    )
    parts = []
    for year in range(2020, 2027):
        w = pd.read_csv(ROOT / f"montreal_weather_{year}.csv", encoding="utf-8-sig")
        w = w.rename(
            columns={
                "Date/Time": "date",
                "Total Snow (cm)": "snow",
                "Total Rain (mm)": "rain",
                "Mean Temp (°C)": "temp",
            }
        )
        w["date"] = pd.to_datetime(w["date"])
        parts.append(w.loc[w.date.dt.year.eq(year), ["date", "snow", "rain", "temp"]])
    weather = pd.concat(parts).set_index("date").sort_index()
    assert not weather.index.duplicated().any()
    weather = weather.reindex(pd.date_range("2020-01-01", "2026-06-30"))
    for c in ["snow", "rain", "temp"]:
        weather[c] = pd.to_numeric(weather[c], errors="coerce")
    missing_weather = weather.isna().sum().to_dict()
    weather[["snow", "rain"]] = weather[["snow", "rain"]].fillna(0)
    rebuilt = pd.DataFrame(index=weather.index)
    rebuilt["snow_7c"] = weather.snow.shift(1).rolling(7).sum().clip(upper=30)
    rebuilt["snow_8_14"] = weather.snow.shift(8).rolling(7).sum()
    rebuilt["snow_1"] = weather.snow.shift(1)
    rebuilt["rain_1"] = weather.rain.shift(1)
    rebuilt["temp_7"] = (
        weather.temp.interpolate(method="time", limit_direction="both")
        .shift(1)
        .rolling(7)
        .mean()
    )
    daily = data.drop_duplicates("date").set_index("date")
    assert np.allclose(daily[weather_cols], rebuilt.loc[daily.index, weather_cols])
    temp_past = weather.temp.ffill().shift(1).rolling(7).mean()
    assert temp_past.loc[daily.index].notna().all()
    changed = pd.Series(
        ~np.isclose(daily.temp_7, temp_past.loc[daily.index]), index=daily.index
    )
    temp_audit = pd.DataFrame(
        {
            "temp_7_supplied": daily.temp_7,
            "temp_7_past_only": temp_past.loc[daily.index],
        }
    )
    temp_audit["changed"] = changed

    data["temp_7"] = data.date.map(temp_past)
    # Recreate the original CSV handoff precision for tree splits.

    TABLES.mkdir(exist_ok=True)
    handoff = TABLES / "model_input.csv"
    data.to_csv(handoff, index=False, encoding="utf-8-sig")
    data = pd.read_csv(handoff, parse_dates=["date"])
    data["snow_7"] = data.date.map(weather.snow.shift(1).rolling(7).sum())
    data["snow_today"] = data.date.map(weather.snow)  # exploration only
    data["log_tows"] = np.log1p(data.tows)
    table("temperature_audit", temp_audit)
    table("A2_annual_counts", yearly)
    print(f"{len(data):,} borough-days, {len(boroughs)} boroughs, {len(daily):,} days.")
    print("Missing observations before repair", missing_weather)
    print(
        "Temperature changes by year",
        changed.groupby(changed.index.year).sum().to_dict(),
    )
    return data, yearly


def add_history(data):
    """No target-day counts enter the predictor sets."""
    data = data.copy()
    boroughs = sorted(data.borough.unique())
    g = data.groupby("borough", sort=False)
    for lag in [1, 2, 3, 7, 14]:
        data[f"tow_lag{lag}"] = g.tows.shift(lag)
    for window in [3, 7, 14]:
        data[f"tow_mean{window}"] = g.tows.transform(
            lambda s, window=window: s.shift(1).rolling(window).mean()
        )
    data["tow_max7"] = g.tows.transform(lambda s: s.shift(1).rolling(7).max())
    data["tow_change1"] = data.tow_lag1 - data.tow_lag2
    data["log_lag1"] = np.log1p(data.tow_lag1)
    data["log_lag7"] = np.log1p(data.tow_lag7)
    daily = (
        data.groupby("date")
        .agg(city_tows=("tows", "sum"), snow_1=("snow_1", "first"))
        .sort_index()
    )
    for lag in [1, 2, 7]:
        daily[f"city_lag{lag}"] = daily.city_tows.shift(lag)
    for window in [3, 7]:
        daily[f"city_mean{window}"] = daily.city_tows.shift(1).rolling(window).mean()
    daily["snow_2_3"] = daily.snow_1.shift(1).rolling(2).sum()
    daily["snow_4_7"] = daily.snow_1.shift(3).rolling(4).sum()
    daily["snow_7_uncapped"] = daily.snow_1.rolling(7).sum()
    age = []
    last = None
    for date, snow in daily.snow_1.items():
        if snow >= 5:
            last = date
        age.append(30 if last is None else min((date - last).days, 30))
    daily["days_since_snow5"] = age
    new_daily = [c for c in daily if c not in ["city_tows", "snow_1"]]
    data = data.merge(
        daily[new_daily],
        left_on="date",
        right_index=True,
        how="left",
        validate="many_to_one",
    )
    data["other_boroughs_lag1"] = data.city_lag1 - data.tow_lag1
    data["log_city_lag1"] = np.log1p(data.city_lag1)
    data["borough_id"] = data.borough.map(
        {b: i for i, b in enumerate(boroughs)}
    ).astype(int)
    data["day_of_year"] = data.date.dt.dayofyear

    data["log_lag2"] = np.log1p(data.tow_lag2)
    return data


calendar_features = ["borough_id", "dow", "month", "trend", "moving_day", "day_of_year"]
weather_features = [
    "snow_7c",
    "snow_8_14",
    "snow_1",
    "rain_1",
    "temp_7",
    "snow_2_3",
    "snow_4_7",
    "snow_7_uncapped",
    "days_since_snow5",
]
own_features = (
    [f"tow_lag{k}" for k in [1, 2, 3, 7, 14]]
    + [f"tow_mean{k}" for k in [3, 7, 14]]
    + ["tow_max7", "tow_change1"]
)
city_features = [
    "city_lag1",
    "city_lag2",
    "city_lag7",
    "city_mean3",
    "city_mean7",
    "other_boroughs_lag1",
]
feature_sets = {
    "weather": calendar_features + weather_features,
    "own_lags": calendar_features + weather_features + own_features,
    "city_lags": calendar_features + weather_features + own_features + city_features,
}
all_features = feature_sets["city_lags"]
