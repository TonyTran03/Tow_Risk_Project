"""Compare report table rows with exported data at the printed precision."""

import re
from pathlib import Path

import pandas as pd

from . import TABLES
from .models import WEATHER


def read(stem):
    return pd.read_csv(TABLES / f"{stem}.csv", index_col=0)


def report_tables():
    city = read("city_day")
    from . import BUSY

    total = (city.observed >= BUSY).sum()
    starts = city.start.sum()

    def ratios(frame):
        frame.insert(frame.columns.get_loc("caught") + 1, "busy_total", total)
        if "starts" in frame:
            frame["start_total"] = starts
        return frame

    cap = read("A3_cap")[["predicted_max", "MAE"]]
    cap["predicted_max"] = cap.predicted_max.astype(int)
    weather = read("A5_coefficients").loc[WEATHER.split(" + "), ["estimate", "p"]]
    weather.index = [
        "Past-week snow (reference borough)",
        "Snow 8–14 days earlier",
        "Yesterday’s snow",
        "Yesterday’s rain",
        "Past-week mean temperature",
    ]
    return {
        "1": read("1_scenario")[["pct_ols", "extra_tows"]],
        "2": ratios(read("2_forecasts")),
        "A2": read("A2_annual_counts").rename(index=str),
        "A3": cap,
        "A4": read("A4_snow_slopes")[
            ["pct_ols", "pct_low_panel14", "pct_high_panel14"]
        ],
        "A5": weather,
        "A6": read("A6_accuracy").drop(columns="negative_pct"),
        "A7": read("A7_rolling"),
        "A8": ratios(read("A8_alerts")),
        "A9": read("A9_residuals"),
    }


def check(path):
    tex = Path(path).read_text(encoding="utf8")
    blocks = re.findall(r"\\midrule(.*?)\\bottomrule.*?Table (A?\d+)\.", tex, re.DOTALL)
    tables = report_tables()
    checked = {}
    for body, name in blocks:
        if name not in tables:
            continue
        frame = tables[name]
        seen = set()
        for line in body.strip().splitlines():
            label, values = line.split("&", 1)
            key = label.strip().split(" (Jan")[0]
            expected = frame.loc[key]
            numbers = re.findall(r"-?\d+(?:\.\d+)?", values.replace(",", ""))
            for token, (column, value) in zip(numbers, expected.items(), strict=True):
                precision = len(token.partition(".")[2])
                ok = (
                    value < float(token)
                    if column == "p" and "textless" in values
                    else abs(value - float(token)) <= 0.5 * 10 ** (-precision) + 1e-10
                )
                if not ok:
                    raise ValueError(
                        f"Table {name}, {key}, {column} reports {token}, calculated {value}"
                    )
            seen.add(key)
        if name != "1" and seen != set(frame.index):
            raise ValueError(f"Missing rows in table {name}")
        checked[name] = len(seen)
    if checked.keys() != tables.keys():
        raise ValueError(f"Missing tables {tables.keys() - checked.keys()}")
    print(
        f"Verified {sum(checked.values())} rows across {len(checked)} numerical tables in {Path(path).name}."
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Path to the LaTeX report")
    check(parser.parse_args().path)
