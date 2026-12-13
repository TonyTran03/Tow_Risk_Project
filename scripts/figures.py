"""Render notebook and report figures from the same data."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

from . import BUSY, FIGURES, table
from .models import LOG, RAW, STATIC


def render(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"fig{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    display(Image(filename=str(path), width=760))


def overview(city, means, data):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(city.index, city.tows + 1, lw=1)
    ax.axhline(BUSY + 1, ls="--", color="grey", label=f"{BUSY} tows")
    ax.set(yscale="log", ylabel="Daily tows + 1", title="Daily towing across Montréal")
    ax.legend()
    render(fig, "A1")
    month = city.groupby(city.index.month).tows.mean()
    weekday = city.groupby(city.index.dayofweek).tows.mean()
    weekday.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for name, series, titles in [
        (
            "A2",
            [means.snow_today, means.snow_7],
            ["Same-day snow (cm)", "Previous seven days (cm)"],
        ),
        ("A3", [month, weekday], ["Month", "Weekday"]),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=name == "A2")
        for ax, values, title in zip(axes, series, titles):
            values.plot.bar(ax=ax, rot=0)
            ax.set(title=title, xlabel="", ylabel="Average daily tows")
            ax.bar_label(ax.containers[0], fmt="%.0f")
            ax.margins(y=0.13)
        render(fig, name)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, values, bins, label in zip(
        axes,
        [data.tows, data.log_tows],
        [np.arange(-0.5, 61.5), 40],
        ["Tows (0–60 shown)", "log(1 + tows)"],
    ):
        ax.hist(values, bins=bins)
        ax.set(xlabel=label, ylabel="Borough-days")
    render(fig, "A4")


def scenario(cars):
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.barh(cars.index[:6], cars.extra_tows.head(6))
    ax.invert_yaxis()
    ax.margins(x=0.14)
    ax.bar_label(ax.containers[0], fmt="%.2f", padding=4)
    ax.set_xlabel("Additional tows per day")
    render(fig, "1")


def diagnostics(residuals):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    results = {}
    for name, ax in zip([STATIC, LOG, RAW], axes):
        frame = residuals[name].sort_values("date")
        daily = frame.groupby("date").resid.mean()
        plot_acf(
            daily,
            lags=28,
            zero=False,
            ax=ax,
            title=f"{name}\nLag-one correlation {daily.autocorr():.2f}",
        )
        ax.set(xlabel="Lag (days)", ylim=(-0.3, 0.8))
        groups = frame.groupby("borough").resid
        tests = pd.DataFrame(
            [acorr_ljungbox(x, lags=[7, 14]).lb_pvalue for _, x in groups]
        )
        results[name] = {
            "median_lag1": groups.apply(lambda x: x.autocorr()).median(),
            "LB7": (tests[7] < 0.05).sum(),
            "LB14": (tests[14] < 0.05).sum(),
        }
    axes[0].set_ylabel("Daily mean residual autocorrelation")
    render(fig, "A5")
    return table("A9_residuals", pd.DataFrame(results).T)
