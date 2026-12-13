"""Tables 1, A4 and A5. Use the fitted M3 from the final fold."""

import numpy as np
import pandas as pd
from patsy import build_design_matrices

from . import WINTER, table
from .models import WEATHER


def contrasts(fold, final):
    train, test = fold.train, fold.test
    weather_cols = WEATHER.split(" + ")
    boroughs = sorted(train.borough.unique())
    time_id = (train.date - train.date.min()).dt.days.to_numpy()
    robust14 = final.get_robustcov_results(
        cov_type="hac-groupsum",
        time=time_id,
        maxlags=14,
        use_correction="cluster",
        df_correction=False,
        use_t=False,
    )
    rci = np.asarray(robust14.conf_int())

    coefs = pd.DataFrame(
        {
            "estimate": final.params,
            "p": robust14.pvalues,
            "lower": rci[:, 0],
            "upper": rci[:, 1],
        }
    )
    table("A5_coefficients", coefs)
    terms = np.eye(len(final.params))[[":snow_7c" in k for k in final.params.index]]
    print(
        "Joint test of equal slopes, p =", robust14.wald_test(terms, scalar=True).pvalue
    )
    effect_rows = []
    for b in boroughs:
        x0 = train.iloc[[0]].copy()
        x0["borough"] = b
        x0["snow_7c"] = 0.0
        x1 = x0.copy()
        x1["snow_7c"] = 1.0
        design_info = getattr(final.model.data, "design_info", None)
        if design_info is None:
            design_info = final.model.data.model_spec
        X0 = np.asarray(build_design_matrices([design_info], x0)[0])
        X1 = np.asarray(build_design_matrices([design_info], x1)[0])
        contrast = (X1 - X0).ravel()
        row = {"borough": b}
        for label, fit in [("ols", final), ("panel14", robust14)]:
            tt = fit.t_test(contrast)
            slope = float(np.asarray(tt.effect).item())
            lo, hi = np.asarray(tt.conf_int()).ravel()
            row.update(
                {
                    f"slope_{label}": slope,
                    f"se_{label}": float(np.asarray(tt.sd).item()),
                    f"p_{label}": float(np.asarray(tt.pvalue).item()),
                    f"pct_{label}": 100 * np.expm1(10 * slope),
                    f"pct_low_{label}": 100 * np.expm1(10 * lo),
                    f"pct_high_{label}": 100 * np.expm1(10 * hi),
                }
            )
        effect_rows.append(row)
    effects = (
        pd.DataFrame(effect_rows)
        .sort_values("pct_ols", ascending=False)
        .reset_index(drop=True)
    )
    effects.insert(0, "rank", np.arange(1, len(effects) + 1))
    winter_test = test.loc[test.month.isin(WINTER)].copy()
    assert winter_test.date.nunique() == 121
    baseline = winter_test.copy()
    for c in weather_cols:
        baseline[c] = 0.0
    plus10 = baseline.copy()
    plus10["snow_7c"] = 10.0
    eta0, eta10 = final.predict(baseline), final.predict(plus10)
    smearing = np.exp(final.resid).groupby(train.borough).mean()
    factor = baseline.borough.map(smearing)
    scenario = baseline[["date", "borough"]].copy()
    scenario["pred_tows_snow0"] = np.maximum(factor * np.exp(eta0) - 1, 0)
    scenario["pred_tows_snow10"] = np.maximum(factor * np.exp(eta10) - 1, 0)
    scenario["extra_tows"] = scenario.pred_tows_snow10 - scenario.pred_tows_snow0
    scenario["uncorrected_extra_tows"] = np.maximum(np.expm1(eta10), 0) - np.maximum(
        np.expm1(eta0), 0
    )
    cars = (
        scenario.groupby("borough")[
            [
                "pred_tows_snow0",
                "pred_tows_snow10",
                "extra_tows",
                "uncorrected_extra_tows",
            ]
        ]
        .mean()
        .reset_index()
    )
    cars["training_smearing_factor"] = cars.borough.map(smearing)
    cars = cars.merge(
        effects[["borough", "pct_ols"]], on="borough", validate="one_to_one"
    ).sort_values("extra_tows", ascending=False)

    return (
        table("1_scenario", cars.set_index("borough")),
        table("A4_snow_slopes", effects.set_index("borough")),
        coefs.loc[weather_cols],
    )
