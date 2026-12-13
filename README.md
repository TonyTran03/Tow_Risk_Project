# Montréal tow risk

Start with [Tow_Risk.ipynb](Tow_Risk.ipynb). All six figures and the computed tables are visible in the executed notebook.

## Run from the project root

With the dependencies installed, choose **Restart Kernel and Run All** in the notebook, or run this command.

```powershell
python scripts/run.py
```

The command runs the same notebook in a fresh kernel using the launching Python environment. It replaces the saved notebook outputs after success. It regenerates CSVs in `results/` and PNGs in `results/figures/`. Saved outputs omit execution counters.

The analysis runs independently of LaTeX. To check a separate report against the exported CSVs, use `python -m scripts.check_report "path/to/Tow_Risk.tex"` with the actual file path.

For a fresh Windows environment, use Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/run.py
```

## Find a result

| Report section | Calculation | Evidence in results/ |
| --- | --- | --- |
| Data and preparation · A1–A2 | [data.py](scripts/data.py) checks the complete panel and rebuilds prior weather | A2_annual_counts.csv, temperature_audit.csv, model_input.csv |
| Initial exploration · A3 and Figures A1–A4 | [exploration.py](scripts/exploration.py) compares snow timing and February 2025 predictions | snow_correlations.csv, A2_snow_bins.csv, A3_cap.csv |
| Methods | [models.py](scripts/models.py) defines formulas and candidates. [validation.py](scripts/validation.py) selects from earlier years | validation.csv, model_ladder.csv |
| Borough interpretation · 1, A4–A5 and Figure 1 | [boroughs.py](scripts/boroughs.py) reuses the final M3 fit | 1_scenario.csv, A4_snow_slopes.csv, A5_coefficients.csv |
| Validation · 2, A6–A8 | [validation.py](scripts/validation.py) scores one set of predictions and counts alerts | 2_forecasts.csv, A6_accuracy.csv, A7_rolling.csv, A8_alerts.csv |
| Diagnostics · A9 and Figure A5 | [figures.py](scripts/figures.py) plots all six figures and tests residuals | A9_residuals.csv |
| Forecast choice and recommendations | [validation.py](scripts/validation.py) and [exploration.py](scripts/exploration.py) | bootstrap.csv, borough_MASE.csv, storm_days.csv |

To audit a specific day, start with `city_day.csv` for citywide alerts and `predictions.csv` for the 17 underlying borough forecasts. Predictions are clipped to zero before scoring. MASE uses each borough’s training error from predicting the same weekday a week earlier. Selection uses 2023–24 and 2024–25. July 2025 through June 2026 was previously inspected, so the final comparison is exploratory. All forecasts assume yesterday’s observed counts are available.

## Analysis inputs

The reproducible run starts with [the supplied borough-day panel](data/processed/tow_risk_clean.csv) and the seven root weather files. It rebuilds the past-only temperature repair and the model input each time. Rebuilding the initial counts from raw events would require `remorquages.csv`, which is absent.

Part C and the forecasting extension were developed with Codex assistance.
