# Bike Rental Forecast Dashboard

Phase 1 implements the forecasting foundation for the Foundations of Data Science
Option B assignment. Five methods learn from historical Capital Bikeshare counts;
their settings and the default method are selected on validation data and saved.
Phase 1 stops before final-test analysis and dashboard development.

The [lecturer's specification](FoDS_Final_Project_B_Classical.pdf) is authoritative;
the [implementation plan](IMPLEMENTATION%20PLAN.md) defines the review checkpoints.
See [Phase 1 decisions, results and requirements](docs/phase1.md),
[column definitions](docs/data_dictionary.md) and the [AI development log](ai_log.md).

## Install and run

The supported runtime is stable **CPython 3.15.2** on Windows x64. Exact direct
dependencies are in `pyproject.toml`; all
application/test dependencies and hashes are locked in `requirements.txt`. The build
backend is pinned separately in `pyproject.toml`. No UI dependencies are installed.

From the repository root, with [uv](https://docs.astral.sh/uv/) 0.13.10 or newer, run these
PowerShell commands (activation is unnecessary):

```powershell
uv python install 3.15.2
uv venv --python 3.15.2 .venv
uv pip install --python .venv/Scripts/python.exe --require-hashes -r requirements.txt
uv pip install --python .venv/Scripts/python.exe --no-deps -e .
.venv/Scripts/python.exe -m bike_forecast.download
.venv/Scripts/python.exe -m pytest -q
```

If an older uv catalog offers only Python release candidates, update uv first
with `uv self update`. Python 3.15.2 is a
[stable maintenance release](https://www.python.org/downloads/release/python-3152/).

The supplied fitted models and results are in `artifacts/phase1/`. Regenerate them
in a new directory:

```powershell
.venv/Scripts/python.exe -m bike_forecast.training --data data/raw/hour.csv --output artifacts/phase1-reproduced
```

Training uses only the prescribed training/validation periods and refuses a
nonempty output directory. Each run creates its own `config.json`; no input config
is required. Full-data training took approximately 5 seconds on the development
machine, excluding installation/download. Numerical results are deterministic in
the tested environment; measured fit times vary.

If a restricted Windows runner places braces in its temporary-directory path,
set `$env:TEMP` and `$env:TMP` to an ordinary writable directory before the editable
installation. This avoids a setuptools path-substitution error encountered in the
Codex sandbox; normal installations do not require this workaround.

There is no application startup command in this phase. UI development requires a
later explicit review and approval.

## Dataset and attribution

Use **hour.csv** from the [UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset),
not `day.csv`. The downloader preserves the original archive, hourly CSV and
`Readme.txt` in ignored `data/raw/`, verifies SHA-256 hashes, and refuses to replace
modified source files. It can be rerun safely. For manual acquisition, download the
[original ZIP](https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip)
and place `hour.csv` in `data/raw/`.

The archive's hourly CSV contains **17,379 rows**. Its SHA-256 is
`e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`.
Source data remains unchanged; exclusions and missing inputs are handled in memory.

Attribution: Fanaee-T, H. (2013), *Bike Sharing*, UCI Machine Learning Repository,
[doi:10.24432/C5W894](https://doi.org/10.24432/C5W894), CC BY 4.0. Also cite Fanaee-T,
H. and Gama, J., *Event labeling combining ensemble detectors and background
knowledge*, Progress in Artificial Intelligence (2013),
[doi:10.1007/s13748-013-0040-3](https://doi.org/10.1007/s13748-013-0040-3), as requested
by the archive's attribution file.

## Project structure

```text
src/bike_forecast/
  download.py       Verified source acquisition
  data.py           Timestamp audit, exclusions and chronological splits
  features.py       Calendar, exact historical lookups and provenance
  preprocessing.py  Training-only medians, encoding, scaling and flags
  models.py         Seasonal baseline and specified Bayesian model
  prediction.py     Frozen forecasts and artifact loading
  evaluation.py     Outcome-based validation MAE
  training.py       Candidate fitting, selection and persistence
tests/              Numerical, data, leakage and persistence checks
docs/               Decisions, requirement traceability and field definitions
artifacts/phase1/    Five fitted models, preprocessing and validation evidence
data/raw/           Unmodified downloaded sources (not versioned)
```

Ridge, Lasso and Poisson use scikit-learn estimators directly. There is no service,
database or runtime AI call.

## Saved files and prediction use

| Path in `artifacts/phase1/` | Meaning |
|---|---|
| `models/*.joblib` | Five selected models and one shared preprocessor |
| `config.json` | Periods, source filename, feature order, transformations, grids, settings, references, environment and frozen default |
| `data_audit.csv` | Counts/findings by scope and exclusion reason |
| `validation_results.csv` | All 33 candidates, settings, MAE, sample counts, fit time and selection flags |
| `validation_predictions.csv` | Selected models' per-hour raw/scored forecasts, actual counts, errors and distribution parameters on Validation only |
| `lasso_coefficients.csv` | Named coefficients/intercept for every Lasso penalty |

Audit columns are `scope, metric, count, detail`; period boundaries in config are
start-inclusive/end-exclusive. Prediction rows identify `timestamp, period, model`.
`signed_residual = actual_count - point_forecast`; `absolute_error` is its absolute
value. Counts and forecasts use rentals/hour; variances use squared rental counts.
`poisson_mean` is the fixed Poisson parameter. Bayesian columns separate noise,
coefficient and total predictive variance. Empty fields mean unavailable for that
method. Intervals and combined validation/test `predictions.csv` and `metrics.csv`
belong to Phase 2.

```python
from bike_forecast.data import read_and_audit
from bike_forecast.prediction import load_bundle

observations = read_and_audit("data/raw/hour.csv").observations
bundle = load_bundle("artifacts/phase1")  # Load only trusted joblib files.
forecast, inputs = bundle.forecast_hour(observations, "2012-08-01 08:00", "bayesian")
print(forecast)  # Raw mean, clipped point forecast, three variance contributions.
print(inputs)    # Seven historical values, source times, flags and replacements.
```

Prediction uses known target calendar fields and completed earlier observations.
The target count is attached only by separate validation/evaluation code.
Single-hour and batch forecasts agree within `rtol=1e-10, atol=1e-8` in the tested
environment. Loading checks the configuration schema and saved feature ordering.
Models and results load with either LF or CRLF text line endings; generated artifacts
have no checksum manifest or checksum gate. Source-download verification and locked
package hashes apply only to acquired inputs/dependencies, not generated artifacts.
