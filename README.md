# Bike Rental Forecast Dashboard

This local browser dashboard forecasts historical Capital Bikeshare rentals,
compares five frozen methods, and explains their uncertainty and errors for the
Foundations of Data Science Option B assignment. Training and validation select
the saved settings/default; the final-test results remain fixed. The four screens
cover source data, forecast-then-reveal, model comparison and model behaviour.
Final delivery checks and any pending items are recorded in the Phase 3 checklist.

The [lecturer's specification](FoDS_Final_Project_B_Classical.pdf) is authoritative;
the [implementation plan](IMPLEMENTATION%20PLAN.md) defines the review checkpoints.
See [Phase 1 decisions, results and requirements](docs/phase1.md),
[Phase 2 findings, decisions and verification](docs/phase2.md),
[Phase 3 application and submission checklist](docs/phase3.md),
[column definitions](docs/data_dictionary.md) and the [AI development log](ai_log.md).

## Install and run

The supported runtime is stable **CPython 3.15.2** on Windows x64. Exact direct
dependencies are in `pyproject.toml`; all
application/test dependencies and hashes are locked in `requirements.txt`. The build
backend is pinned separately in `pyproject.toml`. The interface uses
**Streamlit 1.67.0** and **Plotly 7.2.0**, included in the locked dependencies.

From the repository root, with [uv](https://docs.astral.sh/uv/) 0.13.10 or newer, run these
PowerShell commands (activation is unnecessary):

```powershell
uv python install 3.15.2
uv venv --python 3.15.2 .venv
uv pip install --python .venv/Scripts/python.exe --require-hashes -r requirements.txt
uv pip install --python .venv/Scripts/python.exe --no-deps -e .
.venv/Scripts/python.exe -m bike_forecast.download
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m streamlit run app.py
```

Open the local browser URL printed by Streamlit (normally
[localhost:8501](http://localhost:8501)). The app loads `artifacts/phase2/` and its
references to `artifacts/phase1/`; it never retrains during dashboard interactions.
The supplied artifacts are sufficient after obtaining `hour.csv`. See the
[Streamlit documentation](https://docs.streamlit.io/) for framework usage.

If an older uv catalog offers only Python release candidates, update uv first
with `uv self update`. Python 3.15.2 is a
[stable maintenance release](https://www.python.org/downloads/release/python-3152/).

The supplied fitted models and validation results are in `artifacts/phase1/`.
Regenerate Phase 1 in a new directory:

```powershell
.venv/Scripts/python.exe -m bike_forecast.training --data data/raw/hour.csv --output artifacts/phase1-reproduced
```

Training uses only the prescribed training/validation periods and refuses a
nonempty output directory. Each run creates its own `config.json`; no input config
is required. Full-data training took approximately 5 seconds on the development
machine, excluding installation/download. Numerical results are deterministic in
the tested environment; measured fit times vary.

The supplied statistical results are in `artifacts/phase2/`. Assessment loads the
frozen Phase 1 models, checks that validation forecasts still agree, and evaluates
the final-test period. It fits only the additional calendar-only Ridge diagnostic;
it does not refit the five main models or change their selected settings/default.
Reproduce Phase 2 into a new directory while preserving the supplied results:

```powershell
.venv/Scripts/python.exe -m bike_forecast.assess --data data/raw/hour.csv --phase1 artifacts/phase1 --output artifacts/phase2-reproduced
```

The assessment command's default output is `artifacts/phase2`; use
`--output artifacts/phase2` for a first run when that directory is absent or empty.
Like training, assessment refuses to overwrite a nonempty directory. Its output
must be outside the frozen Phase 1 directory. Keep the referenced Phase 1 files
alongside the Phase 2 results, as described below.

If a restricted Windows runner places braces in its temporary-directory path,
set `$env:TEMP` and `$env:TMP` to an ordinary writable directory before the editable
installation. This avoids a setuptools path-substitution error encountered in the
Codex sandbox; normal installations do not require this workaround.

The Atlas interface follows the approved [design reference](docs/UI%20desine.html),
using native controls and interactive plots backed by the complete saved results.
Forecasting reads completed earlier hours; **Reveal recorded count** is a separate
action. Changing the selected hour or model clears the previous forecast/outcome.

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
app.py              Local Streamlit entry point and horizontal navigation
src/bike_forecast/
  download.py       Verified source acquisition
  data.py           Timestamp audit, exclusions and chronological splits
  features.py       Calendar, exact historical lookups and provenance
  preprocessing.py  Training-only medians, encoding, scaling and flags
  models.py         Seasonal baseline and specified Bayesian model
  prediction.py     Frozen forecasts and artifact loading
  uncertainty.py    Poisson/Gaussian central prediction intervals
  evaluation.py     Point errors, probability scores and interval statistics
  training.py       Candidate fitting, selection and persistence
  experiments.py    Ridge history comparison, Lasso sparsity and count distributions
  diagnostics.py    Full-test summaries, grouped coverage and error provenance
  assess.py         Frozen replay and Phase 2 result generation
  ui/
    common.py       Cached artifact loading and shared visual components
    overview.py     Source audit, date exploration and distributions
    forecast.py     Forecast, input provenance and separate outcome reveal
    compare.py      Fixed scores, filtered forecasts and CSV downloads
    behaviour.py    Five required statistical inspection panels
    atlas.css       Local Atlas theme and responsive styling
tests/              Numerical, data, leakage and persistence checks
docs/               Decisions, requirement traceability and field definitions
scripts/build_report.py  Rebuild the technical report from saved evidence
report.pdf          Technical report with the four required parts
artifacts/phase1/    Five fitted models, preprocessing and validation evidence
artifacts/phase2/    Statistical evaluation and required diagnostic results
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

Phase 2 produces these twelve files:

| Path in `artifacts/phase2/` | Meaning |
|---|---|
| `config.json` | Frozen settings/default, Phase 1 references, evaluation rules, distribution boundaries and TV |
| `data_audit.csv` | Observed/expected/missing hours and exclusions by scope/period |
| `validation_results.csv` | Original 33 candidates plus both Ridge input-set experiments; `experiment` and `input_set` distinguish their roles |
| `predictions.csv` | Every selected model's Validation/Test forecasts, actuals, errors, calendar inputs, distribution parameters and available 80%/95% intervals |
| `metrics.csv` | Fixed full-test MAE/RMSE, evaluated-hour count, original fit time, default flag, Poisson probability score and overall interval statistics |
| `interval_coverage.csv` | Poisson/Bayesian coverage and mean width at each nominal level, overall and by hour/working-day status, with group counts |
| `residuals_by_hour.csv` | Frozen default model's mean signed test residual and sample count for each hour |
| `largest_errors.csv` | Ten largest absolute test errors for the frozen default, including predictions and available intervals; ties ordered by timestamp |
| `largest_error_inputs.csv` | Calendar/history inputs for those errors, source times/ranges, missing flags, replacements and whether each input is used by the model |
| `history_experiment.csv` | Independently selected calendar-only/full Ridge settings, sample counts, validation MAEs and calendar-minus-full MAE |
| `lasso_regularization.csv` | Saved Lasso candidates, validation MAE, predictor sparsity, intercept, tolerance and selected penalty |
| `count_distribution.csv` | Shared training-derived bins, counts and proportions for Training/Validation |

Phase 2's `config.json` references `../phase1/config.json`,
`../phase1/models/preprocessor.joblib`, the five `../phase1/models/*.joblib` files,
and `../phase1/lasso_coefficients.csv`. References are relative to that config's
directory; models and the full named Lasso coefficient path are reused rather than
duplicated. Preserve those relative locations when moving or sharing artifacts.

Audit columns are `scope, metric, count, detail`; period boundaries in config are
start-inclusive/end-exclusive. Prediction rows identify `timestamp, period, model`.
`signed_residual = actual_count - point_forecast`; `absolute_error` is its absolute
value. Positive signed residuals mean underprediction. Counts, forecasts, MAE/RMSE,
interval endpoints and widths use rentals per hourly observation; variances use
squared rental counts. Fit time is in seconds and retains the Phase 1 measurement
definition in config, including its treatment of Lasso warm starts.

Ridge, Lasso and Bayesian point forecasts are clipped at zero, without rounding,
for scoring. `raw_mean` preserves their original output. `poisson_mean` is the
fixed Poisson distribution parameter; its central intervals use integer Poisson
quantiles. Bayesian intervals use the raw Gaussian mean and total predictive
variance, retaining negative endpoints. Bayesian columns separately record noise,
coefficient and total variance. The same 80%/95% endpoints are saved and evaluated
with inclusive coverage bounds.

Coverage, nominal levels, bin proportions and TV are fractions on a 0–1 scale;
Poisson negative log probability uses natural logarithms (nats). Empty statistical
fields mean unavailable for that method, or an empty group with `n=0`, never zero
error/coverage. An empty `replacement` means no imputation was needed. In
`count_distribution.csv`, the final empty upper boundary means unbounded; the
first bin is `[0, upper]` and subsequent bins are `(lower, upper]`. JSON represents
the unbounded upper boundary as `null`. Lasso nonzero counts exclude the intercept
and use the saved absolute coefficient tolerance of `1e-8`.

```python
from bike_forecast.data import read_and_audit
from bike_forecast.prediction import load_bundle

observations = read_and_audit("data/raw/hour.csv").observations
bundle = load_bundle("artifacts/phase2")  # Loads referenced, trusted Phase 1 joblib files.
forecast, inputs = bundle.forecast_hour(observations, "2012-08-01 08:00", "bayesian")
print(forecast)  # Raw/clipped means, three variance contributions and 80%/95% intervals.
print(inputs)    # Seven historical values, source times, flags and replacements.
```

Prediction uses known target calendar fields and completed earlier observations.
The target count is attached only by separate validation/evaluation code.
Single-hour and batch forecasts agree within `rtol=1e-10, atol=1e-8` in the tested
environment. Loading checks the configuration schema and saved feature ordering.
Models and results load with either LF or CRLF text line endings; generated artifacts
have no checksum manifest or checksum gate. Source-download verification and locked
package hashes apply only to acquired inputs/dependencies, not generated artifacts.

## Submission materials and verification

| Deliverable | Location/status |
|---|---|
| Application and tests | `app.py`, `src/`, `tests/`; startup command above |
| Models, preprocessing and results | `artifacts/phase1/` and `artifacts/phase2/`; keep both directories together |
| Technical report | [report.pdf](report.pdf); all 15 pages rendered/inspected, with byte-identical regeneration verified |
| Genuine AI development records | [ai_log.md](ai_log.md) |
| Approximately three-minute demo | [Verified recording](docs/demo.webm), **2:57.667**, silent; [recording script and checks](docs/demo.md) |
| Full requirement checklist | [docs/phase3.md](docs/phase3.md), covering every lecturer PDF page |

Verification passed in the working environment (**212 tests in 8.29 seconds**) and
an isolated checkout of `e52b03b` (**212 tests in 11.49 seconds**, warnings treated
as errors). After updating that checkout to the final UI code `3f54f11`, all
**212 tests passed again in 8.68 seconds**. The fresh environment's
**46 packages are compatible**, and all
**18,160 Test forecasts** agree with saved outputs, including available intervals
and variances. Real-browser checks covered the four screens/five inspection tabs,
Forecast/Reveal/reset, a five-row full-metrics download and a 24-row filtered
Poisson forecast download. A 390-pixel viewport had no page overflow. The report's
15 pages were rendered and inspected; regeneration reproduced its bytes.
The final demonstration plays to completion without video errors; its real
24-row Bayesian CSV download matches the saved results. Completed checks are
recorded in the [Phase 3 checklist](docs/phase3.md).

Phase 3 remains on local branch `codex/phase-3-atlas-dashboard` for user review.
No push or merge has been performed for this phase. The existing repository URL
is provided for reference; assessor access is not asserted.

The dashboard does not require ReportLab. To reproduce the report separately,
install the optional pinned **ReportLab 4.4.9** dependency and write a new file:

```powershell
uv pip install --python .venv/Scripts/python.exe "reportlab==4.4.9"
.venv/Scripts/python.exe scripts/build_report.py --output .work/report-reproduced.pdf
```

The report builder reads saved results and verifies a worked replay with the
project models; it does not fit models or rewrite their artifacts. Its optional
`--verification` argument can update the executed-check record for a later build;
its default now records the completed Phase 3 verification above. The optional
`--model-python` argument can point to the project interpreter when ReportLab runs
in a separate environment.
