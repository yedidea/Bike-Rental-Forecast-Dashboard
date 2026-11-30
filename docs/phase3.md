# Phase 3 — Atlas dashboard and submission checklist

Date: 2026-11-30. Branch: `codex/phase-3-atlas-dashboard`.
Base: approved merge `ed5813a`. Source of truth: the
[lecturer's 25-page PDF](../FoDS_Final_Project_B_Classical.pdf) and the
[Implementation Plan](../IMPLEMENTATION%20PLAN.md).

The four-screen application is implemented. This record distinguishes the
implementation and executed automated checks from final delivery checks still
in progress. **PENDING** entries below must be replaced with observed results,
not assumed complete from an application launch.

## Implemented application

Start from the repository root after the installation steps in [README](../README.md):

```powershell
.venv/Scripts/python.exe -m streamlit run app.py
```

The application loads the supplied Phase 2 tables and follows their relative
references to the frozen Phase 1 models, preprocessing and Lasso coefficient path.
The model files and statistical outputs retain their existing locations. No fit,
validation selection, test recalibration or artifact rewrite occurs during a
normal dashboard interaction.

| Screen | Implemented behaviour | Main code |
|---|---|---|
| Data overview | Full-source audit; selected-date observed/missing counts; hourly gaps; hour/workday means with n; source rows/definitions; fixed splits and count distributions | `ui/overview.py` |
| Forecast one hour | All observed Test hours and five saved methods; Forecast followed by separate Reveal; source inputs/missing flags/replacements; intervals and Bayesian variance contributions; saved model reference | `ui/forecast.py` |
| Compare models | Frozen Validation selection; fixed five-model Test scores/timing; model/date plot; exact displayed-row CSV and complete metrics CSV; separate Poisson count-probability loss | `ui/compare.py` |
| Inspect behaviour | Lasso penalties and named coefficient comparisons; Ridge history experiment; overall/grouped interval coverage; ten largest errors with input evidence; signed residuals by hour | `ui/behaviour.py` |

Paths in the table are relative to `src/bike_forecast/`. Shared loading and visual
components are in `ui/common.py`; `app.py` provides the entry point and navigation.

## Design and implementation decisions

The approved [Atlas design](UI%20desine.html) remains unchanged as a reference.
The application carries over its warm paper background, rust/purple palette,
serif headings, horizontal four-screen navigation, bordered panels, prominent
summary cards and two-column reading order. `ui/atlas.css` supplies local styling;
native Streamlit widgets perform the interactions, and Plotly renders the complete
underlying data. The static design's sample data and placeholders are not runtime
inputs. This adaptation keeps controls functional and maintainable within the
approved Python stack instead of maintaining a second application in HTML.

Forecast state is local to a Streamlit session. The Forecast action constructs
allowed calendar/history inputs and runs a saved model. It does not return the
target's actual count. Reveal reads the actual only after a forecast exists;
changing the hour or model clears both prior forecast and revealed outcome. Tests
patch every model/preprocessor `fit` method to fail, so an accidental UI refit is
detected.

Overview dates affect source exploration; Compare dates affect only its time plot
and corresponding download. Fixed Training/Validation distributions, validation
selection, full-Test metrics and the saved default remain unchanged. Missing
timestamps are plotted as gaps, and empty groups have n = 0 with unavailable
statistics. CSV downloads preserve saved numerical precision and selected row
identity. Display rounding does not change scoring or selection.

Ridge/Lasso/Bayesian scored points are clipped at zero; their raw means remain
available. Bayesian intervals retain the raw Gaussian center and negative
endpoints. Baseline/Ridge/Lasso interval outputs are labelled unavailable. The
interface displays coverage as percentages while saved coverage uses fractions.
Model paths, period labels and explanatory captions make these conventions
inspectable without introducing model-fitting controls.

## Executed verification and pending delivery checks

| Check | Observed status/evidence |
|---|---|
| Automated suite | **212 passed in 8.94 seconds**, including numerical/data tests, frozen replay, leakage checks and Streamlit AppTest interactions |
| Dependency compatibility | **46 packages checked** in the project environment; Python 3.15.2, Streamlit 1.67.0 and Plotly 7.2.0 are pinned |
| Screen navigation and no retraining | `tests/test_ui.py` exercises all four screens with fitting prohibited |
| Forecast → Reveal and reset | All five methods checked against saved predictions; changing hour/model clears both states; unavailable/non-Test targets fail clearly |
| Overview and Compare filters | `tests/test_overview_compare.py`; actual-data AppTest smoke checks also confirmed 23 observed rows on 2011-01-02 and 24 Ridge Test rows on 2012-08-01, with fixed summaries unchanged |
| Behaviour panels | `tests/test_ui_behaviour.py` checks selectors, plotted values, named coefficients, interval groups and selected-error evidence against saved artifacts |
| Fresh-checkout installation/run | **PENDING — final isolated checkout installation, dependency check, tests and startup evidence** |
| Real-browser visual and interaction review | **PENDING — final observed Atlas layout, controls, plots and download checks** |
| Report PDF rendering/inspection | **PENDING — final page-by-page visual verification of `report.pdf`** |
| Demonstration recording | **PENDING — approximately three-minute recording and playback verification; repeatable script in [demo.md](demo.md)** |
| Final GitHub handoff | **PENDING — final branch/PR or release/commit identifier and assessor-access check** |

The current report exists at [report.pdf](../report.pdf). Its reproducible builder
is [scripts/build_report.py](../scripts/build_report.py), using optional ReportLab
4.4.9. Report generation does not change the fitted models or source evidence.
The optional `--verification` argument must describe checks actually executed;
the builder otherwise marks final verification as pending.

## Lecturer requirements: all 25 pages

“Implemented” below identifies code and inspectable evidence. It does not override
the pending browser, fresh-checkout, PDF or recording checks above.

| PDF page | Requirement | Implementation/evidence | Status |
|---:|---|---|---|
| 1 | Browser application with four required screens | `app.py`; four `ui/` render modules; `tests/test_ui.py` | Implemented; final browser review pending |
| 2 | Offline fitting; frozen saved models; forecast inputs separate from outcomes | `training.py`, `assess.py`, `prediction.py`, `ui/forecast.py`; forbidden-fit and reveal tests | Implemented and automated checks passed |
| 3 | UCI `hour.csv`, correct hourly target/availability, attribution and readable fields | `download.py`, README attribution, `docs/data_dictionary.md`, Overview source table | Implemented |
| 4 | Timestamp integrity, duplicate/exclusion policy, missing-hour gaps and audit download | `data.py`, `ui/overview.py`, `data_audit.csv`, data/filter tests | Implemented and automated checks passed |
| 5 | Exact chronological Train/Validation/Test boundaries; no later-data fitting | `data.PERIODS`, frozen config, `training.py`, split/leakage tests | Implemented and automated checks passed |
| 6 | Five calendar fields and seven exact-time historical inputs with provenance | `features.py`, `input_details`, Forecast inputs and error-case tables | Implemented and automated checks passed |
| 7 | Training medians, seven flags, categorical encoding, scaling and fixed feature order | `preprocessing.py`; saved preprocessor/config; preprocessing tests | Implemented and automated checks passed |
| 8 | Seasonal hour/working-day means, group counts and global fallback | `models.SeasonalBaseline`, saved baseline, model tests | Implemented and automated checks passed |
| 9 | Ridge/Lasso penalties, full representation, coefficients and clipping | Frozen candidates/config, `training.py`, `prediction.py`, coefficient path | Implemented and automated checks passed |
| 10 | Poisson log link, positive mean, L2 selection and fixed count law | Saved Poisson model; `uncertainty.py`, `evaluation.py`, numerical tests | Implemented and automated checks passed |
| 11 | Specified Bayesian Gaussian prior including intercept; posterior solves | `models.BayesianLinearRegression`; saved posterior and training-noise procedure | Implemented and automated checks passed |
| 12 | Predictive mean/noise/coefficient/total variance; independent toy calculation | Model tests, Forecast variance table, worked replay in report | Implemented; report visual check pending |
| 13 | Same Validation hours; within-method settings and deterministic default selection | `validation_results.csv`, `config.json`, validation-selection panel/tests | Implemented and automated checks passed |
| 14 | Central 80%/95% Poisson/Gaussian intervals, unavailable methods, negative Gaussian bounds | `uncertainty.py`, shared forecast display, saved endpoints/tests | Implemented and automated checks passed |
| 15 | Interactive Test-hour selection, Forecast, source-input inspection, separate Reveal and reset | `ui/forecast.py`, five-model AppTest workflow | Implemented and automated checks passed |
| 16 | Five-model fixed full-Test MAE/RMSE/n/timing; filtered time plot and CSVs | `metrics.csv`, `ui/compare.py`, filtering and score tests | Implemented; browser download review pending |
| 17 | Stable Poisson log probability; interval coverage/width overall and by hour/workday | `evaluation.py`, `interval_coverage.csv`, Compare/Behaviour panels and tests | Implemented and automated checks passed |
| 18 | At least five Lasso penalties, MAE/sparsity plots, selected setting, named coefficient comparison | Eight saved penalties; `lasso_regularization.csv`, frozen coefficient path, Behaviour tests | Implemented and automated checks passed |
| 19 | Independently tuned calendar-only/full Ridge on identical Validation hours | `experiments.py`, `history_experiment.csv`, Behaviour history table/tests | Implemented and automated checks passed |
| 20 | Training-derived shared bins, overflow, proportions/n and Total Variation | `count_distribution.csv`, config boundaries, Overview chart/table, quantile/TV tests | Implemented and automated checks passed |
| 21 | Ten default-model errors, source inspection, signed hourly residuals and three written cases | `largest_errors.csv`, input evidence, residuals, Behaviour panels, Phase 2 analysis/report | Implemented; report visual check pending |
| 22 | Separated responsibilities; required CSV/JSON and saved fitted objects | Module layout; all twelve Phase 2 outputs; relative references to frozen Phase 1 | Implemented |
| 23 | Leakage, zero/missing/window, frozen-state, numerical, loaded-model, UI/export checks | Current 212-test suite; explicit pending real-browser/export checks above | Automated checks passed; final browser checks pending |
| 24 | At least six genuine AI interactions with corrections; installation/run instructions | `ai_log.md` contains design/implementation/checking records and real corrected proposals; README commands | Documented; final fresh-checkout verification pending |
| 25 | GitHub source/results; four-part report; approximately three-minute working-app recording | Repository, `report.pdf`, report builder, `docs/demo.md`; recording and final submission identifier pending | Final delivery checks pending |

## Submission references

- [Application entry point](../app.py), [installation instructions](../README.md), and [automated tests](../tests/).
- [Frozen Phase 1 artifacts](../artifacts/phase1/) and [Phase 2 evidence](../artifacts/phase2/).
- [Technical report](../report.pdf) and [AI development log](../ai_log.md).
- [Demo script](demo.md) and [expected recording](demo.webm) — **PENDING recording/playback verification**.
- [GitHub repository](https://github.com/yedidea/Bike-Rental-Forecast-Dashboard); final handoff identifier/access verification remains pending.
