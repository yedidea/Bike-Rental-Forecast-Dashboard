# Phase 1 review

Source: lecturer PDF pp. 3–13 and 22–24, and the implementation plan's Phase 1.
Branch: `codex/phase-1-forecasting-foundation`. Development date: 2026-11-29.

## Scope and measured results

The audit preserves 17,379 observed hours out of 17,544 expected hours, with 165 gaps,
no duplicate timestamps and no invalid-row exclusions. Training has 11,539 observed
hours and 125 gaps; Validation has 2,208 hours and no gaps; Final Test has 3,632 hours
and 40 gaps. Test counts are audit information only.

All 25 candidates fit Training and score the same Validation hours. Selected models
remain fitted on Training; there is no post-selection refit.

| Method | Selected alpha | Validation MAE (rentals/hour) |
|---|---:|---:|
| Seasonal Baseline | — | 123.884706 |
| Ridge | 0.01 | 50.228369 |
| Lasso | 0.001 | 50.231320 |
| Poisson | 0.001 | 83.981572 |
| **Bayesian Linear Regression — frozen default** | **0.000001** | **50.228308** |

Bayesian observation-noise variance is 2359.9610447020673, estimated from Training.
The Bayesian/Ridge gap is about 0.000061 rentals/hour; the default follows the agreed
lowest-MAE rule, and this tiny gap does not establish a meaningful statistical
advantage. All selected regression alphas lie at their grids' lower boundaries.
These are the best tested settings, not claims of global optima. No final-test
scores were computed.

## Technical decisions

| Decision | Source | Reason and verification |
|---|---|---|
| Exact hourly lookups, no row shift | PDF pp. 3–6 | Missing rows stay missing. Tests check zeroes, omitted hours, full 24-hour windows and target/future mutations. |
| Identical full rows deduplicate; conflicting groups exclude all rows | Agreed plan | No arbitrary winner in a conflict. Audit reasons are mutually exclusive and reconcile with source counts. |
| Invalid timestamp/count excludes; invalid normalized weather becomes missing; invalid binary calendar fails | Plan plus engineering judgment | Targets are never imputed; missing history uses medians; unknown calendar flags are not invented. |
| Full training-fitted one-hot calendar, seven scaled history values, two binary calendar fields and seven missing flags | PDF pp. 6–7 | Shared 59-column representation on original training data. Constant scale=1; unknown valid categories give zero blocks; entirely missing training predictors error because no median exists. |
| Small fitted-state classes and functions; sklearn estimators used directly | Engineering judgment | Clear data/feature/model/prediction/training/evaluation responsibilities without extra frameworks. |
| Logarithmic grids | Plan; exact ranges chosen here | Ridge 0.01–1000 (6); Lasso 0.001–100 (6); Poisson 0.001–10 (5); Bayesian 0.000001–1 (7), by factors of ten. All candidates retained in results. |
| Deterministic solvers; convergence warnings fail training | Engineering judgment | Ridge Cholesky; cyclic Lasso max_iter=50000, tol=1e-5; Poisson max_iter=5000, tol=1e-8. One numerical thread; no random algorithm/seed needed. |
| Bayesian prior includes intercept; Cholesky linear solves | PDF pp. 11–12 | Matches the specified prior. The lecturer's exact mean 4 / coefficient variance 2 / total variance 3 example passes. |
| Noise = training OLS RSS/(n−rank), floor 1e-8 | Plan plus engineering judgment | Numerical rank handles redundant dummy columns; saturated designs error; floor handles perfect fits with positive noise. |
| Preserve raw means; clip linear point forecasts only; no rounding | PDF pp. 9, 12–13 | Raw distribution parameters and scored forecasts are separate. Clipping/selection checks verify this. |
| Within-method exact ties choose smaller alpha; cross-method ties use agreed priority | Plan plus engineering judgment | Baseline → Ridge → Lasso → Poisson → Bayesian; tested with reversed candidate ordering. |
| Joblib objects, JSON settings, CSV evidence; refuse nonempty output directories | Engineering judgment | Compact arrays plus readable settings, no accidental run replacement. SHA-256 detects changed companions; load only trusted joblib files. |
| Lasso nonzero threshold 1e-8, excluding intercept | Engineering judgment | Preserve named coefficient paths for the later experiment; no diagnostic interpretation/plots yet. |
| Fit timing brackets estimator.fit only | Engineering judgment | Excludes preprocessing, prediction, selection and serialization; shared preprocessing and Bayesian noise-estimation timings saved separately. |

## Requirements and evidence

| PDF pages | Phase 1 requirement | Implementation and checks |
|---|---|---|
| 3–5 | Source audit, splits and missing hours | `download.py`, `data.py`; corresponding tests; `data_audit.csv` |
| 6–7 | Available history, provenance, frozen transformation | `features.py`, `preprocessing.py`; corresponding tests; saved preprocessor/config |
| 8–10 | Baseline, Ridge, Lasso, Poisson | `models.py`, `training.py`; model/training tests; fitted models/results |
| 11–12 | Bayesian posterior and predictive variance | `models.py`; lecturer numerical example and matrix/variance checks |
| 13 | Validation-only setting/default selection | `training.py`, `evaluation.py`; ties and test-mutation integration tests |
| 22 | Separate outcomes from prediction; save fitted state | `prediction.py`, `training.py`; reload parity, checksums and artifact checks |
| 23 | Leakage, frozen state and numerical checks | Automated fixtures and full-data reload verification |
| 24 | Genuine AI log and installation | `ai_log.md`, README, locked dependencies; clean-environment execution |

## Verification and limitations

**75 automated tests pass**. The second clean Python environment installs locked
dependencies and the local package successfully. Final full-data verification is
recorded in `ai_log.md`. The PDF's 2012-08-01 08:00 history is reproduced: count lags
487/760/788; previous mean 300.4166667; weather 0.64/0.83/0.1343; Wednesday=3.

The verified runtime is **CPython 3.15.0rc2 on Windows x64**, the 3.15 build available
through this machine's uv catalog. Stable Python 3.15 and other platforms remain
unverified. A sandbox temporary path containing braces triggered a setuptools error;
a plain workspace temporary path resolved it.

Phase 2 remains untouched: no final-test scores, intervals/coverage/probability
scores, Ridge history comparison, distribution comparison or test-error analysis.
Phase 3 UI, submission report and recording remain future deliverables. Phase 1
stops for user review and approval.
