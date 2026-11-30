# Phase 1 review

Source: lecturer PDF pp. 3–13 and 22–24, and the implementation plan's Phase 1.
Branch: `codex/phase-1-forecasting-foundation`. Updated: 2026-11-30 after PR #1 review.

This document records the approved Phase 1 checkpoint. Subsequent evaluation is
documented in [Phase 2](phase2.md); the Phase 1 artifacts remain unchanged.

## Scope and measured results

The audit preserves 17,379 observed hours out of 17,544 expected hours, with 165 gaps,
no duplicate timestamps and no invalid-row exclusions. Training has 11,539 observed
hours and 125 gaps; Validation has 2,208 hours and no gaps; Final Test has 3,632 hours
and 40 gaps. Test counts are audit information only.

All 33 candidates fit Training and score the same Validation hours. Selected models
remain fitted on Training; there is no post-selection refit.

| Method | Selected alpha | Validation MAE (rentals/hour) |
|---|---:|---:|
| Seasonal Baseline | — | 123.884706 |
| Ridge | 0.0001 | 50.228289527 |
| Lasso | 0.00001 | 50.228319038 |
| Poisson | 0.00001 | 83.960775750 |
| **Bayesian Linear Regression — frozen default** | **0.00000001** | **50.228288913** |

Bayesian observation-noise variance is 2359.9610447020673, estimated from Training.
The Bayesian/Ridge gap is about 0.000000614 rentals/hour; the default follows the
agreed exact lowest-MAE rule. This negligible gap does not establish a meaningful
statistical advantage. All selected regression alphas still lie at their expanded
grids' lower boundaries. These are the best tested settings, not global optima.
No final-test scores were computed.

### Effect of the bounded alpha expansion

Each grid adds two smaller positive penalties, a factor of 100 below its old minimum.
The original candidates remain in the run. This is a fixed grid, with no automatic
expansion or test-data feedback.

| Method | Previous submitted MAE | Updated MAE | Reduction (rentals/hour) |
|---|---:|---:|---:|
| Ridge | 50.228369048 | 50.228289527 | 0.000079521 |
| Lasso | 50.231320228 | 50.228319038 | 0.003001190 |
| Poisson | 83.981572206 | 83.960775750 | 0.020796456 |
| Bayesian | 50.228307682 | 50.228288913 | 0.000018769 |

The largest reduction is below 0.021 rentals/hour (about 0.025% of Poisson's prior
MAE). The expansion yields no practically meaningful improvement on this validation
period. It supplies evidence that the old lower boundary was worth checking without
claiming an optimal penalty. On the same new solver path, restricting Lasso to its
old grid gives MAE 50.231320347; its expansion gain is 0.003001309, essentially the
same conclusion. This separates the small initialization change from the grid change.

An initial third-decade trial at Lasso alpha=1e-6 failed the existing iteration cap.
The final search deliberately stops after two added decades. Small penalties also
failed cold-started fits on a valid synthetic fixture even at 100,000 iterations.
Descending warm starts converged on that fixture in at most 262 iterations, keeping
the original 50,000 cap and 1e-5 tolerance. Each candidate is an independent copy;
only Training data is used to initialize and fit it.

## Technical decisions

| Decision | Source | Reason and verification |
|---|---|---|
| Exact hourly lookups, no row shift | PDF pp. 3–6 | Missing rows stay missing. Tests check zeroes, omitted hours, full 24-hour windows and target/future mutations. |
| Equivalent UCI observations deduplicate; conflicting groups exclude all rows | Plan plus requested correction | Compare the 14 defined observation fields present in the CSV; parsed date/hour form the group key. Ignore `instant` and extra import metadata, preserving them in the first retained row. Every meaningful field conflict is tested; audit reasons reconcile. |
| Invalid timestamp/count excludes; invalid normalized weather becomes missing; invalid binary calendar fails | Plan plus engineering judgment | Targets are never imputed; missing history uses medians; unknown calendar flags are not invented. |
| Full training-fitted one-hot calendar, seven scaled history values, two binary calendar fields and seven missing flags | PDF pp. 6–7 | Shared 59-column representation on original training data. Constant scale=1; unknown valid categories give zero blocks; entirely missing training predictors error because no median exists. |
| Small fitted-state classes and functions; sklearn estimators used directly | Engineering judgment | Clear data/feature/model/prediction/training/evaluation responsibilities without extra frameworks. |
| Bounded logarithmic grids | Plan plus requested expansion | Ridge 1e-4–1000 (8); Lasso 1e-5–100 (8); Poisson 1e-5–10 (7); Bayesian 1e-8–1 (9), by factors of ten. All candidates retained in results. |
| Deterministic solvers; convergence warnings fail training | Engineering judgment | Ridge Cholesky; cyclic Lasso max_iter=50000, tol=1e-5, descending training-only warm starts; Poisson max_iter=5000, tol=1e-8. One numerical thread; no random algorithm/seed needed. |
| Bayesian prior includes intercept; Cholesky linear solves | PDF pp. 11–12 plus numerical repair | Posterior mean/covariance are preserved. Coefficient variance uses the squared norm of a triangular solve to avoid cancellation under weak priors and redundant dummy columns. Lecturer example and an independent rank-one weak-prior example pass. |
| Noise = training OLS RSS/(n−rank), floor 1e-8 | Plan plus engineering judgment | Numerical rank handles redundant dummy columns; saturated designs error; floor handles perfect fits with positive noise. |
| Preserve raw means; clip linear point forecasts only; no rounding | PDF pp. 9, 12–13 | Raw distribution parameters and scored forecasts are separate. Clipping/selection checks verify this. |
| Within-method exact ties choose smaller alpha; cross-method ties use agreed priority | Plan plus engineering judgment | Baseline → Ridge → Lasso → Poisson → Bayesian; tested with reversed candidate ordering. |
| Joblib objects, JSON settings, CSV evidence; refuse nonempty output directories | Engineering judgment plus requested simplification | Load schema/feature-order checks remain; artifact checksum generation, configuration, validation and tamper test are removed. Parsed-result and prediction tests handle both LF/CRLF. Load only trusted joblib files. |
| Lasso nonzero threshold 1e-8, excluding intercept | Engineering judgment | Preserve named coefficient paths for the later experiment; no diagnostic interpretation/plots yet. |
| Fit timing brackets estimator.fit only | Engineering judgment | Excludes preprocessing, copying, prediction, selection and serialization. Lasso time is its individual warm-started fit, excluding predecessor fits. Shared preprocessing and Bayesian noise-estimation timings are saved separately. |

## Requirements and evidence

| PDF pages | Phase 1 requirement | Implementation and checks |
|---|---|---|
| 3–5 | Source audit, splits and missing hours | `download.py`, `data.py`; corresponding tests; `data_audit.csv` |
| 6–7 | Available history, provenance, frozen transformation | `features.py`, `preprocessing.py`; corresponding tests; saved preprocessor/config |
| 8–10 | Baseline, Ridge, Lasso, Poisson | `models.py`, `training.py`; model/training tests; fitted models/results |
| 11–12 | Bayesian posterior and predictive variance | `models.py`; lecturer numerical example and matrix/variance checks |
| 13 | Validation-only setting/default selection | `training.py`, `evaluation.py`; ties and test-mutation integration tests |
| 22 | Separate outcomes from prediction; save fitted state | `prediction.py`, `training.py`; reload parity, LF/CRLF parsed-result and artifact checks |
| 23 | Leakage, frozen state and numerical checks | Automated fixtures and full-data reload verification |
| 24 | Genuine AI log and installation | `ai_log.md`, README, locked dependencies; clean-environment execution |

## Verification and limitations

**92 automated tests pass with warnings treated as errors on stable Python 3.15.2**.
The regenerated dependency lock retains the same compatible package versions.
Final full-data and fresh-clone verification is
recorded in `ai_log.md`. The PDF's 2012-08-01 08:00 history is reproduced: count lags
487/760/788; previous mean 300.4166667; weather 0.64/0.83/0.1343; Wednesday=3.

A fresh LF Git clone of implementation commit `69b8a84` passed all 92 tests in a
new environment. All 11,040 committed validation predictions and three single-hour
forecasts per model match loaded outputs. Independent training in the clone
reproduced all 33 candidate scores, selections, coefficient data, audits and
predictions; measured fit times are intentionally excluded from equality checks.
The clone imported its own installed package with Python isolation enabled and
downloaded its source independently. Its working tree remained clean.

The verified runtime is **CPython 3.15.2 on Windows x64**. Updating the outdated uv
catalog exposed the stable release; the earlier release-candidate limitation is
resolved. Other operating systems remain unverified. Source-download checks and
package hashes remain separate from generated artifacts. A sandbox temporary path
containing braces requires a plain workspace temporary path for setuptools.

Phase 2 remains untouched: no final-test scores, intervals/coverage/probability
scores, Ridge history comparison, distribution comparison or test-error analysis.
Phase 3 UI, submission report and recording remain future deliverables. Phase 1
stops for user review and approval.
