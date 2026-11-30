# Phase 2 review

Source: lecturer PDF pp. 14–23 and Implementation Plan §§5.1–5.9.
Branch: `codex/phase-2-statistical-evaluation`. Date: 2026-11-30.
Base: approved Phase 1 merged in PR #1, commit `e80fdc2` (including fixes through
`1539e1e`). The Phase 1 artifacts and their selected settings remain unchanged.

## Scope and point accuracy

Phase 2 replays the frozen models, completes the statistical experiments, and saves
the data needed for later dashboard panels and the submission report. The review
notes below supply measured interpretations; the UI, report PDF and recording
remain Phase 3 deliverables, subject to approval of all four screen designs.

All five models score the same **3,632 observed Test hours**, from 2012-08-01 through
2012-12-31. The 40 missing Test hours have no invented outcomes. The combined
`predictions.csv` contains **29,200 rows**: five models × (2,208 Validation + 3,632 Test).
Outcomes are attached after prediction. Completed earlier Test observations are
valid history for later forecasts, but never update any fitted parameter.

| Model | Test MAE | Test RMSE | Saved fit time (seconds) |
|---|---:|---:|---:|
| Seasonal Baseline | 115.818283 | 162.581074 | 0.001593 |
| Ridge | 48.955439 | 73.415187 | 0.004447 |
| Lasso | 48.955495 | 73.415225 | 0.027379 |
| Poisson | 86.630156 | 174.703508 | 0.102408 |
| **Bayesian — frozen default** | **48.955438** | **73.415186** | **0.002945** |

MAE/RMSE use unrounded scored forecasts and have units of rentals/hour. RMSE gives
large errors more influence. Ridge, Lasso and Bayesian are effectively tied in
observed point accuracy; their tiny numerical differences do not demonstrate a
meaningful advantage. All three substantially improve on the seasonal baseline.
Poisson improves baseline MAE but has worse RMSE, showing greater sensitivity to
occasional large errors. No significance test or causal advantage is claimed.

Bayesian remains the default because of its **Validation** MAE 50.2282889134,
selected before Test was evaluated. No Test rank, coverage result or diagnostic
changes the default, penalties, preprocessing, variance or coefficients.

Fit times are the unchanged Phase 1 measurements of each selected estimator's
`fit` call. They exclude preprocessing, candidate search, prediction, serialization
and Bayesian noise estimation. Lasso timing includes only that candidate's
warm-started fit, excluding predecessor fits and copying. These are descriptive
single-run measurements, not a speed benchmark; shared preprocessing/noise timing
and the full definition remain in `config.json`.

## Prediction intervals and probability score

Central intervals use SciPy quantiles at 0.1/0.9 and 0.025/0.975. Poisson uses its
fixed fitted mean. Bayesian uses its **raw** mean and total predictive variance;
exact normal quantiles replace the PDF's rounded constants. Only its scored point
forecast is clipped at zero. Negative Gaussian endpoints remain unchanged.

Coverage includes endpoints and divides by each group's own observed-hour count.
Mean width is the average saved upper minus lower endpoint. The saved coverage
values are fractions; the following table displays percentages.

| Model | Nominal level | Test coverage | Mean width (rentals/hour) |
|---|---:|---:|---:|
| Poisson | 80% | 23.46% | 37.47 |
| Poisson | 95% | 34.77% | 57.27 |
| Bayesian | 80% | 72.41% | 124.86 |
| Bayesian | 95% | 83.67% | 190.96 |

Poisson's mean negative log probability is **25.714408 nats/hour** over all 3,632
Test outcomes, calculated with `-poisson.logpmf(actual, mean)`. This is a discrete
count-probability score; no Gaussian density score is substituted or compared.

Both constructions under-cover. Poisson's variance equals its fitted mean, with
coefficient uncertainty excluded as required; its narrow intervals and inaccurate
means can both contribute to poor coverage. The results alone do not isolate those
causes. Bayesian accounts for noise and coefficient uncertainty, but its fixed
training noise variance **2359.9610** dominates the mean Test coefficient variance
**13.2178**, so width varies little despite differing hourly error patterns.

The companion `interval_coverage.csv` contains 108 rows: two models × two levels ×
(overall + 24 hour groups + two working-day groups). For example, Bayesian coverage
at 09:00 is 13.25% / 29.80% for 80% / 95% intervals (`n=151`), and at 17:00 it is
17.76% / 28.29% (`n=152`). Its 80% coverage reaches 100% at 03:00 and 04:00. Hourly
mean 80% widths span only 124.82–124.96. These results show that aggregate coverage
conceals strong time-of-day differences.

Working days have 2,457 observations; nonworking days have 1,175. Bayesian coverage
is 73.02% / 83.96% on working days and 71.15% / 83.06% on nonworking days. Poisson
coverage is 26.09% / 38.91% versus 17.96% / 26.13%, respectively. Empty groups in
other valid datasets retain `n=0` and unavailable statistics, never a fabricated zero.

## Validation experiments

### Historical information

Both Ridge variants use the same 11,539 Training and 2,208 Validation hours, saved
calendar encoding, zero-clipped point forecasts and eight positive penalties
from 1e-4 through 1000. Selection is independent for each variant using Validation
MAE; exact ties choose the smaller alpha. The full-input scores reuse the approved
Phase 1 fits. Only the additional calendar-only diagnostic is newly fitted.

| Inputs | Selected alpha | Validation MAE |
|---|---:|---:|
| Calendar only: hour, weekday, month, holiday, workingday | 0.0001 | 115.167844 |
| Full: calendar, seven historical values and seven missing flags | 0.0001 | 50.228290 |

Calendar-only MAE minus full-input MAE is **64.939555 rentals/hour**, a **56.39%**
reduction relative to calendar-only Ridge. Calendar-only Ridge also improves on
the Validation seasonal baseline MAE 123.884706, while the full-input model gains
much more. The experiment adds rental history and previous-hour weather together;
it does not identify a separate feature effect or establish causation. The extra
Ridge fit remains separate from the principal five methods and is not saved as a
sixth selectable forecast model.

### Lasso regularization

The experiment reuses all eight approved Training fits and their Validation
scores. Nonzero predictor coefficients satisfy `abs(coefficient) > 1e-8`; the
intercept is excluded and stored separately. Counts refer to the 59 transformed
columns, including individual calendar dummy columns and missingness flags.

| Alpha | Validation MAE | Nonzero predictor coefficients |
|---|---:|---:|
| **0.00001 — selected** | **50.228319** | **55** |
| 0.0001 | 50.228592 | 55 |
| 0.001 | 50.231320 | 55 |
| 0.01 | 50.259580 | 53 |
| 0.1 | 50.727915 | 42 |
| 1 | 54.621723 | 14 |
| 10 | 57.342291 | 3 |
| 100 | 156.451883 | 2 |

Stronger penalties produce sparser fits here, with increasing Validation error.
For example, `cnt_mean_24h` changes from −2.339566 at alpha 1e-5 to zero at 1;
`temp_lag_1h` changes from 11.627225 to zero at 10. `cnt_lag_24h` remains nonzero
at 10 (27.885690) but is zero at 100. Coefficients are in the saved transformed
representation. Correlated predictors can redistribute weight, so signs and zeros
do not establish causal effects or irrelevance of an underlying quantity.

`lasso_regularization.csv` contains the plot-ready summary and intercepts.
`lasso_coefficients_reference` points to the unchanged named coefficient path in
Phase 1; no redundant copy or refit is needed. `validation_results.csv` retains
all main candidates, their Lasso sparsity counts, and both Ridge experiment grids.

### Count distribution

Training quantiles at 20%, 40%, 60% and 80%, using linear interpolation, give fixed
cuts **23, 81, 154, 263**. The first bin includes zero; later bins exclude their
lower cut and include their upper cut. The last bin is unbounded above. Duplicate
cuts collapse deterministically; a zero cut keeps a `[0, 0]` bin. These choices
ensure every observed count belongs to exactly one bin, including extreme values.

| Count range | Training count | Training proportion | Validation count | Validation proportion |
|---|---:|---:|---:|---:|
| 0–23 | 2,350 | 20.3657% | 300 | 13.5870% |
| 24–81 | 2,271 | 19.6811% | 263 | 11.9112% |
| 82–154 | 2,304 | 19.9671% | 199 | 9.0127% |
| 155–263 | 2,317 | 20.0797% | 438 | 19.8370% |
| 264 and above | 2,297 | 19.9064% | 1,008 | 45.6522% |
| **Total** | **11,539** | **100%** | **2,208** | **100%** |

Binned Total Variation is **0.2574576955** (`0.5 * sum(abs(p - q))`). The highest
range gains 25.7458 percentage points, while 82–154 has the largest decline,
10.9544 points. Validation therefore places much greater weight on high-count
hours than Training. This offers context for weaker calendar-only forecasts and
the gain from recent history, but the distribution comparison alone cannot prove
why a model's errors changed. TV depends on the stated bins. No Test counts affect
these boundaries or proportions.

## Error evidence

`largest_errors.csv` ranks the default Bayesian model's ten largest absolute Test
errors, breaking exact ties by ascending timestamp. `largest_error_inputs.csv`
preserves five calendar fields and seven historical inputs for each case, including
source timestamps/windows, missing flags, replacements and model usage. All seven
historical inputs are observed in all ten cases; missing-input replacement does
not explain these errors.

Three actual cases from that table are:

| Target | Actual | Forecast | Signed residual | 80% interval | 95% interval |
|---|---:|---:|---:|---|---|
| 2012-10-02 08:00 | 134 | 547.795 | −413.795 | [485.291, 610.299] | [452.204, 643.386] |
| 2012-09-25 17:00 | 967 | 576.187 | +390.813 | [513.677, 638.697] | [480.586, 671.788] |
| 2012-09-08 16:00 | 114 | 495.703 | −381.703 | [433.228, 558.179] | [400.155, 591.252] |

1. **October 2, 08:00:** Tuesday, working day, no holiday. Count inputs are 260
   at 07:00, 784 at October 1 08:00, and 805 at September 25 08:00. The complete
   preceding-day mean is 273.0417 over October 1 08:00–October 2 07:00. Previous-hour
   temperature/humidity/wind are 0.58/0.83/0.1045 in supplied normalized units.
   Rentals fall from 260 to 134 despite much higher corresponding day/week history;
   the forecast remains high. The dataset does not establish the cause of the drop.
2. **September 25, 17:00:** Tuesday, working day, no holiday. Counts are 495 at
   16:00, 898 at September 24 17:00, and 338 at September 18 17:00. The preceding
   24-hour mean is 312.375; previous-hour weather is 0.66/0.39/0.2985. Rentals jump
   from 495 to 967, exceeding the forecast. Previous-day and previous-week signals
   differ substantially. This case is consistent with the model's average 17:00
   underprediction, but does not establish which feature caused this error.
3. **September 8, 16:00:** Saturday, nonworking day, no holiday. Counts are 512 at
   15:00, 470 at September 7 16:00, and 462 at September 1 16:00. The preceding
   24-hour mean is 352; previous-hour weather is 0.56/0.88/0.2537. The observed
   512 → 114 drop is absent from the recent/day/week history. High prior humidity
   is recorded; it is insufficient evidence to attribute the drop to weather.

All three outcomes fall outside both saved intervals. The hourly residual table
also shows mean actual-minus-forecast residuals of **+50.08 at 07:00**, **+45.86
at 08:00**, **−45.39 at 09:00**, and **+36.34 at 17:00**. Positive values indicate
average underprediction. The October 2 case runs opposite to the overall 08:00
pattern, illustrating why individual failures and signed averages differ; opposing
errors can cancel.

Possible later investigations, not changes to this submission, are:

- Compare hour-by-workingday and hour-by-history interactions on a new chronological
  validation design to test whether additive effects miss rush-hour transitions.
- Evaluate completed-hour trend features on later validation for abrupt changes.
  These cannot guarantee anticipation of a drop that begins after forecast time.
- Use a separate training/calibration split to test hour-dependent residual scales
  for Gaussian intervals, and an overdispersed count distribution for Poisson's
  limitations. Compare coverage, width and probability loss together.

These hypotheses require new validation evidence. The final Test results are not
used to fit, calibrate, tune or select any submitted model.

## One reproducible forecast

At **2012-08-01 08:00**, the frozen Bayesian model forecasts **664.377863**, with
80% interval **[601.910522, 726.845203]** and 95% interval **[568.842310, 759.913416]**.
Noise variance is 2359.961045, coefficient variance 15.970166, total 2375.931211.
Known calendar is Wednesday (3), hour 8, month 8, holiday 0, workingday 1. The
lecturer's historical inputs are reproduced: counts 487/760/788 at t−1/t−24/t−168,
complete previous-day mean 300.416667, and previous-hour weather 0.64/0.83/0.1343.
The recorded count **681** is attached afterward, giving residual and absolute
error **16.622137**. It may become historical input for 09:00 without refitting.

## Organization, decisions and verification

`uncertainty.py` calculates intervals from model outputs; `evaluation.py` supplies
pure statistical calculations; `experiments.py` contains Training/Validation
diagnostics; `diagnostics.py` summarizes Test outcomes and input provenance;
`assess.py` orchestrates replay and persistence. The existing prediction API uses
the same interval function for batch and single-hour forecasts. No dependency was
added. Model files and coefficient paths are referenced relative to Phase 2 rather
than duplicated. Retain both artifact directories together when moving results.

| PDF pages / Plan | Requirement | Evidence |
|---|---|---|
| 14–15 / 5.1, 5.3 | Distribution quantiles and reproducible forecast boundary | `uncertainty.py`, existing prediction API; quantile, clipping and reload tests |
| 16 / 5.2 | Common hours, MAE/RMSE and consistent fit time | `predictions.csv`, `metrics.csv`; hand-calculated lecturer example and independent saved-score checks |
| 17 / 5.3 | Stable Poisson loss, overall/hour/workingday coverage and width | Metrics and 108-row `interval_coverage.csv`; inclusive endpoints, empty groups and invalid-input tests |
| 18 / 5.4 | Lasso scores, sparsity and named coefficient paths | Eight penalties in results/summary; relative coefficient reference; selected path consistency tests |
| 19 / 5.5 | Independently selected calendar/full Ridge variants | 16 diagnostic candidate rows and two-row `history_experiment.csv`; same hours and training-only fit tests |
| 20 / 5.6 | Training-defined common bins, proportions and TV | `count_distribution.csv` and config; duplicates, zero, overflow and hand-calculated TV tests |
| 21 / 5.7 | Ten errors, inputs, three cases and hourly signed residuals | Error/provenance files, 24-row `residuals_by_hour.csv`, written cases above; tie and exact-source tests |
| 22 / 5.8 | Required outputs, frozen models and clear responsibilities | All 12 Phase 2 files, unchanged Phase 1 models/preprocessor, README schemas, relative-reference reload tests |
| 23 / 5.9 | Numerical, leakage, frozen-state and persistence checks | Full suite, Test-mutation checks and fit spies; source Phase 1 file-byte equality test |

The automated suite passes **190 tests with warnings treated as errors** on stable
CPython 3.15.2, including all Phase 1 regression checks. Tests prevent refitting the
five main models or preprocessing during assessment; only calendar-only Ridge
fits are permitted. Mutating Test counts/weather leaves Validation experiments,
selected settings, the frozen default and earlier forecasts unchanged. Full-data
saved-result and repeat-run verification is recorded in `ai_log.md`.

The numerical tolerance remains `rtol=1e-10, atol=1e-8`. Measured calendar-only fit
times vary across runs; statistical results and selections are reproducible.
No artifact checksum gate was added. Undercoverage and abrupt-error limitations
are findings, not reasons to change frozen settings after seeing Test. Verification
ran on Windows x64; other platforms and the future UI remain untested.
