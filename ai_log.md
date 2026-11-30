# AI development log — Phase 1

Records 1–7 describe the original implementation and its then-current checks.
Records 8 onward document the 2026-11-30 corrections; these supersede the original
artifact-checksum design, alpha grids and release-candidate environment.

Date: 2026-11-29 (Asia/Jerusalem). Assistant: Codex. These are genuine records from
this development session, including explicit coordinator-to-subagent tasks. Prompt
and response excerpts are shortened from those exchanges, not invented user chats.
Verification outcomes below were executed during this work. No user approval of
Phase 1 or authorization for Phase 2 is implied.

## 1. Design — authorized scope and module boundaries

**Task:** Start Phase 1 on a new branch while preserving the lecturer's requirements.

**Prompt (user excerpt):** “Start implementing **Phase 1** ... Keep data processing,
feature engineering, models, training, and evaluation clearly separated.”

**Response excerpt:** “The plan defines Phase 1 as data preparation, five trained
models, saved preprocessing, and validation-based model selection.”

**Decision:** Read the implementation plan and convert the lecturer's PDF for direct
inspection. Create `codex/phase-1-forecasting-foundation`. Use one small Python
package with separate modules for ingestion, features, preprocessing, models,
prediction, training and outcome-based validation; no UI or later experiments.

**References:** `src/bike_forecast/`, `pyproject.toml`, `README.md`, `docs/phase1.md`.

**Verification:** Git reported the new branch. Full-data training produced five
fitted models and validation-only outputs. Automated artifact tests ensure no test
timestamps appear in saved validation predictions.

## 2. Design — exact Bayesian specification and phase checklist

**Task:** Independently check subtle requirements before implementation.

**Prompt (coordinator excerpt):** “Read IMPLEMENTATION PLAN.md and .work/lecturer.md
... Return concise Phase 1 checklist and recommended edge-case tests, especially
Bayesian exact formulas/noise/intercept, audit rules, feature leakage, clipping and
selection.”

**Response excerpt:** “Critical Bayesian detail: intercept column receives the same
N(0,1/alpha) prior as every other coefficient.”

**Decision:** Implement the stated Gaussian model directly with the intercept in the
prior. Estimate noise from training OLS residuals divided by n−rank; select positive
prior precision using validation MAE. Use Cholesky solves for mean and covariance.
Save baseline group counts as well as means. Keep Phase 2 diagnostics out of scope.

**References:** `models.py`, `training.py`, `tests/test_models.py`, `docs/phase1.md`.

**Verification:** Lecturer's toy posterior and predictive values pass: mean 4,
coefficient variance 2, noise variance 1, total variance 3. All 28 model checks pass.

## 3. Implementation — timestamp audit and traceable history

**Task:** Implement data ingestion, chronology and raw features.

**Prompt (coordinator excerpt):** “Exact timestamp lookup, complete 24-hour mean,
normalized source weather, derived Sunday=0 calendar ... Forecast inputs never read
target cnt/weather or future values.”

**Response excerpt:** “History uses exact reindex lookups for every lag and a
24-column matrix requiring all 24 values.”

**Decision:** Deduplicate identical complete source rows and exclude all conflicts;
record exclusive exclusion reasons. Preserve zeroes and gaps. Construct history
from exact source timestamps; retain seven source ranges, flags and replacements.
Fail invalid calendar flags rather than inventing known-ahead values.

**References:** `data.py`, `features.py`, `tests/test_data.py`, `tests/test_features.py`.

**Verification:** 20 targeted tests pass. Real CSV audit: 17,379 retained rows,
165 absent hours, no exclusions. The PDF's missing Jan 2 05:00 row and Aug 1 08:00
history examples match. The first targeted run emitted 12 pandas deprecation
warnings for `dayofweek`; changing to `day_of_week` produced 20 passes without warnings.

## 4. Implementation — shared preprocessing and fixed input schema

**Task:** Implement one training-fitted transformation for all regressions.

**Prompt (coordinator excerpt):** “seven missing flags fixed even if never missing
during training ... Entirely missing training column clear error (no fabricated median).”

**Response excerpt:** “Exact output order is scaled seven history columns, one-hot
hour/weekday/month ... holiday/workingday, seven *_missing flags.”

**Decision:** Fit medians, full categorical encoding and scaling on Training only.
Explicitly append all seven flags. Unknown valid categories get zero one-hot blocks;
constant numerical columns use scale 1. Reject entirely missing training predictors.

**References:** `preprocessing.py`, `tests/test_preprocessing.py`, saved preprocessor.

**Verification:** 13 tests pass: frozen learned state, input-order stability, zeroes,
imputation/flags, unknown categories, constants and invalid inputs. No rejected
implementation proposal or failed test was reported in this task.

## 5. Checking/debugging — correct the custom estimator fitted-state check

**Task:** Implement and verify the custom baseline and Bayesian models.

**Prompt (coordinator excerpt):** “Tests toy lecturer example, positivity/symmetry,
baseline/fallback/counts, validation invalid params/data, noise estimate.”

**Response excerpt:** “First run produced 6 failed/22 passed because current sklearn
requires estimator tags. Replaced that helper with explicit fitted-attribute guards
raising NotFittedError.”

**Corrected proposal:** `sklearn.check_is_fitted` was initially used on plain custom
classes. This failed with the installed sklearn API. Replaced it with direct checks
for fitted attributes; adding an estimator inheritance framework was unnecessary.

**References:** `SeasonalBaseline.predict`, `BayesianLinearRegression._design`,
`tests/test_models.py`.

**Verification:** Initial run: 6 failures, 22 passes. Corrected run: **28 passes in
1.77 seconds**, including calls before fit and the independent Bayesian calculation.

## 6. Checking/debugging — integration and deprecated calendar access

**Task:** Independently verify complete training/persistence and frozen state.

**Prompt (coordinator excerpt):** “Test save/reload all5 prediction parity and frozen
settings ... mutate final-test records and rerun training preserving medians/scaling/
model params/default/selected alphas (ignore timing/hash metadata).”

**Response excerpt:** “12 passed in 1.18s, no warnings ... First run had Pandas4Warning
in new fixture (`dayofweek` alias), corrected to `day_of_week`, rerun clean.”

**Corrected proposal:** The initial integration fixture used deprecated pandas
calendar access. Changed the fixture to the supported `day_of_week` API. This was a
real compatibility correction, not a claimed forecasting defect.

**References:** `tests/test_training.py`; production code was read-only during this
independent integration task.

**Verification:** 12 integration tests pass with full candidate grids on synthetic
data. All five models survive save/load; target/future changes do not change current
forecasts; test-data changes do not change fits or default choice. Common validation
hours, exact ties, clipping, MAE, coefficient paths, checksums and overwrite refusal
are checked. Independent source reviews found no actionable defect.

## 7. Checking/debugging — installation, download and final verification

**Task:** Verify reproducibility and deliver inspectable fitted artifacts.

**Prompt (user excerpt):** “Implement meaningful automated tests and run them to
verify correctness ... Document important design decisions and maintain the required
AI development log.”

**Response excerpt:** “The first full training run succeeded on all 17,379 source
rows ... all candidates used the same 2,208 validation hours.”

**Corrections:** The first editable installation failed because the sandbox's
temporary path contained braces interpreted by setuptools. Setting TEMP/TMP to a
plain workspace directory fixed the installation. The starter README was UTF-16,
which the patch tool could not read; converted its existing heading to UTF-8 before
adding documentation. No source document was altered.

**References:** `requirements.txt`, `pyproject.toml`, `download.py`,
`tests/test_download.py`, `artifacts/phase1/`, README and Phase 1 review.

**Executed verification:**

- `python -m pytest -q`: **75 passed in 1.79 seconds** in the development environment.
- Installed all hash-locked dependencies and the local package in a second clean
  CPython 3.15.0rc2 virtual environment; `uv pip check` reports all 17 packages compatible.
- Ran the downloader in a new directory and verified the original archive/CSV hashes.
- Full-data training fitted 25 candidates and selected/saved all five methods.
  The validation-only default is Bayesian, MAE 50.22830768198532.
- Clean environment: `python -m pytest -q -W error` → **75 passed in 5.43 seconds**.
- Reloaded all five final model files and compared all **11,040 saved validation
  prediction rows**, including available variance columns, within `rtol=1e-10,
  atol=1e-8`. Three single-hour validation forecasts per model also match batch output.
- The real PDF input-history example agrees, the shared representation has 59
  columns, artifact hashes validate, and no final-test scores are present.

The available Python 3.15 runtime is a release candidate; stable 3.15 and other
platforms have not been checked. Phase 2 and UI work require further approval.

## 8. Review correction — PR #1 artifact loading and stable Python

**Date:** 2026-11-30. **Task:** Fix the user's Phase 1 review requests and PR #1.

**Prompt (user excerpt):** “Completely remove the unnecessary artifact checksum
mechanism ... Replace Python 3.15.0rc2 with a compatible, stable Python 3.15 release.”

**Evidence:** The [PR #1 finding](https://github.com/yedidea/Bike-Rental-Forecast-Dashboard/pull/1#discussion_r4733850478)
reported that committed LF CSV files did not match hashes calculated on CRLF files.
The original checksum proposal therefore rejected valid unmodified checkouts.

**Response excerpt:** “PR #1 confirms the loading failure: Git converted CSV line
endings, so byte-level checksums rejected otherwise valid artifacts.”

**Decision/correction:** Remove artifact manifests, hash generation/helper,
load-time hash checks, dataset hash field and the artifact-tampering test. Preserve
schema/feature-order validation, source-download verification, package lock hashes,
overwrite protection, saved-model loading and numerical prediction consistency.
Replace the removed test with LF/CRLF parsing and prediction parity for every model
and available variance column. Do not replace checksums with another artifact gate.

An updated local uv 0.13.10 catalog supplied stable CPython 3.15.2. Created fresh
environments and replaced the project's `.venv`; the previous release-candidate
environment was retained only in ignored scratch storage. Updated `.python-version`,
Python requirement, dependency lock and instructions. Re-resolving on 3.15.2 required
no dependency-version changes.

**References:** `prediction.py`, `training.py`, `tests/test_training.py`,
`.python-version`, `pyproject.toml`, `requirements.txt`, README.

**Verification:** Runtime reports 3.15.2 with release level `final`; `uv pip check`
reports all 17 installed packages compatible. The stable full suite passed **92
tests with warnings treated as errors**. Both LF and CRLF model/result tests pass.

## 9. Implementation/checking — observation identity, not row identifiers

**Task:** Repair the definition of equivalent duplicate observations.

**Prompt (coordinator excerpt):** “duplicate equivalence should compare meaningful
observation fields, excluding instant or other row identifiers, retaining one
identical observation and excluding conflicting observations.”

**Response excerpt:** “New identifier regression reproduced old bug (1 failed,
26 passed), then fix gives 27 passed.”

**Decision/correction:** Use the explicit 14-field UCI observation schema, comparing
the fields present in the input. Parsed date/hour define the timestamp group.
`instant` and extra import metadata remain in retained rows but do not create
conflicts. All conflicting observations at a timestamp are still excluded.

**References:** `data.py`, `tests/test_data.py`, regenerated `data_audit.csv`.

**Verification:** The added regression fails against the old full-row comparison.
Corrected data tests pass (27), and combined data/feature tests pass (35). Conflicts
are parametrized over all 14 meaningful fields, including calendar, weather,
components and count. Three-row groups and period/full audit totals reconcile.
The original dataset still has 17,379 retained observations and no exclusions.

## 10. Design/checking — bounded alpha extension and stable numerics

**Task:** Extend the grids without test selection or unnecessary search machinery.

**Prompt (user excerpt):** “Extend the logarithmic search ranges downward ... Choose
settings using Validation MAE only ... Keep the search simple, bounded, and reproducible.”

**Response excerpts:** “The attempted 1e-6 failed the existing 50,000-iteration
limit” and “Descending cyclic warm starts converged for every Lasso penalty through
1e-5 ... at most 262 iterations.”

**Decisions and actual corrections:**

- Initially proposed three additional decades for each model. A full-data Lasso
  alpha=1e-6 trial failed the convergence cap. Restricted the final extension to
  two decades per regression: 33 total candidates including the baseline. This
  is a fixed bound, not an automated search-until-improvement loop.
- The valid 336-row fixture still failed at alpha=1e-5 from a cold start, including
  a trial 100,000-iteration cap (7 setup errors / 6 passes in the integration suite).
  Independent seeded random-coordinate fitting also failed at 1e-5. Descending
  warm starts converged all fixture penalties in at most 262 iterations. Kept
  cyclic selection, the original 50,000 cap, tolerance 1e-5 and warnings-as-errors.
  Each fit is a deep copy of its predecessor, so saved candidates cannot mutate.
  All starts and fits use Training only; validation chooses among them afterward.
- Small Bayesian priors amplified cancellation in dense covariance multiplication.
  An independent rank-one test at alpha=1e-9 failed before the fix: calculated
  coefficient variance 0.039999961853 versus exact 0.03999999999947. Use the saved
  precision Cholesky factor and a triangular solve for the equivalent squared
  norm. Keep the required posterior covariance, mean and intercept prior intact.

**References:** `training.py`, `models.py`, `tests/test_models.py`, `docs/phase1.md`,
regenerated model files and validation results.

**Verification:** Corrected numerical suite: 29 passes with warnings as errors.
Stable full suite: **92 passed in 5.94 seconds**. All 33 candidates converged on the
original 11,539 Training / 2,208 Validation hours. Selected alphas: Ridge 1e-4,
Lasso/Poisson 1e-5, Bayesian 1e-8. Bayesian remains the frozen default, validation
MAE 50.228288913425274. The largest MAE reduction from the previous submission is
0.020796456 rentals/hour for Poisson: no practically meaningful improvement.
The expanded minima still win, and no claim of global optimality is made.

Two full-data runs reproduced the same selections and scores; the second updated
the timing definition in configuration. All 11,040 final saved validation rows,
including distribution parameters, match reloaded models. Three individual
validation forecasts per model match batch predictions. The lecturer's exact
input-history example also matches. No final-test scores were calculated.

Independent read-only source review found no blocker against the PDF/plan. It
confirmed the need to describe Lasso timing as the current warm-started fit only,
excluding predecessor fits and copying; configuration and documentation now do so.

## 11. Final verification — fresh Git checkout

**Task:** Verify the actual versioned models and results after Git line-ending
normalization, with a clean Python environment and no inherited package paths.

**Prompt (user excerpt):** “Verify saved-model loading and prediction consistency
from a fresh checkout ... Verify training/validation separation and absence of
future-data leakage.”

**Decision:** Make a local commit on the existing Phase 1 branch and clone that
revision with `core.autocrlf=false`. Install the hash-locked dependencies and package,
download the original source, run all tests, compare every supplied validation
forecast to loaded-model predictions, and regenerate into a separate directory.
The PR is not merged or pushed as part of this work.

**Executed outcomes:** Local implementation commit
`69b8a84628b23bd6a8b4d48c4f59d16c9328b54d` was cloned into an ignored, separate
directory. Git's shell subprocess was blocked by the Windows sandbox on the first
attempts; rerunning the same local clone with approved sandbox escalation succeeded.
This did not change the source revision or use the working tree as a substitute.

- Clone checkout uses `core.autocrlf=false`; assertions confirm every supplied CSV
  has LF line endings. This reproduces the condition described in PR #1.
- Created a fresh Python 3.15.2 virtual environment, installed the locked packages
  and clone's editable package, and downloaded source independently. Dependency
  compatibility checks pass. `PYTHONPATH` was cleared and Python used `-I`; the
  loaded package path was asserted to be inside the clone's own `src/` directory.
- `python -I -m pytest -q -W error`: **92 passed in 6.01 seconds**. These include
  training-only preprocessing/fits, test-mutation invariance, target/future
  leakage checks and both LF/CRLF persisted-result variants.
- All five supplied models load. All four CSV results parse correctly. All
  **11,040** committed validation prediction rows match loaded predictions,
  including distribution parameters and variances, within `rtol=1e-10, atol=1e-8`.
  Three single-hour predictions per method also match the corresponding rows.
- Training from scratch in the clone reproduced every candidate score (33),
  selected alpha, default, Lasso coefficient, audit count and saved prediction.
  Only measured fit times are excluded from the reproducibility comparison.
- The clone's working tree stayed clean. No saved test-period scores, UI code,
  Phase 2 experiment, remote push or PR merge was introduced.

A final independent read-only review found no material discrepancy between the
four requested fixes, the lecturer's Phase 1 requirements, documentation and
regenerated artifacts. The only environment coverage limitation is that verification
ran on Windows x64; LF/CRLF behavior was tested explicitly, but other operating
systems were not run. The following documentation-only commit records this outcome
without changing the verified code, models or results.
