# AI development log — Phase 1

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
