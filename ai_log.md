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

## 12. Phase 2 planning — begin from the approved foundation

**Date:** 2026-11-30. **Task:** Implement Phase 2 only, preserving the approved
models and leaving all four dashboard screens for joint design and approval.

**Prompt (user excerpts):** “Phase 1 has been approved. Make sure you are working
from the latest approved Phase 1 code, including all fixes” and “Never use Test
data to select models, tune hyperparameters, or change previously frozen settings.”

**Decision and evidence:** Read the Implementation Plan's Phase 2 and original
lecturer PDF requirements, especially pp. 14–23. The GitHub connector confirmed
PR #1 was merged, with approved head `1539e1e` and merge `e80fdc2`. Fetching origin
confirmed the latest approved source; its tree matched the local Phase 1 fixes.
Created `codex/phase-2-statistical-evaluation` from `origin/main` at that merge.
The current work does not merge, push or change the approved model artifacts.

Use the existing installed NumPy/Pandas/SciPy/sklearn stack and plain functions.
Keep interval construction, statistical calculations, validation experiments,
Test diagnostics and orchestration separate. Reuse the saved full-Ridge candidates
and Lasso coefficient path. Fit only the additional calendar-only Ridge diagnostic,
on Training, and select its penalty independently using Validation MAE.

**References:** `assess.py`, `uncertainty.py`, `evaluation.py`, `experiments.py`,
`diagnostics.py`, README and `docs/phase2.md`. No dependency was added.

## 13. Phase 2 implementation — uncertainty, experiments and error evidence

**Prompt (user excerpt):** “Complete the statistical evaluations, required
experiments, prediction intervals, model comparisons, and error analyses.”

**Response excerpt:** “The evaluation code now separates forecast calculations
from outcome scoring. The required interval and metric calculations pass their
focused tests.”

**Decisions:** Use exact SciPy central quantiles for Poisson and Gaussian intervals,
retaining the raw Gaussian mean and negative endpoints. Compute stable Poisson
loss with natural-log `logpmf`; coverage includes equality and uses each group's
own count. Empty groups have zero samples and unavailable statistics. Count bins
use training linear quantiles, collapsed duplicate cuts and a final overflow bin.
Exact error ties use ascending timestamp. Saved Phase 2 configuration references
the unchanged Phase 1 models/preprocessor and named Lasso coefficients relatively.

The new integration tests share the existing Training fixture, then exercise
schemas, complete common hours, saved statistics, model loading, single-hour
agreement and input provenance. Fit spies prohibit refitting main models or
preprocessing. Test-count/weather mutations must leave Validation results,
experiments, settings/default and earlier forecasts unchanged. Original Phase 1
checks remain in the suite. Removed one unused interval-level constant during
cleanup; no statistical behavior changed.

**Executed evidence:** Initial complete suite: **190 passed in 7.41 seconds**.
Full-data assessment wrote 29,200 prediction rows, five metrics, 108 coverage
groups, 24 hourly residuals, ten largest errors and 120 input-provenance rows.
The three selected failure examples use actual complete histories; no weather
event or other cause was invented. `docs/phase2.md` distinguishes observations
from proposed later validation experiments and retains the frozen settings.

An independent read-only review against the plan/PDF reported: “No actionable
blockers found. Phase 2 code and tests cover the required statistics, experiments,
output schemas, frozen-model replay, validation-only selection, uncertainty edge
cases and error provenance.” It identified the final documentation/verification
as remaining work; those checks are recorded below.

## 14. Phase 2 checking — independent saved-result and reproduction checks

**Prompt (coordinator excerpt):** “Final artifacts now at artifacts/phase2.
Perform independent full-data verification ... compare all 29,200 saved forecasts
including intervals/distribution/variance to fresh loaded bundle outputs ...
Do not use production summarize helpers for verifying same values.”

**Response excerpt:** “Independent full-data verification PASSED ... compared all
29,200 validation/test forecasts and all 198,560 model-output cells ... 25
single-hour replays (5 per model) also matched.”

**Executed outcomes on stable CPython 3.15.2, Windows x64:**

- Generated the final twelve files with `python -m bike_forecast.assess --output
  artifacts/phase2`. Model references load successfully; every saved output cell
  matches reloaded predictions, including unavailable fields, within the unchanged
  `rtol=1e-10, atol=1e-8`. Independently checked SciPy quantiles/log probabilities,
  all five metric rows, all 108 coverage/width groups, all 24 residual groups,
  top-ten ordering/full rows, all 120 provenance rows and all five bins/TV.
- Re-ran the full assessment into ignored `.work/phase2-reproduced`. All eleven
  CSV files match numerically. The configuration matches after resolving relative
  references. The only excluded values are the eight newly measured calendar-only
  fit durations. Original main-model timings remain exactly preserved.
- Final `python -m pytest -q -W error`: **190 passed in 6.91 seconds**, including
  all Phase 1 regressions, lecturer numerical examples and leakage/frozen-fit checks.
- `git diff --quiet origin/main -- artifacts/phase1` passes: no approved model,
  preprocessing object, settings or validation artifact changed. `git diff --check`
  reports no whitespace errors. No artifact checksum mechanism was reintroduced.

**Measured results:** Bayesian remains the Validation-selected default with Test
MAE 48.955438 / RMSE 73.415186; Ridge/Lasso have effectively the same point accuracy.
Poisson MAE is 86.630156 / RMSE 174.703508 and mean negative log probability is
25.714408. Bayesian 80%/95% coverage is 72.41%/83.67%; Poisson is 23.46%/34.77%.
These undercoverage results are reported without recalibration or Test tuning.
Full-input Ridge improves calendar-only Validation MAE by 64.939555 rentals/hour.
Training/Validation binned TV is 0.2574576955. The eight-penalty Lasso path and its
selected alpha 1e-5 remain unchanged.

The ignored verification scripts were one-off independent checks; repository tests
cover the same calculations on controlled fixtures without requiring a download.
README, Phase 2 review notes and the plan's status now describe the actual checkpoint.
The plan retained its existing UTF-16 encoding after the patch tool rejected it as
non-UTF-8; only its status text changed. A final independent read-only documentation
review found no material errors or missing Phase 2 requirements; it confirmed the
saved results, three cases and qualified limitations. Other operating systems and
the future UI have not been tested. Work stops for Phase 2 review; no Phase 3
implementation or merge.

## 15. Phase 3 design — approved Atlas reference and frozen interfaces

**Date:** 2026-11-30. **Prompt (user excerpts):** “I've selected Design C (Atlas)
as the approved UI design” and “Work on a new Phase 3 branch based on the latest
approved Phase 2 code.”

**Response excerpt:** “I’m carrying Atlas’s warm palette, serif headings,
horizontal navigation and card layout into Streamlit. The prototype’s sample-only
controls will be replaced with the complete saved data and real model predictions.”

Read the original PDF requirements, Implementation Plan and `docs/UI desine.html`.
The GitHub connector confirmed PR #2 merged at `ed5813a`, including Phase 2 commit
`f6b7d96`. Fetched origin and created `codex/phase-3-atlas-dashboard` from that merge.
Preserved the supplied HTML as a reference. Native Streamlit controls, Plotly
figures and local Atlas CSS provide real interactions without a separate HTML
application or runtime model fitting. Pinned compatible Streamlit 1.67.0 and
Plotly 7.2.0 and regenerated the hash-locked environment. ReportLab 4.4.9 is an
optional report-generation dependency rather than an app requirement.

**References:** `app.py`, `ui/common.py`, `ui/atlas.css`, `.streamlit/config.toml`,
`pyproject.toml`, `requirements.txt`. Installation succeeds on Python 3.15.2;
`uv pip check` confirms all 46 installed packages are compatible.

## 16. Phase 3 implementation — four screens and controlled reveal

**Prompt (user excerpt):** “Make every control fully functional using the actual
Phase 1 and Phase 2 models, data, and saved results. No mock data or placeholder
functionality.”

**Response excerpt:** “The overview and comparison screens now use the full
dataset and saved results, including real gaps, date filters and CSV exports.”

Implemented four render modules sharing cached fitted objects, parsed result
tables, Atlas styling and forecast-detail displays. The forecast function returns
only model output and input provenance. The separate Reveal action reads the
selected target count. Selection callbacks and a result/selection guard clear
stale forecast and reveal state. Compare exports precisely the filtered saved
Test rows; full metrics remain fixed. Behaviour exposes every coefficient,
candidate, coverage group and error case required by the PDF.

Tests exercise actual app controls through Streamlit AppTest, compare all five
methods against saved predictions, mutate target/future observations, inspect
missing inputs, and fail if any model/preprocessor fit is attempted. Dedicated
checks cover inclusive date filters, gaps versus zero, empty groups, fixed
summaries, all diagnostic selectors and unavailable intervals.

**References:** `ui/overview.py`, `ui/forecast.py`, `ui/compare.py`,
`ui/behaviour.py`, `tests/test_ui.py`, `tests/test_overview_compare.py`,
`tests/test_ui_behaviour.py`. Initial complete Phase 3 suite: **212 passed in
8.94 seconds** with warnings treated as errors.

## 17. Phase 3 checking — real browser and report inspection

**Prompt (user excerpt):** “Verify the entire application against the lecturer's
PDF, including a real browser walkthrough and fresh-install checks.”

**Response excerpt:** “The browser replay produced the saved Bayesian forecast
of 664.378 for 2012-08-01 08:00, then revealed the actual 681 only after the separate
button. Switching models cleared both results correctly.”

Actual corrections during inspection: the first Forecast draft unpacked a period
as a tuple; inspection of the saved configuration showed named boundary fields,
and the implementation was corrected before its workflow tests. Browser visual
inspection showed that current Streamlit markup no longer used an older panel
wrapper selector. Replaced that selector with observed structure, hid decorative
radio circles while preserving keyboard inputs, and restored Atlas card spacing.
Computed styles also revealed Streamlit's 0.6 caption opacity; setting opacity
to 1 preserved the approved readable color. Native widget behavior was retained.

Chrome's sandboxed launch failed and sandboxed HTTP servers were unreachable.
Approved local browser/server execution outside the sandbox allowed the actual
walkthrough. Clicking a radio's intentionally hidden input timed out; clicking
its visible label performed the navigation. No application workaround was added.
One comparison dropdown was reset by a development reload while CSS changed; the
browser check was restarted against the settled page.

The four-part report was built from saved evidence with vector figures and an
actual model-backed Bayesian calculation. All 15 draft pages were rendered and
visually inspected; a caption/page-break overflow was corrected. Final browser,
fresh-checkout, recording and report verification outcomes are recorded in the
following completion entry after execution.

## 18. Phase 3 verification — isolated installation and saved evidence

**Prompt (user excerpt):** “Preserve the existing trained models,
configurations, results, and time-leakage protections. The UI must never retrain
models.”

**Response excerpt:** “The fresh installation also works in Chrome: it forecasts
664.378, keeps the outcome hidden, and reveals 681 only after the separate action.”

Cloned the local Phase 3 branch at `e52b03b` into an isolated ignored directory,
created a new Python 3.15.2 environment, installed hash-locked dependencies, and
independently downloaded the original source. Isolated imports were checked to
come from the clone. All **212 tests passed in 11.49 seconds** with warnings as
errors; **46 packages** passed compatibility checks. All **18,160 Test forecasts**
from loaded models matched saved predictions, variances and available intervals.
The fresh app also passed an actual Chrome Forecast/Reveal check. Working-tree
and clone artifacts were compared with approved Phase 2 commit `ed5813a`; neither
Phase 1 nor Phase 2 outputs changed.

Browser inspection covered four screens and five diagnostic tabs, both selection
resets, unavailable intervals, exact five-row metrics and 24-row Bayesian/Poisson
exports, and a 390-pixel viewport without horizontal overflow. The final caption
rule needed `!important` to override Streamlit; computed opacity is now 1.
All 15 final report pages were rendered and visually inspected; a second build
reproduced the same PDF bytes. Added binary Git attributes for PDF and WebM so
Windows line-ending conversion cannot damage these deliverables.

**References:** `docs/phase3.md`, `README.md`, `report.pdf`,
`scripts/build_report.py`, `.gitattributes`. The final code remains local on
`codex/phase-3-atlas-dashboard`; no push or merge has been performed.

## 19. Phase 3 final visual correction and demonstration

**Prompt (user excerpt):** “Complete the remaining Phase 3 deliverables, including
report.pdf, documentation, automated UI/integration tests, and the approximately
3-minute demo recording where feasible.”

**Response excerpt:** “Frame inspection caught one visual defect: several plot
axis labels were clipped. I’m fixing the shared chart spacing, then checking
desktop and mobile views and refreshing the recording so it shows the corrected
UI.”

The recording rehearsal exposed automation issues rather than prediction
failures: filling date segments alone did not commit the date until the calendar
selection, a visibility assertion ran before the streamed caption appeared, and
an error count existed in both the accessible grid and its summary card. Replaced
those actions with the actual calendar selection, awaited the visible outcome
state and scoped summary-card assertions. A complete working-app recording was
then inspected; its frames exposed clipped Plotly axis labels. Fixed spacing
once in the shared chart helper with automatic margins and title separation,
and visually checked the corrected chart. Restarted the verification server
after its file watcher missed the change during the large isolated-install run.

The complete strict suite passed **212 tests in 8.29 seconds** after that fix.
The clean isolated checkout was updated to final UI code `3f54f11`; its strict
suite passed **212 tests in 8.68 seconds** with imports from the clone and all
frozen artifacts unchanged. The demonstration was re-recorded from the start
against the corrected application. Its final playback and export evidence are
recorded in `docs/demo.md`; earlier attempts are excluded from the deliverables.

The final continuous silent capture is **177.667 seconds**, 1440 × 1000 at 15 fps.
Chrome played it to the end without an error, and extracted frames were inspected
at normal resolution. The captured download's 24 Bayesian rows matched every
saved column exactly. All local deliverables are complete for user review.

**References:** `ui/common.py`, `ui/atlas.css`, `tests/`, `docs/demo.md`,
`docs/phase3.md`. No models were retrained and no Test-based setting changed.
