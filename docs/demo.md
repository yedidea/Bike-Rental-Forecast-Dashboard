# Three-minute demonstration

Recording status: **VERIFIED — [demo.webm](demo.webm), 2:57.667, recorded 2026-11-30.**
This continuous, silent Chrome capture shows the running application at
1440 × 1000 pixels and 15 frames/second. It includes all four screens, the
separate Forecast/Reveal actions, source inputs, actual CSV download, an error
case and statistical diagnostics. The script below also supports a narrated
manual recording; its timings are approximate transition targets.

## Prepare before recording

1. Follow [README installation](../README.md), obtain `data/raw/hour.csv`, and keep
   the supplied `artifacts/phase1/` and `artifacts/phase2/` directories together.
2. Run `.venv/Scripts/python.exe -m streamlit run app.py` from the repository root.
   Open the local URL printed by Streamlit.
3. Use a browser window about 1440 × 1000 pixels or larger at 100% zoom. Confirm the
   four navigation options are visible. Start on **Data overview** at the top.
4. Open the recorder for that browser window. Use a readable capture resolution
   and save the final capture as `docs/demo.webm`. Prepare the browser's download
   indicator so a real CSV download can be shown during the recording.
5. Rehearse the actions once without recording. Do not fit models, alter results,
   or substitute the static design HTML for the working Streamlit application.

## Timed script — 3:00 total

| Time | Action in the running application | What to explain/show |
|---|---|---|
| **0:00–0:10** | On **Data overview**, show the source counters and hourly plots. | The source has 17,379 observed hours and 165 missing timestamps. Missing observations remain gaps, not zeros. |
| **0:10–0:30** | Navigate to **Forecast one hour**. Select **2012-08-01 08:00** and **Bayesian · default**. Press **Forecast**. Do not reveal the count yet. | The model was fitted on Training and selected on Validation. The forecast is about **664.378 rentals**, using saved parameters. Show the 80% and 95% intervals and the hidden-outcome state. |
| **0:30–0:45** | Scroll to **Inputs used & source provenance**. Point out previous-hour count/weather, previous-day/week counts and the 24-hour source window. | The 07:00 count is **487**, previous-day count **760**, previous-week count **788**, and previous-24-hour mean **300.416667**. Weather is from 07:00 in normalized units. Target-hour count/weather are excluded. |
| **0:45–0:55** | Return to the controls and press **Reveal recorded count**. Show the recorded count and error. Then change the model to **Ridge**. | The recorded count is **681**, with signed/absolute error about **16.622 rentals** for the Bayesian forecast. Changing the model clears both the old forecast and revealed outcome. |
| **0:55–1:15** | Open **Compare models**. Show the fixed full-Test score table and frozen Validation selection. Set the plot to **Bayesian**, **2012-08-01** through **2012-08-01** using the calendar picker. | Every main method is scored on the same **3,632 Test hours**. The date/model controls affect the plot and export; they do not change the full-Test table or selected default. Confirm the caption says 24 observed hours. |
| **1:15–1:35** | Press **Download displayed forecasts CSV**, then open **Displayed forecast rows**. | This is a real CSV containing exactly the displayed Bayesian/Test/date rows, with original numerical precision. The expected filename is `bayesian_test_2012-08-01_2012-08-01.csv`. |
| **1:35–2:15** | Open **Inspect behaviour → Largest errors**. Choose **#1 · 2012-10-02 08:00**. Show its actual, forecast, error and input evidence. | This frozen-default case recorded **134** rentals against a forecast about **547.795**, an absolute error about **413.795**. Inspect the observed inputs; do not invent an event or causal weather explanation. |
| **2:15–2:35** | Open **Regularisation**. Show both Lasso plots and change **Lasso alpha** to **100**. Briefly show the named coefficient table/intercept. | Eight penalties were compared on Validation. At alpha 100 only **2 predictor coefficients** remain nonzero; the intercept is separate. These are saved fits, not models retrained by the selector. |
| **2:35–2:50** | Open **Interval coverage**. Select **Bayesian**, then **95% interval**. Show overall coverage and the hourly grouping table. | Observed Test coverage is about **83.67%**, below 95%, with mean width about **190.96 rentals**. The original Gaussian endpoints are retained; group sample counts are visible. |
| **2:50–3:00** | Open **Residuals by hour**, briefly show the zero reference line and sample counts, then stop recording. | Positive residuals mean underprediction. The dashboard makes saved-model evidence inspectable while keeping the fitted models and default fixed. |

The mandatory recording moments are the historical forecast, source-input table,
separate revealed outcome, five-model comparison, one error inspection and a CSV
download. If a transition takes longer than rehearsed, shorten the optional Lasso
or residual commentary rather than omit one of those moments.

## Executed recording checks

- Chrome read a duration of **177.667 seconds**, dimensions **1440 × 1000**, and
  played from beginning to `ended = true` with no video error (accelerated playback
  was used for the end-to-end decoding check).
- Frames extracted from the final file were inspected at the forecast, input,
  reveal, comparison/export, error-inspection and diagnostic stages. Plot labels
  are readable after the shared chart-spacing correction.
- The real browser download completed as
  `bayesian_test_2012-08-01_2012-08-01.csv`. Every column in all **24 rows** matched
  the corresponding saved Bayesian Test predictions, with no value changes.
- The capture used actual controls and fitted-model outputs throughout. It has
  no narration or substituted data. Earlier rehearsal/capture attempts are not
  submission deliverables.
