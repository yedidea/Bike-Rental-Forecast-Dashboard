# Three-minute demonstration

Recording status: **PENDING — `docs/demo.webm` has not yet been recorded and verified.**
The planned [recording link](demo.webm) becomes the submission deliverable only
after the file exists and playback has been checked. The timed script below can
be used for either manual recording or a repeatable automated capture.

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
| **0:00–0:20** | On **Data overview**, show the source counters, then select From **2011-01-02** and To **2011-01-02**. Open **Missing timestamps in this range**. | The source has 17,379 observed hours and 165 missing timestamps overall. This selected day has 23 observations; 05:00 is absent and remains a gap, not a zero. |
| **0:20–0:40** | Navigate to **Forecast one hour**. Select **2012-08-01 08:00** and **Bayesian · default**. Press **Forecast**. Do not reveal the count yet. | The model was fitted on Training and selected on Validation. The forecast is about **664.378 rentals**, using saved parameters. Show the 80% and 95% intervals and the hidden-outcome state. |
| **0:40–1:00** | Scroll to **Inputs used & source provenance**. Point out previous-hour count/weather, previous-day/week counts and the 24-hour source window. | The 07:00 count is **487**, previous-day count **760**, previous-week count **788**, and previous-24-hour mean **300.416667**. Weather is from 07:00 in normalized units. Target-hour count/weather are excluded. |
| **1:00–1:15** | Return to the controls and press **Reveal recorded count**. Show the recorded count and error. Then change the model to **Ridge**. | The recorded count is **681**, with signed/absolute error about **16.622 rentals** for the Bayesian forecast. Changing the model clears both the old forecast and revealed outcome. |
| **1:15–1:40** | Open **Compare models**. Show the fixed full-Test score table and frozen Validation selection. Set the plot to **Bayesian**, **2012-08-01** through **2012-08-01**. | Every main method is scored on the same **3,632 Test hours**. The date/model controls affect the plot and export; they do not change the full-Test table or selected default. The filtered plot contains 24 observed hours. |
| **1:40–1:50** | Press **Download displayed forecasts CSV** and briefly show the browser's saved-download indicator. | This is a real CSV containing exactly the displayed Bayesian/Test/date rows, with original numerical precision. The expected filename is `bayesian_test_2012-08-01_2012-08-01.csv`. |
| **1:50–2:15** | Open **Inspect behaviour → Largest errors**. Choose **#1 · 2012-10-02 08:00**. Show its actual, forecast, error and input evidence. | This frozen-default case recorded **134** rentals against a forecast about **547.795**, an absolute error about **413.795**. Inspect the observed inputs; do not invent an event or causal weather explanation. |
| **2:15–2:35** | Open **Regularisation**. Show both Lasso plots and change **Lasso alpha** to **100**. Briefly show the named coefficient table/intercept. | Eight penalties were compared on Validation. At alpha 100 only **2 predictor coefficients** remain nonzero; the intercept is separate. These are saved fits, not models retrained by the selector. |
| **2:35–2:50** | Open **Interval coverage**. Select **Bayesian**, then **95% interval**. Show overall coverage and the hourly grouping table. | Observed Test coverage is about **83.67%**, below 95%, with mean width about **190.96 rentals**. The original Gaussian endpoints are retained; group sample counts are visible. |
| **2:50–3:00** | Open **Residuals by hour**, briefly show the zero reference line and sample counts, then stop recording. | Positive residuals mean underprediction. The dashboard makes saved-model evidence inspectable while keeping the fitted models and default fixed. |

The mandatory recording moments are the historical forecast, source-input table,
separate revealed outcome, five-model comparison, one error inspection and a CSV
download. If a transition takes longer than rehearsed, shorten the optional Lasso
or residual commentary rather than omit one of those moments.

## Verify the saved recording

- **PENDING:** Confirm duration is approximately three minutes, the file plays from
  beginning to end, and text/charts are readable at normal playback size.
- **PENDING:** Confirm every mandatory moment above is visibly recorded using the
  running app and its actual controls, including the download completing.
- **PENDING:** Inspect the downloaded CSV: 24 Bayesian Test rows dated 2012-08-01,
  matching the displayed series. This check does not regenerate or alter results.
- **PENDING:** Replace the recording-status line above with the actual filename,
  duration, recording date and playback result; update the link in README and the
  Phase 3 checklist if another final format is used.
