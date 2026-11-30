"""Build report.pdf from saved evidence; requires reportlab==4.4.9.

Run with the project Python after installing the optional report dependency:
    python scripts/build_report.py
When using another ReportLab runtime, pass --model-python pointing to the
project environment. Models are loaded only to verify the worked replay; no fit
or artifact write occurs. --verification accepts the final executed-check text.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from xml.sax.saxutils import escape

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.graphics.shapes import Drawing, Line, PolyLine, Rect, String, Circle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak


ROOT = Path(__file__).resolve().parents[1]
WIDTH = A4[0] - 88
INK = colors.HexColor("#322C37")
MUTED = colors.HexColor("#61535D")
PAPER = colors.HexColor("#F7F1E9")
RULE = colors.HexColor("#E5D8CD")
ACCENT = colors.HexColor("#A63D25")
VIOLET = colors.HexColor("#51469C")
TEAL = colors.HexColor("#286B55")
WHITE = colors.HexColor("#FFFDFA")
NAMES = {"seasonal_baseline": "Seasonal Baseline", "ridge": "Ridge", "lasso": "Lasso",
         "poisson": "Poisson", "bayesian": "Bayesian"}
STYLES = {
    "title": ParagraphStyle("title", fontName="Times-Bold", fontSize=31, leading=34, textColor=INK, spaceAfter=15),
    "heading": ParagraphStyle("heading", fontName="Times-Bold", fontSize=23, leading=27, textColor=INK, spaceAfter=13),
    "sub": ParagraphStyle("sub", fontName="Helvetica-Bold", fontSize=11, leading=15, textColor=ACCENT, spaceBefore=11, spaceAfter=6),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.7, leading=14, textColor=INK, spaceAfter=9),
    "small": ParagraphStyle("small", fontName="Helvetica", fontSize=8.1, leading=11.3, textColor=MUTED, spaceAfter=7),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.4, leading=11.5, textColor=INK),
    "headcell": ParagraphStyle("headcell", fontName="Helvetica-Bold", fontSize=8.2, leading=11, textColor=WHITE),
    "formula": ParagraphStyle("formula", fontName="Courier", fontSize=9.2, leading=14, textColor=VIOLET, spaceAfter=10),
    "kicker": ParagraphStyle("kicker", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=ACCENT, spaceAfter=8),
}


def read_csv(name):
    with (ROOT / "artifacts/phase2" / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(value, decimals=3):
    return f"{float(value):,.{decimals}f}"


def para(text, style="body"):
    return Paragraph(text, STYLES[style])


def table(headers, rows, widths=None, padding=7):
    data = [[para(escape(str(cell)), "headcell") for cell in headers]]
    data += [[para(escape(str(cell)).replace("\n", "<br/>"), "cell") for cell in row] for row in rows]
    result = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), VIOLET),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, colors.HexColor("#F1E9E0")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), padding), ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
    ]))
    return result


def chart(labels, series, height=190, y_max=None, y_min=0, y_label="", lines=False, target=None, width=WIDTH):
    """Small vector chart with directly labelled axes and a compact legend."""
    drawing = Drawing(width, height)
    left, right, bottom, top = 43, 12, 45, 23
    plot_w, plot_h = width - left - right, height - bottom - top
    values = [float(value) for _, values, _ in series for value in values]
    y_max = y_max if y_max is not None else max(values) * 1.12
    span = y_max - y_min
    def y(value):
        return bottom + (float(value) - y_min) / span * plot_h
    drawing.add(String(left, height - 10, y_label, fontName="Helvetica", fontSize=8, fillColor=MUTED))
    for tick in range(5):
        value = y_min + tick * span / 4
        ypos = y(value)
        drawing.add(Line(left, ypos, width - right, ypos, strokeColor=RULE, strokeWidth=0.5))
        drawing.add(String(left - 6, ypos - 2.5, f"{value:g}", textAnchor="end", fontName="Helvetica", fontSize=7.5, fillColor=MUTED))
    if target is not None:
        drawing.add(Line(left, y(target), width - right, y(target), strokeColor=MUTED, strokeWidth=1, strokeDashArray=[4, 3]))
    slot = plot_w / len(labels)
    if lines:
        for _, data, color in series:
            points = [(left + (i + 0.5) * slot, y(value)) for i, value in enumerate(data)]
            drawing.add(PolyLine([coordinate for point in points for coordinate in point], strokeColor=color, strokeWidth=1.6, fillColor=None))
            if len(labels) <= 8:
                for x, ypos in points:
                    drawing.add(Circle(x, ypos, 2.3, strokeColor=color, fillColor=color))
    else:
        bar_w = slot * 0.72 / len(series)
        for series_index, (_, data, color) in enumerate(series):
            for index, value in enumerate(data):
                xpos = left + index * slot + slot * 0.14 + series_index * bar_w
                low = min(y(0), y(value))
                drawing.add(Rect(xpos, low, bar_w - 1, abs(y(value) - y(0)), fillColor=color, strokeColor=None))
    for index, label in enumerate(labels):
        if len(labels) <= 12 or index % 2 == 0:
            drawing.add(String(left + (index + 0.5) * slot, bottom - 13, str(label), textAnchor="middle", fontName="Helvetica", fontSize=7.6, fillColor=MUTED))
    legend_x = left
    for name, _, color in series:
        drawing.add(Rect(legend_x, 8, 8, 8, fillColor=color, strokeColor=None))
        drawing.add(String(legend_x + 13, 8.5, name, fontName="Helvetica", fontSize=8, fillColor=MUTED))
        legend_x += 13 + len(name) * 4.2 + 25
    return drawing


MODEL_EVIDENCE = r'''
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
from bike_forecast.data import read_and_audit
from bike_forecast.features import build_features
from bike_forecast.prediction import load_bundle
bundle = load_bundle(root / "artifacts/phase2")
observations = read_and_audit(root / "data/raw/hour.csv").observations
target = pd.Timestamp("2012-08-01 08:00")
raw = build_features(observations, pd.DatetimeIndex([target]))
x = bundle.preprocessor.transform(raw)[0]
m = bundle.models["bayesian"].posterior_mean_
groups = {"Intercept": float(m[0]), "Scaled historical inputs": 0.0,
          "Calendar category columns": 0.0, "Binary calendar inputs": 0.0, "Missing flags": 0.0}
for name, value, coefficient in zip(bundle.preprocessor.feature_names_, x, m[1:], strict=True):
    group = "Missing flags" if name.endswith("_missing") else "Binary calendar inputs" if name in ("holiday", "workingday") else "Calendar category columns" if name.startswith(("hour_", "weekday_", "month_")) else "Scaled historical inputs"
    groups[group] += float(value * coefficient)
prediction, details = bundle.forecast_hour(observations, target, "bayesian")
result = prediction.iloc[0].to_dict()
assert abs(sum(groups.values()) - result["raw_mean"]) < 1e-8
saved = pd.read_csv(root / "artifacts/phase2/predictions.csv")
saved = saved.loc[(saved.timestamp == str(target)) & (saved.model == "bayesian")].iloc[0]
for key, value in result.items():
    assert np.isclose(value, saved[key], rtol=1e-10, atol=1e-8)
print(json.dumps({"forecast": result, "actual": int(observations.at[target, "cnt"]),
                  "contributions": groups, "raw": raw.iloc[0].to_dict(),
                  "inputs": json.loads(details.to_json(orient="records", date_format="iso"))}))
'''


def load_evidence(model_python):
    outcome = subprocess.run([str(model_python), "-c", MODEL_EVIDENCE, str(ROOT)], check=True, capture_output=True, text=True)
    return json.loads(outcome.stdout)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(PAPER)
    canvas.rect(0, 0, A4[0], A4[1], stroke=0, fill=1)
    canvas.setStrokeColor(RULE)
    canvas.line(44, 39, A4[0] - 44, 39)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.setFillColor(ACCENT)
    canvas.drawString(44, A4[1] - 29, "RENTAL LAB  /  ATLAS")
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(A4[0] - 44, A4[1] - 29, "FOUNDATIONS OF DATA SCIENCE  /  OPTION B")
    canvas.drawString(44, 25, "Bike Rental Forecast Dashboard  |  Technical report")
    canvas.drawRightString(A4[0] - 44, 25, f"{doc.page:02d}")
    canvas.restoreState()


def build_report(output, model_python, verification):
    config = json.loads((ROOT / "artifacts/phase2/config.json").read_text())
    replay = load_evidence(model_python)
    forecast = replay["forecast"]
    metrics = read_csv("metrics.csv")
    coverage = read_csv("interval_coverage.csv")
    lasso = read_csv("lasso_regularization.csv")
    history = read_csv("history_experiment.csv")
    distribution = read_csv("count_distribution.csv")
    residuals = read_csv("residuals_by_hour.csv")
    errors = read_csv("largest_errors.csv")
    error_inputs = read_csv("largest_error_inputs.csv")
    default = config["default_model"]
    story = []
    def page(part, title, elements):
        if story:
            story.append(PageBreak())
        story.extend([para(part, "kicker"), para(title, "heading"), *elements])

    page("PART 1 / APPLICATION AND DESIGN", "Forecast first. Reveal later.", [
        para("Bike Rental Forecast Dashboard", "title"),
        para("A local Python application for replaying hourly Capital Bikeshare forecasts, comparing five statistical methods and investigating their uncertainty and errors."),
        table(["Training observations", "Validation observations", "Final-test observations"], [["11,539", "2,208", "3,632"]], [WIDTH / 3] * 3),
        Spacer(1, 15),
        para("The analyst's task", "sub"),
        para("An operations analyst selects a recorded test hour and asks what could have been forecast at its start. The target is the system-wide rental count during that hour. At 08:00, the 07:00 count and weather are available; the 08:00 outcome and observed weather are not. The application forecasts before a separate action reveals the recorded result."),
        table(["Screen", "Analyst action and evidence"], [
            ["Data overview", "Explore source rows, readable field definitions, gaps, date-filtered hourly patterns, audit downloads and the fixed Training/Validation count distribution."],
            ["Forecast one hour", "Choose a recorded Test hour and model; calculate a frozen-model forecast, inspect source inputs/settings, then reveal the outcome and errors."],
            ["Compare models", "Read validation selection and fixed full-test scores; filter an actual-versus-predicted plot and export its displayed rows; inspect Poisson probability loss."],
            ["Inspect model behaviour", "Explore Lasso sparsity, the Ridge history experiment, interval coverage, largest errors with provenance, and signed residuals by hour."],
        ], [130, WIDTH - 130]),
        para("What the evidence says", "sub"),
        para("Bayesian, Ridge and Lasso have effectively identical Test point accuracy: approximately <b>48.96 MAE</b> and <b>73.42 RMSE</b>. Bayesian is the frozen Validation-selected default. Its 95% intervals cover only <b>83.67%</b> of Test outcomes; Poisson's cover <b>34.77%</b>. Accurate point forecasts therefore do not imply reliable uncertainty intervals."),
        para("Evidence base: original UCI hour.csv; approved frozen artifacts/phase1; statistical outputs in artifacts/phase2. This report uses measured results, not values embedded in the HTML design prototype.", "small"),
    ])

    page("PART 1 / APPLICATION AND DESIGN", "One forecasting path, four views", [
        para("The approved Atlas direction is expressed through warm paper surfaces, editorial headings, terracotta/purple accents and a consistent four-screen navigation. Streamlit supplies the working controls and Plotly the interactive plots; the HTML prototype serves as visual guidance rather than the application's data source."),
        table(["Module boundary", "Inputs -> outputs / responsibility"], [
            ["data.py", "Original hourly CSV -> validated, sorted observations and an audit table; chronological period assignment."],
            ["features.py + preprocessing.py", "Target timestamps and completed history -> raw feature rows/provenance -> the saved 59-column numeric representation."],
            ["models.py + prediction.py", "Permitted inputs and saved fitted state -> raw/scored means, distribution parameters and forecast input details."],
            ["uncertainty.py + evaluation.py", "Predictive parameters -> intervals; only the separate evaluation functions receive actual outcomes for scores."],
            ["training.py + assess.py", "Offline fit/Validation selection and frozen replay -> reproducible models, configuration, CSV results and diagnostics."],
            ["app.py + ui/common.py", "Load shared DashboardData and cached read-only models/results; route horizontal navigation to the four screen modules."],
            ["ui/overview.py, forecast.py, compare.py, behaviour.py", "User selections and saved results -> plots, tables, CSV downloads and per-session forecast/reveal state."],
        ], [153, WIDTH - 153]),
        para("Decision 1: isolate forecast and reveal state", "sub"),
        para("A forecast belongs to one session, target timestamp and selected model. Changing either selection clears the old prediction and revealed outcome. The reveal action is enabled only after a corresponding forecast exists. This was chosen over a single combined forecast/outcome action or shared global state: it enforces the historical task and prevents stale results from being presented for a new selection."),
        para("Decision 2: reuse the frozen prediction bundle", "sub"),
        para("The app calls the same loaded-model path used by offline evaluation. It does not retrain on interaction or approximate predictions from embedded HTML samples. This avoids changing settings during inspection and makes single-hour predictions checkable against saved rows. Cached read-only data/model loading is separate from session-specific forecast/reveal state."),
        para("Operational behavior", "sub"),
        para("Full-test score tables remain fixed when a plot's model/date filter changes. A displayed-data download uses that exact selection. Missing hours stay gaps; models without intervals show unavailable values. Invalid or unavailable selections produce a clear message rather than a fabricated zero."),
    ])

    replay_rows = []
    readable = {"cnt_lag_1h": "Previous hour count", "cnt_lag_24h": "Previous day count", "cnt_lag_168h": "Previous week count",
                "cnt_mean_24h": "Previous 24-hour mean", "temp_lag_1h": "Earlier temperature", "hum_lag_1h": "Earlier humidity", "windspeed_lag_1h": "Earlier wind speed"}
    for item in replay["inputs"]:
        start = item["source_start"].replace("T", " ")[:16]
        end = item["source_end"].replace("T", " ")[:16]
        replay_rows.append([readable[item["feature"]], number(item["raw_value"], 4), start if start == end else f"{start}\nto {end}", "No / none"])
    page("PART 1 / COMPLETE HISTORICAL REPLAY", "2012-08-01 at 08:00", [
        para("<b>1. Issue time.</b> Forecast the rentals during 08:00-08:59 using the saved Bayesian model. Calendar inputs are hour=8, weekday=3 (Wednesday, Sunday=0), month=8, holiday=0 and workingday=1. The target-hour count and weather stay outside prediction."),
        table(["Historical predictor", "Raw value", "Completed source hour / range", "Missing / replacement"], replay_rows, [135, 65, 188, WIDTH - 388]),
        para("Weather values retain UCI's normalized units. All 24 observations required for the mean are available. All seven missingness flags are false, so no median replacement is applied. The same saved transformation produces the model's 59 inputs.", "small"),
        para("2. Apply the saved model", "sub"),
        table(["Output before reveal", "Value"], [
            ["Raw mean = scored point forecast", number(forecast["raw_mean"], 6)],
            ["Central 80% interval", f"[{number(forecast['lower_80'])}, {number(forecast['upper_80'])}]"],
            ["Central 95% interval", f"[{number(forecast['lower_95'])}, {number(forecast['upper_95'])}]"],
            ["Saved configuration", "Bayesian prior precision alpha=1e-8; training noise variance=2359.961045"],
        ], [240, WIDTH - 240]),
        para("3. Reveal the recorded outcome", "sub"),
        para(f"The separate reveal action reads <b>{replay['actual']} rentals</b>. Signed residual = actual - forecast = <b>+{number(replay['actual'] - forecast['point_forecast'], 6)}</b>; the absolute error is the same positive number. The outcome lies inside both saved intervals. At 09:00, the completed 08:00 count can become history without changing any fitted parameter."),
        para("Reproducibility: the report generator loads the frozen bundle, reconstructs this hour, verifies agreement with predictions.csv at rtol=1e-10 / atol=1e-8, and recomputes the coefficient-group calculation shown in Part 2.", "small"),
    ])

    page("PART 2 / DATA AND MODELLING", "Observed hours are not a complete calendar", [
        para("The UCI Bike Sharing hourly file describes system-wide Capital Bikeshare rentals in 2011-2012. It contains <b>17,379 rows</b> across <b>17,544 expected hours</b>: <b>165 timestamps are absent</b>. The audit finds no duplicate timestamps, invalid targets, exclusions or invalid normalized weather in this supplied source. Genuine recorded zeroes are supported, although the original file contains none."),
        table(["Period (inclusive dates)", "Expected", "Observed", "Missing", "Role"], [
            ["2011-01-01 to 2012-04-30", "11,664", "11,539", "125", "Fit models and preprocessing"],
            ["2012-05-01 to 2012-07-31", "2,208", "2,208", "0", "Select configurations/default"],
            ["2012-08-01 to 2012-12-31", "3,672", "3,632", "40", "Evaluate frozen forecasts"],
        ], [164, 58, 58, 53, WIDTH - 333]),
        para("Audit and exclusion rules", "sub"),
        para("Timestamps are parsed from dteday and integer hr, sorted and compared with a complete hourly calendar. Targets must be finite, nonnegative integer counts. Equivalent UCI observations at the same timestamp retain one row; differing row IDs or import metadata alone do not create a conflict. Conflicting observation groups and invalid timestamps/targets are excluded with counted reasons. Invalid weather becomes missing history; invalid binary calendar fields fail clearly. Original source files remain unchanged."),
        para("Exact history, not the previous CSV row", "sub"),
        para("For target t, count lags use exactly t-1, t-24 and t-168 hours. The previous-day mean requires all 24 counts from t-24 through t-1. Earlier temperature, humidity and wind come from t-1. For the real 2011-01-02 06:00 example, 05:00 is absent; the 04:00 row cannot substitute for the one-hour lag. Missing targets are never imputed or scored."),
        para("Training-only transformation", "sub"),
        para("Seven historical predictors receive their own Training median, followed by Training-fitted mean/standard-deviation scaling. Seven explicit binary flags preserve missingness before replacement. Hour, weekday and month use full Training-fitted one-hot encoding; holiday and workingday remain binary. The saved order is 7 scaled history + 43 categorical columns + 2 calendar flags + 7 missing flags = <b>59 columns</b>."),
        para("Constant numeric columns use scale 1; unseen valid categories map to an all-zero one-hot block. An entirely missing training predictor raises an error because no training median exists. Source times, missing flags and replacement values remain inspectable. No predictor uses instant, casual, registered, the target count or target-hour observed weather."),
        para("Screen / evidence: Data overview; artifacts/phase2/data_audit.csv; docs/data_dictionary.md; data.py, features.py and preprocessing.py.", "small"),
    ])

    selected = config["selected_settings"]
    page("PART 2 / FIVE METHODS AND SELECTION", "Fit earlier. Choose later. Freeze once.", [
        table(["Method", "Statistical definition"], [
            ["Seasonal Baseline", "Training mean cnt grouped by (hour, workingday), with group sample counts. An unseen pair uses the overall Training mean."],
            ["Ridge", "Linear raw mean b + x^T w with L2 coefficient penalty. An unpenalized intercept and the full shared representation."],
            ["Lasso", "Linear raw mean b + x^T w with L1 coefficient penalty; some predictor coefficients become exactly zero."],
            ["Poisson", "Log-link mean mu=exp(b + x^T w), L2 penalty and conditional Poisson count law with variance equal to mu."],
            ["Bayesian linear", "Zero-mean Gaussian prior beta ~ N(0, I/alpha), including the intercept, and Gaussian observation noise with training-estimated variance sigma2."],
        ], [111, WIDTH - 111]),
        para("Saved Validation choices", "sub"),
        table(["Method", "Selected alpha", "Validation MAE", "Candidates"], [
            [NAMES[name] + (" *" if name == default else ""), "n/a" if selected[name]["alpha"] is None else f"{selected[name]['alpha']:g}", number(selected[name]["validation_mae"], 9), "1" if name == "seasonal_baseline" else str(len(config["candidate_grids"][name]))]
            for name in NAMES
        ], [150, 100, 150, WIDTH - 400]),
        para("* Bayesian is the frozen default. All 33 candidates fit the same 11,539 Training targets and score the same 2,208 Validation targets. No model is refitted on Validation after selection.", "small"),
        para("Search, scoring and deterministic decisions", "sub"),
        para("The bounded logarithmic grids are Ridge 1e-4 to 1000, Lasso 1e-5 to 100, Poisson 1e-5 to 10 and Bayesian prior precision 1e-8 to 1. Each selected regression setting lies at its grid's lower edge: these are best tested settings, not proven optima. A reviewed expansion of two decades produced only small validation gains; it did not justify unbounded search."),
        para("Validation MAE uses fractional predictions, with negative Ridge/Lasso/Bayesian point forecasts clipped to zero. Raw means remain separately available. Exact within-method ties choose smaller alpha; exact cross-method ties prefer Baseline, Ridge, Lasso, Poisson, then Bayesian. Bayesian's approximately 0.000000614 MAE advantage over Ridge determines the saved choice but is not a meaningful practical advantage."),
        para("Deterministic numerical fits use one thread. Convergence warnings fail training. Lasso uses descending Training-only warm starts and copies each fitted candidate; its objective and tolerance are unchanged. Equal numeric alpha values across estimators do not imply equal regularization because objective scaling differs.", "small"),
    ])

    contribution_rows = [[name, number(value, 6)] for name, value in replay["contributions"].items()]
    contribution_rows.append(["Sum = raw predictive mean", number(forecast["raw_mean"], 6)])
    page("PART 2 / ACTUAL BAYESIAN CALCULATION", "Uncertainty has two separate sources", [
        para("Let Phi be the 11,539 by 60 training design matrix: the shared 59 inputs plus a leading intercept. The prior precision is alpha=1e-8 and the estimated observation-noise variance is sigma2=2359.9610447020673. The intercept receives the same stated prior as all other coefficients."),
        para("A = alpha I + Phi^T Phi / sigma2<br/>A m = Phi^T y / sigma2;  A S = I<br/>mu = phi^T m;  v = sigma2 + phi^T S phi", "formula"),
        para("Noise is estimated from Training-only ordinary least squares residual sum of squares divided by n minus numerical rank; a 1e-8 floor handles a perfect fit. Rank accounts for redundant one-hot columns. Cholesky solves produce the posterior mean/covariance. Coefficient variance is evaluated as ||L^-1 phi|| squared when A=L L^T, avoiding cancellation under a weak prior."),
        para("Worked input: 2012-08-01 08:00", "sub"),
        table(["Contribution from saved coefficients", "Rentals"], contribution_rows, [WIDTH - 145, 145]),
        para("The grouped dot products above use the actual saved coefficients and the actual transformed replay input. They are not invented coefficient examples. All missing flags are zero for this hour.", "small"),
        para(f"Coefficient variance = <b>{number(forecast['coefficient_variance'], 9)}</b><br/>Noise variance = <b>{number(forecast['noise_variance'], 9)}</b><br/>Total variance = {number(forecast['noise_variance'], 9)} + {number(forecast['coefficient_variance'], 9)} = <b>{number(forecast['total_variance'], 9)}</b><br/>Predictive standard deviation = sqrt(total variance) = <b>{number(math.sqrt(forecast['total_variance']), 6)}</b> rentals."),
        para(f"The central 80% interval is {number(forecast['raw_mean'], 6)} +/- 1.281551566 x {number(math.sqrt(forecast['total_variance']), 6)} = [{number(forecast['lower_80'])}, {number(forecast['upper_80'])}]. The 95% multiplier is 1.959963985. Exact SciPy quantiles are used in saved outputs."),
        para("Distribution rule: the Gaussian mean remains raw even when a scored point forecast is clipped to zero. Negative interval endpoints are retained. These are intervals for a future observation, not just confidence intervals for the mean. Gaussian count approximation and constant noise are limitations assessed in Parts 3 and 4.", "small"),
    ])

    page("PART 3 / POINT ACCURACY AND PROBABILITY", "Similar linear forecasts, different count behavior", [
        para("Every Test score uses the same 3,632 observed hours from August through December 2012. The 40 missing hours have no fabricated targets. Test information never reselects the default, hyperparameters or preprocessing."),
        table(["Method", "MAE", "RMSE", "n", "Fit seconds"], [[NAMES[row["model"]] + (" *" if row["model"] == default else ""), number(row["mae"], 6), number(row["rmse"], 6), row["n_test"], number(row["training_time_seconds"], 6)] for row in metrics], [130, 105, 105, 55, WIDTH - 395]),
        Spacer(1, 12),
        chart(["Baseline", "Ridge", "Lasso", "Poisson", "Bayesian"], [("MAE", [float(row["mae"]) for row in metrics], ACCENT), ("RMSE", [float(row["rmse"]) for row in metrics], VIOLET)], y_max=200, y_label="Rentals per hourly observation"),
        para("Figure 1. Fixed Test errors. The asterisk identifies the Validation-selected default. The three linear methods have effectively identical point accuracy; tiny differences are not evidence of a substantive ranking.", "small"),
        para("Interpretation", "sub"),
        para("Ridge, Lasso and Bayesian reduce MAE substantially relative to the seasonal lookup. Poisson improves baseline MAE but has worse RMSE: its errors include larger extremes. RMSE emphasizes large errors by squaring them; these two metrics therefore expose different behavior."),
        para("Poisson probability score", "sub"),
        para("Mean negative log probability is <b>25.714408 nats/hour</b> over 3,632 Test outcomes. Each loss is -log Poisson(actual; fitted mean), computed with a stable logpmf rather than a large factorial or rounded mean. This is a discrete count score; no Gaussian density is substituted or compared."),
        para("Timing is the original selected estimator's fit call only, excluding preprocessing, search, prediction, serialization and Bayesian noise estimation. Lasso time covers its individual warm-started fit, not predecessor fits. These single-run measurements are descriptive, not a speed benchmark. Screen / evidence: Compare models; metrics.csv and predictions.csv.", "small"),
    ])

    overall = [row for row in coverage if row["group_by"] == "overall"]
    hourly80 = {model: [float(row["coverage"]) * 100 for row in coverage if row["model"] == model and row["group_by"] == "hour" and float(row["nominal_level"]) == .8] for model in ("poisson", "bayesian")}
    page("PART 3 / UNCERTAINTY AUDIT", "Nominal coverage is not observed reliability", [
        table(["Model", "Nominal", "Observed Test coverage", "Mean width"], [[NAMES[row["model"]], f"{float(row['nominal_level']) * 100:.0f}%", f"{float(row['coverage']) * 100:.2f}%", number(row["mean_width"], 2)] for row in overall], [112, 75, 175, WIDTH - 362]),
        Spacer(1, 12),
        chart([f"{hour:02d}" for hour in range(24)], [("Poisson 80%", hourly80["poisson"], ACCENT), ("Bayesian 80%", hourly80["bayesian"], VIOLET)], y_max=100, lines=True, target=80, y_label="Observed coverage (%) by target hour"),
        para("Figure 2. Coverage of the saved 80% intervals; dashed line is nominal 80%. Each hour has its own sample count (148-152). Endpoints count as covered. No interval is recalibrated using Test outcomes.", "small"),
        para("Time-of-day differences matter", "sub"),
        para("Bayesian 80% / 95% coverage is only <b>13.25% / 29.80%</b> at 09:00 (n=151) and <b>17.76% / 28.29%</b> at 17:00 (n=152), while 80% coverage reaches 100% at 03:00 and 04:00. Its hourly mean 80% widths range only 124.82-124.96. Fixed training noise dominates coefficient uncertainty, yielding almost constant widths despite strongly different errors."),
        para("Poisson's 80% / 95% coverage at 07:00 is 1.99% / 1.99% (n=151). On working days (n=2,457), coverage is 26.09% / 38.91%; on nonworking days (n=1,175), it is 17.96% / 26.13%. Bayesian's corresponding groups are 73.02% / 83.96% and 71.15% / 83.06%."),
        para("Both interval constructions under-cover overall. Poisson assumes variance equal to its fitted mean and excludes coefficient-estimation uncertainty; inaccurate means and overly narrow distributions can both contribute. The audit does not isolate one cause. Bayesian's Gaussian approximation produces negative lower endpoints in 878 of its 80% intervals and 1,097 of its 95% intervals; those endpoints remain in calculations and exports."),
        para("Screen / evidence: Inspect model behaviour - Interval coverage; interval_coverage.csv (108 groups), metrics.csv and the original endpoints in predictions.csv. Width is upper minus lower in rentals; unavailable or empty groups are never reported as zero coverage.", "small"),
    ])

    small_width = (WIDTH - 12) / 2
    lasso_labels = [f"{float(row['alpha']):g}" for row in lasso]
    plots = Table([[chart(lasso_labels, [("Validation MAE", [float(row["validation_mae"]) for row in lasso], ACCENT)], width=small_width, y_max=180, height=165, lines=True, y_label="MAE (rentals)"), chart(lasso_labels, [("Nonzero predictors", [float(row["nonzero_coefficients"]) for row in lasso], VIOLET)], width=small_width, y_max=60, height=165, lines=True, y_label="Count out of 59")]], colWidths=[small_width + 6] * 2)
    plots.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    page("PART 3 / VALIDATION EXPERIMENTS", "Regularization and the value of history", [
        plots,
        para("Figure 3. Eight Lasso penalties, equally spaced in log10 alpha. The selected alpha is 1e-5 (leftmost point). Nonzero counts exclude the intercept and use abs(coefficient) > 1e-8.", "small"),
        table(["Lasso alpha", "Validation MAE", "Nonzero predictors"], [[f"{float(row['alpha']):g}" + (" *" if row["selected"] == "True" else ""), number(row["validation_mae"], 6), row["nonzero_coefficients"]] for row in lasso], [130, 185, WIDTH - 315], padding=5),
        para("Here, stronger penalties make the fit sparser while worsening Validation MAE. The transformed cnt_mean_24h coefficient moves from -2.339566 at alpha=1e-5 to zero at 1; temp_lag_1h moves from 11.627225 to zero at 10. Correlated inputs can redistribute weights, so coefficient signs or zeros do not establish causal effects."),
        para("Does completed-hour information help?", "sub"),
        table(["Ridge input set", "Selected alpha", "Validation MAE"], [[row["input_set"].replace("_", " "), f"{float(row['selected_alpha']):g}", number(row["validation_mae"], 6)] for row in history], [220, 110, WIDTH - 330]),
        para("Each variant selects independently from the same eight positive penalties using the same 11,539 Training and 2,208 Validation targets. Calendar-only MAE minus full-input MAE is <b>64.939555 rentals/hour</b>, a 56.39% reduction relative to calendar-only Ridge. The full model adds both rental history and earlier weather; this experiment does not separate their effects or establish causality."),
        para("Screens / evidence: Inspect model behaviour - Regularization and History experiment; lasso_regularization.csv, unchanged Phase 1 named coefficient path, history_experiment.csv and validation_results.csv. The calendar-only diagnostic is not a sixth main forecast model.", "small"),
    ])

    distribution_labels = ["0-23", "24-81", "82-154", "155-263", "264+"]
    page("PART 3 / DISTRIBUTION COMPARISON", "Validation contains more high-count hours", [
        para("Bins are defined once from Training's 20th, 40th, 60th and 80th percentiles, using linear interpolation: <b>23, 81, 154 and 263</b>. These boundaries are frozen before Validation comparison. Duplicate boundaries collapse deterministically; the first bin includes zero and the final bin has no upper bound."),
        chart(distribution_labels, [("Training", [float(row["training_proportion"]) * 100 for row in distribution], ACCENT), ("Validation", [float(row["validation_proportion"]) * 100 for row in distribution], VIOLET)], height=220, y_max=50, y_label="Observed-hour proportion (%)"),
        para("Figure 4. Common training-defined count bins. Each period is normalized by its own observed-hour count; this is not a plot of a model's predictive distribution.", "small"),
        table(["Count range", "Train n", "Train %", "Validation n", "Validation %"], [[label, f"{int(row['training_count']):,}", f"{float(row['training_proportion']) * 100:.4f}", f"{int(row['validation_count']):,}", f"{float(row['validation_proportion']) * 100:.4f}"] for label, row in zip(distribution_labels, distribution, strict=True)] + [["Total", "11,539", "100", "2,208", "100"]], [110, 85, 95, 105, WIDTH - 395]),
        para("TV = 0.5 x sum |Training proportion - Validation proportion|<br/>TV = 0.2574576955", "formula"),
        para("The 264-and-above range rises from <b>19.9064%</b> to <b>45.6522%</b>, an increase of 25.7458 percentage points. The largest decline is in 82-154, down 10.9544 points. Validation puts substantially more weight on high-demand hours than Training."),
        para("This shift provides context for the limited calendar-only forecasts and the value of recent history, but the comparison does not prove what caused errors or identify a causal weather effect. TV depends on the chosen boundaries. Test counts play no role in this experiment."),
        para("Screen / evidence: Data overview - Count distribution; count_distribution.csv and config.json. This panel always uses the complete fixed Training and Validation periods, regardless of date filters elsewhere.", "small"),
    ])

    page("PART 3 / DEFAULT-MODEL ERRORS", "The average hides transition-hour bias", [
        chart([f"{int(row['hour']):02d}" for row in residuals], [("Actual minus forecast", [float(row["mean_signed_residual"]) for row in residuals], VIOLET)], y_min=-60, y_max=60, height=180, target=0, y_label="Mean signed residual (rentals) / Bayesian"),
        para("Figure 5. Full-Test default-model residuals with a zero reference. Positive means underprediction; negative means overprediction. Every hour contributes 148-152 observations. Opposing errors can cancel in this signed mean.", "small"),
        para("Mean residuals are +50.08 at 07:00, +45.86 at 08:00, -45.39 at 09:00 and +36.34 at 17:00. These patterns suggest time-dependent response limitations worth evaluating later; they do not identify an external event or prove a causal explanation."),
        table(["Rank", "Test timestamp", "Actual", "Forecast", "Signed error"], [[row["rank"], row["timestamp"][:16], row["actual_count"], number(row["point_forecast"], 2), f"{float(row['signed_residual']):+.2f}"] for row in errors], [40, 162, 66, 99, WIDTH - 367]),
        para("The ten cases are ranked by absolute error for the <b>Validation-selected Bayesian default</b>, with ascending timestamp breaking exact ties. All 70 historical input values across these cases are observed: these are not failures caused by median replacement. The three highest-ranked cases are examined next."),
        para("Screens / evidence: Inspect model behaviour - Largest errors and Residuals by hour; largest_errors.csv, largest_error_inputs.csv and residuals_by_hour.csv. Selecting an error exposes the same timestamp, model, inputs, sources and saved uncertainty.", "small"),
    ])

    case_elements = []
    explanations = [
        "The count fell from 260 in the completed previous hour to 134, despite corresponding day/week counts of 784/805. The forecast stayed high. The observed record establishes the drop, but not its cause.",
        "Rentals jumped from 495 to 967. The corresponding previous day was already high at 898, whereas the previous week was 338. The additive forecast of 576.19 missed much of this increase.",
        "Rentals fell sharply from 512 to 114 while day/week history remained near 470/462. High previous-hour humidity is observed, but this alone does not establish a weather cause or reveal what occurred during the target hour.",
    ]
    for index, row in enumerate(errors[:3]):
        values = {item["feature"]: item for item in error_inputs if item["timestamp"] == row["timestamp"]}
        case_elements.append(para(f"Case {index + 1}: {row['timestamp'][:16]}", "sub"))
        case_elements.append(para(f"<b>Actual {row['actual_count']}; forecast {number(row['point_forecast'], 3)}; signed residual {float(row['signed_residual']):+.3f}.</b> "
            f"Calendar: weekday={row['weekday']} (Sunday=0), month={row['month']}, holiday={row['holiday']}, workingday={row['workingday']}. "
            f"80% interval [{number(row['lower_80'], 2)}, {number(row['upper_80'], 2)}]; 95% [{number(row['lower_95'], 2)}, {number(row['upper_95'], 2)}]. Both miss the recorded outcome."))
        case_elements.append(para("Historical counts at t-1 / t-24 / t-168: <b>" + " / ".join(number(values[key]["raw_value"], 0) for key in ["cnt_lag_1h", "cnt_lag_24h", "cnt_lag_168h"]) + "</b>; complete preceding 24-hour mean: <b>" + number(values["cnt_mean_24h"]["raw_value"], 4) + "</b>. Previous-hour normalized temperature / humidity / wind: " + " / ".join(number(values[key]["raw_value"], 4) for key in ["temp_lag_1h", "hum_lag_1h", "windspeed_lag_1h"]) + ". No historical value is missing and no replacement is used."))
        case_elements.append(para(explanations[index]))
    case_elements.append(para("Source-time interpretation is identical across cases: t-1 for previous count/weather; the same target hour one day and one week earlier; and every hour from t-24 through t-1 for the mean. Exact timestamps are retained in largest_error_inputs.csv. No future observation explains or modifies a forecast.", "small"))
    page("PART 4 / LIMITATIONS AND IMPROVEMENTS", "Three recorded failures, no invented causes", case_elements)

    page("PART 4 / IMPROVEMENT PROPOSALS", "What a later validation study could test", [
        table(["Observed limitation", "Proposed change and affected code", "How to evaluate later"], [
            ["Peak-hour bias and sudden changes despite complete history", "Test hour-by-workingday and hour-by-history interactions, or additional completed-hour trend inputs. Affects features.py, preprocessing.py and training.py.", "Use a new chronological validation protocol; compare MAE/RMSE and hourly signed residuals on identical targets. Preserve input availability and avoid tuning on this final Test period."],
            ["Almost constant Bayesian widths under-cover peak hours", "Investigate hour-dependent residual scales or calibration using a separate calibration period. Affects models.py / uncertainty.py and assessment configuration.", "Compare nominal versus observed coverage together with width, by hour and workday. Use held-out temporal calibration/evaluation; retain raw endpoints and explicit assumptions."],
            ["Poisson distribution under-covers, with large occasional errors", "Investigate an overdispersed count law and review mean-model specification. Affects model fitting, probability/interval calculations and evaluation.", "On later validation data, compare point scores, coverage/width and compatible count log-probability scores. Do not attribute all failure to dispersion alone."],
        ], [132, 189, WIDTH - 321]),
        para("These are proposals, not implemented improvements", "sub"),
        para("The submitted settings, coefficients, medians, encoder/scaler and default remain frozen. The mandatory five models and feature set are retained. New variants would be a separate later study, not an alteration of the reported benchmark."),
        para("Assumptions and limits of the evidence", "sub"),
        para("Completed-hour observations are assumed available immediately when an hour ends. Counts are system-wide, not station-level supply decisions. Data are historical, the final test spans only five months, and missing timestamps cannot be treated as observed zeroes. Gaussian forecasts can assign probability to negative counts; Poisson fixes variance to its fitted mean. Observed distribution changes, coefficient signs and error-case context do not establish causation."),
        para("The small numerical differences among linear methods do not justify claiming one is statistically superior. Hyperparameter choices remain lower-grid-boundary choices. Fit-time figures are single-run measurements. Other operating systems have not been verified; the tested application environment is stable CPython 3.15.2 on Windows x64."),
    ])

    page("PART 4 / VERIFICATION AND REPRODUCIBILITY", "Evidence that the software follows the task", [
        table(["Check", "Executed evidence"], [
            ["Time availability", "Fixtures mutate target count/weather and later rows without changing an earlier forecast; eligible prior observations change only their proper inputs. Missing hours and genuine zeroes remain distinct."],
            ["Independent numerical examples", "Counts 1-24 give mean 12.5; incomplete window is missing. Lecturer MAE=2 and RMSE=sqrt(14/3); inclusive coverage=2/3. Bayesian toy mean=4, coefficient variance=2, noise=1, total=3."],
            ["Frozen state and persistence", "Test-data mutations do not change fits/default. Save/reload and LF/CRLF checks preserve predictions and feature ordering. Phase 1 artifacts stayed unchanged during Phase 2."],
            ["Full saved-result verification", "All 29,200 forecasts and 198,560 output cells match loaded models; 25 single-hour replays match. Independently checked all 5 metric rows, 108 coverage groups, 24 residual groups, top 10 errors, 120 provenance rows and 5 distribution bins."],
            ["Phase 2 automated suite", "190 tests passed with warnings treated as errors on Python 3.15.2. A repeated full assessment reproduced all statistical outputs, excluding newly measured diagnostic fit times."],
            ["Phase 3 final checks", verification],
        ], [143, WIDTH - 143]),
        para("Genuine AI-assisted development", "sub"),
        para("The repository's ai_log.md records real design, implementation and checking exchanges. Corrected proposals include custom sklearn fitted-state checks incompatible with plain classes, deprecated pandas calendar access, Lasso cold-start nonconvergence at weak penalties, and cancellation-prone Bayesian variance arithmetic. The repairs were followed by executed tests; generated-artifact checksum gates were removed after review in favor of numerical reload consistency. No runtime conversational model makes forecasts."),
        para("Run and reproduce", "sub"),
        para("Install the locked requirements and local package in Python 3.15.2; obtain hour.csv with python -m bike_forecast.download. Reproduce model fitting with python -m bike_forecast.training into a new empty directory, and frozen evaluation with python -m bike_forecast.assess. Run python -I -m pytest -q -W error. Start with python -m streamlit run app.py. Regenerate this PDF with python scripts/build_report.py after installing reportlab==4.4.9."),
        para("Both training and assessment refuse a nonempty output directory. Phase 2 references the approved Phase 1 objects by relative paths; keep those directories together. The report generator verifies its actual replay against saved results and does not fit or modify models.", "small"),
    ])

    page("SOURCES AND DELIVERABLE MAP", "Trace each claim to its evidence", [
        table(["Evidence / deliverable", "Location and purpose"], [
            ["Primary assignment", "FoDS_Final_Project_B_Classical.pdf, especially pp. 3-14 (data/models), 16-23 (evaluation/checks), 24-25 (AI log/submission)."],
            ["Planning and design", "IMPLEMENTATION PLAN.md; docs/UI desine.html is the approved Atlas visual reference, not executable model evidence."],
            ["Fitted models and selection", "artifacts/phase1/models/; config.json; validation_results.csv; lasso_coefficients.csv. Models/preprocessing are trusted local joblib artifacts."],
            ["Main statistical results", "artifacts/phase2/predictions.csv, metrics.csv, interval_coverage.csv, validation_results.csv and config.json."],
            ["Diagnostic evidence", "history_experiment.csv, lasso_regularization.csv, count_distribution.csv, largest_errors.csv, largest_error_inputs.csv and residuals_by_hour.csv within artifacts/phase2/."],
            ["Instructions and development record", "README.md; ai_log.md; docs/phase1.md; docs/phase2.md; tests/. The three-minute demonstration, recording link and verification record are documented separately in docs/demo.md."],
        ], [160, WIDTH - 160]),
        para("Dataset attribution", "sub"),
        para('Fanaee-T, H. (2013). <i>Bike Sharing</i>. UCI Machine Learning Repository. DOI: <link href="https://doi.org/10.24432/C5W894" color="#51469C">10.24432/C5W894</link>. Licensed CC BY 4.0. The original hourly CSV is used, with source attribution and acquisition instructions retained.'),
        para('Fanaee-T, H. and Gama, J. (2013). <i>Event labeling combining ensemble detectors and background knowledge</i>. Progress in Artificial Intelligence. DOI: <link href="https://doi.org/10.1007/s13748-013-0040-3" color="#51469C">10.1007/s13748-013-0040-3</link>.'),
        para("Technical references", "sub"),
        para('<link href="https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html" color="#51469C">scikit-learn Ridge</link>; <link href="https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html" color="#51469C">Lasso</link>; <link href="https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.PoissonRegressor.html" color="#51469C">PoissonRegressor</link>. Exact installed versions are pinned in project configuration.'),
        para('<link href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.poisson.html" color="#51469C">SciPy Poisson distribution</link>; <link href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html" color="#51469C">SciPy normal distribution</link>; <link href="https://docs.streamlit.io/" color="#51469C">Streamlit documentation</link>; <link href="https://plotly.com/python/" color="#51469C">Plotly Python documentation</link>.'),
        para('Repository: <link href="https://github.com/yedidea/Bike-Rental-Forecast-Dashboard" color="#51469C">github.com/yedidea/Bike-Rental-Forecast-Dashboard</link>. All displayed analysis numbers derive from the saved source artifacts. Values in prose/tables are rounded only for readability; scoring and exports retain their original precision.', "small"),
    ])

    rl_config.invariant = True
    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=44, rightMargin=44,
        topMargin=53, bottomMargin=53, title="Bike Rental Forecast Dashboard - Technical report",
        author="Bike Rental Forecast Dashboard project", subject="Foundations of Data Science, Option B")
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Saved report: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "report.pdf")
    parser.add_argument("--model-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--verification", default=(
        "Fresh e52b03b checkout: hash-locked 46-package install; 212 tests passed in 11.49s "
        "with warnings as errors. AppTest covered four screens/five diagnostic tabs; all "
        "18,160 Test forecasts matched saved outputs, including intervals/variances. Browser "
        "checks verified separate 664.378 forecast/681 reveal, state resets, unavailable "
        "intervals, exact 24-row forecast and five-row metrics exports. At 390px, no page "
        "overflow. Frozen artifacts matched approved ed5813a; report regeneration matched "
        "bytes. Three-minute demo documented separately in docs/demo.md."
    ))
    args = parser.parse_args()
    build_report(args.output, args.model_python, args.verification)


if __name__ == "__main__":
    main()
