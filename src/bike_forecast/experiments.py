"""Validation-only diagnostics using the frozen Phase 1 preprocessing and fits."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .data import PERIODS
from .evaluation import mean_absolute_error
from .preprocessing import BINARY_FEATURES, CATEGORICAL_FEATURES


def _counts(values, name):
    values = np.asarray(values, dtype=float)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or (values < 0).any() or not np.equal(values, np.floor(values)).all()):
        raise ValueError(f"{name} must be nonempty finite nonnegative integer counts.")
    return values


def _calendar_matrix(features, targets, preprocessor, period):
    """Use only known calendar values, without history or its missing flags."""
    start, end = PERIODS[period]
    if (not isinstance(features.index, pd.DatetimeIndex) or not features.index.is_unique
            or features.empty or not ((features.index >= start) & (features.index < end)).all()):
        raise ValueError(f"Features must contain unique observed {period} timestamps.")
    if isinstance(targets, pd.Series) and not targets.index.equals(features.index):
        raise ValueError(f"{period} count timestamps must match feature timestamps in order.")
    counts = _counts(targets, f"{period} targets")
    if len(counts) != len(features):
        raise ValueError(f"{period} targets and features must contain the same hours.")
    calendar = features[CATEGORICAL_FEATURES + BINARY_FEATURES].astype(float)
    bounds = {"hour": (0, 23), "weekday": (0, 6), "month": (1, 12),
              "holiday": (0, 1), "workingday": (0, 1)}
    for column, (low, high) in bounds.items():
        values = calendar[column]
        if not (values.between(low, high) & values.eq(np.floor(values))).all():
            raise ValueError(f"Invalid calendar values in {column}.")
    matrix = np.column_stack([
        preprocessor.encoder_.transform(calendar[CATEGORICAL_FEATURES].astype(int)),
        calendar[BINARY_FEATURES].to_numpy(),
    ])
    return matrix, counts


def ridge_history_experiment(
    train_features, validation_features, y_train, y_validation,
    preprocessor, phase1_results, ridge_alphas,
):
    """Tune calendar-only Ridge independently and reuse the saved full-fit scores."""
    alphas = np.asarray(ridge_alphas, dtype=float)
    if (alphas.ndim != 1 or len(alphas) < 3 or not np.isfinite(alphas).all()
            or (alphas <= 0).any() or len(np.unique(alphas)) != len(alphas)):
        raise ValueError("Ridge requires at least three distinct finite positive penalties.")
    x_train, y_train = _calendar_matrix(train_features, y_train, preprocessor, "training")
    x_validation, y_validation = _calendar_matrix(
        validation_features, y_validation, preprocessor, "validation",
    )
    columns = ["model", "alpha", "n_training", "n_validation", "validation_mae", "fit_seconds"]
    full = phase1_results.loc[phase1_results["model"].eq("ridge"), columns].copy()
    if (len(full) != len(alphas) or not np.array_equal(np.sort(full["alpha"]), np.sort(alphas))
            or not full["n_training"].eq(len(y_train)).all()
            or not full["n_validation"].eq(len(y_validation)).all()):
        raise ValueError("Saved full-Ridge candidates must match the penalty grid and sample counts.")
    if not np.isfinite(full[["validation_mae", "fit_seconds"]]).all().all() or (
        full[["validation_mae", "fit_seconds"]] < 0
    ).any().any():
        raise ValueError("Saved full-Ridge scores and fit times must be finite and nonnegative.")
    full["input_set"] = "full"
    rows = []
    with threadpool_limits(limits=1):
        for alpha in sorted(alphas):
            model = Ridge(alpha=float(alpha), solver="cholesky")
            start = perf_counter()
            model.fit(x_train, y_train)
            seconds = perf_counter() - start
            forecast = np.maximum(model.predict(x_validation), 0)
            rows.append({
                "model": "ridge", "alpha": float(alpha), "input_set": "calendar_only",
                "n_training": len(y_train), "n_validation": len(y_validation),
                "validation_mae": mean_absolute_error(y_validation, forecast),
                "fit_seconds": seconds,
            })
    candidates = pd.concat([pd.DataFrame(rows), full], ignore_index=True)
    candidates["experiment"] = "history"
    candidates["selected"] = False
    candidates["default"] = False
    selected = candidates.sort_values(["validation_mae", "alpha"], kind="stable").groupby(
        "input_set", sort=False,
    ).head(1)
    candidates.loc[selected.index, "selected"] = True
    summary = candidates.loc[candidates["selected"], [
        "input_set", "alpha", "n_training", "n_validation", "validation_mae",
    ]].rename(columns={"alpha": "selected_alpha"}).reset_index(drop=True)
    scores = summary.set_index("input_set")["validation_mae"]
    summary["calendar_minus_full_mae"] = scores["calendar_only"] - scores["full"]
    return candidates, summary


def count_distribution(training_counts, validation_counts):
    """Freeze quantile cuts from training, then compare right-closed count bins."""
    training = _counts(training_counts, "Training")
    validation = _counts(validation_counts, "Validation")
    quantiles = [0.2, 0.4, 0.6, 0.8]
    candidate_cuts = np.quantile(training, quantiles, method="linear")
    cuts = np.unique(candidate_cuts)
    n_bins = len(cuts) + 1
    training_frequencies = np.bincount(np.searchsorted(cuts, training, side="left"), minlength=n_bins)
    validation_frequencies = np.bincount(np.searchsorted(cuts, validation, side="left"), minlength=n_bins)
    p = training_frequencies / len(training)
    q = validation_frequencies / len(validation)
    bins = pd.DataFrame({
        "bin": np.arange(1, n_bins + 1), "lower": np.r_[0.0, cuts],
        "upper": np.r_[cuts, np.nan],
        "training_count": training_frequencies, "validation_count": validation_frequencies,
        "training_proportion": p, "validation_proportion": q,
    })
    summary = {
        "quantiles": quantiles, "quantile_method": "linear",
        "candidate_cutpoints": candidate_cuts.tolist(), "cutpoints": cuts.tolist(),
        "bin_rule": "First bin [0, upper]; subsequent bins (lower, upper]; final upper is unbounded. Duplicate cuts are collapsed; a zero cut retains [0, 0].",
        "boundaries": [
            {"lower": float(row.lower), "upper": None if pd.isna(row.upper) else float(row.upper)}
            for row in bins.itertuples()
        ],
        "n_training": len(training), "n_validation": len(validation),
        "total_variation": float(np.abs(p - q).sum() / 2),
    }
    return bins, summary


def summarize_lasso(phase1_results, coefficients, feature_names, tolerance):
    """Check the saved named coefficient path and expose its sparsity per alpha."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Coefficient tolerance must be finite and nonnegative.")
    feature_names = list(feature_names)
    if not feature_names or len(set(feature_names)) != len(feature_names) or "intercept" in feature_names:
        raise ValueError("Predictor names must be nonempty, unique, and exclude the intercept.")
    summary = phase1_results.loc[phase1_results["model"].eq("lasso")].copy()
    alphas = summary["alpha"].to_numpy(dtype=float)
    if (len(alphas) < 5 or len(np.unique(alphas)) != len(alphas)
            or not np.isfinite(alphas).all() or (alphas <= 0).any()):
        raise ValueError("Saved Lasso results require at least five distinct positive penalties.")
    if not np.isfinite(summary["validation_mae"]).all() or (summary["validation_mae"] < 0).any():
        raise ValueError("Saved Lasso validation MAE must be finite and nonnegative.")
    for column in ("n_training", "n_validation"):
        counts = _counts(summary[column], column)
        if np.unique(counts).size != 1 or counts[0] == 0:
            raise ValueError("Saved Lasso candidates must use the same nonempty training/validation hours.")
    if set(coefficients["alpha"]) != set(alphas):
        raise ValueError("Lasso coefficient penalties must match the saved candidates.")
    if summary["selected"].sum() != 1:
        raise ValueError("Exactly one saved Lasso configuration must be selected.")
    expected_selected = summary.sort_values(["validation_mae", "alpha"], kind="stable").index[0]
    if not summary.loc[expected_selected, "selected"]:
        raise ValueError("Saved Lasso selection disagrees with validation MAE and tie rule.")
    required_names = {"intercept", *feature_names}
    for index, candidate in summary.iterrows():
        path = coefficients.loc[coefficients["alpha"].eq(candidate["alpha"])]
        if len(path) != len(required_names) or set(path["feature"]) != required_names:
            raise ValueError("Each Lasso penalty must contain exactly the named predictors and one intercept.")
        if not np.isfinite(path["coefficient"]).all():
            raise ValueError("Saved Lasso coefficients must be finite.")
        if "selected" in path and not path["selected"].eq(candidate["selected"]).all():
            raise ValueError("Lasso coefficient selection flags disagree with saved results.")
        values = path.set_index("feature")["coefficient"]
        nonzero = int(values.loc[feature_names].abs().gt(tolerance).sum())
        if candidate["nonzero_coefficients"] != nonzero:
            raise ValueError("Saved Lasso sparsity count disagrees with its named coefficient path.")
        summary.loc[index, "intercept"] = values["intercept"]
    summary["nonzero_coefficients"] = summary["nonzero_coefficients"].astype(int)
    summary["coefficient_tolerance"] = float(tolerance)
    summary["experiment"] = "regularization"
    summary["input_set"] = "full"
    return summary.sort_values("alpha", kind="stable").reset_index(drop=True)
