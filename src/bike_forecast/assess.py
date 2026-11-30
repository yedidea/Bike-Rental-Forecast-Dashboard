"""Evaluate frozen Phase 1 models and save the required Phase 2 evidence."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .data import read_and_audit, split_periods
from .diagnostics import error_inputs, largest_errors, summarize_test
from .evaluation import poisson_negative_log_probability
from .experiments import count_distribution, ridge_history_experiment, summarize_lasso
from .features import CALENDAR_FEATURES, build_features
from .prediction import MODEL_ORDER, load_bundle


def replay_period(bundle, observations, targets, period):
    """Predict with permitted inputs before attaching outcomes for evaluation."""
    features = build_features(observations, targets)
    frames = []
    for name in MODEL_ORDER:
        frame = bundle.predict(features, name)
        frame.index.name = "timestamp"
        frame.insert(0, "period", period)
        frame.insert(1, "model", name)
        frame[CALENDAR_FEATURES] = features[CALENDAR_FEATURES]
        frame["actual_count"] = observations.loc[targets, "cnt"]
        frame["signed_residual"] = frame["actual_count"] - frame["point_forecast"]
        frame["absolute_error"] = frame["signed_residual"].abs()
        frame["negative_log_probability"] = (
            poisson_negative_log_probability(frame["actual_count"], frame["poisson_mean"])
            if name == "poisson" else np.nan
        )
        frames.append(frame.reset_index())
    return pd.concat(frames, ignore_index=True)


def _check_validation_replay(replayed, phase1_directory, tolerance):
    """Check numerical agreement with the approved run, independent of file bytes."""
    saved = pd.read_csv(phase1_directory / "validation_predictions.csv", parse_dates=["timestamp"])
    saved = saved.set_index(["model", "timestamp"]).sort_index()
    current = replayed.set_index(["model", "timestamp"]).sort_index()
    if not saved.index.is_unique or not saved.index.equals(current.index):
        raise ValueError("Validation target hours differ from the frozen Phase 1 run.")
    columns = ["actual_count", "raw_mean", "point_forecast", "poisson_mean",
               "noise_variance", "coefficient_variance", "total_variance"]
    if not np.allclose(saved[columns], current[columns], equal_nan=True, **tolerance):
        raise ValueError("Validation outcomes or forecasts differ from the frozen Phase 1 run.")


def assess_and_save(data_path, phase1_directory, output_directory):
    """Only the calendar-only diagnostic is fitted; main models remain unchanged."""
    phase1 = Path(phase1_directory).resolve()
    output = Path(output_directory).resolve()
    if output == phase1 or phase1 in output.parents:
        raise ValueError("Phase 2 output must be outside the frozen Phase 1 directory.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    bundle = load_bundle(phase1)
    if bundle.config["phase"] != 1 or not bundle.config["frozen"]:
        raise ValueError("Phase 2 requires a frozen Phase 1 bundle.")
    audited = read_and_audit(data_path)
    observations = audited.observations
    periods = split_periods(observations)
    if any(frame.empty for frame in periods.values()):
        raise ValueError("Training, validation and test must each have observed target hours.")
    for period, frame in periods.items():
        if len(frame) != bundle.config["observed_counts"][period]:
            raise ValueError(f"Observed {period} count differs from the frozen Phase 1 run.")

    print("Replaying Validation and checking approved predictions...", flush=True)
    validation_predictions = replay_period(bundle, observations, periods["validation"].index, "validation")
    _check_validation_replay(validation_predictions, phase1, bundle.config["prediction_tolerance"])
    phase1_results = pd.read_csv(phase1 / "validation_results.csv")
    coefficients = pd.read_csv(phase1 / "lasso_coefficients.csv")

    print("Preparing the training/validation experiments...", flush=True)
    train_features = build_features(observations, periods["training"].index)
    validation_features = build_features(observations, periods["validation"].index)
    history_candidates, history_summary = ridge_history_experiment(
        train_features, validation_features,
        periods["training"]["cnt"], periods["validation"]["cnt"],
        bundle.preprocessor, phase1_results, bundle.config["candidate_grids"]["ridge"],
    )
    lasso_summary = summarize_lasso(
        phase1_results, coefficients, bundle.preprocessor.feature_names_,
        bundle.config["coefficient_nonzero_tolerance"],
    )
    distribution, distribution_summary = count_distribution(
        periods["training"]["cnt"], periods["validation"]["cnt"],
    )

    print("Replaying Test with the frozen models and selections...", flush=True)
    test_predictions = replay_period(bundle, observations, periods["test"].index, "test")
    predictions = pd.concat([validation_predictions, test_predictions], ignore_index=True)
    metrics, coverage, residuals = summarize_test(predictions, bundle.config)
    errors = largest_errors(predictions, bundle.config["default_model"])
    inputs = error_inputs(observations, errors, bundle.preprocessor)

    main_results = phase1_results.assign(experiment="main", input_set="full")
    main_results.loc[main_results["model"].eq("seasonal_baseline"), "input_set"] = "calendar_lookup"
    validation_results = pd.concat([main_results, history_candidates], ignore_index=True)

    def reference(path):
        return os.path.relpath(path, output).replace("\\", "/")

    config = deepcopy(bundle.config)
    config["phase"] = 2
    config["source_phase1_config"] = reference(phase1 / "config.json")
    config["preprocessor_reference"] = reference(phase1 / bundle.config["preprocessor_reference"])
    config["model_references"] = {
        name: reference(phase1 / path) for name, path in bundle.config["model_references"].items()
    }
    config["lasso_coefficients_reference"] = reference(phase1 / "lasso_coefficients.csv")
    config["evaluation"] = {
        "main_models_refitted": False,
        "intervals": {"levels": [0.8, 0.95], "rule": "central scipy distribution quantiles",
                      "bayesian_mean": "raw, unclipped", "gaussian_negative_endpoints": "retained",
                      "coverage": "inclusive saved endpoints", "unavailable": "empty CSV fields"},
        "probability_score": "Poisson mean negative log probability, natural logarithms; fitted mean fixed",
        "errors": {"signed_residual": "actual_count minus point_forecast",
                   "largest": "absolute_error descending, timestamp ascending; frozen default model",
                   "empty_groups": "n=0; unavailable statistics are empty CSV fields"},
        "history_experiment": {"full": "reuse approved Phase 1 Ridge candidates",
                               "calendar_only": "same saved calendar encoder and binary calendar inputs; fit Training only",
                               "selection": "Validation MAE independently per input set; exact ties choose smaller alpha",
                               "difference": "calendar_only MAE minus full MAE"},
        "lasso_experiment": "reuse approved candidate scores and all named coefficients; exclude intercept from sparsity",
        "distribution": distribution_summary,
        "training_time": "unchanged Phase 1 per-estimator fit time; see timing.definition",
    }

    output.mkdir(parents=True, exist_ok=True)
    for filename, frame in {
        "data_audit.csv": audited.audit,
        "validation_results.csv": validation_results,
        "predictions.csv": predictions,
        "metrics.csv": metrics,
        "interval_coverage.csv": coverage,
        "residuals_by_hour.csv": residuals,
        "largest_errors.csv": errors,
        "largest_error_inputs.csv": inputs,
        "history_experiment.csv": history_summary,
        "lasso_regularization.csv": lasso_summary,
        "count_distribution.csv": distribution,
    }.items():
        frame.to_csv(output / filename, index=False)
    (output / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/hour.csv"))
    parser.add_argument("--phase1", type=Path, default=Path("artifacts/phase1"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase2"))
    args = parser.parse_args()
    config = assess_and_save(args.data, args.phase1, args.output)
    print(f"Saved Phase 2 results to {args.output}; frozen default: {config['default_model']}")


if __name__ == "__main__":
    main()
