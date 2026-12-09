"""Evaluate nested model selection and ablate glucose-derived proxy inputs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from run_complete_case_experiments import has_observations, prepare_fold
from train_manchester_baseline import (
    GLUCOSE_FEATURES,
    PROCESSED_DIR,
    SLEEP_SUMMARY_COLUMNS,
    classification_metrics,
    make_windows,
)
from validate_manchester_lopo import make_model_set


DEFAULT_OUTPUT_DIR = PROCESSED_DIR / "proxy_formula_validation"
THRESHOLDS = (1, 2, 3)
SLEEP_FEATURES = [f"{column}_mean" for column in SLEEP_SUMMARY_COLUMNS]


def feature_sets() -> dict[str, list[str]]:
    return {
        "glucose_only": list(GLUCOSE_FEATURES),
        "sleep_summary_only": list(SLEEP_FEATURES),
        "glucose_plus_sleep_summary": list(GLUCOSE_FEATURES) + list(SLEEP_FEATURES),
    }


def load_cohort(
    processed_dir: Path,
    days: int,
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for path in sorted(processed_dir.glob("participant_*.csv")):
        participant = path.stem.removeprefix("participant_")
        source = pd.read_csv(path)
        if not has_observations(source, SLEEP_SUMMARY_COLUMNS):
            continue
        windows = make_windows(source, days)
        if not windows.empty:
            frames[participant] = windows.reset_index(drop=True)
    if len(frames) < 3:
        raise RuntimeError(
            "At least three participants with glucose and daily sleep summaries "
            "are required for nested validation."
        )
    return frames


def concatenate_frames(
    frames: dict[str, pd.DataFrame],
    participants: set[str],
) -> pd.DataFrame:
    selected = [
        frames[participant].assign(participant_id=participant)
        for participant in sorted(participants)
        if participant in frames
    ]
    if not selected:
        return pd.DataFrame()
    return pd.concat(selected, ignore_index=True)


def temporal_partitions(
    frames: dict[str, pd.DataFrame],
    participants: set[str],
    outer_train_fraction: float,
    validation_train_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    inner_train_frames: dict[str, pd.DataFrame] = {}
    validation_frames: dict[str, pd.DataFrame] = {}
    outer_train_frames: dict[str, pd.DataFrame] = {}
    test_frames: dict[str, pd.DataFrame] = {}

    for participant in sorted(participants):
        windows = frames[participant]
        outer_split = int(len(windows) * outer_train_fraction)
        outer_train = windows.iloc[:outer_split]
        outer_test = windows.iloc[outer_split:]
        inner_split = int(len(outer_train) * validation_train_fraction)
        if inner_split <= 0 or inner_split >= len(outer_train) or outer_test.empty:
            raise RuntimeError(
                f"Insufficient chronological windows for nested split: {participant}"
            )
        inner_train_frames[participant] = outer_train.iloc[:inner_split]
        validation_frames[participant] = outer_train.iloc[inner_split:]
        outer_train_frames[participant] = outer_train
        test_frames[participant] = outer_test

    return (
        concatenate_frames(inner_train_frames, set(inner_train_frames)),
        concatenate_frames(validation_frames, set(validation_frames)),
        concatenate_frames(outer_train_frames, set(outer_train_frames)),
        concatenate_frames(test_frames, set(test_frames)),
    )


def fit_predict(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    features: list[str],
    model_name: str,
) -> np.ndarray:
    if "risk_score" in features or "window_id" in features:
        raise ValueError("Targets and window identifiers cannot be model features.")
    train_features, evaluation_features = prepare_fold(train, evaluation, features)
    model = make_model_set()[model_name]
    model.fit(train_features, train["risk_score"].to_numpy())
    return np.clip(np.asarray(model.predict(evaluation_features), dtype=float), 0, 5)


def select_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
) -> tuple[str, dict[str, float]]:
    scores: dict[str, float] = {}
    for model_name in make_model_set():
        prediction = fit_predict(train, validation, features, model_name)
        scores[model_name] = float(
            mean_absolute_error(validation["risk_score"], prediction)
        )
    return min(scores, key=scores.get), scores


def summarize_predictions(
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, Any]:
    truth_series = pd.Series(truth.astype(int))
    regression = {
        "mae": float(mean_absolute_error(truth, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
        "r2": (
            float(r2_score(truth, prediction))
            if np.unique(truth).size > 1
            else None
        ),
    }
    classification: dict[str, Any] = {}
    for threshold in THRESHOLDS:
        labels = (truth_series >= threshold).astype(int)
        binary_prediction = (prediction >= threshold).astype(int)
        classification[str(threshold)] = classification_metrics(
            labels,
            binary_prediction,
            prediction,
        )
    return {"regression": regression, "classification_by_threshold": classification}


def run_temporal_validation(
    frames: dict[str, pd.DataFrame],
    participants: set[str],
    outer_train_fraction: float,
    validation_train_fraction: float,
) -> dict[str, Any]:
    inner_train, validation, outer_train, test = temporal_partitions(
        frames,
        participants,
        outer_train_fraction,
        validation_train_fraction,
    )
    results: dict[str, Any] = {}
    for variant, features in feature_sets().items():
        chosen_model, validation_mae = select_model(inner_train, validation, features)
        prediction = fit_predict(outer_train, test, features, chosen_model)
        results[variant] = {
            "features": features,
            "selected_model": chosen_model,
            "validation_mae_by_model": validation_mae,
            "test_metrics": summarize_predictions(
                test["risk_score"].to_numpy(), prediction
            ),
        }
    return {
        "validation_scheme": (
            "chronological inner validation within each participant's outer "
            "training period; final test is the last chronological segment"
        ),
        "outer_train_fraction": outer_train_fraction,
        "inner_train_fraction": validation_train_fraction,
        "inner_train_windows": int(len(inner_train)),
        "validation_windows": int(len(validation)),
        "final_fit_windows": int(len(outer_train)),
        "test_windows": int(len(test)),
        "test_participants": sorted(test["participant_id"].unique().tolist()),
        "variants": results,
    }


def select_model_inner_lopo(
    frames: dict[str, pd.DataFrame],
    training_participants: set[str],
    features: list[str],
) -> tuple[str, dict[str, float]]:
    truth_by_model: dict[str, list[np.ndarray]] = {
        name: [] for name in make_model_set()
    }
    prediction_by_model: dict[str, list[np.ndarray]] = {
        name: [] for name in make_model_set()
    }

    for validation_participant in sorted(training_participants):
        inner_train_participants = training_participants - {validation_participant}
        inner_train = concatenate_frames(frames, inner_train_participants)
        validation = frames[validation_participant].assign(
            participant_id=validation_participant
        )
        for model_name in truth_by_model:
            prediction = fit_predict(inner_train, validation, features, model_name)
            truth_by_model[model_name].append(validation["risk_score"].to_numpy())
            prediction_by_model[model_name].append(prediction)

    scores = {
        model_name: float(
            mean_absolute_error(
                np.concatenate(truth_by_model[model_name]),
                np.concatenate(prediction_by_model[model_name]),
            )
        )
        for model_name in truth_by_model
    }
    return min(scores, key=scores.get), scores


def run_lopo_validation(
    frames: dict[str, pd.DataFrame],
    participants: set[str],
) -> dict[str, Any]:
    truth_by_variant: dict[str, list[np.ndarray]] = {
        variant: [] for variant in feature_sets()
    }
    prediction_by_variant: dict[str, list[np.ndarray]] = {
        variant: [] for variant in feature_sets()
    }
    selected_by_variant: dict[str, dict[str, str]] = {
        variant: {} for variant in feature_sets()
    }
    validation_mae_by_variant: dict[str, dict[str, dict[str, float]]] = {
        variant: {} for variant in feature_sets()
    }
    test_windows_by_participant: dict[str, int] = {}

    for held_out in sorted(participants):
        outer_train_participants = participants - {held_out}
        outer_train = concatenate_frames(frames, outer_train_participants)
        test = frames[held_out].assign(participant_id=held_out)
        test_windows_by_participant[held_out] = int(len(test))
        truth = test["risk_score"].to_numpy()

        for variant, features in feature_sets().items():
            chosen_model, validation_mae = select_model_inner_lopo(
                frames,
                outer_train_participants,
                features,
            )
            prediction = fit_predict(outer_train, test, features, chosen_model)
            truth_by_variant[variant].append(truth)
            prediction_by_variant[variant].append(prediction)
            selected_by_variant[variant][held_out] = chosen_model
            validation_mae_by_variant[variant][held_out] = validation_mae

    results: dict[str, Any] = {}
    for variant, features in feature_sets().items():
        model_counts = Counter(selected_by_variant[variant].values())
        results[variant] = {
            "features": features,
            "selected_model_frequency": dict(sorted(model_counts.items())),
            "selected_model_by_outer_fold": selected_by_variant[variant],
            "validation_mae_by_outer_fold": validation_mae_by_variant[variant],
            "test_metrics": summarize_predictions(
                np.concatenate(truth_by_variant[variant]),
                np.concatenate(prediction_by_variant[variant]),
            ),
        }
    return {
        "validation_scheme": (
            "nested LOPO: model family selected by inner LOPO among training "
            "participants; outer held-out participant used only for testing"
        ),
        "outer_folds": len(participants),
        "test_windows": int(sum(test_windows_by_participant.values())),
        "test_windows_by_participant": test_windows_by_participant,
        "test_participants": sorted(participants),
        "variants": results,
    }


def write_summary_csv(report: dict[str, Any], path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for protocol, protocol_data in report["protocol_results"].items():
        for variant, result in protocol_data["variants"].items():
            if "selected_model" in result:
                model_selection = result["selected_model"]
            else:
                model_selection = "; ".join(
                    f"{name}: {count}"
                    for name, count in result["selected_model_frequency"].items()
                )
            metrics = result["test_metrics"]
            class_3 = metrics["classification_by_threshold"]["3"]
            rows.append(
                {
                    "validation": protocol,
                    "feature_set": variant,
                    "model_selected_by_validation": model_selection,
                    "participants": len(
                        protocol_data.get("test_participants", report["cohort"])
                    ),
                    "test_windows": protocol_data["test_windows"],
                    "MAE": metrics["regression"]["mae"],
                    "RMSE": metrics["regression"]["rmse"],
                    "R2": metrics["regression"]["r2"],
                    "precision_risk_score_ge_3": class_3["precision"],
                    "recall_risk_score_ge_3": class_3["recall"],
                    "F1_risk_score_ge_3": class_3["f1"],
                    "balanced_accuracy_risk_score_ge_3": class_3[
                        "balanced_accuracy"
                    ],
                    "F1_risk_score_ge_1": metrics["classification_by_threshold"][
                        "1"
                    ]["f1"],
                    "F1_risk_score_ge_2": metrics["classification_by_threshold"][
                        "2"
                    ]["f1"],
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--outer-train-fraction", type=float, default=0.7)
    parser.add_argument("--validation-train-fraction", type=float, default=0.7)
    args = parser.parse_args()
    if args.days <= 0:
        raise ValueError("--days must be positive.")
    if not 0.5 <= args.outer_train_fraction < 1:
        raise ValueError("--outer-train-fraction must be in [0.5, 1).")
    if not 0 < args.validation_train_fraction < 1:
        raise ValueError("--validation-train-fraction must be in (0, 1).")

    frames = load_cohort(args.processed_dir, args.days)
    participants = set(frames)
    variants = feature_sets()
    for features in variants.values():
        if "risk_score" in features or "window_id" in features:
            raise RuntimeError("The target or window ID was included as a feature.")

    report = {
        "dataset": "T1D-UOM Manchester",
        "window_days": args.days,
        "target": (
            "risk_score of the next window, calculated by the existing proxy "
            "formula; it is not an observed DKA outcome"
        ),
        "cohort": sorted(participants),
        "n_participants": len(participants),
        "features": variants,
        "preprocessing": (
            "median imputation fitted on each training fold only, with missing "
            "indicators; validation and test are transform-only"
        ),
        "model_selection": (
            "select the fixed XGBoost, Random Forest, or Ridge model with the "
            "lowest pooled validation MAE; refit on the outer training data"
        ),
        "classification": (
            "fixed risk_score cutoffs >=1, >=2, and >=3 applied directly to "
            "continuous predictions; no threshold tuning or prediction rounding"
        ),
        "proxy_formula_ablation": (
            "compare glucose inputs, daily-sleep-summary inputs only, and both; "
            "the sleep-only model cannot directly access glucose or sensor "
            "missingness features used to construct the target"
        ),
        "protocol_results": {
            "temporal_nested_validation": run_temporal_validation(
                frames,
                participants,
                args.outer_train_fraction,
                args.validation_train_fraction,
            ),
            "lopo_nested_validation": run_lopo_validation(frames, participants),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / f"proxy_formula_validation_{args.days}d.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    summary_path = args.output_dir / f"proxy_formula_summary_{args.days}d.csv"
    write_summary_csv(report, summary_path)
    print(json.dumps({"report": str(report_path), "summary": str(summary_path)}, indent=2))


if __name__ == "__main__":
    main()
