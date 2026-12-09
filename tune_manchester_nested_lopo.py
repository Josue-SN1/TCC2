"""Tune Manchester regressors with nested leave-one-participant-out validation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from train_manchester_baseline import (
    GLUCOSE_FEATURES,
    NUTRITION_COLUMNS,
    PROCESSED_DIR,
    SLEEP_SUMMARY_COLUMNS,
    classification_metrics,
    has_nutrition_observations,
    make_windows,
)
from validate_manchester_lopo import make_model_set


DEFAULT_OUTPUT = PROCESSED_DIR / "nested_lopo_tuning_7d.json"
THRESHOLDS = (1, 3)
FEATURE_SETS = {
    "glucose": list(GLUCOSE_FEATURES),
    "glucose_sleep_summary": list(GLUCOSE_FEATURES)
    + [f"{column}_mean" for column in SLEEP_SUMMARY_COLUMNS],
    "glucose_nutrition": list(GLUCOSE_FEATURES)
    + [f"{column}_total" for column in NUTRITION_COLUMNS],
    "glucose_sleep_summary_nutrition": list(GLUCOSE_FEATURES)
    + [f"{column}_mean" for column in SLEEP_SUMMARY_COLUMNS]
    + [f"{column}_total" for column in NUTRITION_COLUMNS],
}
FEATURE_SET_LABELS = {
    "glucose": "Glicose",
    "glucose_sleep_summary": "Glicose + resumo diário de sono",
    "glucose_nutrition": "Glicose + nutrição",
    "glucose_sleep_summary_nutrition": (
        "Glicose + resumo diário de sono + nutrição"
    ),
}


@lru_cache(maxsize=1)
def model_templates() -> dict[str, Any]:
    return make_model_set()


def parameter_candidates() -> dict[str, list[dict[str, Any]]]:
    return {
        "XGBoost": [
            {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.05},
            {"n_estimators": 50, "max_depth": 2, "learning_rate": 0.05},
            {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.03},
            {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.03},
            {"n_estimators": 200, "max_depth": 2, "learning_rate": 0.03},
            {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05},
            {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.1},
            {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03},
            {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05},
        ],
        "Random Forest": [
            {"n_estimators": 300, "min_samples_leaf": 2, "max_depth": None},
            {"n_estimators": 100, "min_samples_leaf": 1, "max_depth": None},
            {"n_estimators": 300, "min_samples_leaf": 1, "max_depth": None},
            {"n_estimators": 300, "min_samples_leaf": 4, "max_depth": None},
            {"n_estimators": 500, "min_samples_leaf": 2, "max_depth": None},
            {"n_estimators": 100, "min_samples_leaf": 2, "max_depth": 8},
            {"n_estimators": 300, "min_samples_leaf": 2, "max_depth": 8},
            {"n_estimators": 300, "min_samples_leaf": 4, "max_depth": 8},
            {"n_estimators": 500, "min_samples_leaf": 4, "max_depth": 12},
        ],
        "Ridge": [
            {"ridge__alpha": alpha} for alpha in (0.01, 0.1, 1.0, 10.0, 100.0)
        ],
    }


def has_sleep_summary_observations(frame: pd.DataFrame) -> bool:
    columns = [column for column in SLEEP_SUMMARY_COLUMNS if column in frame]
    return bool(columns) and frame[columns].apply(
        pd.to_numeric, errors="coerce"
    ).notna().any().any()


def load_cohort(
    processed_dir: Path,
    days: int,
    feature_set: str = "glucose",
    nutrition_observed_only: bool = False,
    sleep_summary_observed_only: bool = False,
) -> dict[str, pd.DataFrame]:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    frames: dict[str, pd.DataFrame] = {}
    for path in sorted(processed_dir.glob("participant_*.csv")):
        participant = path.stem.removeprefix("participant_")
        source = pd.read_csv(path)
        if nutrition_observed_only and not has_nutrition_observations(source):
            continue
        if sleep_summary_observed_only and not has_sleep_summary_observations(
            source
        ):
            continue
        windows = make_windows(
            source,
            days,
            preserve_missing_nutrition="nutrition" in feature_set,
        )
        if not windows.empty:
            frames[participant] = windows.reset_index(drop=True)
    if len(frames) < 3:
        raise RuntimeError("Nested LOPO requires at least three participants with valid windows.")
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


def inner_lopo_splits(
    frames: dict[str, pd.DataFrame],
    outer_training_participants: set[str],
) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    for validation_participant in sorted(outer_training_participants):
        inner_training_participants = (
            outer_training_participants - {validation_participant}
        )
        if validation_participant not in frames or not inner_training_participants:
            raise ValueError("An inner LOPO split has no training or validation participant.")
        training = concatenate_frames(frames, inner_training_participants)
        validation = frames[validation_participant].assign(
            participant_id=validation_participant
        )
        if set(training["participant_id"]) & set(validation["participant_id"]):
            raise RuntimeError("Participant leakage detected in an inner LOPO split.")
        yield validation_participant, training, validation


def prepare_fold(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    training_values = training.reindex(columns=features).apply(
        pd.to_numeric, errors="coerce"
    )
    evaluation_values = evaluation.reindex(columns=features).apply(
        pd.to_numeric, errors="coerce"
    )
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    training_imputed_values = imputer.fit_transform(training_values)
    evaluation_imputed_values = imputer.transform(evaluation_values)
    if not isinstance(training_imputed_values, np.ndarray) or not isinstance(
        evaluation_imputed_values, np.ndarray
    ):
        raise TypeError("Imputation of dense features must return dense arrays.")
    training_imputed = pd.DataFrame(
        training_imputed_values,
        columns=features,
        index=training.index,
    )
    evaluation_imputed = pd.DataFrame(
        evaluation_imputed_values,
        columns=features,
        index=evaluation.index,
    )
    missing_features = training_values.columns[training_values.isna().any()]
    if not missing_features.empty:
        training_missing = training_values[missing_features].isna().astype(float)
        evaluation_missing = evaluation_values[missing_features].isna().astype(float)
        training_missing.columns = [
            f"{feature}__missing" for feature in missing_features
        ]
        evaluation_missing.columns = training_missing.columns
        training_imputed = pd.concat([training_imputed, training_missing], axis=1)
        evaluation_imputed = pd.concat([evaluation_imputed, evaluation_missing], axis=1)
    return (
        training_imputed,
        evaluation_imputed,
    )


def fit_predict(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    model_name: str,
    parameters: dict[str, Any] | None = None,
    features: list[str] | None = None,
) -> np.ndarray:
    if training.empty or evaluation.empty:
        raise ValueError("Training and evaluation sets must both contain windows.")
    model_features = features or GLUCOSE_FEATURES
    if "risk_score" in model_features or "window_id" in model_features:
        raise RuntimeError("The target or window identifier cannot be a model feature.")
    training_features, evaluation_features = prepare_fold(
        training,
        evaluation,
        model_features,
    )
    model = clone(model_templates()[model_name])
    if parameters:
        model.set_params(**parameters)
    model.fit(training_features, training["risk_score"].to_numpy())
    return np.clip(np.asarray(model.predict(evaluation_features), dtype=float), 0, 5)


def tune_parameters(
    frames: dict[str, pd.DataFrame],
    outer_training_participants: set[str],
    model_name: str,
    candidates: list[dict[str, Any]],
    features: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    candidate_scores: dict[str, float] = {}
    for candidate in candidates:
        participant_errors: list[float] = []
        for _, training, validation in inner_lopo_splits(
            frames,
            outer_training_participants,
        ):
            prediction = fit_predict(
                training,
                validation,
                model_name,
                candidate,
                features,
            )
            participant_errors.append(
                float(mean_absolute_error(validation["risk_score"], prediction))
            )
        candidate_scores[json.dumps(candidate, sort_keys=True)] = float(
            np.mean(participant_errors)
        )
    best_key = min(candidate_scores, key=lambda key: candidate_scores[key])
    return json.loads(best_key), candidate_scores


def regression_summary(
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float | None]:
    return {
        "mae": float(mean_absolute_error(truth, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
        "r2": (
            float(r2_score(truth, prediction))
            if np.unique(truth).size > 1
            else None
        ),
    }


def summarize_predictions(
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {"regression": regression_summary(truth, prediction)}
    truth_series = pd.Series(truth.astype(int))
    result["classification_by_threshold"] = {}
    for threshold in THRESHOLDS:
        labels = (truth_series >= threshold).astype(int)
        predicted_labels = (prediction >= threshold).astype(int)
        result["classification_by_threshold"][str(threshold)] = (
            classification_metrics(labels, predicted_labels, prediction)
        )
    return result


def macro_metric(
    participant_results: dict[str, dict[str, Any]],
    metric: str,
) -> float | None:
    values = [
        result["regression"][metric]
        for result in participant_results.values()
        if result["regression"][metric] is not None
    ]
    return float(np.mean(values)) if values else None


def paired_bootstrap_mae_difference(
    first: dict[str, dict[str, Any]],
    second: dict[str, dict[str, Any]],
    samples: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    participants = sorted(set(first) & set(second))
    if not participants:
        raise ValueError("Paired participant results are required for bootstrap.")
    differences = np.array(
        [
            first[participant]["regression"]["mae"]
            - second[participant]["regression"]["mae"]
            for participant in participants
        ],
        dtype=float,
    )
    rng = np.random.default_rng(seed)
    draws = rng.choice(differences, size=(samples, len(differences)), replace=True)
    bootstrap_means = draws.mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    return {
        "participants": len(participants),
        "mean_mae_difference_first_minus_second": float(differences.mean()),
        "ci_95_lower": float(lower),
        "ci_95_upper": float(upper),
        "bootstrap_samples": samples,
    }


def run_nested_lopo(
    frames: dict[str, pd.DataFrame],
    features: list[str] | None = None,
) -> dict[str, Any]:
    model_features = features or GLUCOSE_FEATURES
    participants = set(frames)
    candidates = parameter_candidates()
    predictions: dict[str, dict[str, list[np.ndarray]]] = {
        model_name: {"fixed": [], "tuned": []}
        for model_name in candidates
    }
    truths: list[np.ndarray] = []
    participant_results: dict[str, dict[str, Any]] = {}
    fold_details: dict[str, Any] = {}

    for held_out in sorted(participants):
        outer_training_participants = participants - {held_out}
        outer_training = concatenate_frames(frames, outer_training_participants)
        evaluation = frames[held_out].assign(participant_id=held_out)
        truth = evaluation["risk_score"].to_numpy(dtype=float)
        truths.append(truth)
        participant_results[held_out] = {}
        fold_details[held_out] = {
            "outer_training_participants": sorted(outer_training_participants),
            "outer_test_windows": int(len(evaluation)),
            "models": {},
        }

        for model_name, model_candidates in candidates.items():
            tuned_parameters, inner_scores = tune_parameters(
                frames,
                outer_training_participants,
                model_name,
                model_candidates,
                model_features,
            )
            fixed_prediction = fit_predict(
                outer_training,
                evaluation,
                model_name,
                features=model_features,
            )
            tuned_prediction = fit_predict(
                outer_training,
                evaluation,
                model_name,
                tuned_parameters,
                model_features,
            )
            for mode, prediction in (
                ("fixed", fixed_prediction),
                ("tuned", tuned_prediction),
            ):
                predictions[model_name][mode].append(prediction)
                participant_results[held_out][f"{model_name}__{mode}"] = (
                    summarize_predictions(truth, prediction)
                )
            fold_details[held_out]["models"][model_name] = {
                "selected_parameters": tuned_parameters,
                "inner_macro_mae_by_candidate": inner_scores,
            }

    all_truth = np.concatenate(truths)
    comparison: dict[str, Any] = {}
    for model_name in candidates:
        comparison[model_name] = {}
        for mode in ("fixed", "tuned"):
            per_participant = {
                participant: metrics[f"{model_name}__{mode}"]
                for participant, metrics in participant_results.items()
            }
            prediction = np.concatenate(predictions[model_name][mode])
            comparison[model_name][mode] = {
                "pooled": summarize_predictions(all_truth, prediction),
                "macro_by_participant": {
                    metric: macro_metric(per_participant, metric)
                    for metric in ("mae", "rmse", "r2")
                },
                "per_participant": per_participant,
            }

    paired_comparisons: dict[str, Any] = {}
    for model_name in candidates:
        fixed_results = {
            participant: metrics[f"{model_name}__fixed"]
            for participant, metrics in participant_results.items()
        }
        tuned_results = {
            participant: metrics[f"{model_name}__tuned"]
            for participant, metrics in participant_results.items()
        }
        paired_comparisons[f"{model_name}_tuned_minus_fixed"] = (
            paired_bootstrap_mae_difference(tuned_results, fixed_results)
        )
    for comparator in ("Random Forest", "Ridge"):
        xgb_tuned = {
            participant: metrics["XGBoost__tuned"]
            for participant, metrics in participant_results.items()
        }
        comparator_tuned = {
            participant: metrics[f"{comparator}__tuned"]
            for participant, metrics in participant_results.items()
        }
        paired_comparisons[f"XGBoost_tuned_minus_{comparator}_tuned"] = (
            paired_bootstrap_mae_difference(xgb_tuned, comparator_tuned)
        )

    selected_parameter_frequencies = {
        model_name: dict(
            Counter(
                json.dumps(
                    fold_details[held_out]["models"][model_name][
                        "selected_parameters"
                    ],
                    sort_keys=True,
                )
                for held_out in sorted(fold_details)
            )
        )
        for model_name in candidates
    }

    return {
        "validation": (
            "nested LOPO: outer held-out participant is excluded from all "
            "training and tuning; inner LOPO selects parameters by macro "
            "participant MAE"
        ),
        "participants": sorted(participants),
        "n_participants": len(participants),
        "window_days": next(iter(frames.values())).attrs.get("window_days", None),
        "target": "next-window ordinal metabolic-risk proxy score (0-5), not observed DKA",
        "features": model_features,
        "n_windows": int(sum(len(frame) for frame in frames.values())),
        "target_distribution": {
            str(score): int(
                sum(int((frame["risk_score"] == score).sum()) for frame in frames.values())
            )
            for score in range(6)
        },
        "preprocessing": (
            "median imputation and missing indicators fitted within each "
            "training fold only; predictions clipped to [0, 5]"
        ),
        "selection_metric": "unweighted mean of inner held-out participant MAEs",
        "classification_thresholds": list(THRESHOLDS),
        "candidate_parameters": candidates,
        "selected_parameter_frequencies": selected_parameter_frequencies,
        "folds": fold_details,
        "comparison": comparison,
        "paired_bootstrap_mae_differences": {
            "interpretation": (
                "Positive values mean the first model/configuration has higher "
                "MAE; intervals resample participants from existing outer-fold "
                "predictions and do not retrain models."
            ),
            "comparisons": paired_comparisons,
        },
    }


def compare_feature_reports(
    reports: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    baseline = reports.get("glucose")
    if baseline is None:
        return {}
    comparisons: dict[str, Any] = {}
    baseline_participants = set(baseline["participants"])
    baseline_windows = baseline["windows_by_participant"]
    for feature_set, report in reports.items():
        if feature_set == "glucose":
            continue
        common_participants = sorted(
            baseline_participants & set(report["participants"])
        )
        comparison: dict[str, Any] = {
            "reference": "glucose",
            "feature_set": feature_set,
            "participants": len(common_participants),
            "interpretation": (
                "Positive differences mean higher MAE for this feature set "
                "than for glucose-only."
            ),
            "same_participant_cohort": (
                baseline_participants == set(report["participants"])
            ),
            "same_windows_by_participant": all(
                baseline_windows.get(participant)
                == report["windows_by_participant"].get(participant)
                for participant in common_participants
            ),
            "models": {},
        }
        for model_name in ("XGBoost", "Random Forest", "Ridge"):
            multimodal = {
                participant: report["comparison"][model_name]["tuned"][
                    "per_participant"
                ][participant]
                for participant in common_participants
            }
            glucose = {
                participant: baseline["comparison"][model_name]["tuned"][
                    "per_participant"
                ][participant]
                for participant in common_participants
            }
            comparison["models"][model_name] = paired_bootstrap_mae_difference(
                multimodal,
                glucose,
            )
        comparisons[feature_set] = comparison
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=sorted(FEATURE_SETS),
        default=["glucose"],
        help="Feature configurations to evaluate with the same nested LOPO protocol.",
    )
    parser.add_argument(
        "--nutrition-observed-only",
        action="store_true",
        help="Use only participants with at least one observed nutrition record.",
    )
    parser.add_argument(
        "--sleep-summary-observed-only",
        action="store_true",
        help=(
            "Use only participants with at least one observed daily sleep "
            "summary record."
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.days not in {3, 7, 14}:
        raise ValueError("--days must be one of 3, 7, or 14.")

    nutrition_cohort = args.nutrition_observed_only or any(
        "nutrition" in feature_set for feature_set in args.feature_sets
    )
    reports: dict[str, dict[str, Any]] = {}
    for feature_set in args.feature_sets:
        frames = load_cohort(
            args.processed_dir,
            args.days,
            feature_set,
            nutrition_observed_only=nutrition_cohort,
            sleep_summary_observed_only=args.sleep_summary_observed_only,
        )
        report = run_nested_lopo(frames, FEATURE_SETS[feature_set])
        report["feature_set"] = feature_set
        report["feature_set_label"] = FEATURE_SET_LABELS[feature_set]
        report["window_days"] = args.days
        report["nutrition_observed_cohort"] = nutrition_cohort
        report["sleep_summary_observed_cohort"] = (
            args.sleep_summary_observed_only
        )
        report["windows_by_participant"] = {
            participant: int(len(frame))
            for participant, frame in sorted(frames.items())
        }
        reports[feature_set] = report

    if len(reports) == 1:
        report = next(iter(reports.values()))
        default_name = (
            f"nested_lopo_tuning_{args.days}d.json"
            if args.feature_sets[0] == "glucose" and not nutrition_cohort
            else f"nested_lopo_tuning_{args.days}d_{args.feature_sets[0]}.json"
        )
    else:
        report = {
            "window_days": args.days,
            "nutrition_observed_cohort": nutrition_cohort,
            "sleep_summary_observed_cohort": (
                args.sleep_summary_observed_only
            ),
            "feature_sets": reports,
            "paired_feature_comparisons": compare_feature_reports(reports),
        }
        default_name = f"nested_lopo_multimodal_tuning_{args.days}d.json"
    output = args.output or args.processed_dir / default_name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(output),
                "feature_sets": args.feature_sets,
                "participants_by_feature_set": {
                    name: report["n_participants"]
                    for name, report in reports.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
