"""Compare complete-case Manchester feature groups with nested evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from train_manchester_baseline import (
    ACTIVITY_COLUMNS,
    GLUCOSE_FEATURES,
    INSULIN_BASAL_COLUMNS,
    INSULIN_BOLUS_COLUMNS,
    SLEEP_SUMMARY_COLUMNS,
    classification_metrics,
    make_windows,
)
from validate_manchester_lopo import make_model_set, regression_metrics


ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "Manchester_processed"
DEFAULT_OUTPUT_DIR = PROCESSED_DIR / "complete_case_feature_tests"
THRESHOLDS = (1, 2, 3)

SOURCE_COLUMNS = {
    "basal": tuple(INSULIN_BASAL_COLUMNS),
    "bolus": tuple(INSULIN_BOLUS_COLUMNS),
    "basal_bolus": tuple(INSULIN_BASAL_COLUMNS + INSULIN_BOLUS_COLUMNS),
    "heart_rate": ("sleep_heart_rate",),
    "activity_steps": tuple(ACTIVITY_COLUMNS),
    "sleep_summary": tuple(SLEEP_SUMMARY_COLUMNS),
}
WINDOW_FEATURES = {
    "basal": tuple(f"{column}_total" for column in INSULIN_BASAL_COLUMNS),
    "bolus": tuple(f"{column}_total" for column in INSULIN_BOLUS_COLUMNS),
    "basal_bolus": tuple(
        f"{column}_total" for column in INSULIN_BASAL_COLUMNS + INSULIN_BOLUS_COLUMNS
    ),
    "heart_rate": ("sleep_heart_rate_mean",),
    "activity_steps": (
        "activity_step_count_mean",
        "activity_step_count_observed_fraction",
    ),
    "sleep_summary": tuple(f"{column}_mean" for column in SLEEP_SUMMARY_COLUMNS),
}
CANDIDATE_GROUPS = ("basal", "bolus", "heart_rate", "activity_steps", "sleep_summary")
GROUP_DESCRIPTIONS = {
    "basal": "total basal insulin in the current window",
    "bolus": "total bolus insulin in the current window",
    "basal_bolus": "basal and bolus totals in the current window",
    "heart_rate": "mean observed sleep-stream heart rate in the current window",
    "activity_steps": (
        "mean observed activity step count per five-minute bin and the fraction "
        "of bins with an observed step count"
    ),
    "sleep_summary": (
        "daily sleep duration, stages, awake/unmeasurable time, and session count"
    ),
}


def has_observations(frame: pd.DataFrame, columns: Iterable[str]) -> bool:
    return all(column in frame and frame[column].notna().any() for column in columns)


def prepare_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_values = train.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    test_values = test.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    train_missing = train_values.isna().astype(float)
    test_missing = test_values.isna().astype(float)
    train_missing.columns = [f"{column}__missing" for column in features]
    test_missing.columns = train_missing.columns

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train_transformed = imputer.fit_transform(train_values)
    test_transformed = imputer.transform(test_values)
    if not isinstance(train_transformed, np.ndarray) or not isinstance(
        test_transformed, np.ndarray
    ):
        raise TypeError("Expected dense imputed features from dense input data.")
    train_imputed = pd.DataFrame(
        train_transformed,
        columns=features,
        index=train.index,
    )
    test_imputed = pd.DataFrame(
        test_transformed,
        columns=features,
        index=test.index,
    )
    return (
        pd.concat([train_imputed, train_missing], axis=1),
        pd.concat([test_imputed, test_missing], axis=1),
    )


def risk_distribution(values: pd.Series) -> dict[str, int]:
    counts = values.value_counts().reindex(range(6), fill_value=0).sort_index()
    return {str(score): int(count) for score, count in counts.items()}


def binary_distribution(
    values: pd.Series,
    thresholds: list[int],
) -> dict[str, dict[str, int]]:
    return {
        str(threshold): {
            "negative": int((values < threshold).sum()),
            "positive": int((values >= threshold).sum()),
        }
        for threshold in thresholds
    }


def summarize_predictions(
    truth: pd.Series,
    prediction: np.ndarray,
    thresholds: list[int],
) -> dict[str, Any]:
    classification: dict[str, Any] = {}
    for threshold in thresholds:
        labels = (truth >= threshold).astype(int)
        binary_prediction = (prediction >= threshold).astype(int)
        classification[str(threshold)] = classification_metrics(
            labels,
            binary_prediction,
            prediction,
        )
    return {
        "regression": regression_metrics(truth, prediction),
        "classification_by_threshold": classification,
    }


def fit_and_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
) -> dict[str, np.ndarray]:
    if train.empty or test.empty:
        raise ValueError("Both training and evaluation windows must be non-empty.")
    train_features, test_features = prepare_fold(train, test, features)
    predictions: dict[str, np.ndarray] = {}
    for name, model in make_model_set().items():
        model.fit(train_features, train["risk_score"])
        predictions[name] = np.clip(model.predict(test_features), 0, 5)
    return predictions


def evaluate_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    thresholds: list[int],
) -> dict[str, Any]:
    predictions = fit_and_predict(train, test, features)
    models = {
        name: summarize_predictions(test["risk_score"], prediction, thresholds)
        for name, prediction in predictions.items()
    }
    return {
        "train_windows": int(len(train)),
        "test_windows": int(len(test)),
        "train_participants": sorted(train["participant_id"].unique().tolist()),
        "test_participants": sorted(test["participant_id"].unique().tolist()),
        "train_risk_distribution": risk_distribution(train["risk_score"]),
        "test_risk_distribution": risk_distribution(test["risk_score"]),
        "train_binary_distribution": binary_distribution(
            train["risk_score"], thresholds
        ),
        "test_binary_distribution": binary_distribution(
            test["risk_score"], thresholds
        ),
        "models": models,
    }


def concatenate_frames(
    frames_by_participant: dict[str, pd.DataFrame],
    participants: Iterable[str],
) -> pd.DataFrame:
    frames = [
        frames_by_participant[participant].assign(participant_id=participant)
        for participant in sorted(participants)
        if participant in frames_by_participant
    ]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def temporal_split(
    frames_by_participant: dict[str, pd.DataFrame],
    participants: set[str],
    train_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_frames: dict[str, pd.DataFrame] = {}
    test_frames: dict[str, pd.DataFrame] = {}
    for participant in sorted(participants):
        windows = frames_by_participant[participant]
        split = int(len(windows) * train_fraction)
        train_frames[participant] = windows.iloc[:split]
        test_frames[participant] = windows.iloc[split:]
    train = concatenate_frames(train_frames, participants)
    test = concatenate_frames(test_frames, participants)
    if train.empty or test.empty:
        raise RuntimeError("The selected cohort has no valid temporal train/test split.")
    return train, test


def run_lopo(
    frames_by_participant: dict[str, pd.DataFrame],
    participants: set[str],
    variant_features: dict[str, list[str]],
    thresholds: list[int],
) -> dict[str, Any]:
    predictions: dict[str, dict[str, list[np.ndarray]]] = {
        variant: {model: [] for model in make_model_set()}
        for variant in variant_features
    }
    truths: list[np.ndarray] = []
    participant_results: dict[str, Any] = {}
    fold_train_windows: dict[str, int] = {}

    for held_out in sorted(participants):
        test = frames_by_participant[held_out].assign(participant_id=held_out)
        train = concatenate_frames(
            frames_by_participant,
            participants - {held_out},
        )
        if train.empty or test.empty:
            raise RuntimeError(f"LOPO fold for participant {held_out} is not evaluable.")
        truths.append(test["risk_score"].to_numpy())
        fold_train_windows[held_out] = int(len(train))
        participant_results[held_out] = {
            "test_windows": int(len(test)),
            "models": {},
        }

        for variant, features in variant_features.items():
            fold_predictions = fit_and_predict(train, test, features)
            for model_name, prediction in fold_predictions.items():
                predictions[variant][model_name].append(prediction)
                participant_results[held_out]["models"].setdefault(
                    model_name, {}
                )
                participant_results[held_out]["models"][model_name][variant] = (
                    summarize_predictions(test["risk_score"], prediction, thresholds)
                )

    all_truth = np.concatenate(truths)
    pooled_models: dict[str, Any] = {}
    for variant, model_predictions in predictions.items():
        pooled_models[variant] = {
            model_name: summarize_predictions(
                pd.Series(all_truth),
                np.concatenate(fold_predictions),
                thresholds,
            )
            for model_name, fold_predictions in model_predictions.items()
        }

    return {
        "train_windows_by_fold": fold_train_windows,
        "test_windows": int(len(all_truth)),
        "train_participants_per_fold": len(participants) - 1,
        "test_participants": sorted(participants),
        "test_risk_distribution": risk_distribution(pd.Series(all_truth)),
        "test_binary_distribution": binary_distribution(
            pd.Series(all_truth), thresholds
        ),
        "variants": pooled_models,
        "per_participant": participant_results,
    }


def make_variant_features(group: str) -> dict[str, list[str]]:
    return {
        "glucose_only": list(GLUCOSE_FEATURES),
        f"glucose_plus_{group}": list(GLUCOSE_FEATURES) + list(WINDOW_FEATURES[group]),
    }


def write_json(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def evaluate_single_group(
    group: str,
    frames_by_participant: dict[str, pd.DataFrame],
    participants: set[str],
    days: int,
    thresholds: list[int],
    train_fraction: float,
    output_dir: Path,
) -> list[dict[str, Any]]:
    variants = make_variant_features(group)
    reports: list[dict[str, Any]] = []
    temporal_train, temporal_test = temporal_split(
        frames_by_participant,
        participants,
        train_fraction,
    )
    temporal_report = {
        "validation": "chronological per-participant train/test",
        "feature_group": group,
        "feature_group_description": GROUP_DESCRIPTIONS[group],
        "window_days": days,
        "train_fraction": train_fraction,
        "classification_policy": (
            "threshold the continuous predicted risk_score at each listed threshold"
        ),
        "thresholds": thresholds,
        "participants": sorted(participants),
        "n_participants": len(participants),
        "features": variants,
        "variants": {
            variant: evaluate_train_test(
                temporal_train,
                temporal_test,
                features,
                thresholds,
            )
            for variant, features in variants.items()
        },
    }
    temporal_path = output_dir / "temporal" / f"{group}.json"
    write_json(temporal_path, temporal_report)
    temporal_report["report_path"] = str(temporal_path)
    reports.append(temporal_report)

    lopo_report = {
        "validation": "leave-one-participant-out",
        "feature_group": group,
        "feature_group_description": GROUP_DESCRIPTIONS[group],
        "window_days": days,
        "classification_policy": (
            "threshold the continuous predicted risk_score at each listed threshold"
        ),
        "thresholds": thresholds,
        "participants": sorted(participants),
        "n_participants": len(participants),
        "features": variants,
        **run_lopo(frames_by_participant, participants, variants, thresholds),
    }
    lopo_path = output_dir / "lopo" / f"{group}.json"
    write_json(lopo_path, lopo_report)
    lopo_report["report_path"] = str(lopo_path)
    reports.append(lopo_report)
    return reports


def ridge_mae(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
) -> float:
    train_features, validation_features = prepare_fold(train, validation, features)
    model = make_model_set()["Ridge"]
    model.fit(train_features, train["risk_score"])
    prediction = np.clip(model.predict(validation_features), 0, 5)
    return float(regression_metrics(validation["risk_score"], prediction)["mae"])


def choose_groups(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    max_groups: int,
) -> tuple[list[str], dict[str, float]]:
    baseline_mae = ridge_mae(train, validation, list(GLUCOSE_FEATURES))
    scores = {
        "glucose_only": baseline_mae,
    }
    for group in CANDIDATE_GROUPS:
        features = list(GLUCOSE_FEATURES) + list(WINDOW_FEATURES[group])
        scores[group] = ridge_mae(train, validation, features)
    improving = [
        group for group in CANDIDATE_GROUPS if scores[group] < baseline_mae
    ]
    improving.sort(key=lambda group: scores[group])
    return improving[:max_groups], scores


def inner_temporal_data(
    frames_by_participant: dict[str, pd.DataFrame],
    participants: set[str],
    outer_train_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    outer_train_frames: dict[str, pd.DataFrame] = {}
    outer_test_frames: dict[str, pd.DataFrame] = {}
    inner_train_frames: dict[str, pd.DataFrame] = {}
    inner_validation_frames: dict[str, pd.DataFrame] = {}

    for participant in sorted(participants):
        windows = frames_by_participant[participant]
        outer_split = int(len(windows) * outer_train_fraction)
        outer_train = windows.iloc[:outer_split]
        outer_test_frames[participant] = windows.iloc[outer_split:]
        outer_train_frames[participant] = outer_train
        inner_split = int(len(outer_train) * 0.7)
        if inner_split > 0 and inner_split < len(outer_train):
            inner_train_frames[participant] = outer_train.iloc[:inner_split]
            inner_validation_frames[participant] = outer_train.iloc[inner_split:]

    inner_train = concatenate_frames(
        inner_train_frames,
        set(inner_train_frames),
    )
    inner_validation = concatenate_frames(
        inner_validation_frames,
        set(inner_validation_frames),
    )
    if inner_train.empty or inner_validation.empty:
        raise RuntimeError(
            "Not enough temporal windows for inner feature selection in the common cohort."
        )
    return inner_train, inner_validation, outer_train_frames, outer_test_frames


def run_nested_temporal_combination(
    frames_by_participant: dict[str, pd.DataFrame],
    participants: set[str],
    thresholds: list[int],
    train_fraction: float,
    max_groups: int,
) -> dict[str, Any]:
    inner_train, inner_validation, outer_train_frames, outer_test_frames = (
        inner_temporal_data(frames_by_participant, participants, train_fraction)
    )
    selected, inner_scores = choose_groups(
        inner_train,
        inner_validation,
        max_groups,
    )
    train = concatenate_frames(outer_train_frames, set(outer_train_frames))
    test = concatenate_frames(outer_test_frames, set(outer_test_frames))
    variant_features = {
        "glucose_only": list(GLUCOSE_FEATURES),
        "glucose_plus_inner_selected": list(GLUCOSE_FEATURES)
        + [
            feature
            for group in selected
            for feature in WINDOW_FEATURES[group]
        ],
    }
    return {
        "validation": "nested chronological per-participant train/test",
        "selection_metric": "Ridge MAE on inner chronological validation",
        "selection_candidate_groups": list(CANDIDATE_GROUPS),
        "max_selected_groups": max_groups,
        "selected_groups": selected,
        "inner_mae_by_group": inner_scores,
        "participants": sorted(participants),
        "n_participants": len(participants),
        "thresholds": thresholds,
        "features": variant_features,
        "variants": {
            variant: evaluate_train_test(train, test, features, thresholds)
            for variant, features in variant_features.items()
        },
    }


def inner_lopo_scores(
    frames_by_participant: dict[str, pd.DataFrame],
    participants: set[str],
) -> dict[str, float]:
    fold_scores: dict[str, list[float]] = {
        group: [] for group in ("glucose_only",) + CANDIDATE_GROUPS
    }
    for validation_participant in sorted(participants):
        validation = frames_by_participant[validation_participant].assign(
            participant_id=validation_participant
        )
        train = concatenate_frames(
            frames_by_participant,
            participants - {validation_participant},
        )
        features_by_group = {
            "glucose_only": list(GLUCOSE_FEATURES),
            **{
                group: list(GLUCOSE_FEATURES) + list(WINDOW_FEATURES[group])
                for group in CANDIDATE_GROUPS
            },
        }
        for group, features in features_by_group.items():
            fold_scores[group].append(
                ridge_mae(
                    train,
                    validation,
                    features,
                )
            )
    return {
        group: float(np.mean(scores)) for group, scores in fold_scores.items()
    }


def run_nested_lopo_combination(
    frames_by_participant: dict[str, pd.DataFrame],
    participants: set[str],
    thresholds: list[int],
    max_groups: int,
) -> dict[str, Any]:
    selected_by_outer_fold: dict[str, list[str]] = {}
    selection_scores: dict[str, dict[str, float]] = {}
    variant_predictions: dict[str, dict[str, list[np.ndarray]]] = {
        "glucose_only": {model: [] for model in make_model_set()},
        "glucose_plus_inner_selected": {model: [] for model in make_model_set()},
    }
    truths: list[np.ndarray] = []
    per_participant: dict[str, Any] = {}
    train_windows_by_fold: dict[str, int] = {}

    for held_out in sorted(participants):
        train_participants = participants - {held_out}
        train = concatenate_frames(frames_by_participant, train_participants)
        test = frames_by_participant[held_out].assign(participant_id=held_out)
        scores = inner_lopo_scores(frames_by_participant, train_participants)
        baseline_mae = scores["glucose_only"]
        improving = [
            group for group in CANDIDATE_GROUPS if scores[group] < baseline_mae
        ]
        improving.sort(key=lambda group: scores[group])
        selected = improving[:max_groups]
        selected_by_outer_fold[held_out] = selected
        selection_scores[held_out] = scores
        truths.append(test["risk_score"].to_numpy())
        train_windows_by_fold[held_out] = int(len(train))
        per_participant[held_out] = {
            "test_windows": int(len(test)),
            "selected_groups": selected,
            "inner_mae_by_group": scores,
            "models": {},
        }

        dynamic_features = list(GLUCOSE_FEATURES) + [
            feature for group in selected for feature in WINDOW_FEATURES[group]
        ]
        fold_features = {
            "glucose_only": list(GLUCOSE_FEATURES),
            "glucose_plus_inner_selected": dynamic_features,
        }
        for variant, features in fold_features.items():
            predictions = fit_and_predict(train, test, features)
            for model_name, prediction in predictions.items():
                variant_predictions[variant][model_name].append(prediction)
                per_participant[held_out]["models"].setdefault(model_name, {})
                per_participant[held_out]["models"][model_name][variant] = (
                    summarize_predictions(test["risk_score"], prediction, thresholds)
                )

    all_truth = np.concatenate(truths)
    pooled = {
        variant: {
            model_name: summarize_predictions(
                pd.Series(all_truth),
                np.concatenate(fold_predictions),
                thresholds,
            )
            for model_name, fold_predictions in model_predictions.items()
        }
        for variant, model_predictions in variant_predictions.items()
    }
    selected_counts: dict[str, int] = {}
    for groups in selected_by_outer_fold.values():
        for group in groups:
            selected_counts[group] = selected_counts.get(group, 0) + 1
    return {
        "validation": "nested leave-one-participant-out",
        "selection_metric": "Ridge MAE in inner leave-one-participant-out folds",
        "selection_candidate_groups": list(CANDIDATE_GROUPS),
        "max_selected_groups": max_groups,
        "participants": sorted(participants),
        "n_participants": len(participants),
        "train_windows_by_fold": train_windows_by_fold,
        "test_windows": int(len(all_truth)),
        "test_risk_distribution": risk_distribution(pd.Series(all_truth)),
        "test_binary_distribution": binary_distribution(
            pd.Series(all_truth), thresholds
        ),
        "thresholds": thresholds,
        "selected_groups_by_outer_fold": selected_by_outer_fold,
        "inner_mae_by_outer_fold": selection_scores,
        "selection_frequency": selected_counts,
        "variants": pooled,
        "per_participant": per_participant,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--thresholds", nargs="+", type=int, default=list(THRESHOLDS))
    parser.add_argument("--max-combined-groups", type=int, default=2)
    args = parser.parse_args()
    if args.days <= 0:
        raise ValueError("--days must be positive.")
    if not 0.5 <= args.train_fraction < 1:
        raise ValueError("--train-fraction must be at least 0.5 and below 1.")
    if not args.thresholds or any(value not in {1, 2, 3, 4, 5} for value in args.thresholds):
        raise ValueError("--thresholds must contain values between 1 and 5.")
    if len(set(args.thresholds)) != len(args.thresholds):
        raise ValueError("--thresholds must not contain duplicates.")
    if args.max_combined_groups < 1:
        raise ValueError("--max-combined-groups must be positive.")

    paths = sorted(args.processed_dir.glob("participant_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No processed participant files in {args.processed_dir}")

    frames_by_participant: dict[str, pd.DataFrame] = {}
    source_eligible: dict[str, set[str]] = {
        group: set() for group in SOURCE_COLUMNS
    }
    source_eligible["glucose_only"] = set()
    for path in paths:
        participant = path.stem.removeprefix("participant_")
        source = pd.read_csv(path)
        if has_observations(source, ("glucose_mg_dl",)):
            source_eligible["glucose_only"].add(participant)
        for group, columns in SOURCE_COLUMNS.items():
            if has_observations(source, columns):
                source_eligible[group].add(participant)
        windows = make_windows(source, args.days)
        if not windows.empty:
            frames_by_participant[participant] = windows

    all_participants = set(source_eligible["glucose_only"])
    window_participants = set(frames_by_participant)
    cohort_by_group = {
        group: participants & window_participants
        for group, participants in source_eligible.items()
    }
    if len(cohort_by_group["glucose_only"]) < 2:
        raise RuntimeError("At least two evaluable glucose participants are required.")

    coverage = {
        "dataset": "T1D-UOM Manchester",
        "window_days": args.days,
        "target": "next-window metabolic-risk proxy ordinal score (0-5), not observed DKA",
        "available_glucose_participants": sorted(all_participants),
        "participants_with_valid_windows": sorted(window_participants),
        "feature_groups": {
            group: {
                "description": GROUP_DESCRIPTIONS[group],
                "source_participants": sorted(source_eligible[group]),
                "evaluated_participants": sorted(cohort_by_group[group]),
                "n_source_participants": len(source_eligible[group]),
                "n_evaluated_participants": len(cohort_by_group[group]),
                "excluded_from_glucose_cohort": sorted(
                    all_participants - source_eligible[group]
                ),
                "window_features": list(WINDOW_FEATURES[group]),
            }
            for group in SOURCE_COLUMNS
        },
    }
    write_json(args.output_dir / "coverage.json", coverage)
    print(json.dumps(coverage, indent=2, ensure_ascii=False))

    single_reports: list[dict[str, Any]] = []
    for group in SOURCE_COLUMNS:
        participants = cohort_by_group[group]
        if len(participants) < 2:
            raise RuntimeError(f"Feature group {group} has fewer than two participants.")
        single_reports.extend(
            evaluate_single_group(
                group,
                frames_by_participant,
                participants,
                args.days,
                args.thresholds,
                args.train_fraction,
                args.output_dir,
            )
        )

    combined_cohort = set.intersection(
        *(cohort_by_group[group] for group in CANDIDATE_GROUPS)
    )
    if len(combined_cohort) < 3:
        raise RuntimeError("Fewer than three participants have every candidate modality.")
    nested_temporal = run_nested_temporal_combination(
        frames_by_participant,
        combined_cohort,
        args.thresholds,
        args.train_fraction,
        args.max_combined_groups,
    )
    nested_lopo = run_nested_lopo_combination(
        frames_by_participant,
        combined_cohort,
        args.thresholds,
        args.max_combined_groups,
    )
    nested_temporal.update(
        {
            "window_days": args.days,
            "target": coverage["target"],
            "feature_group_descriptions": GROUP_DESCRIPTIONS,
        }
    )
    nested_lopo.update(
        {
            "window_days": args.days,
            "target": coverage["target"],
            "feature_group_descriptions": GROUP_DESCRIPTIONS,
        }
    )
    temporal_path = args.output_dir / "combined" / "temporal_nested.json"
    lopo_path = args.output_dir / "combined" / "lopo_nested.json"
    write_json(temporal_path, nested_temporal)
    write_json(lopo_path, nested_lopo)

    summary = {
        "target": coverage["target"],
        "window_days": args.days,
        "thresholds": args.thresholds,
        "validation_methods": [
            f"temporal {args.train_fraction:.0%}/{1 - args.train_fraction:.0%}",
            "LOPO",
        ],
        "feature_group_participants": {
            group: sorted(cohort_by_group[group]) for group in SOURCE_COLUMNS
        },
        "single_group_reports": [
            report["report_path"] for report in single_reports
        ],
        "nested_combination_reports": [str(temporal_path), str(lopo_path)],
    }
    write_json(args.output_dir / "run_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
