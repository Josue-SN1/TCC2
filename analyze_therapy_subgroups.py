"""Summarize nested-LOPO errors by the insulin-delivery profiles in Table 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "Manchester_processed"
MODEL_NAMES = ("XGBoost", "Random Forest", "Ridge")
THERAPY_GROUPS = {
    "MDI": (
        "2302",
        "2305",
        "2306",
        "2313",
        "2314",
        "2401",
        "2403",
        "2404",
        "2405",
    ),
    "Bomba": (
        "2301",
        "2304",
        "2307",
        "2308",
        "2309",
        "2310",
        "2320",
    ),
    "Não informado": ("2303",),
}


def bootstrap_mean_interval(
    values: list[float],
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    if not values:
        raise ValueError("At least one participant metric is required.")
    draws = rng.choice(values, size=(samples, len(values)), replace=True)
    means = draws.mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def summarize_groups(
    report: dict[str, Any],
    samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    participant_ids = set(report["participants"])
    assigned_ids = {
        participant for members in THERAPY_GROUPS.values() for participant in members
    }
    if not participant_ids.issubset(assigned_ids):
        unexpected = sorted(participant_ids - assigned_ids)
        raise ValueError(
            "The report cohort does not match the source device mapping. "
            f"Unmapped participants: {unexpected}."
        )

    window_counts = report["windows_by_participant"]
    group_results: dict[str, Any] = {}
    model_differences: dict[str, Any] = {}
    rng = np.random.default_rng(seed)

    for model_name in MODEL_NAMES:
        model_comparison = report["comparison"][model_name]
        model_results = model_comparison["tuned"]["per_participant"]
        fixed_results = model_comparison["fixed"]["per_participant"]
        model_differences[model_name] = {}
        for group_name, group_ids in THERAPY_GROUPS.items():
            available_ids = [participant for participant in group_ids if participant in participant_ids]
            person_mae = [
                float(model_results[participant]["regression"]["mae"])
                for participant in available_ids
            ]
            person_rmse = [
                float(model_results[participant]["regression"]["rmse"])
                for participant in available_ids
            ]
            counts = [int(window_counts[participant]) for participant in available_ids]
            tuning_deltas = [
                float(
                    model_results[participant]["regression"]["mae"]
                    - fixed_results[participant]["regression"]["mae"]
                )
                for participant in available_ids
            ]
            if person_mae:
                mae_ci = (
                    bootstrap_mean_interval(person_mae, samples, rng)
                    if len(person_mae) > 1
                    else None
                )
                delta_ci = (
                    bootstrap_mean_interval(tuning_deltas, samples, rng)
                    if len(tuning_deltas) > 1
                    else None
                )
                macro_mae = float(np.mean(person_mae))
                median_mae = float(np.median(person_mae))
                pooled_mae = float(np.average(person_mae, weights=counts))
                pooled_rmse = float(
                    np.sqrt(np.average(np.square(person_rmse), weights=counts))
                )
                mean_tuning_delta = float(np.mean(tuning_deltas))
            else:
                mae_ci = None
                delta_ci = None
                macro_mae = None
                median_mae = None
                pooled_mae = None
                pooled_rmse = None
                mean_tuning_delta = None
            group_results.setdefault(group_name, {})[model_name] = {
                "participants": available_ids,
                "n_participants": len(available_ids),
                "n_windows": sum(counts),
                "macro_mae": macro_mae,
                "median_participant_mae": median_mae,
                "bootstrap_95_ci_macro_mae": (
                    list(mae_ci) if mae_ci is not None else None
                ),
                "pooled_mae": pooled_mae,
                "pooled_rmse": pooled_rmse,
                "tuned_minus_fixed_macro_mae": mean_tuning_delta,
                "bootstrap_95_ci_tuned_minus_fixed_macro_mae": (
                    list(delta_ci) if delta_ci is not None else None
                ),
                "per_participant": {
                    participant: {
                        "n_windows": count,
                        "mae_tuned": mae,
                        "rmse_tuned": rmse,
                        "mae_fixed": float(
                            fixed_results[participant]["regression"]["mae"]
                        ),
                        "tuned_minus_fixed_mae": delta,
                    }
                    for participant, count, mae, rmse, delta in zip(
                        available_ids,
                        counts,
                        person_mae,
                        person_rmse,
                        tuning_deltas,
                    )
                },
            }

        mdi = group_results["MDI"][model_name]
        pump = group_results["Bomba"][model_name]
        mdi_values = [
            model_results[participant]["regression"]["mae"]
            for participant in mdi["participants"]
        ]
        pump_values = [
            model_results[participant]["regression"]["mae"]
            for participant in pump["participants"]
        ]
        bootstrap_differences = (
            rng.choice(pump_values, size=(samples, len(pump_values)), replace=True).mean(axis=1)
            - rng.choice(mdi_values, size=(samples, len(mdi_values)), replace=True).mean(axis=1)
        )
        lower, upper = np.quantile(bootstrap_differences, [0.025, 0.975])
        model_differences[model_name] = {
            "contrast": "Bomba menos MDI; positivo indica maior MAE na bomba",
            "difference_macro_mae": float(np.mean(pump_values) - np.mean(mdi_values)),
            "bootstrap_95_ci": [float(lower), float(upper)],
            "bootstrap_samples": samples,
        }

    return {
        "feature_set": report.get("feature_set", "glucose"),
        "n_participants": report["n_participants"],
        "n_windows": int(
            report.get("n_windows", sum(window_counts.values()))
        ),
        "metric": (
            "Primary: mean of participant-level MAEs (each participant has "
            "equal weight); pooled MAE and RMSE are secondary."
        ),
        "uncertainty": (
            "Participant bootstrap of the already-computed outer-fold "
            "predictions; no model refitting."
        ),
        "groups": group_results,
        "pump_minus_mdi": model_differences,
    }


def summarize_feature_differences(
    reports: dict[str, dict[str, Any]],
    samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    baseline = reports.get("glucose")
    if baseline is None:
        return {}
    baseline_participants = set(baseline["participants"])
    rng = np.random.default_rng(seed)
    results: dict[str, Any] = {}
    for feature_set, report in reports.items():
        if feature_set == "glucose":
            continue
        common = baseline_participants & set(report["participants"])
        results[feature_set] = {}
        for group_name, group_ids in THERAPY_GROUPS.items():
            participants = sorted(common & set(group_ids))
            results[feature_set][group_name] = {}
            for model_name in MODEL_NAMES:
                baseline_scores = baseline["comparison"][model_name]["tuned"][
                    "per_participant"
                ]
                feature_scores = report["comparison"][model_name]["tuned"][
                    "per_participant"
                ]
                differences = {
                    participant: float(
                        feature_scores[participant]["regression"]["mae"]
                        - baseline_scores[participant]["regression"]["mae"]
                    )
                    for participant in participants
                }
                values = list(differences.values())
                interval = (
                    bootstrap_mean_interval(values, samples, rng)
                    if len(values) > 1
                    else None
                )
                results[feature_set][group_name][model_name] = {
                    "n_participants": len(participants),
                    "contrast": "feature set minus glucose; positive means worse MAE",
                    "mean_participant_mae_difference": (
                        float(np.mean(values)) if values else None
                    ),
                    "bootstrap_95_ci": list(interval) if interval else None,
                    "per_participant": differences,
                }
    return results


def load_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--glucose-report",
        type=Path,
        default=REPORT_DIR / "nested_lopo_tuning_7d.json",
    )
    parser.add_argument(
        "--multimodal-report",
        type=Path,
        default=REPORT_DIR / "nested_lopo_multimodal_tuning_7d.json",
    )
    parser.add_argument(
        "--sleep-sensitivity-report",
        type=Path,
        default=REPORT_DIR / "nested_lopo_sleep_observed_sensitivity_7d.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPORT_DIR / "therapy_subgroup_analysis_7d.json",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        raise ValueError("--bootstrap-samples must be positive.")

    analyses: dict[str, Any] = {}
    glucose_report = load_report(args.glucose_report)
    analyses["glucose_17_participant_cohort"] = summarize_groups(
        glucose_report,
        samples=args.bootstrap_samples,
        seed=args.seed,
    )

    multimodal_report = load_report(args.multimodal_report)
    analyses["matched_15_participant_cohort"] = {
        "feature_sets": {
            feature_set: summarize_groups(
                report,
                samples=args.bootstrap_samples,
                seed=args.seed,
            )
            for feature_set, report in multimodal_report["feature_sets"].items()
        },
        "paired_feature_differences_by_group": summarize_feature_differences(
            multimodal_report["feature_sets"],
            samples=args.bootstrap_samples,
            seed=args.seed,
        ),
    }

    if args.sleep_sensitivity_report.exists():
        sleep_report = load_report(args.sleep_sensitivity_report)
        analyses["sleep_observed_sensitivity_cohort"] = {
            "feature_sets": {
                feature_set: summarize_groups(
                    report,
                    samples=args.bootstrap_samples,
                    seed=args.seed,
                )
                for feature_set, report in sleep_report["feature_sets"].items()
            },
            "paired_feature_differences_by_group": summarize_feature_differences(
                sleep_report["feature_sets"],
                samples=args.bootstrap_samples,
                seed=args.seed,
            ),
        }

    output = {
        "source": (
            "Alsuhaymi et al. (2025), Table 2, DOI 10.1038/s41597-025-05695-1"
        ),
        "therapy_groups": {
            group: list(participants)
            for group, participants in THERAPY_GROUPS.items()
        },
        "pump_device_models": {
            "Tandem t:slim X2": ["2301", "2307"],
            "Medtronic MiniMed 780G": ["2304", "2308", "2309", "2310"],
            "Omnipod 5": ["2320"],
        },
        "analyses": analyses,
        "interpretation": (
            "Exploratory subgroup summaries only. Treatment type is not "
            "randomized, groups are small, and group differences must not be "
            "interpreted as causal treatment effects or clinical superiority."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
