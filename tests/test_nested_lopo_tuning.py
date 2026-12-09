import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from tune_manchester_nested_lopo import (
    FEATURE_SETS,
    compare_feature_reports,
    fit_predict,
    has_sleep_summary_observations,
    inner_lopo_splits,
    load_cohort,
    paired_bootstrap_mae_difference,
    parameter_candidates,
    prepare_fold,
    tune_parameters,
)


class NestedLopoTuningTests(unittest.TestCase):
    def test_candidate_sets_include_the_existing_fixed_parameters(self):
        candidates = parameter_candidates()

        self.assertIn(
            {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.05},
            candidates["XGBoost"],
        )
        self.assertIn(
            {"n_estimators": 300, "min_samples_leaf": 2, "max_depth": None},
            candidates["Random Forest"],
        )
        self.assertIn({"ridge__alpha": 1.0}, candidates["Ridge"])

    def test_inner_lopo_excludes_outer_test_participant_and_validation_group(self):
        frames = {
            participant: pd.DataFrame(
                {"risk_score": [0, 1], "feature": [0.0, 1.0]}
            )
            for participant in ("p1", "p2", "p3", "outer")
        }

        splits = list(inner_lopo_splits(frames, {"p1", "p2", "p3"}))

        self.assertEqual(len(splits), 3)
        for validation_participant, training, validation in splits:
            self.assertNotIn("outer", set(training["participant_id"]))
            self.assertEqual(
                set(validation["participant_id"]),
                {validation_participant},
            )
            self.assertNotIn(
                validation_participant,
                set(training["participant_id"]),
            )

    def test_fold_imputation_uses_only_training_values(self):
        training = pd.DataFrame(
            {
                "glucose_mean": [100.0, np.nan, 300.0],
                "risk_score": [0, 1, 2],
            }
        )
        evaluation = pd.DataFrame(
            {"glucose_mean": [1000.0, np.nan], "risk_score": [3, 4]}
        )

        train_features, test_features = prepare_fold(
            training,
            evaluation,
            ["glucose_mean"],
        )

        self.assertEqual(train_features["glucose_mean"].tolist(), [100, 200, 300])
        self.assertEqual(test_features["glucose_mean"].tolist(), [1000, 200])
        self.assertEqual(test_features["glucose_mean__missing"].tolist(), [0, 1])

    def test_complete_training_features_do_not_gain_constant_missing_indicators(self):
        training = pd.DataFrame(
            {"glucose_mean": [100.0, 200.0], "risk_score": [0, 1]}
        )
        evaluation = pd.DataFrame(
            {"glucose_mean": [150.0], "risk_score": [2]}
        )

        train_features, test_features = prepare_fold(
            training,
            evaluation,
            ["glucose_mean"],
        )

        self.assertEqual(list(train_features.columns), ["glucose_mean"])
        self.assertEqual(list(test_features.columns), ["glucose_mean"])

    def test_feature_sets_include_requested_modalities(self):
        self.assertIn(
            "sleep_summary_duration_s_mean",
            FEATURE_SETS["glucose_sleep_summary"],
        )
        self.assertIn(
            "nutrition_carbs_g_total",
            FEATURE_SETS["glucose_nutrition"],
        )
        self.assertIn(
            "nutrition_fibre_g_total",
            FEATURE_SETS["glucose_sleep_summary_nutrition"],
        )

    def test_nutrition_cohort_excludes_participants_without_observations(self):
        windows = pd.DataFrame(
            {
                "glucose_mean": [100.0],
                "risk_score": [1],
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for participant in ("p1", "p2", "p3"):
                pd.DataFrame({"nutrition_carbs_g": [10.0]}).to_csv(
                    root / f"participant_{participant}.csv",
                    index=False,
                )
            pd.DataFrame({"nutrition_carbs_g": [np.nan]}).to_csv(
                root / "participant_missing.csv",
                index=False,
            )
            with patch(
                "tune_manchester_nested_lopo.make_windows",
                return_value=windows,
            ) as make_windows_mock:
                frames = load_cohort(
                    root,
                    days=7,
                    feature_set="glucose_nutrition",
                    nutrition_observed_only=True,
                )

        self.assertEqual(set(frames), {"p1", "p2", "p3"})
        self.assertEqual(make_windows_mock.call_count, 3)
        self.assertTrue(
            all(
                call.kwargs["preserve_missing_nutrition"]
                for call in make_windows_mock.call_args_list
            )
        )

    def test_sleep_summary_observation_check_requires_an_observed_value(self):
        observed = pd.DataFrame({"sleep_summary_duration_s": [np.nan, 420.0]})
        missing = pd.DataFrame(
            {"sleep_summary_duration_s": [np.nan, np.nan]}
        )
        absent = pd.DataFrame({"sleep_step_count": [1.0]})

        self.assertTrue(has_sleep_summary_observations(observed))
        self.assertFalse(has_sleep_summary_observations(missing))
        self.assertFalse(has_sleep_summary_observations(absent))

    def test_sleep_summary_observed_cohort_excludes_empty_participant(self):
        windows = pd.DataFrame(
            {
                "glucose_mean": [100.0],
                "risk_score": [1],
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for participant in ("p1", "p2", "p3"):
                pd.DataFrame(
                    {"sleep_summary_duration_s": [420.0]}
                ).to_csv(root / f"participant_{participant}.csv", index=False)
            pd.DataFrame(
                {"sleep_summary_duration_s": [np.nan]}
            ).to_csv(root / "participant_missing.csv", index=False)
            with patch(
                "tune_manchester_nested_lopo.make_windows",
                return_value=windows,
            ) as make_windows_mock:
                frames = load_cohort(
                    root,
                    days=7,
                    feature_set="glucose_sleep_summary",
                    sleep_summary_observed_only=True,
                )

        self.assertEqual(set(frames), {"p1", "p2", "p3"})
        self.assertEqual(make_windows_mock.call_count, 3)

    def test_fit_predict_uses_the_selected_feature_set(self):
        training = pd.DataFrame(
            {
                "nutrition_carbs_g_total": [10.0, 20.0, 30.0],
                "risk_score": [0, 1, 2],
            }
        )
        evaluation = pd.DataFrame(
            {"nutrition_carbs_g_total": [15.0], "risk_score": [1]}
        )
        selected_features = ["nutrition_carbs_g_total"]

        with patch(
            "tune_manchester_nested_lopo.prepare_fold",
            wraps=prepare_fold,
        ) as prepare_mock:
            prediction = fit_predict(
                training,
                evaluation,
                "Ridge",
                features=selected_features,
            )

        self.assertEqual(prepare_mock.call_args.args[2], selected_features)
        self.assertEqual(prediction.shape, (1,))
        self.assertTrue(np.isfinite(prediction).all())

    def test_inner_tuning_scores_average_participant_errors(self):
        frames = {}
        for participant, offset in (("p1", 0.0), ("p2", 10.0), ("p3", 20.0)):
            values = np.array([offset, offset + 1.0, offset + 2.0])
            frames[participant] = pd.DataFrame(
                {
                    "glucose_mean": values,
                    "glucose_std": [1.0, 1.0, 1.0],
                    "glucose_min": values - 1.0,
                    "glucose_max": values + 1.0,
                    "glucose_missing_fraction": [0.0, 0.0, 0.0],
                    "risk_score": [0, 1, 2],
                }
            )

        parameters, scores = tune_parameters(
            frames,
            {"p1", "p2", "p3"},
            "Ridge",
            [{"ridge__alpha": 0.1}, {"ridge__alpha": 1.0}],
        )

        self.assertIn(parameters, ({"ridge__alpha": 0.1}, {"ridge__alpha": 1.0}))
        self.assertEqual(len(scores), 2)
        self.assertTrue(all(np.isfinite(value) for value in scores.values()))

    def test_paired_bootstrap_reports_first_minus_second_mae(self):
        first = {
            "p1": {"regression": {"mae": 2.0}},
            "p2": {"regression": {"mae": 3.0}},
        }
        second = {
            "p1": {"regression": {"mae": 1.0}},
            "p2": {"regression": {"mae": 1.0}},
        }

        result = paired_bootstrap_mae_difference(first, second, samples=100)

        self.assertEqual(result["participants"], 2)
        self.assertEqual(result["mean_mae_difference_first_minus_second"], 1.5)
        self.assertGreater(result["ci_95_lower"], 0)

    def test_feature_comparison_pairs_the_same_participants_and_windows(self):
        participants = ["p1", "p2", "p3"]
        windows = {participant: 4 for participant in participants}

        def make_report(mae):
            per_participant = {
                participant: {"regression": {"mae": mae}}
                for participant in participants
            }
            return {
                "participants": participants,
                "windows_by_participant": windows,
                "comparison": {
                    model: {"tuned": {"per_participant": per_participant}}
                    for model in ("XGBoost", "Random Forest", "Ridge")
                },
            }

        comparisons = compare_feature_reports(
            {
                "glucose": make_report(1.0),
                "glucose_nutrition": make_report(1.5),
            }
        )
        result = comparisons["glucose_nutrition"]

        self.assertTrue(result["same_participant_cohort"])
        self.assertTrue(result["same_windows_by_participant"])
        self.assertEqual(result["participants"], 3)
        self.assertEqual(
            result["models"]["Ridge"]["mean_mae_difference_first_minus_second"],
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
