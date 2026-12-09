import unittest

import pandas as pd

from run_proxy_formula_ablation import feature_sets, temporal_partitions


class ProxyFormulaAblationTests(unittest.TestCase):
    def test_temporal_validation_keeps_final_test_after_training_and_validation(self):
        windows = pd.DataFrame(
            {
                "window_id": range(10),
                "risk_score": range(10),
            }
        )

        train, validation, outer_train, test = temporal_partitions(
            {"p1": windows},
            {"p1"},
            outer_train_fraction=0.7,
            validation_train_fraction=0.7,
        )

        self.assertEqual(train["window_id"].tolist(), [0, 1, 2, 3])
        self.assertEqual(validation["window_id"].tolist(), [4, 5, 6])
        self.assertEqual(outer_train["window_id"].tolist(), [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(test["window_id"].tolist(), [7, 8, 9])
        self.assertFalse(
            set(outer_train["window_id"]).intersection(test["window_id"])
        )

    def test_feature_ablation_excludes_target_and_window_identifier(self):
        variants = feature_sets()

        self.assertIn("glucose_mean", variants["glucose_only"])
        self.assertIn("sleep_summary_duration_s_mean", variants["sleep_summary_only"])
        self.assertIn("glucose_mean", variants["glucose_plus_sleep_summary"])
        self.assertIn(
            "sleep_summary_duration_s_mean",
            variants["glucose_plus_sleep_summary"],
        )
        for features in variants.values():
            self.assertNotIn("risk_score", features)
            self.assertNotIn("window_id", features)


if __name__ == "__main__":
    unittest.main()
