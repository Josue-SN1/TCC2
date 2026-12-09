import unittest

import numpy as np
import pandas as pd

from run_complete_case_experiments import has_observations, prepare_fold
from train_manchester_baseline import make_windows


class CompleteCaseExperimentTests(unittest.TestCase):
    def test_cohort_requires_observations_in_each_requested_source_column(self):
        source = pd.DataFrame(
            {
                "basal": [0.2, np.nan],
                "bolus": [np.nan, np.nan],
            }
        )

        self.assertTrue(has_observations(source, ("basal",)))
        self.assertFalse(has_observations(source, ("basal", "bolus")))
        self.assertFalse(has_observations(source, ("not_present",)))

    def test_imputation_uses_training_median_and_keeps_missing_indicators(self):
        train = pd.DataFrame({"insulin": [1.0, np.nan, 3.0]})
        test = pd.DataFrame({"insulin": [100.0, np.nan]})

        train_features, test_features = prepare_fold(train, test, ["insulin"])

        self.assertEqual(train_features["insulin"].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(test_features["insulin"].tolist(), [100.0, 2.0])
        self.assertEqual(train_features["insulin__missing"].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(test_features["insulin__missing"].tolist(), [0.0, 1.0])

    def test_insulin_without_observations_stays_missing_in_windows(self):
        timestamps = pd.date_range("2024-01-01", periods=20, freq="5min")
        timestamps = timestamps.append(
            pd.date_range("2024-01-08", periods=20, freq="5min")
        )
        source = pd.DataFrame(
            {
                "timestamp": timestamps,
                "glucose_mg_dl": [150.0] * len(timestamps),
                "basal_basal_dose": [np.nan] * len(timestamps),
            }
        )

        windows = make_windows(source, days=7)

        self.assertEqual(len(windows), 1)
        self.assertTrue(pd.isna(windows.loc[0, "basal_basal_dose_total"]))


if __name__ == "__main__":
    unittest.main()
