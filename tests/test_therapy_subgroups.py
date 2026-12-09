import unittest

from analyze_therapy_subgroups import (
    THERAPY_GROUPS,
    summarize_groups,
)


class TherapySubgroupTests(unittest.TestCase):
    def test_device_groups_match_the_article_counts(self):
        self.assertEqual(
            THERAPY_GROUPS["MDI"],
            (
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
        )
        self.assertEqual(
            THERAPY_GROUPS["Bomba"],
            ("2301", "2304", "2307", "2308", "2309", "2310", "2320"),
        )
        self.assertEqual(THERAPY_GROUPS["Não informado"], ("2303",))

    def test_group_summary_uses_participant_macro_mae(self):
        participants = ["2301", "2302", "2303", "2305"]
        tuned_mae = {"2301": 1.0, "2302": 2.0, "2303": 3.0, "2305": 4.0}
        fixed_mae = {"2301": 1.5, "2302": 2.5, "2303": 3.5, "2305": 4.5}
        per_participant = {
            participant: {
                "regression": {
                    "mae": tuned_mae[participant],
                    "rmse": tuned_mae[participant] + 0.1,
                }
            }
            for participant in participants
        }
        fixed_participant = {
            participant: {
                "regression": {
                    "mae": fixed_mae[participant],
                    "rmse": fixed_mae[participant] + 0.1,
                }
            }
            for participant in participants
        }
        report = {
            "participants": participants,
            "n_participants": len(participants),
            "n_windows": 4,
            "windows_by_participant": {
                participant: 1 for participant in participants
            },
            "comparison": {
                model: {
                    "fixed": {"per_participant": fixed_participant},
                    "tuned": {"per_participant": per_participant},
                }
                for model in ("XGBoost", "Random Forest", "Ridge")
            },
        }

        result = summarize_groups(report, samples=100, seed=1)

        self.assertEqual(
            result["groups"]["MDI"]["XGBoost"]["macro_mae"],
            3.0,
        )
        self.assertEqual(
            result["groups"]["Bomba"]["XGBoost"]["macro_mae"],
            1.0,
        )
        self.assertEqual(
            result["groups"]["MDI"]["XGBoost"][
                "tuned_minus_fixed_macro_mae"
            ],
            -0.5,
        )
        unknown_device = result["groups"]["Não informado"]["XGBoost"]
        self.assertEqual(unknown_device["participants"], ["2303"])
        self.assertEqual(unknown_device["n_participants"], 1)
        self.assertEqual(unknown_device["macro_mae"], 3.0)
        self.assertIsNone(unknown_device["bootstrap_95_ci_macro_mae"])
        self.assertEqual(
            result["pump_minus_mdi"]["XGBoost"]["difference_macro_mae"],
            -2.0,
        )


if __name__ == "__main__":
    unittest.main()
