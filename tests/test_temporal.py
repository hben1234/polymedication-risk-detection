import unittest

import pandas as pd

from polymedication.temporal import (
    FEATURE_COLUMNS,
    build_temporal_snapshots,
    temporal_group_split,
)


class TemporalSnapshotTests(unittest.TestCase):
    def test_features_precede_target_and_target_counts_future_active_drugs(self):
        events = pd.DataFrame(
            [
                {
                    "PATIENT": "p1",
                    "DESCRIPTION": "baseline",
                    "START": "2020-01-01",
                    "STOP": "2020-12-31",
                    "TOTALCOST": 10,
                    "BASE_COST": 10,
                    "PAYER_COVERAGE": 5,
                    "duration_days": 365,
                },
                *[
                    {
                        "PATIENT": "p1",
                        "DESCRIPTION": f"future-{index}",
                        "START": "2021-02-01",
                        "STOP": "2021-12-31",
                        "TOTALCOST": 100,
                        "BASE_COST": 100,
                        "PAYER_COVERAGE": 50,
                        "duration_days": 333,
                    }
                    for index in range(5)
                ],
                {
                    "PATIENT": "p2",
                    "DESCRIPTION": "observation-end",
                    "START": "2022-06-01",
                    "STOP": "2022-06-30",
                    "TOTALCOST": 1,
                    "BASE_COST": 1,
                    "PAYER_COVERAGE": 0,
                    "duration_days": 29,
                },
            ]
        )

        snapshots = build_temporal_snapshots(events)
        row = snapshots[
            (snapshots["patient_id"] == "p1")
            & (snapshots["index_date"] == pd.Timestamp("2021-01-01"))
        ].iloc[0]

        self.assertEqual(row["medications_started_lookback"], 1)
        self.assertEqual(row["total_cost_lookback"], 10)
        self.assertEqual(row["future_active_medications"], 5)
        self.assertEqual(row["future_polypharmacy"], 1)
        self.assertEqual(row["target_date"], pd.Timestamp("2021-07-01"))
        self.assertTrue(set(FEATURE_COLUMNS).isdisjoint({
            "future_active_medications",
            "future_polypharmacy",
            "n_medications",
        }))

    def test_requires_longitudinal_coverage(self):
        events = pd.DataFrame(
            [
                {
                    "PATIENT": "p1",
                    "DESCRIPTION": "drug",
                    "START": "2022-01-01",
                    "STOP": "2022-01-31",
                    "TOTALCOST": 10,
                    "BASE_COST": 10,
                    "PAYER_COVERAGE": 5,
                    "duration_days": 30,
                }
            ]
        )

        with self.assertRaisesRegex(ValueError, "does not span"):
            build_temporal_snapshots(events)

    def test_open_ended_prescriptions_remain_active_through_observation_end(self):
        events = pd.DataFrame(
            [
                {
                    "PATIENT": "p1",
                    "DESCRIPTION": "ongoing",
                    "START": "2020-01-01",
                    "STOP": None,
                    "TOTALCOST": 10,
                    "BASE_COST": 10,
                    "PAYER_COVERAGE": 5,
                    "duration_days": None,
                },
                {
                    "PATIENT": "p2",
                    "DESCRIPTION": "observation-end",
                    "START": "2022-06-01",
                    "STOP": "2022-06-30",
                    "TOTALCOST": 1,
                    "BASE_COST": 1,
                    "PAYER_COVERAGE": 0,
                    "duration_days": 29,
                },
            ]
        )

        snapshots = build_temporal_snapshots(events)
        row = snapshots[
            (snapshots["patient_id"] == "p1")
            & (snapshots["index_date"] == pd.Timestamp("2021-01-01"))
        ].iloc[0]

        self.assertEqual(row["active_medications_at_index"], 1)
        self.assertEqual(row["future_active_medications"], 1)

    def test_temporal_split_keeps_patients_and_forecast_horizons_separate(self):
        snapshots = pd.DataFrame(
            [
                {"patient_id": patient, "index_date": index, "target_date": index + pd.DateOffset(months=6)}
                for patient, dates in (
                    ("p1", pd.date_range("2020-01-01", periods=6, freq="MS")),
                    ("p2", pd.date_range("2020-01-01", periods=6, freq="MS")),
                    ("p3", pd.date_range("2020-10-01", periods=3, freq="MS")),
                    ("p4", pd.date_range("2020-10-01", periods=3, freq="MS")),
                )
                for index in dates
            ]
        )

        train_idx, test_idx = temporal_group_split(snapshots, test_size=0.25)
        train = snapshots.iloc[train_idx]
        test = snapshots.iloc[test_idx]

        self.assertTrue(set(train["patient_id"]).isdisjoint(test["patient_id"]))
        self.assertLess(train["target_date"].max(), test["index_date"].min())


if __name__ == "__main__":
    unittest.main()
