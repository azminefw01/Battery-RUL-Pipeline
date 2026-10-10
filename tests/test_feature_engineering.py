import unittest

import pandas as pd

from src.feature_engineering import add_lifecycle_features


class TestAddLifecycleFeatures(unittest.TestCase):

    def test_max_cycle_is_calculated_per_battery(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-002", "BAT-002"],
            "cycle_index": [1, 5, 1, 10]
        })

        result = add_lifecycle_features(battery_data)

        self.assertEqual(
            result["max_cycle"].tolist(),
            [5, 5, 10, 10]
        )

    def test_cycle_progress_is_calculated_correctly(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-001"],
            "cycle_index": [1, 3, 6]
        })

        result = add_lifecycle_features(battery_data)

        self.assertEqual(
            result["cycle_progress"].tolist(),
            [1 / 6, 3 / 6, 1.0]
        )

    def test_original_dataframe_is_not_modified(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001"],
            "cycle_index": [1, 5]
        })

        original = battery_data.copy(deep=True)

        add_lifecycle_features(battery_data)

        pd.testing.assert_frame_equal(
            battery_data,
            original
        )


if __name__ == "__main__":
    unittest.main()