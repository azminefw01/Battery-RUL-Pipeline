import unittest

import pandas as pd

from src.cleaning import clean_timestamp
from src.cleaning import clean_pack_temperature


class TestCleanTimestamp(unittest.TestCase):

    def test_timestamp_is_converted_to_datetime(self):
        battery_observations = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001"],
            "timestamp": [
                "2025-01-01 08:00:00",
                "2025-01-01 09:00:00"
            ],
            "cycle_index": [1, 2]
        })

        result = clean_timestamp(battery_observations)

        self.assertTrue(
            pd.api.types.is_datetime64_any_dtype(
                result["timestamp"]
            )
        )

    def test_original_dataframe_is_not_modified(self):
        battery_observations = pd.DataFrame({
            "battery_id": ["BAT-001"],
            "timestamp": ["2025-01-01 08:00:00"],
            "cycle_index": [1]
        })

        original = battery_observations.copy(deep=True)

        clean_timestamp(battery_observations)

        pd.testing.assert_frame_equal(
            battery_observations,
            original
        )

class TestCleanPackTemperature(unittest.TestCase):

    def test_missing_temperature_is_interpolated(self):
        battery_observations = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-001"],
            "cycle_index": [1, 2, 3],
            "pack_temp_c": [20.0, None, 24.0]
        })

        result = clean_pack_temperature(battery_observations)

        self.assertAlmostEqual(
            result.loc[result["cycle_index"] == 2, "pack_temp_c"].iloc[0],
            22.0
        )

    def test_original_dataframe_is_not_modified(self):
        battery_observations = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-001"],
            "cycle_index": [1, 2, 3],
            "pack_temp_c": [20.0, None, 24.0]
        })

        original = battery_observations.copy(deep=True)

        clean_pack_temperature(battery_observations)

        pd.testing.assert_frame_equal(
            battery_observations,
            original
        )


if __name__ == "__main__":
    unittest.main()