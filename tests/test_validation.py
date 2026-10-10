import unittest

import pandas as pd
import pandas as pd


from main import (
    validate_cleaned_data,
    validate_engineered_data,
)


class TestValidateCleanedData(unittest.TestCase):

    def setUp(self):
        self.battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-002"],
            "cycle_index": [1, 2, 1],
            "timestamp": pd.to_datetime([
                "2025-01-01 08:00:00",
                "2025-01-01 09:00:00",
                "2025-01-01 08:00:00"
            ]),
            "state_of_health_pct": [100.0, 99.0, 100.0],
            "pack_temp_c": [25.0, 26.0, 24.0],
            "chemistry": ["LFP", "LFP", "NMC"],
            "climate_zone": ["Desert", "Desert", "Nordic"],
            "usage_strategy": [
                "Balanced",
                "Balanced",
                "Conservative"
            ]
        })

    def test_valid_data_passes(self):
        validate_cleaned_data(self.battery_data)

    def test_missing_required_column_raises_error(self):
        battery_data = self.battery_data.drop(columns=["chemistry"])

        with self.assertRaisesRegex(
            ValueError, "Missing required columns"
        ):
            validate_cleaned_data(battery_data)

    def test_empty_dataset_raises_error(self):
        battery_data = self.battery_data.iloc[0:0]

        with self.assertRaisesRegex(
            ValueError, "dataset is empty"
        ):
            validate_cleaned_data(battery_data)

    def test_missing_battery_id_raises_error(self):
        battery_data = self.battery_data.copy()
        battery_data.loc[0, "battery_id"] = None

        with self.assertRaisesRegex(
            ValueError, "Missing battery IDs"
        ):
            validate_cleaned_data(battery_data)

    def test_duplicate_battery_cycle_raises_error(self):
        battery_data = pd.concat(
            [
                self.battery_data,
                self.battery_data.iloc[[0]]
            ],
            ignore_index=True
        )

        with self.assertRaisesRegex(
            ValueError, "Duplicate battery-cycle records"
        ):
            validate_cleaned_data(battery_data)

    def test_missing_chemistry_raises_error(self):
        battery_data = self.battery_data.copy()
        battery_data.loc[0, "chemistry"] = None

        with self.assertRaisesRegex(
            ValueError, "no matched battery metadata"
        ):
            validate_cleaned_data(battery_data)

    def test_missing_climate_zone_raises_error(self):
        battery_data = self.battery_data.copy()
        battery_data.loc[0, "climate_zone"] = None

        with self.assertRaisesRegex(
            ValueError, "no matched climate zone"
        ):
            validate_cleaned_data(battery_data)


if __name__ == "__main__":
    unittest.main()