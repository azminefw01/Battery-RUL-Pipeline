import unittest

import pandas as pd
import numpy as np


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

class TestValidateEngineeredData(unittest.TestCase):

    def setUp(self):
        self.battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-002"],
            "cycle_index": [1, 2, 1],
            "max_cycle": [2, 2, 1],
            "cycle_progress": [0.5, 1.0, 1.0],
            "initial_soh": [100.0, 100.0, 95.0],
            "previous_soh": [np.nan, 100.0, np.nan],
            "soh_degradation": [0.0, 1.0, 0.0],
            "soh_change": [np.nan, -1.0, np.nan],
            "cycle_gap": [np.nan, 1.0, np.nan],
            "soh_change_per_cycle": [np.nan, -1.0, np.nan],
            "soh_change_per_hour": [np.nan, -0.5, np.nan],
            "efc_change": [np.nan, 1.0, np.nan],
            "efc_change_per_cycle": [np.nan, 1.0, np.nan],
            "average_discharge_power_kw": [20.0, 20.0, 15.0],
            "average_charge_power_kw": [20.0, 20.0, 18.0],
            "pack_temp_rise_c": [2.0, 3.0, np.nan],
            "discharge_utilization_pct": [20.0, 25.0, 30.0],
            "charge_time_fraction": [40.0, 45.0, 50.0],
            "pack_temp_c": [27.0, 28.0, np.nan],
            "remaining_useful_cycles": [1.0, 0.0, np.nan],
            "remaining_useful_efc": [1.0, 0.0, np.nan],
            "eol_reached": [True, True, False],
        })

    def test_valid_data_passes(self):
        validate_engineered_data(self.battery_data)

    def test_missing_required_feature_raises_error(self):
        battery_data = self.battery_data.drop(
            columns=["average_charge_power_kw"]
        )

        with self.assertRaisesRegex(
            ValueError, "Missing engineered features"
        ):
            validate_engineered_data(battery_data)

    def test_missing_max_cycle_raises_error(self):
        battery_data = self.battery_data.copy()
        battery_data.loc[0, "max_cycle"] = np.nan

        with self.assertRaisesRegex(
            ValueError, "Missing maximum cycle values"
        ):
            validate_engineered_data(battery_data)

    def test_missing_cycle_progress_raises_error(self):
        battery_data = self.battery_data.copy()
        battery_data.loc[0, "cycle_progress"] = np.nan

        with self.assertRaisesRegex(
            ValueError, "Missing cycle progress values"
        ):
            validate_engineered_data(battery_data)

    def test_cycle_progress_outside_range_raises_error(self):
        battery_data = self.battery_data.copy()
        battery_data.loc[0, "cycle_progress"] = 1.1

        with self.assertRaisesRegex(
            ValueError, "outside 0–1"
        ):
            validate_engineered_data(battery_data)

    def test_infinite_values_raise_error(self):
        battery_data = self.battery_data.copy()
        battery_data.loc[1, "average_discharge_power_kw"] = np.inf

        with self.assertRaisesRegex(
            ValueError, "Infinite values detected"
        ):
            validate_engineered_data(battery_data)

    def test_unexpected_missing_value_raises_error(self):
        battery_data = self.battery_data.copy()
        battery_data.loc[0, "average_discharge_power_kw"] = np.nan

        with self.assertRaisesRegex(
            ValueError, "Unexpected missing values detected"
        ):
            validate_engineered_data(battery_data)

    def test_inconsistent_rul_missing_pattern_raises_error(self):
        battery_data = self.battery_data.copy()

        # BAT-002 has eol_reached=False, so both RUL values
        # should be missing. Make one of them non-missing.
        battery_data.loc[2, "remaining_useful_cycles"] = 0.0

        with self.assertRaisesRegex(
            ValueError, "Unexpected missing-value pattern"
        ):
            validate_engineered_data(battery_data)


if __name__ == "__main__":
    unittest.main()