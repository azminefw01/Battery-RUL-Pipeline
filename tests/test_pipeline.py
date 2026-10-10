import unittest
from unittest.mock import patch

import pandas as pd

from main import process_battery_data


class TestProcessBatteryData(unittest.TestCase):

    @patch("main.load_datasets")
    def test_pipeline_processes_battery_data(self, mock_load_datasets):

        battery_metadata = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-002"],
            "chemistry": ["LFP", "NMC"],
            "manufacturer": ["Maker-A", "Maker-B"],
            "climate_zone": ["Desert", "Nordic"],
            "nominal_capacity_kwh": [100.0, 90.0],
            "usage_strategy": ["Balanced", "Conservative"],
            "dataset_split": ["train", "test"],
        })

        battery_observations = pd.DataFrame({
            "battery_id": [
                "BAT-001", "BAT-001", "BAT-002", "BAT-002"
            ],
            "cycle_index": [1, 2, 1, 2],
            "timestamp": [
                "2025-01-01 08:00:00",
                "2025-01-01 09:00:00",
                "2025-01-02 08:00:00",
                "2025-01-02 09:00:00",
            ],
            "state_of_health_pct": [100.0, 99.0, 98.0, 97.0],
            "pack_temp_c": [25.0, None, 15.0, 16.0],
            "ambient_temp_c": [23.0, 24.0, 10.0, 11.0],
            "equivalent_full_cycles": [0.0, 1.0, 0.0, 1.0],
            "time_since_previous_cycle_hours": [1.0, 1.0, 1.0, 1.0],
            "discharge_duration_min": [30.0, 30.0, 30.0, 30.0],
            "energy_discharged_kwh": [10.0, 10.0, 9.0, 9.0],
            "pack_voltage_charge_v": [400.0, 400.0, 380.0, 380.0],
            "charge_current_a": [20.0, 20.0, 18.0, 18.0],
            "charge_duration_min": [30.0, 30.0, 30.0, 30.0],
            "remaining_useful_cycles": [1.0, 0.0, 1.0, 0.0],
            "remaining_useful_efc": [1.0, 0.0, 1.0, 0.0],
            "eol_reached": [True, True, True, True],
        })

        mock_load_datasets.return_value = (
            battery_metadata,
            battery_observations,
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
        )

        result = process_battery_data(data_dir=None)

        self.assertEqual(len(result), 4)

        self.assertEqual(
            result["battery_id"].nunique(),
            2,
        )

        self.assertTrue(
            pd.api.types.is_datetime64_any_dtype(result["timestamp"])
        )

        expected_columns = [
            "chemistry",
            "climate_zone",
            "max_cycle",
            "cycle_progress",
            "soh_degradation",
            "average_discharge_power_kw",
            "average_charge_power_kw",
            "pack_temp_rise_c",
        ]

        for column in expected_columns:
            with self.subTest(column=column):
                self.assertIn(column, result.columns)

        self.assertEqual(
            result["pack_temp_c"].isna().sum(),
            0,
        )

        mock_load_datasets.assert_called_once_with(None)


if __name__ == "__main__":
    unittest.main()