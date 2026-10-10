import unittest

import pandas as pd

from src.cleaning import clean_timestamp
from src.cleaning import clean_pack_temperature
from src.cleaning import (
    clean_timestamp,
    clean_pack_temperature,
    merge_metadata,
)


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

class TestMergeMetadata(unittest.TestCase):

    def test_metadata_is_merged_correctly(self):
        battery_observations = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-002"],
            "cycle_index": [1, 2, 1],
            "state_of_health_pct": [100.0, 99.5, 100.0]
        })

        battery_metadata = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-002"],
            "chemistry": ["LFP", "NMC"],
            "manufacturer": ["Maker-A", "Maker-B"],
            "climate_zone": ["Desert", "Nordic"],
            "nominal_capacity_kwh": [75.0, 80.0],
            "usage_strategy": ["Balanced", "Conservative"],
            "dataset_split": ["train", "test"]
        })

        result = merge_metadata(
            battery_observations,
            battery_metadata
        )

        self.assertEqual(len(result), len(battery_observations))

        self.assertEqual(
            result["chemistry"].tolist(),
            ["LFP", "LFP", "NMC"]
        )

        self.assertEqual(
            result["climate_zone"].tolist(),
            ["Desert", "Desert", "Nordic"]
        )

    def test_original_observations_are_not_modified(self):
        battery_observations = pd.DataFrame({
            "battery_id": ["BAT-001"],
            "cycle_index": [1],
            "state_of_health_pct": [100.0]
        })

        battery_metadata = pd.DataFrame({
            "battery_id": ["BAT-001"],
            "chemistry": ["LFP"],
            "manufacturer": ["Maker-A"],
            "climate_zone": ["Desert"],
            "nominal_capacity_kwh": [75.0],
            "usage_strategy": ["Balanced"],
            "dataset_split": ["train"]
        })

        original = battery_observations.copy(deep=True)

        merge_metadata(
            battery_observations,
            battery_metadata
        )

        pd.testing.assert_frame_equal(
            battery_observations,
            original
        )

    def test_duplicate_metadata_ids_raise_error(self):
        battery_observations = pd.DataFrame({
            "battery_id": ["BAT-001"],
            "cycle_index": [1],
            "state_of_health_pct": [100.0]
        })

        battery_metadata = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001"],
            "chemistry": ["LFP", "NMC"],
            "manufacturer": ["Maker-A", "Maker-B"],
            "climate_zone": ["Desert", "Nordic"],
            "nominal_capacity_kwh": [75.0, 80.0],
            "usage_strategy": ["Balanced", "Conservative"],
            "dataset_split": ["train", "test"]
        })

        with self.assertRaises(pd.errors.MergeError):
            merge_metadata(
                battery_observations,
                battery_metadata
            )


if __name__ == "__main__":
    unittest.main()