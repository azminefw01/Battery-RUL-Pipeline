import unittest

import pandas as pd


from src.feature_engineering import (
    add_lifecycle_features,
    add_soh_features,
    add_degradation_rate_features,
    add_efc_features,
    add_power_features,
    add_temperature_features,
    add_utilization_features,
    engineer_features,
)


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

class TestAddSohFeatures(unittest.TestCase):

    def test_soh_features_are_calculated_correctly(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-001"],
            "cycle_index": [1, 3, 6],
            "state_of_health_pct": [100.0, 98.0, 95.0]
        })

        result = add_soh_features(battery_data)

        self.assertEqual(
            result["initial_soh"].tolist(),
            [100.0, 100.0, 100.0]
        )

        self.assertEqual(
            result["soh_degradation"].tolist(),
            [0.0, 2.0, 5.0]
        )

        self.assertTrue(
            pd.isna(result.loc[0, "previous_soh"])
        )

        self.assertEqual(
            result["previous_soh"].iloc[1:].tolist(),
            [100.0, 98.0]
        )

        self.assertTrue(
            pd.isna(result.loc[0, "soh_change"])
        )

        self.assertEqual(
            result["soh_change"].iloc[1:].tolist(),
            [-2.0, -3.0]
        )

        self.assertTrue(
            pd.isna(result.loc[0, "cycle_gap"])
        )

        self.assertEqual(
            result["cycle_gap"].iloc[1:].tolist(),
            [2.0, 3.0]
        )

    def test_features_are_calculated_separately_per_battery(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-002", "BAT-002"],
            "cycle_index": [1, 2, 1, 4],
            "state_of_health_pct": [100.0, 98.0, 95.0, 90.0]
        })

        result = add_soh_features(battery_data)

        battery_002 = result[
            result["battery_id"] == "BAT-002"
        ]

        self.assertEqual(
            battery_002["initial_soh"].tolist(),
            [95.0, 95.0]
        )

        self.assertTrue(
            pd.isna(battery_002["previous_soh"].iloc[0])
        )

        self.assertEqual(
            battery_002["soh_change"].iloc[1],
            -5.0
        )

        self.assertEqual(
            battery_002["cycle_gap"].iloc[1],
            3.0
        )

    def test_original_dataframe_is_not_modified(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001"],
            "cycle_index": [1, 2],
            "state_of_health_pct": [100.0, 98.0]
        })

        original = battery_data.copy(deep=True)

        add_soh_features(battery_data)

        pd.testing.assert_frame_equal(
            battery_data,
            original
        )

class TestAddDegradationRateFeatures(unittest.TestCase):

    def test_degradation_rates_are_calculated_correctly(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-001"],
            "cycle_index": [1, 3, 6],
            "soh_change": [None, -2.0, -3.0],
            "cycle_gap": [None, 2.0, 3.0],
            "time_since_previous_cycle_hours": [None, 4.0, 6.0]
        })

        result = add_degradation_rate_features(battery_data)

        self.assertTrue(
            pd.isna(result["soh_change_per_cycle"].iloc[0])
        )

        self.assertEqual(
            result["soh_change_per_cycle"].iloc[1:].tolist(),
            [-1.0, -1.0]
        )

        self.assertTrue(
            pd.isna(result["soh_change_per_hour"].iloc[0])
        )

        self.assertEqual(
            result["soh_change_per_hour"].iloc[1:].tolist(),
            [-0.5, -0.5]
        )

    def test_original_dataframe_is_not_modified(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001"],
            "soh_change": [None, -2.0],
            "cycle_gap": [None, 2.0],
            "time_since_previous_cycle_hours": [None, 4.0]
        })

        original = battery_data.copy(deep=True)

        add_degradation_rate_features(battery_data)

        pd.testing.assert_frame_equal(
            battery_data,
            original
        )

class TestAddEfcFeatures(unittest.TestCase):

    def test_efc_features_are_calculated_correctly(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-001"],
            "cycle_index": [1, 3, 6],
            "equivalent_full_cycles": [1.0, 3.0, 6.0],
            "cycle_gap": [None, 2.0, 3.0]
        })

        result = add_efc_features(battery_data)

        self.assertTrue(
            pd.isna(result["efc_change"].iloc[0])
        )

        self.assertEqual(
            result["efc_change"].iloc[1:].tolist(),
            [2.0, 3.0]
        )

        self.assertTrue(
            pd.isna(result["efc_change_per_cycle"].iloc[0])
        )

        self.assertEqual(
            result["efc_change_per_cycle"].iloc[1:].tolist(),
            [1.0, 1.0]
        )

    def test_efc_features_are_calculated_per_battery(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-002", "BAT-002"],
            "cycle_index": [1, 3, 1, 4],
            "equivalent_full_cycles": [1.0, 3.0, 2.0, 5.0],
            "cycle_gap": [None, 2.0, None, 3.0]
        })

        result = add_efc_features(battery_data)

        battery_002 = result[
            result["battery_id"] == "BAT-002"
        ]

        self.assertTrue(
            pd.isna(battery_002["efc_change"].iloc[0])
        )

        self.assertEqual(
            battery_002["efc_change"].iloc[1],
            3.0
        )

        self.assertEqual(
            battery_002["efc_change_per_cycle"].iloc[1],
            1.0
        )

    def test_original_dataframe_is_not_modified(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001"],
            "equivalent_full_cycles": [1.0, 3.0],
            "cycle_gap": [None, 2.0]
        })

        original = battery_data.copy(deep=True)

        add_efc_features(battery_data)

        pd.testing.assert_frame_equal(
            battery_data,
            original
        )

class TestAddPowerFeatures(unittest.TestCase):

    def test_power_features_are_calculated_correctly(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001"],
            "energy_discharged_kwh": [10.0, 15.0],
            "discharge_duration_min": [30.0, 45.0],
            "pack_voltage_charge_v": [400.0, 800.0],
            "charge_current_a": [50.0, 25.0]
        })

        result = add_power_features(battery_data)

        self.assertEqual(
            result["average_discharge_power_kw"].tolist(),
            [20.0, 20.0]
        )

        self.assertEqual(
            result["average_charge_power_kw"].tolist(),
            [20.0, 20.0]
        )

    def test_original_dataframe_is_not_modified(self):
        battery_data = pd.DataFrame({
            "energy_discharged_kwh": [10.0],
            "discharge_duration_min": [30.0],
            "pack_voltage_charge_v": [400.0],
            "charge_current_a": [50.0]
        })

        original = battery_data.copy(deep=True)

        add_power_features(battery_data)

        pd.testing.assert_frame_equal(
            battery_data,
            original
        )

class TestAddTemperatureFeatures(unittest.TestCase):

    def test_temperature_rise_is_calculated_correctly(self):
        battery_data = pd.DataFrame({
            "pack_temp_c": [30.0, 20.0, 15.0],
            "ambient_temp_c": [25.0, 22.0, 15.0]
        })

        result = add_temperature_features(battery_data)

        self.assertEqual(
            result["pack_temp_rise_c"].tolist(),
            [5.0, -2.0, 0.0]
        )

    def test_missing_temperature_propagates(self):
        battery_data = pd.DataFrame({
            "pack_temp_c": [30.0, None],
            "ambient_temp_c": [25.0, 20.0]
        })

        result = add_temperature_features(battery_data)

        self.assertEqual(
            result["pack_temp_rise_c"].iloc[0],
            5.0
        )

        self.assertTrue(
            pd.isna(result["pack_temp_rise_c"].iloc[1])
        )

    def test_original_dataframe_is_not_modified(self):
        battery_data = pd.DataFrame({
            "pack_temp_c": [30.0],
            "ambient_temp_c": [25.0]
        })

        original = battery_data.copy(deep=True)

        add_temperature_features(battery_data)

        pd.testing.assert_frame_equal(
            battery_data,
            original
        )

class TestAddUtilizationFeatures(unittest.TestCase):

    def test_utilization_features_are_calculated_correctly(self):
        battery_data = pd.DataFrame({
            "energy_discharged_kwh": [30.0, 20.0],
            "nominal_capacity_kwh": [60.0, 80.0],
            "charge_duration_min": [40.0, 30.0],
            "discharge_duration_min": [60.0, 90.0]
        })

        result = add_utilization_features(battery_data)

        self.assertEqual(
            result["discharge_utilization_pct"].tolist(),
            [50.0, 25.0]
        )

        self.assertEqual(
            result["charge_time_fraction"].tolist(),
            [40.0, 25.0]
        )

    def test_original_dataframe_is_not_modified(self):
        battery_data = pd.DataFrame({
            "energy_discharged_kwh": [30.0],
            "nominal_capacity_kwh": [60.0],
            "charge_duration_min": [40.0],
            "discharge_duration_min": [60.0]
        })

        original = battery_data.copy(deep=True)

        add_utilization_features(battery_data)

        pd.testing.assert_frame_equal(
            battery_data,
            original
        )

class TestEngineerFeatures(unittest.TestCase):

    def test_all_engineered_features_are_created(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001", "BAT-001"],
            "cycle_index": [1, 2, 3],
            "state_of_health_pct": [100.0, 98.0, 95.0],
            "equivalent_full_cycles": [1.0, 2.0, 3.0],
            "time_since_previous_cycle_hours": [0.0, 2.0, 4.0],
            "energy_discharged_kwh": [10.0, 12.0, 15.0],
            "discharge_duration_min": [30.0, 30.0, 45.0],
            "pack_voltage_charge_v": [400.0, 400.0, 400.0],
            "charge_current_a": [50.0, 50.0, 50.0],
            "pack_temp_c": [30.0, 31.0, 32.0],
            "ambient_temp_c": [25.0, 25.0, 26.0],
            "nominal_capacity_kwh": [60.0, 60.0, 60.0],
            "charge_duration_min": [40.0, 40.0, 45.0]
        })

        result = engineer_features(battery_data)

        expected_columns = [
            "max_cycle",
            "cycle_progress",
            "initial_soh",
            "soh_degradation",
            "previous_soh",
            "soh_change",
            "cycle_gap",
            "soh_change_per_cycle",
            "soh_change_per_hour",
            "efc_change",
            "efc_change_per_cycle",
            "average_discharge_power_kw",
            "average_charge_power_kw",
            "pack_temp_rise_c",
            "discharge_utilization_pct",
            "charge_time_fraction"
        ]

        for column in expected_columns:
            with self.subTest(column=column):
                self.assertIn(column, result.columns)

    def test_original_dataframe_is_not_modified(self):
        battery_data = pd.DataFrame({
            "battery_id": ["BAT-001", "BAT-001"],
            "cycle_index": [1, 2],
            "state_of_health_pct": [100.0, 98.0],
            "equivalent_full_cycles": [1.0, 2.0],
            "time_since_previous_cycle_hours": [0.0, 2.0],
            "energy_discharged_kwh": [10.0, 12.0],
            "discharge_duration_min": [30.0, 30.0],
            "pack_voltage_charge_v": [400.0, 400.0],
            "charge_current_a": [50.0, 50.0],
            "pack_temp_c": [30.0, 31.0],
            "ambient_temp_c": [25.0, 25.0],
            "nominal_capacity_kwh": [60.0, 60.0],
            "charge_duration_min": [40.0, 40.0]
        })

        original = battery_data.copy(deep=True)

        engineer_features(battery_data)

        pd.testing.assert_frame_equal(
            battery_data,
            original
        )


if __name__ == "__main__":
    unittest.main()