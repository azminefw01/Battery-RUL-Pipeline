from pathlib import Path

from src.ingestion import load_datasets
from src.cleaning import (
    clean_timestamp,
    clean_pack_temperature,
    merge_metadata,
)
from src.feature_engineering import engineer_features
from src.eda import run_eda

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "datasets"


def main():
    (
        battery_metadata,
        battery_observations,
        test_batteries,
        train_batteries,
        validation_batteries
    ) = load_datasets(DATA_DIR)

    battery_data = clean_timestamp(battery_observations)
    battery_data = clean_pack_temperature(battery_data)
    battery_data = merge_metadata(
        battery_data,
        battery_metadata
    )

    battery_data = engineer_features(battery_data)

    # print("\n--- Pipeline Validation ---")
    #
    # print("Dataset shape:", battery_data.shape)
    #
    # print(
    #     "Unique batteries:",
    #     battery_data["battery_id"].nunique()
    # )
    #
    # print(
    #     "Duplicate rows:",
    #     battery_data.duplicated().sum()
    # )
    #
    # print("\nMissing values in engineered features:")
    #
    # engineered_columns = [
    #     "max_cycle",
    #     "cycle_progress",
    #     "initial_soh",
    #     "soh_degradation",
    #     "previous_soh",
    #     "soh_change",
    #     "cycle_gap",
    #     "soh_change_per_cycle",
    #     "soh_change_per_hour",
    #     "efc_change",
    #     "efc_change_per_cycle",
    #     "average_discharge_power_kw",
    #     "average_charge_power_kw",
    #     "pack_temp_rise_c",
    #     "discharge_utilization_pct",
    #     "charge_time_fraction"
    # ]
    #
    # print(
    #     battery_data[engineered_columns]
    #     .isna()
    #     .sum()
    # )

    # print(
    #     battery_data[
    #         [
    #             "battery_id",
    #             "cycle_index",
    #             "max_cycle",
    #             "cycle_progress"
    #         ]
    #     ].head(10)
    # )

    # print(
    #     battery_data[
    #         [
    #             "battery_id",
    #             "cycle_index",
    #             "state_of_health_pct",
    #             "initial_soh",
    #             "soh_degradation",
    #             "previous_soh",
    #             "soh_change",
    #             "cycle_gap"
    #         ]
    #     ].head(10)
    # )

    # print(
    #     battery_data[
    #         [
    #             "battery_id",
    #             "cycle_index",
    #             "soh_change",
    #             "cycle_gap",
    #             "time_since_previous_cycle_hours",
    #             "soh_change_per_cycle",
    #             "soh_change_per_hour"
    #         ]
    #     ].head(10)
    # )

    # print(
    #     battery_data[
    #         [
    #             "battery_id",
    #             "cycle_index",
    #             "equivalent_full_cycles",
    #             "cycle_gap",
    #             "efc_change",
    #             "efc_change_per_cycle"
    #         ]
    #     ].head(10)
    # )

    # print(
    #     battery_data[
    #         [
    #             "battery_id",
    #             "cycle_index",
    #             "energy_discharged_kwh",
    #             "discharge_duration_min",
    #             "average_discharge_power_kw",
    #             "pack_voltage_charge_v",
    #             "charge_current_a",
    #             "average_charge_power_kw"
    #         ]
    #     ].head(10)
    # )

    # print(
    #     battery_data[
    #         [
    #             "battery_id",
    #             "cycle_index",
    #             "ambient_temp_c",
    #             "pack_temp_c",
    #             "pack_temp_rise_c"
    #         ]
    #     ].head(10)
    # )

    # print(
    #     battery_data[
    #         [
    #             "battery_id",
    #             "energy_discharged_kwh",
    #             "nominal_capacity_kwh",
    #             "discharge_utilization_pct",
    #             "charge_duration_min",
    #             "discharge_duration_min",
    #             "charge_time_fraction"
    #         ]
    #     ].head(10)
    # )

    # import numpy as np
    #
    # numeric_data = battery_data.select_dtypes(
    #     include="number"
    # )
    #
    # print(
    #     "Infinite numeric values:",
    #     np.isinf(numeric_data.to_numpy()).sum()
    # )

    # eda_results = run_eda(battery_data)
    # print(eda_results["battery_summary"].head())


if __name__ == "__main__":
    main()