import pandas as pd
import numpy as np

from pathlib import Path

from src.ingestion import load_datasets
from src.cleaning import (
    clean_timestamp,
    clean_pack_temperature,
    merge_metadata,
)
from src.feature_engineering import engineer_features
from src.eda import run_eda


def validate_cleaned_data(battery_data):
    required_columns = [
        "battery_id",
        "cycle_index",
        "timestamp",
        "state_of_health_pct",
        "pack_temp_c",
        "chemistry",
        "climate_zone",
        "usage_strategy"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in battery_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if battery_data.empty:
        raise ValueError("The cleaned dataset is empty.")

    if battery_data["battery_id"].isna().any():
        raise ValueError("Missing battery IDs detected.")

    if battery_data.duplicated(
        subset=["battery_id", "cycle_index"]
    ).any():
        raise ValueError(
            "Duplicate battery-cycle records detected."
        )

    if battery_data["chemistry"].isna().any():
        raise ValueError(
            "Some observations have no matched battery metadata."
        )

    if battery_data["climate_zone"].isna().any():
        raise ValueError(
            "Some observations have no matched climate zone."
        )

    print("Cleaned data validation passed.")



def validate_engineered_data(battery_data):
    required_features = [
        "max_cycle",
        "cycle_progress",
        "initial_soh",
        "previous_soh",
        "soh_degradation",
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
        "charge_time_fraction",
    ]

    required_columns = required_features + [
        "pack_temp_c",
        "remaining_useful_cycles",
        "remaining_useful_efc",
        "eol_reached",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in battery_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing engineered features: {missing_columns}"
        )

    if battery_data.empty:
        raise ValueError("The engineered dataset is empty.")

    if battery_data["max_cycle"].isna().any():
        raise ValueError("Missing maximum cycle values.")

    if battery_data["cycle_progress"].isna().any():
        raise ValueError("Missing cycle progress values.")

    if not battery_data["cycle_progress"].between(0, 1).all():
        raise ValueError(
            "Cycle progress contains values outside 0–1."
        )

    numeric_features = [
        "cycle_progress",
        "soh_degradation",
        "soh_change_per_cycle",
        "soh_change_per_hour",
        "efc_change_per_cycle",
        "average_discharge_power_kw",
        "average_charge_power_kw",
        "pack_temp_rise_c",
        "discharge_utilization_pct",
        "charge_time_fraction",
    ]

    non_numeric_features = [
        column
        for column in numeric_features
        if not pd.api.types.is_numeric_dtype(battery_data[column])
    ]

    if non_numeric_features:
        raise ValueError(
            f"Non-numeric engineered features detected: "
            f"{non_numeric_features}"
        )

    infinite_counts = np.isinf(
        battery_data[numeric_features]
    ).sum()

    infinite_features = infinite_counts[infinite_counts > 0]

    if not infinite_features.empty:
        raise ValueError(
            f"Infinite values detected: {infinite_features.to_dict()}"
        )

    expected_missing_features = {
        "previous_soh",
        "soh_change",
        "cycle_gap",
        "soh_change_per_cycle",
        "soh_change_per_hour",
        "efc_change",
        "efc_change_per_cycle",
        "pack_temp_c",
        "pack_temp_rise_c",
        "remaining_useful_cycles",
        "remaining_useful_efc",
    }

    missing_counts = battery_data.isna().sum()
    missing_counts = missing_counts[missing_counts > 0]

    unexpected_missing = {
        column: int(count)
        for column, count in missing_counts.items()
        if column not in expected_missing_features
    }

    if unexpected_missing:
        raise ValueError(
            f"Unexpected missing values detected: {unexpected_missing}"
        )

    expected_rul_missing = ~battery_data["eol_reached"].astype(bool)

    for column in [
        "remaining_useful_cycles",
        "remaining_useful_efc",
    ]:
        if not battery_data[column].isna().equals(expected_rul_missing):
            raise ValueError(
                f"Unexpected missing-value pattern in {column}."
            )

    print("Missing-value validation passed.")
    print("Feature engineering validation passed.")


def main():

    # --------------------------------------------------
    # 1. Locate datasets
    # --------------------------------------------------

    # data_dir = Path("datasets")

    PROJECT_ROOT = Path(__file__).resolve().parent
    data_dir = PROJECT_ROOT / "datasets"


    # --------------------------------------------------
    # 2. Load raw datasets
    # --------------------------------------------------

    (
        battery_metadata,
        battery_observations,
        test_batteries,
        train_batteries,
        validation_batteries
    ) = load_datasets(data_dir)

    print("Raw observations:", battery_observations.shape)


    # --------------------------------------------------
    # 3. Clean and combine datasets
    # --------------------------------------------------

    battery_data = clean_timestamp(battery_observations)

    battery_data = clean_pack_temperature(battery_data)

    battery_data = merge_metadata(
        battery_data,
        battery_metadata
    )

    validate_cleaned_data(battery_data)

    print("After cleaning and merging:", battery_data.shape)
    print(
        "Missing pack temperature:",
        battery_data["pack_temp_c"].isna().sum()
    )


    # --------------------------------------------------
    # 4. Feature engineering
    # --------------------------------------------------

    battery_data = engineer_features(battery_data)

    validate_engineered_data(battery_data)


    # denominator_checks = {
    #     "cycle_gap": battery_data["cycle_gap"],
    #     "time_since_previous_cycle_hours": (
    #         battery_data["time_since_previous_cycle_hours"]
    #     ),
    #     "discharge_duration_min": (
    #         battery_data["discharge_duration_min"]
    #     ),
    #     "nominal_capacity_kwh": (
    #         battery_data["nominal_capacity_kwh"]
    #     ),
    #     "total_operation_time_min": (
    #             battery_data["charge_duration_min"]
    #             + battery_data["discharge_duration_min"]
    #     )
    # }
    #
    # print("\nDenominator validation:")
    #
    # for column, values in denominator_checks.items():
    #     print(
    #         f"{column}: "
    #         f"missing={values.isna().sum()}, "
    #         f"zero={(values == 0).sum()}, "
    #         f"negative={(values < 0).sum()}"
    #     )
    #
    # calculated_features = [
    #     "soh_change_per_cycle",
    #     "soh_change_per_hour",
    #     "average_discharge_power_kw",
    #     "average_charge_power_kw",
    #     "discharge_utilization_pct",
    #     "charge_time_fraction"
    # ]
    #
    # print("\nCalculated feature diagnostics:")
    #
    # for column in calculated_features:
    #     values = battery_data[column]
    #
    #     print(
    #         f"{column}: "
    #         f"missing={values.isna().sum()}, "
    #         f"infinite={np.isinf(values).sum()}"
    #     )


    print("After feature engineering:", battery_data.shape)


    # --------------------------------------------------
    # 5. EDA
    # --------------------------------------------------

    eda_results = run_eda(battery_data)


if __name__ == "__main__":
    main()