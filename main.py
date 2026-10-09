from pathlib import Path

from src.ingestion import load_datasets
from src.cleaning import (
    clean_timestamp,
    clean_pack_temperature,
    merge_metadata,
)
from src.feature_engineering import engineer_features
from src.eda import run_eda


def main():

    # --------------------------------------------------
    # 1. Locate datasets
    # --------------------------------------------------

    data_dir = Path("datasets")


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

    print("After cleaning and merging:", battery_data.shape)
    print(
        "Missing pack temperature:",
        battery_data["pack_temp_c"].isna().sum()
    )


    # --------------------------------------------------
    # 4. Feature engineering
    # --------------------------------------------------

    battery_data = engineer_features(battery_data)

    print("After feature engineering:", battery_data.shape)


    # --------------------------------------------------
    # 5. EDA
    # --------------------------------------------------

    run_eda(battery_data)


if __name__ == "__main__":
    main()