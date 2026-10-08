from pathlib import Path

from src.ingestion import load_datasets
from src.cleaning import clean_pack_temperature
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
    # 3. Clean
    # --------------------------------------------------

    battery_observations_clean = clean_pack_temperature(
        battery_observations
    )

    print("After cleaning:", battery_observations_clean.shape)
    print(
        "Missing pack temperature:",
        battery_observations_clean["pack_temp_c"].isna().sum()
    )


    # --------------------------------------------------
    # 4. Feature engineering
    # --------------------------------------------------

    battery_data = engineer_features(
        battery_observations_clean
    )

    print("After feature engineering:", battery_data.shape)


    # --------------------------------------------------
    # 5. EDA
    # --------------------------------------------------

    run_eda(battery_data)


if __name__ == "__main__":
    main()