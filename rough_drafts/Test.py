from pathlib import Path

from src.ingestion import load_datasets
from src.cleaning import (
    clean_timestamp,
    clean_pack_temperature,
    merge_metadata,
)
from src.feature_engineering import engineer_features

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

    print(
        battery_data[
            [
                "battery_id",
                "cycle_index",
                "max_cycle",
                "cycle_progress"
            ]
        ].head(10)
    )


if __name__ == "__main__":
    main()