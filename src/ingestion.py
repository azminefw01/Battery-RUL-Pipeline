import pandas as pd


def load_datasets(data_dir):
    battery_metadata = pd.read_csv(
        data_dir / "battery_metadata.csv"
    )

    battery_observations = pd.read_csv(
        data_dir / "battery_observations.csv"
    )

    test_batteries = pd.read_csv(
        data_dir / "test_batteries.csv"
    )

    train_batteries = pd.read_csv(
        data_dir / "train_batteries.csv"
    )

    validation_batteries = pd.read_csv(
        data_dir / "validation_batteries.csv"
    )

    return (
        battery_metadata,
        battery_observations,
        test_batteries,
        train_batteries,
        validation_batteries
    )