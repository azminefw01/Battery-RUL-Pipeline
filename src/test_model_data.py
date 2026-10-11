from src.model_data import load_model_data


def main():
    model_data = load_model_data()

    print("Model data shape:", model_data.shape)
    print("Unique batteries:", model_data["battery_id"].nunique())
    print("\nObservations by split:")
    print(model_data["dataset_split"].value_counts())

    print("\nMissing values in target:")
    print(model_data["remaining_useful_cycles"].isna().sum())

    print("\nFirst five rows:")
    print(model_data.head())


if __name__ == "__main__":
    main()