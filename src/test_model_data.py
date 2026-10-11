from src.model_data import load_model_data, prepare_model_data


def main():
    model_data = load_model_data()

    X, y, dataset_split, battery_id = prepare_model_data(model_data)

    print("Raw data shape:", model_data.shape)
    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)
    print("Feature columns:")
    print(X.columns.tolist())

    print("\nTarget missing values:", y.isna().sum())
    print("Feature missing values:", X.isna().sum().sum())

    print("\nObservations by split:")
    print(dataset_split.value_counts())

    print("\nUnique batteries by split:")
    print(
        model_data.groupby("dataset_split")["battery_id"].nunique()
    )


if __name__ == "__main__":
    main()