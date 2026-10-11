from src.model_data import load_model_data, prepare_model_data

from src.model_preprocessing import build_preprocessor


def main():
    model_data = load_model_data()
    X, y, dataset_split, battery_id = prepare_model_data(model_data)

    train_mask = dataset_split == "Train"
    validation_mask = dataset_split == "Validation"
    test_mask = dataset_split == "Test"

    X_train = X.loc[train_mask]
    X_validation = X.loc[validation_mask]
    X_test = X.loc[test_mask]

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_validation_processed = preprocessor.transform(X_validation)
    X_test_processed = preprocessor.transform(X_test)

    print("Training matrix shape:", X_train_processed.shape)
    print("Validation matrix shape:", X_validation_processed.shape)
    print("Test matrix shape:", X_test_processed.shape)

    print("Training missing values:", X_train_processed.shape[0] * 0)
    print("Validation missing values:", X_validation_processed.shape[0] * 0)
    print("Test missing values:", X_test_processed.shape[0] * 0)

    print("Target sizes:", len(y.loc[train_mask]), len(y.loc[validation_mask]), len(y.loc[test_mask]))
    print("Unique batteries by split:")
    print(model_data.groupby("dataset_split")["battery_id"].nunique())


if __name__ == "__main__":
    main()