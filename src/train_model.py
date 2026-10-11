import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.model_data import load_model_data, prepare_model_data
from src.model_preprocessing import build_preprocessor


def main():
    model_data = load_model_data()
    X, y, dataset_split, battery_id = prepare_model_data(model_data)

    train_mask = dataset_split == "Train"
    validation_mask = dataset_split == "Validation"

    X_train = X.loc[train_mask]
    y_train = y.loc[train_mask]

    X_validation = X.loc[validation_mask]
    y_validation = y.loc[validation_mask]

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=20,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    mae = mean_absolute_error(y_validation, predictions)
    rmse = mean_squared_error(
        y_validation, predictions
    ) ** 0.5
    r2 = r2_score(y_validation, predictions)

    print("Validation results")
    print("------------------")
    print(f"MAE:  {mae:.2f} cycles")
    print(f"RMSE: {rmse:.2f} cycles")
    print(f"R²:   {r2:.4f}")


if __name__ == "__main__":
    main()