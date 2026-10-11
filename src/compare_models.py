from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.model_data import load_model_data, prepare_model_data
from src.model_preprocessing import build_preprocessor


def evaluate_model(model, X_train, y_train, X_validation, y_validation):
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", model),
        ]
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_validation)

    return {
        "MAE": mean_absolute_error(y_validation, predictions),
        "RMSE": mean_squared_error(y_validation, predictions) ** 0.5,
        "R2": r2_score(y_validation, predictions),
    }


def main():
    model_data = load_model_data()
    X, y, dataset_split, _ = prepare_model_data(model_data)

    train_mask = dataset_split == "Train"
    validation_mask = dataset_split == "Validation"

    X_train = X.loc[train_mask]
    y_train = y.loc[train_mask]
    X_validation = X.loc[validation_mask]
    y_validation = y.loc[validation_mask]

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=150,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
        ),
    }

    for name, model in models.items():
        results = evaluate_model(
            model,
            X_train,
            y_train,
            X_validation,
            y_validation,
        )

        print(f"\n{name}")
        print("-" * len(name))
        print(f"MAE:  {results['MAE']:.2f} cycles")
        print(f"RMSE: {results['RMSE']:.2f} cycles")
        print(f"R²:   {results['R2']:.4f}")


if __name__ == "__main__":
    main()