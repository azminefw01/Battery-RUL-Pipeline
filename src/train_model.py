import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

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

    # test_mask = dataset_split == "Test"
    #
    # X_test = X.loc[test_mask]
    # y_test = y.loc[test_mask]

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

    validation_results = pd.DataFrame({
        "actual_rul": y_validation.to_numpy(),
        "predicted_rul": predictions,
    })

    validation_results["absolute_error"] = (
        validation_results["actual_rul"]
        - validation_results["predicted_rul"]
    ).abs()

    validation_results["rul_range"] = pd.cut(
        validation_results["actual_rul"],
        bins=[-1, 100, 300, 600, float("inf")],
        labels=["0–100", "101–300", "301–600", "601+"],
    )

    print("\nValidation performance by actual RUL range")
    print("-------------------------------------------")

    print(
        validation_results.groupby(
            "rul_range", observed=False
        ).agg(
            observations=("actual_rul", "size"),
            mae=("absolute_error", "mean"),
        ).round(2)
    )

    validation_results["prediction_error"] = (
            validation_results["predicted_rul"]
            - validation_results["actual_rul"]
    )

    print("\nPrediction bias by actual RUL range")
    print("------------------------------------")

    print(
        validation_results.groupby(
            "rul_range", observed=False
        ).agg(
            observations=("actual_rul", "size"),
            mean_error=("prediction_error", "mean"),
            median_error=("prediction_error", "median"),
        ).round(2)
    )

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_validation)

    print("\nDummy baseline")
    print("--------------")
    print(
        f"MAE:  {mean_absolute_error(y_validation, baseline_predictions):.2f} cycles"
    )
    print(
        f"RMSE: {mean_squared_error(y_validation, baseline_predictions) ** 0.5:.2f} cycles"
    )
    print(f"R²:   {r2_score(y_validation, baseline_predictions):.4f}")

    # HistGradientBoosting model
    boosting_model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "regressor",

                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    min_samples_leaf=30,
                    l2_regularization=2.0,
                    random_state=42,
                ),
            ),
        ]
    )

    boosting_model.fit(X_train, y_train)

    boosting_predictions = boosting_model.predict(X_validation)

    print("\nHistGradientBoosting results")
    print("----------------------------")
    print(
        f"MAE:  {mean_absolute_error(y_validation, boosting_predictions):.2f} cycles"
    )
    print(
        f"RMSE: {mean_squared_error(y_validation, boosting_predictions) ** 0.5:.2f} cycles"
    )
    print(f"R²:   {r2_score(y_validation, boosting_predictions):.4f}")

    boosting_results = pd.DataFrame({
        "actual_rul": y_validation.to_numpy(),
        "predicted_rul": boosting_predictions,
    })

    boosting_results["prediction_error"] = (
            boosting_results["predicted_rul"]
            - boosting_results["actual_rul"]
    )

    boosting_results["rul_range"] = pd.cut(
        boosting_results["actual_rul"],
        bins=[-1, 100, 300, 600, float("inf")],
        labels=["0–100", "101–300", "301–600", "601+"],
    )

    print("\nHistGradientBoosting bias by actual RUL range")
    print("--------------------------------------------")

    print(
        boosting_results.groupby(
            "rul_range", observed=False
        ).agg(
            observations=("actual_rul", "size"),
            mae=(
                "prediction_error",
                lambda errors: errors.abs().mean(),
            ),
            mean_error=("prediction_error", "mean"),
            median_error=("prediction_error", "median"),
        ).round(2)
    )

    importance = permutation_importance(
        boosting_model,
        X_validation,
        y_validation,
        scoring="neg_mean_absolute_error",
        n_repeats=3,
        random_state=42,
        n_jobs=-1,
    )

    feature_importance = pd.DataFrame({
        "feature": X_validation.columns,
        "importance": importance.importances_mean,
    })

    print("\nPermutation importance — selected features")
    print("-------------------------------------------")

    print(
        feature_importance[
            feature_importance["feature"].isin([
                "time_since_previous_cycle_hours",
                "soh_change_per_hour",
                "soh_change",
                "state_of_health_pct",
                "cycle_index",
                "equivalent_full_cycles",
            ])
        ]
        .sort_values("importance", ascending=False)
        .round(4)
        .to_string(index=False)
    )

    # Final held-out test evaluation
    # test_predictions = boosting_model.predict(X_test)
    #
    # print("\nFinal Test Results — HistGradientBoosting")
    # print("-----------------------------------------")
    # print(f"MAE:  {mean_absolute_error(y_test, test_predictions):.2f} cycles")
    # print(
    #     f"RMSE: {mean_squared_error(y_test, test_predictions) ** 0.5:.2f} cycles"
    # )
    # print(f"R²:   {r2_score(y_test, test_predictions):.4f}")
    #
    #
    # test_results = pd.DataFrame({
    #     "actual_rul": y_test.to_numpy(),
    #     "predicted_rul": test_predictions,
    # })
    #
    # test_results["prediction_error"] = (
    #     test_results["predicted_rul"]
    #     - test_results["actual_rul"]
    # )
    #
    # test_results["absolute_error"] = (
    #     test_results["prediction_error"].abs()
    # )
    #
    # test_results["rul_range"] = pd.cut(
    #     test_results["actual_rul"],
    #     bins=[-1, 100, 300, 600, float("inf")],
    #     labels=["0–100", "101–300", "301–600", "601+"],
    # )
    #
    # print("\nTest performance by actual RUL range")
    # print("------------------------------------")
    #
    # print(
    #     test_results.groupby(
    #         "rul_range", observed=False
    #     ).agg(
    #         observations=("actual_rul", "size"),
    #         mae=("absolute_error", "mean"),
    #         mean_error=("prediction_error", "mean"),
    #         median_error=("prediction_error", "median"),
    #     ).round(2)
    # )


if __name__ == "__main__":
    main()