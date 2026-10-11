from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL_FEATURES = [
    "chemistry",
    "manufacturer",
    "climate_zone",
    "usage_strategy",
]

NUMERIC_FEATURES = [
    "nominal_capacity_kwh",
    "cycle_index",
    "battery_age_days",
    "time_since_previous_cycle_hours",
    "equivalent_full_cycles",
    "cycle_gap",
    "efc_change",
    "efc_change_per_cycle",
    "ambient_temp_c",
    "pack_temp_c",
    "pack_temp_rise_c",
    "cooling_active",
    # "cumulative_high_temp_hours",
    "soc_start_pct",
    "soc_end_pct",
    "depth_of_discharge_pct",
    "high_soc_exposure_fraction",
    "low_soc_exposure_fraction",
    "charge_c_rate",
    "discharge_c_rate",
    "charge_current_a",
    "discharge_current_a",
    "pack_voltage_mean_v",
    "pack_voltage_charge_v",
    "pack_voltage_discharge_v",
    "internal_resistance_mOhm",
    "charge_duration_min",
    "discharge_duration_min",
    "energy_discharged_kwh",
    "average_discharge_power_kw",
    "average_charge_power_kw",
    "discharge_utilization_pct",
    "charge_time_fraction",
    "state_of_health_pct",
    "initial_soh",
    "previous_soh",
    "soh_change",
    "soh_change_per_cycle",
    "soh_change_per_hour",
    "soh_degradation",
]


def build_preprocessor():
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return preprocessor