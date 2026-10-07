import numpy as np
import pandas as pd

pd.set_option("display.max_rows", None)
pd.set_option('display.max_columns', None)
pd.set_option("display.width", None)




# ===========================================================================
# LOADING THE DATASETS
# ===========================================================================

try:
    battery_metadata = pd.read_csv(r"datasets\battery_metadata.csv")
    battery_observations = pd.read_csv(r"datasets\battery_observations.csv")
    test_batteries = pd.read_csv(r"datasets\test_batteries.csv")
    train_batteries = pd.read_csv(r"datasets\train_batteries.csv")
    validation_batteries = pd.read_csv(r"datasets\validation_batteries.csv")

except FileNotFoundError:
    print("File not found")




# ===========================================================================
# CLEANING PACK_TEMP_C
# ===========================================================================

# pack_temp_missing = (
#     battery_observations["pack_temp_c"].isna()
# )
#
# print(
#     pack_temp_missing.sum()
# )
#
# print(
#     battery_observations.loc[
#         pack_temp_missing,
#         ["battery_id", "cycle_index", "timestamp"]
#     ].head(20)
# )

# Scattered. No obvious patterns yet


# temp_missing_runs = (
#     battery_observations
#     .sort_values(["battery_id", "cycle_index"])
#     .assign(
#         temp_missing=lambda df: df["pack_temp_c"].isna()
#     )
# )
#
# temp_missing_runs["missing_group"] = (
#     temp_missing_runs
#     .groupby("battery_id")["temp_missing"]
#     .transform(lambda x: x.ne(x.shift()).cumsum())
# )
#
# missing_temp_groups = (
#     temp_missing_runs[
#         temp_missing_runs["temp_missing"]
#     ]
#     .groupby(["battery_id", "missing_group"])
#     .agg(
#         start_cycle=("cycle_index", "min"),
#         end_cycle=("cycle_index", "max"),
#         missing_count=("cycle_index", "size")
#     )
# )
#
# print(
#     missing_temp_groups["missing_count"].value_counts().sort_index()
# )

# Out of 1,711 missing-value runs:
# 1,695 are single missing observations
# 16 are runs of 2 consecutive missing observations
# There are no longer gaps


# temp_context = (
#     battery_observations
#     .sort_values(["battery_id", "cycle_index"])
#     .copy()
# )
#
# temp_context["prev_pack_temp"] = (
#     temp_context
#     .groupby("battery_id")["pack_temp_c"]
#     .shift(1)
# )
#
# temp_context["next_pack_temp"] = (
#     temp_context
#     .groupby("battery_id")["pack_temp_c"]
#     .shift(-1)
# )
#
# temp_context["neighbor_temp_difference"] = (
#     temp_context["next_pack_temp"]
#     - temp_context["prev_pack_temp"]
# )
#
# print(
#     temp_context[
#         temp_context["pack_temp_c"].isna()
#     ]["neighbor_temp_difference"].describe()
# )

# You got 1,690, rather than 1,727, because some missing observations don't have both a usable previous and next temperature—for example, missing values at the beginning/end of a battery sequence, or next to another missing value.


# temp_sorted = battery_observations.sort_values(
#     ["battery_id", "cycle_index"]
# )
#
# boundary_missing = temp_sorted[
#     temp_sorted["pack_temp_c"].isna()
# ].groupby("battery_id").agg(
#     first_missing_cycle=("cycle_index", "min"),
#     last_missing_cycle=("cycle_index", "max"),
#     total_missing=("pack_temp_c", "size")
# )
#
# print(boundary_missing.head(20))
#
# print()
#
# boundary_temp_check = (
#     temp_sorted
#     .groupby("battery_id")
#     .agg(
#         first_cycle=("cycle_index", "min"),
#         last_cycle=("cycle_index", "max"),
#         first_temp=("pack_temp_c", "first"),
#         last_temp=("pack_temp_c", "last")
#     )
# )
#
# print(
#     boundary_temp_check[
#         boundary_temp_check["first_temp"].isna() |
#         boundary_temp_check["last_temp"].isna()
#     ]
# )

# 1,727 missing values (~1%)
# 1,695 isolated gaps
# 16 two-observation gaps
# No longer missing runs
# No missing values at the beginning or end of a battery
# Neighboring temperatures are generally close
# Temperature is an ordered continuous measurement
# So linear interpolation within each battery is justified.

battery_observations_clean = battery_observations.copy()

battery_observations_clean = battery_observations_clean.sort_values(["battery_id", "cycle_index"])

battery_observations_clean["pack_temp_c"] = (
    battery_observations_clean
    .groupby("battery_id")["pack_temp_c"]
    .transform(lambda x: x.interpolate())
)

# print(
#     battery_observations_clean["pack_temp_c"].isna().sum()
# )
# 2

original_known = battery_observations["pack_temp_c"].notna()

# print(
#     (
#         battery_observations_clean.loc[original_known, "pack_temp_c"]
#         != battery_observations.loc[original_known, "pack_temp_c"]
#     ).sum()
# )
# 0

# print()

# print(
#     battery_observations_clean[
#         battery_observations_clean["pack_temp_c"].isna()
#     ][[
#         "battery_id",
#         "cycle_index",
#         "timestamp",
#         "pack_temp_c"
#     ]]
# )

# print()

# print(
#     battery_observations_clean["pack_temp_c"].isna().sum()
# )

# print(
#     battery_observations_clean[
#         battery_observations_clean["pack_temp_c"].isna()
#     ][["battery_id", "cycle_index"]]
# )

# print(
#     pd.crosstab(
#         battery_observations_clean["eol_reached"],
#         battery_observations_clean["remaining_useful_cycles"].isna()
#     )
# )

# print(
#     battery_observations_clean[
#         ["remaining_useful_cycles", "remaining_useful_efc"]
#     ].corr()
# )

rul_comparison = battery_observations_clean[
    ["remaining_useful_cycles", "remaining_useful_efc"]
].dropna().copy()

# rul_comparison["efc_per_cycle"] = (
#     rul_comparison["remaining_useful_efc"]
#     / rul_comparison["remaining_useful_cycles"]
# )
#
# print(rul_comparison["efc_per_cycle"].describe())


# metadata_categorical_columns = [
#     "chemistry",
#     "manufacturer",
#     "climate_zone",
#     "usage_strategy",
#     "dataset_split"
# ]
#
# for column in metadata_categorical_columns:
#     print(f"\n--- {column} ---")
#     print(battery_metadata[column].unique())
#
# print(battery_observations_clean["degradation_status"].unique())

# chemistry → 3 consistent categories
# manufacturer → 4 consistent categories
# climate_zone → 4 consistent categories
# usage_strategy → 4 consistent categories
# dataset_split → 3 consistent categories
# degradation_status → 4 consistent categories


# print("Original rows:", len(battery_observations))
# print("Cleaned rows:", len(battery_observations_clean))
#
# print(
#     "Original IDs:", battery_observations["battery_id"].nunique()
# )
# print(
#     "Cleaned IDs:", battery_observations_clean["battery_id"].nunique()
# )




# ===========================================================================
# CLEANING TIMESTAMP
# ===========================================================================

battery_observations_clean["timestamp"] = pd.to_datetime(
    battery_observations_clean["timestamp"]
)

# print(battery_observations_clean["timestamp"].dtype)
#
# print(battery_observations_clean["timestamp"].head())


age_check = (
    battery_observations_clean
    .sort_values(["battery_id", "cycle_index"])
    .groupby("battery_id")
    .agg(
        first_timestamp=("timestamp", "first"),
        last_timestamp=("timestamp", "last"),
        first_age_days=("battery_age_days", "first"),
        last_age_days=("battery_age_days", "last")
    )
)

age_check["elapsed_days_from_timestamp"] = (
    age_check["last_timestamp"] - age_check["first_timestamp"]
).dt.total_seconds() / 86400

age_check["age_difference"] = (
    age_check["last_age_days"] - age_check["first_age_days"]
)

# print(age_check["age_difference"].describe())
# print()
# print(age_check["elapsed_days_from_timestamp"].describe())

age_time_check = (
    battery_observations_clean
    .sort_values(["battery_id", "cycle_index"])
    .copy()
)

age_time_check["timestamp_elapsed_days"] = (
    age_time_check
    .groupby("battery_id")["timestamp"]
    .diff()
    .dt.total_seconds() / 86400
)

age_time_check["age_elapsed_days"] = (
    age_time_check
    .groupby("battery_id")["battery_age_days"]
    .diff()
)

age_time_check["age_time_difference"] = (
    age_time_check["age_elapsed_days"]
    - age_time_check["timestamp_elapsed_days"]
)

# print(age_time_check["age_time_difference"].describe())




# ===========================================================================
# JOINING METADATA
# ===========================================================================

metadata_for_join = battery_metadata[
    [
        "battery_id",
        "chemistry",
        "manufacturer",
        "climate_zone",
        "nominal_capacity_kwh",
        "usage_strategy",
        "dataset_split"
    ]
]

battery_data = battery_observations_clean.merge(
    metadata_for_join,
    on="battery_id",
    how="left",
    validate="many_to_one"
)

# print("Before:", battery_observations_clean.shape)
# print("After: ", battery_data.shape)
#
# print(
#     battery_data[
#         [
#             "battery_id",
#             "chemistry",
#             "manufacturer",
#             "climate_zone",
#             "nominal_capacity_kwh",
#             "usage_strategy",
#             "dataset_split"
#         ]
#     ].head()
# )

# The numbers match

metadata_columns = [
    "chemistry",
    "manufacturer",
    "climate_zone",
    "nominal_capacity_kwh",
    "usage_strategy",
    "dataset_split"
]

# print(battery_data[metadata_columns].isna().sum())

# No null or missing values

# print(
#     battery_data[
#         ["battery_id", "cycle_index", "timestamp"]
#     ].head(10)
# )

battery_data["max_cycle"] = (
    battery_data.groupby("battery_id")["cycle_index"]
    .transform("max")
)

battery_data["cycle_progress"] = (
    battery_data["cycle_index"] / battery_data["max_cycle"]
)

# print(
#     battery_data[
#         ["battery_id", "cycle_index", "max_cycle", "cycle_progress"]
#     ].head(10)
# )

# print(
#     battery_data[
#         ["cycle_index", "equivalent_full_cycles"]
#     ].describe()
# )
#
# print(
#     battery_data[
#         ["cycle_index", "equivalent_full_cycles"]
#     ].corr()
# )

initial_soh = (
    battery_data
    .sort_values(["battery_id", "cycle_index"])
    .groupby("battery_id")["state_of_health_pct"]
    .first()
)

# print(initial_soh.describe())
# print(initial_soh.head(10))

# soh_degradation = initial SOH − current SOH

battery_data["initial_soh"] = (
    battery_data
    .groupby("battery_id")["state_of_health_pct"]
    .transform("first")
)

battery_data["soh_degradation"] = (
    battery_data["initial_soh"]
    - battery_data["state_of_health_pct"]
)

# print(
#     battery_data[
#         [
#             "battery_id",
#             "cycle_index",
#             "initial_soh",
#             "state_of_health_pct",
#             "soh_degradation"
#         ]
#     ].head(10)
# )

# At cycle 10, this battery has lost 0.123 percentage points of SOH relative to its own starting point.

first_observations = (
    battery_data
    .sort_values(["battery_id", "cycle_index"])
    .groupby("battery_id")
    .first()
)

# print(first_observations["soh_degradation"].describe())
# print(
#     "Non-zero initial degradation:",
#     (first_observations["soh_degradation"] != 0).sum()
# )

# print(
#     battery_data[
#         ["cycle_index", "soh_degradation"]
#     ].corr()
# )

# Degradation
#     ^
#     |                   •
#     |              •  •
#     |          • •
#     |       •
#     |    •
#     | •
#     +------------------------> Cycle

degradation_corr = (
    battery_data
    .groupby("battery_id")
    .apply(
        lambda group: group["cycle_index"].corr(
            group["soh_degradation"]
        )
    )
)

# print(degradation_corr.describe())




# ===========================================================================
# LAGGING
# ===========================================================================

battery_data["previous_soh"] = (
    battery_data
    .groupby("battery_id")["state_of_health_pct"]
    .shift(1)
)

# print(
#     battery_data[
#         [
#             "battery_id",
#             "cycle_index",
#             "state_of_health_pct",
#             "previous_soh"
#         ]
#     ].head(10)
# )
#
# print(
#     battery_data[
#         [
#             "battery_id",
#             "cycle_index",
#             "state_of_health_pct",
#             "previous_soh"
#         ]
#     ].tail(10)
# )

# ΔSOH = SOHcurrent − SOHprevious

battery_data["soh_change"] = (
    battery_data["state_of_health_pct"]
    - battery_data["previous_soh"]
)

# print(
#     battery_data[
#         [
#             "battery_id",
#             "cycle_index",
#             "state_of_health_pct",
#             "previous_soh",
#             "soh_change"
#         ]
#     ].head(10)
# )

nan_soh_change = (
    battery_data
    .groupby("battery_id")["soh_change"]
    .apply(lambda x: x.isna().sum())
)

# print(nan_soh_change.value_counts())
#
# print()
#
# print(battery_data["soh_change"].describe())

battery_data["cycle_gap"] = (
    battery_data
    .groupby("battery_id")["cycle_index"]
    .diff()
)

# print(
#     battery_data[
#         [
#             "battery_id",
#             "cycle_index",
#             "cycle_gap",
#             "soh_change"
#         ]
#     ].head(10)
# )
#
# print()
#
# print(battery_data["cycle_gap"].value_counts().sort_index().head(10))

# Most consecutive observations are consecutive cycles.
# A relatively small number skip one cycle.
# Very few skip two cycles.
# There are no gaps larger than 3 in the observed sequence.


battery_data["soh_change_per_cycle"] = (
    battery_data["soh_change"] / battery_data["cycle_gap"]
)

# print(
#     battery_data[
#         [
#             "battery_id",
#             "cycle_index",
#             "cycle_gap",
#             "soh_change",
#             "soh_change_per_cycle"
#         ]
#     ].head(10)
# )
#
# print()
#
# print(battery_data["soh_change_per_cycle"].describe())

# print(
# battery_data.loc[
#     battery_data["soh_change_per_cycle"].idxmin(),
#     [
#         "battery_id",
#         "cycle_index",
#         "cycle_gap",
#         "state_of_health_pct",
#         "previous_soh",
#         "soh_change",
#         "soh_change_per_cycle"
#     ]
# ]
# )

# print(
# battery_data.loc[
#     (battery_data["battery_id"] == "BAT-00106") &
#     (battery_data["cycle_index"].between(63, 73)),
#     [
#         "battery_id",
#         "cycle_index",
#         "state_of_health_pct",
#         "soh_change",
#         "soh_change_per_cycle"
#     ]
# ]
# )


battery_data["soh_change_per_hour"] = (
    battery_data["soh_change"]
    / battery_data["time_since_previous_cycle_hours"]
)

# print(
#     battery_data[
#         [
#             "battery_id",
#             "cycle_index",
#             "soh_change",
#             "time_since_previous_cycle_hours",
#             "soh_change_per_hour"
#         ]
#     ].head(10)
# )
#
# print()
#
# print(battery_data["soh_change_per_hour"].describe())

# print(
# battery_data.loc[
#     battery_data["soh_change_per_hour"].idxmin(),
#     [
#         "battery_id",
#         "cycle_index",
#         "soh_change",
#         "time_since_previous_cycle_hours",
#         "soh_change_per_hour"
#     ]
# ]
# )

# print(
# battery_data.loc[
#     (battery_data["battery_id"] == "BAT-00131") &
#     (battery_data["cycle_index"].between(269, 279)),
#     [
#         "battery_id",
#         "cycle_index",
#         "state_of_health_pct",
#         "soh_change",
#         "time_since_previous_cycle_hours",
#         "soh_change_per_hour"
#     ]
# ]
# )

# state_of_health_pct
#         │
#         ├── previous_soh
#         │       │
#         │       └── soh_change
#         │                │
#         │                ├── cycle_gap
#         │                │       ↓
#         │                │   soh_change_per_cycle
#         │                │
#         │                └── time_since_previous_cycle_hours
#         │                        ↓
#         │                  soh_change_per_hour


first_timestamp = (
    battery_data
    .groupby("battery_id")["timestamp"]
    .transform("min")
)

battery_data["time_since_first_observation_days"] = (
    (battery_data["timestamp"] - first_timestamp)
    .dt.total_seconds()
    / 86400
)

# print(
#     battery_data[
#         [
#             "battery_id",
#             "cycle_index",
#             "timestamp",
#             "time_since_first_observation_days"
#         ]
#     ].head(10)
# )
#
# print()
#
# print(
#     battery_data["time_since_first_observation_days"].describe()
# )


battery_data[
    ["equivalent_full_cycles", "depth_of_discharge_pct"]
].corr()

# print(
# battery_data[
#     [
#         "battery_id",
#         "cycle_index",
#         "depth_of_discharge_pct",
#         "equivalent_full_cycles"
#     ]
# ].head(10)
# )


battery_data["efc_change"] = (
    battery_data
    .groupby("battery_id")["equivalent_full_cycles"]
    .diff()
)

# print(
#     battery_data[
#         [
#             "battery_id",
#             "cycle_index",
#             "depth_of_discharge_pct",
#             "equivalent_full_cycles",
#             "efc_change"
#         ]
#     ].head(10)
# )
#
# print()
#
# print(battery_data["efc_change"].describe())
#
# print()
#
# print(
#     (
#         battery_data["efc_change"]
#         - battery_data["depth_of_discharge_pct"] / 100
#     ).describe()
# )

# print(
# battery_data.loc[
#     (
#         battery_data["efc_change"]
#         - battery_data["depth_of_discharge_pct"] / 100
#     ).idxmax(),
#     [
#         "battery_id",
#         "cycle_index",
#         "depth_of_discharge_pct",
#         "equivalent_full_cycles",
#         "efc_change"
#     ]
# ]
# )

# print(
# battery_data.loc[
#     (battery_data["battery_id"] == "BAT-00092") &
#     (battery_data["cycle_index"].between(86, 95)),
#     [
#         "battery_id",
#         "cycle_index",
#         "cycle_gap",
#         "depth_of_discharge_pct",
#         "equivalent_full_cycles",
#         "efc_change"
#     ]
# ]
# )

battery_data["efc_change_per_cycle"] = (
    battery_data["efc_change"] / battery_data["cycle_gap"]
)

#print(battery_data["efc_change_per_cycle"].describe())

# print()

efc_per_cycle_difference = (
    battery_data["efc_change_per_cycle"]
    - battery_data["depth_of_discharge_pct"] / 100
)

# print(efc_per_cycle_difference.describe())

# print(
# battery_data.loc[
#     efc_per_cycle_difference.nlargest(1).index,
#     [
#         "battery_id",
#         "cycle_index",
#         "cycle_gap",
#         "depth_of_discharge_pct",
#         "equivalent_full_cycles",
#         "efc_change",
#         "efc_change_per_cycle"
#     ]
# ]
# )


battery_data["discharge_charge_current_ratio"] = (
    battery_data["discharge_current_a"]
    / battery_data["charge_current_a"]
)

# print(battery_data["discharge_charge_current_ratio"].describe())
#
# print()
#
# print(
#     battery_data[
#         ["charge_current_a", "discharge_current_a"]
#     ].describe()
# )

battery_data.drop(
    columns="discharge_charge_current_ratio",
    inplace=True
)

battery_data["average_discharge_power_kw"] = (
    battery_data["energy_discharged_kwh"]
    / (battery_data["discharge_duration_min"] / 60)
)

# print(battery_data["average_discharge_power_kw"].describe())

battery_data["average_charge_power_kw"] = (
    battery_data["pack_voltage_charge_v"]
    * battery_data["charge_current_a"]
    / 1000
)

# print(battery_data["average_charge_power_kw"].describe())

battery_data["pack_temp_rise_c"] = (
    battery_data["pack_temp_c"]
    - battery_data["ambient_temp_c"]
)

# print(battery_data["pack_temp_rise_c"].describe())

# print(
# battery_data.loc[
#     battery_data["pack_temp_rise_c"].nsmallest(10).index,
#     [
#         "battery_id",
#         "cycle_index",
#         "ambient_temp_c",
#         "pack_temp_c",
#         "pack_temp_rise_c",
#         "cooling_active",
#         "cumulative_high_temp_hours"
#     ]
# ].sort_values("pack_temp_rise_c")
# )

battery_data["discharge_utilization_pct"] = (
    battery_data["energy_discharged_kwh"]
    / battery_data["nominal_capacity_kwh"]
    * 100
)

# print(battery_data["discharge_utilization_pct"].describe())

utilization_vs_dod = (
    battery_data["discharge_utilization_pct"]
    - battery_data["depth_of_discharge_pct"]
)

# print(utilization_vs_dod.describe())
#
# print()
#
# print(
#     battery_data[
#         ["discharge_utilization_pct", "depth_of_discharge_pct"]
#     ].corr()
# )

# print(
#     battery_data[
#         [
#             "high_soc_exposure_fraction",
#             "low_soc_exposure_fraction"
#         ]
#     ].describe()
# )

# print(
#     battery_data[
#         ["charge_c_rate", "discharge_c_rate"]
#     ].describe()
# )
#
# print(
#     battery_data[
#         ["charge_c_rate", "discharge_c_rate"]
#     ].corr()
# )

battery_data["total_c_rate"] = (
    battery_data["charge_c_rate"]
    + battery_data["discharge_c_rate"]
)

# print(battery_data["total_c_rate"].describe())

battery_data.drop(columns="total_c_rate", inplace=True)

# print(
#     battery_data["time_since_previous_cycle_hours"].describe()
# )

# print(
#     battery_data[
#         ["charge_duration_min", "discharge_duration_min"]
#     ].describe()
# )

battery_data["charge_time_fraction"] = (
    battery_data["charge_duration_min"]
    / (
        battery_data["charge_duration_min"]
        + battery_data["discharge_duration_min"]
    )
    * 100
)

# print(battery_data["charge_time_fraction"].describe())

# print(
#     battery_data[
#         ["energy_discharged_kwh", "discharge_utilization_pct"]
#     ].corr()
# )

# print(
#     battery_data[
#         ["cycle_index", "cycle_progress"]
#     ].corr()
# )
#
# print(
#     battery_data[
#         ["cycle_progress"]
#     ].describe()
# )

# count = 1
# for c in battery_data.columns.tolist():
#     print(f"{count} - {c}")
#     count += 1

if "total_c_rate" in battery_data.columns:
    battery_data.drop(columns="total_c_rate", inplace=True)

# count = 1
# for c in battery_data.columns.tolist():
#     print(f"{count} - {c}")
#     count += 1

print("Shape:", battery_data.shape)

print("\nMissing values:")
print(battery_data.isna().sum()[battery_data.isna().sum() > 0])

print("\nInfinite values:")
print(
    np.isinf(
        battery_data.select_dtypes(include="number")
    ).sum().sum()
)