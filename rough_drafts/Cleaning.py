import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf

pd.set_option("display.max_rows", None)
pd.set_option('display.max_columns', None)
pd.set_option("display.width", None)




# ===========================================================================
# LOADING THE DATASETS
# ===========================================================================

try:
    battery_metadata = pd.read_csv(r"../datasets/battery_metadata.csv")
    battery_observations = pd.read_csv(r"../datasets/battery_observations.csv")
    test_batteries = pd.read_csv(r"../datasets/test_batteries.csv")
    train_batteries = pd.read_csv(r"../datasets/train_batteries.csv")
    validation_batteries = pd.read_csv(r"../datasets/validation_batteries.csv")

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
# FEATURE ENGINEERING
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

# print("Shape:", battery_data.shape)
#
# print("\nMissing values:")
# print(battery_data.isna().sum()[battery_data.isna().sum() > 0])
#
# print("\nInfinite values:")
# print(
#     np.isinf(
#         battery_data.select_dtypes(include="number")
#     ).sum().sum()
# )




# ===========================================================================
# EXPLORATORY DATA ANALYSIS
# ===========================================================================

# plt.figure(figsize=(10, 6))
#
# plt.scatter(
#     battery_data["cycle_index"],
#     battery_data["state_of_health_pct"],
#     alpha=0.1
# )
#
# plt.xlabel("Cycle Index")
# plt.ylabel("State of Health (%)")
# plt.title("Battery SOH vs Cycle Index")
#
# plt.show()


# sample_batteries = (
#     battery_data["battery_id"]
#     .drop_duplicates()
#     .sample(10, random_state=42)
# )
#
# sample_data = battery_data[
#     battery_data["battery_id"].isin(sample_batteries)
# ]
#
# plt.figure(figsize=(10, 6))
#
# for battery_id, group in sample_data.groupby("battery_id"):
#     group = group.sort_values("cycle_index")
#
#     plt.plot(
#         group["cycle_index"],
#         group["state_of_health_pct"],
#         label=battery_id
#     )
#
# plt.xlabel("Cycle Index")
# plt.ylabel("State of Health (%)")
# plt.title("SOH Degradation Trajectories — 10 Sample Batteries")
# plt.legend()
#
# plt.show()


# strategy_soh = (
#     battery_data
#     .groupby("usage_strategy")["state_of_health_pct"]
#     .agg(
#         count="count",
#         mean="mean",
#         median="median",
#         std="std",
#         min="min",
#         max="max"
#     )
#     .sort_values("mean")
# )
#
# print(strategy_soh)

# battery_data["cycle_bin"] = (
#     ((battery_data["cycle_index"] - 1) // 100) * 100 + 1
# )
#
# strategy_lifecycle = (
#     battery_data
#     .groupby(["cycle_bin", "usage_strategy"])["state_of_health_pct"]
#     .agg(
#         mean_soh="mean",
#         count="count"
#     )
#     .reset_index()
# )
#
# print(strategy_lifecycle.to_string(index=False))

# strategy_lifetime = (
#     battery_data
#     .groupby(["battery_id", "usage_strategy"])["cycle_index"]
#     .max()
#     .groupby("usage_strategy")
#     .agg(
#         count="count",
#         mean="mean",
#         median="median",
#         std="std",
#         min="min",
#         max="max"
#     )
#     .sort_values("mean")
# )
#
# print(strategy_lifetime)

# strategy_c_rate = (
#     battery_data
#     .groupby("usage_strategy")[
#         ["charge_c_rate", "discharge_c_rate"]
#     ]
#     .agg(["mean", "median", "std"])
# )
#
# print(strategy_c_rate)

#                     ┌── High discharge C-rate
# Aggressive ─────────┤
#                     └── High charge C-rate
#                     ↓
#               Short lifetime
#
#
#                     ┌── Very high charge C-rate
# Fast-Charge Heavy ──┤
#                     └── Moderate discharge C-rate
#                     ↓
#               Intermediate lifetime
#
#
# Balanced ────────────┐
#                      ├── Similar C-rates
# Conservative ────────┘
#                      ↓
#               VERY different lifetimes


# strategy_soc = (
#     battery_data
#     .groupby("usage_strategy")[
#         [
#             "depth_of_discharge_pct",
#             "high_soc_exposure_fraction",
#             "low_soc_exposure_fraction"
#         ]
#     ]
#     .agg(["mean", "median", "std"])
# )
#
# print(strategy_soc)

# dod_degradation = (
#     battery_data[
#         ["depth_of_discharge_pct", "soh_degradation"]
#     ]
#     .corr()
# )
#
# print(dod_degradation)

# dod_degradation_rate = (
#     battery_data[
#         ["depth_of_discharge_pct", "soh_change_per_cycle"]
#     ]
#     .corr()
# )
#
# print(dod_degradation_rate)

# high_soc_degradation = (
#     battery_data[
#         ["high_soc_exposure_fraction", "soh_change_per_cycle"]
#     ]
#     .corr()
# )
#
# print(high_soc_degradation)


battery_summary = (
    battery_data
    .groupby("battery_id")
    .agg(
        max_cycle=("max_cycle", "first"),
        mean_dod=("depth_of_discharge_pct", "mean"),
        mean_high_soc=("high_soc_exposure_fraction", "mean"),
        mean_low_soc=("low_soc_exposure_fraction", "mean"),
        mean_charge_c_rate=("charge_c_rate", "mean"),
        mean_discharge_c_rate=("discharge_c_rate", "mean")
    )
    .reset_index()
)

# print(battery_summary.head())
# print("\nShape:", battery_summary.shape)

dod_lifetime = (
    battery_summary[
        ["mean_dod", "max_cycle"]
    ]
    .corr()
)

# print(dod_lifetime)

high_soc_lifetime = (
    battery_summary[
        ["mean_high_soc", "max_cycle"]
    ]
    .corr()
)

# print(high_soc_lifetime)

stress_behavior_corr = (
    battery_summary[
        [
            "mean_dod",
            "mean_high_soc",
            "mean_low_soc",
            "mean_charge_c_rate",
            "mean_discharge_c_rate"
        ]
    ]
    .corr()
)

# print(stress_behavior_corr)

chemistry_lifetime = (
    battery_data
    .groupby(["battery_id", "chemistry"])["max_cycle"]
    .first()
    .groupby("chemistry")
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        min="min",
        max="max"
    )
    .sort_values("mean")
)

# print(chemistry_lifetime)

manufacturer_lifetime = (
    battery_data
    .groupby(["battery_id", "manufacturer"])["max_cycle"]
    .first()
    .groupby("manufacturer")
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        min="min",
        max="max"
    )
    .sort_values("mean")
)

# print(manufacturer_lifetime)

strategy_chemistry = pd.crosstab(
    battery_data.drop_duplicates("battery_id")["chemistry"],
    battery_data.drop_duplicates("battery_id")["usage_strategy"]
)

# print(strategy_chemistry)

strategy_chemistry_pct = pd.crosstab(
    battery_data.drop_duplicates("battery_id")["chemistry"],
    battery_data.drop_duplicates("battery_id")["usage_strategy"],
    normalize="index"
) * 100

# print(strategy_chemistry_pct.round(1))


strategy_degradation = (
    battery_data
    .groupby("usage_strategy")["soh_change_per_cycle"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        min="min",
        max="max"
    )
)

# print(strategy_degradation)

early_life_degradation = (
    battery_data[
        battery_data["cycle_index"] <= 300
    ]
    .groupby("usage_strategy")["soh_change_per_cycle"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std"
    )
)

# print(early_life_degradation)

charge_rate_degradation = (
    battery_data[
        ["charge_c_rate", "soh_change_per_cycle"]
    ]
    .corr()
)

# print(charge_rate_degradation)

discharge_rate_degradation = (
    battery_data[
        ["discharge_c_rate", "soh_change_per_cycle"]
    ].corr()
)

# print(discharge_rate_degradation)


# regression_data = battery_data[
#     battery_data["cycle_index"] <= 300
# ][
#     [
#         "soh_change_per_cycle",
#         "depth_of_discharge_pct",
#         "charge_c_rate",
#         "discharge_c_rate"
#     ]
# ].dropna()
#
# print(regression_data.shape)
# print(regression_data.head())
#
# X = regression_data[
#     [
#         "depth_of_discharge_pct",
#         "charge_c_rate",
#         "discharge_c_rate"
#     ]
# ]
#
# y = regression_data["soh_change_per_cycle"]
#
# X = sm.add_constant(X)
#
# model = sm.OLS(y, X).fit()
#
# print(model.summary())


battery_level = (
    battery_data
    .groupby("battery_id")
    .agg(
        max_cycle=("max_cycle", "first"),
        mean_dod=("depth_of_discharge_pct", "mean"),
        mean_charge_c_rate=("charge_c_rate", "mean"),
        mean_discharge_c_rate=("discharge_c_rate", "mean"),
        mean_soh_change_per_cycle=("soh_change_per_cycle", "mean")
    )
    .reset_index()
)

# print(battery_level.shape)
# print(battery_level.head())

battery_level_corr = battery_level[
    [
        "mean_dod",
        "mean_charge_c_rate",
        "mean_discharge_c_rate",
        "mean_soh_change_per_cycle"
    ]
].corr()

# print(battery_level_corr)

# X_battery = battery_level[
#     [
#         "mean_dod",
#         "mean_charge_c_rate",
#         "mean_discharge_c_rate"
#     ]
# ]
#
# y_battery = battery_level["mean_soh_change_per_cycle"]
#
# X_battery = sm.add_constant(X_battery)
#
# battery_model = sm.OLS(y_battery, X_battery).fit()
#
# print(battery_model.summary())


#                      Strategy
#
# Aggressive batteries degrade fastest, Conservative slowest.
#
#                         ↓
#
#                  Lifecycle control
#
# That difference remains during cycles 1–300.
#
#                         ↓
#
#              Individual operating conditions
#
# DoD has the strongest simple relationship with degradation.
#
#                         ↓
#
#              Multivariable cycle-level model
#
# DoD and discharge C-rate retain relationships; charge C-rate does not.
#
#                         ↓
#
#                 Battery-level analysis
#
# DoD remains significant, while the C-rate effects disappear once DoD is included.


chemistry_strategy_lifetime = (
    battery_data
    .groupby(["chemistry", "usage_strategy"])["max_cycle"]
    .agg(
        count="count",
        mean="mean",
        median="median"
    )
    .reset_index()
)

# print(chemistry_strategy_lifetime)

battery_level_with_chemistry = (
    battery_level
    .merge(
        battery_data[["battery_id", "chemistry"]].drop_duplicates(),
        on="battery_id",
        how="left",
        validate="one_to_one"
    )
)

# print(
#     battery_level_with_chemistry
#     .groupby("chemistry")["mean_soh_change_per_cycle"]
#     .agg(
#         count="count",
#         mean="mean",
#         median="median",
#         std="std"
#     )
# )

chemistry_strategy_degradation = (
    battery_level_with_chemistry
    .merge(
        battery_data[["battery_id", "usage_strategy"]].drop_duplicates(),
        on="battery_id",
        how="left",
        validate="one_to_one"
    )
    .groupby(["chemistry", "usage_strategy"])["mean_soh_change_per_cycle"]
    .agg(
        count="count",
        mean="mean",
        median="median"
    )
    .reset_index()
)

# print(chemistry_strategy_degradation)


# fig, axes = plt.subplots(1, 3, figsize=(18, 5))
#
# axes[0].scatter(
#     battery_level["mean_dod"],
#     battery_level["mean_soh_change_per_cycle"],
#     alpha=0.7
# )
# axes[0].set_xlabel("Mean DoD (%)")
# axes[0].set_ylabel("Mean SOH Change per Cycle")
# axes[0].set_title("DoD vs Degradation Rate")
#
# axes[1].scatter(
#     battery_level["mean_charge_c_rate"],
#     battery_level["mean_soh_change_per_cycle"],
#     alpha=0.7
# )
# axes[1].set_xlabel("Mean Charge C-Rate")
# axes[1].set_ylabel("Mean SOH Change per Cycle")
# axes[1].set_title("Charge C-Rate vs Degradation Rate")
#
# axes[2].scatter(
#     battery_level["mean_discharge_c_rate"],
#     battery_level["mean_soh_change_per_cycle"],
#     alpha=0.7
# )
# axes[2].set_xlabel("Mean Discharge C-Rate")
# axes[2].set_ylabel("Mean SOH Change per Cycle")
# axes[2].set_title("Discharge C-Rate vs Degradation Rate")
#
# plt.tight_layout()
# plt.show()


# strategies = battery_data["usage_strategy"].dropna().unique()
#
# plt.figure(figsize=(10, 6))
#
# for strategy in strategies:
#     strategy_data = (
#         battery_level
#         .merge(
#             battery_data[["battery_id", "usage_strategy"]].drop_duplicates(),
#             on="battery_id",
#             how="left",
#             validate="one_to_one"
#         )
#     )
#
#     strategy_data = strategy_data[
#         strategy_data["usage_strategy"] == strategy
#     ]
#
#     plt.scatter(
#         strategy_data["mean_dod"],
#         strategy_data["mean_soh_change_per_cycle"],
#         alpha=0.7,
#         label=strategy
#     )
#
# plt.xlabel("Mean DoD (%)")
# plt.ylabel("Mean SOH Change per Cycle")
# plt.title("Battery-Level DoD vs Degradation by Usage Strategy")
# plt.legend()
# plt.show()


# print(
# battery_level[
#     battery_level["mean_soh_change_per_cycle"] < -0.08
# ].sort_values("mean_soh_change_per_cycle")
# )

outlier_ids = battery_level[
    battery_level["mean_soh_change_per_cycle"] < -0.08
]["battery_id"]

# print(
# battery_data[
#     battery_data["battery_id"].isin(outlier_ids)
# ][
#     [
#         "battery_id",
#         "chemistry",
#         "manufacturer",
#         "climate_zone",
#         "usage_strategy"
#     ]
# ].drop_duplicates().sort_values(
#     "battery_id"
# )
# )

# All 15 extreme batteries are Nordic

climate_degradation = (
    battery_level
    .merge(
        battery_data[
            ["battery_id", "climate_zone"]
        ].drop_duplicates(),
        on="battery_id",
        how="left",
        validate="one_to_one"
    )
    .groupby("climate_zone")["mean_soh_change_per_cycle"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        min="min",
        max="max"
    )
    .reset_index()
)

# print(climate_degradation)

climate_strategy = pd.crosstab(
    battery_data["climate_zone"],
    battery_data["usage_strategy"],
    normalize="index"
) * 100

# print(climate_strategy.round(1))

# Nordic degradation is NOT explained by more aggressive usage
# If anything, Nordic has fewer Aggressive and Fast-Charge Heavy batteries than Desert or Equatorial.
# Yet Nordic has by far the fastest degradation
# Nordic: -0.0785 vs ~ -0.030 to -0.040 elsewhere

battery_temperature = (
    battery_data
    .groupby("battery_id")
    .agg(
        mean_ambient_temp=("ambient_temp_c", "mean"),
        mean_pack_temp=("pack_temp_c", "mean"),
        mean_high_temp_hours=("cumulative_high_temp_hours", "mean"),
        mean_soh_change_per_cycle=("soh_change_per_cycle", "mean")
    )
    .reset_index()
)

# print(
#     battery_temperature[
#         [
#             "mean_ambient_temp",
#             "mean_pack_temp",
#             "mean_high_temp_hours",
#             "mean_soh_change_per_cycle"
#         ]
#     ].corr()
# )

climate_temperature = (
    battery_data
    .groupby("climate_zone")
    .agg(
        mean_ambient_temp=("ambient_temp_c", "mean"),
        mean_pack_temp=("pack_temp_c", "mean"),
        mean_high_temp_hours=("cumulative_high_temp_hours", "mean"),
        mean_degradation=("soh_change_per_cycle", "mean")
    )
    .reset_index()
)

# print(climate_temperature.round(3))

climate_dod_corr = (
    battery_level
    .merge(
        battery_data[
            ["battery_id", "climate_zone"]
        ].drop_duplicates(),
        on="battery_id",
        how="left",
        validate="one_to_one"
    )
    .groupby("climate_zone")
    .apply(
        lambda g: g["mean_dod"].corr(
            g["mean_soh_change_per_cycle"]
        )
    )
)

# print(climate_dod_corr)

climate_discharge_corr = (
    battery_level
    .merge(
        battery_data[
            ["battery_id", "climate_zone"]
        ].drop_duplicates(),
        on="battery_id",
        how="left",
        validate="one_to_one"
    )
    .groupby("climate_zone")
    .apply(
        lambda g: g["mean_discharge_c_rate"].corr(
            g["mean_soh_change_per_cycle"]
        )
    )
)

# print(climate_discharge_corr)

# Higher typical DoD and higher typical discharge C-rate are associated with faster battery degradation, even after stratifying by climate zone.


climate_data = (
    battery_level
    .merge(
        battery_data[
            ["battery_id", "climate_zone"]
        ].drop_duplicates(),
        on="battery_id",
        how="left",
        validate="one_to_one"
    )
)

climates = climate_data["climate_zone"].unique()

# plt.figure(figsize=(10, 6))
#
# for climate in climates:
#     subset = climate_data[
#         climate_data["climate_zone"] == climate
#     ]
#
#     plt.scatter(
#         subset["mean_dod"],
#         subset["mean_soh_change_per_cycle"],
#         alpha=0.7,
#         label=climate
#     )
#
# plt.xlabel("Mean DoD (%)")
# plt.ylabel("Mean SOH Change per Cycle")
# plt.title("DoD vs Degradation by Climate Zone")
# plt.legend()
# plt.show()

# for climate in climates:
#     subset = climate_data[
#         climate_data["climate_zone"] == climate
#     ]
#
#     correlation = subset[
#         ["mean_dod", "mean_soh_change_per_cycle"]
#     ].corr().iloc[0, 1]
#
#     print(
#         f"{climate}: "
#         f"correlation = {correlation:.3f}"
#     )

# for climate in climates:
#     subset = climate_data[
#         climate_data["climate_zone"] == climate
#     ]
#
#     x = subset["mean_dod"]
#     y = subset["mean_soh_change_per_cycle"]
#
#     slope, intercept = np.polyfit(x, y, 1)
#
#     print(
#         f"{climate}: "
#         f"slope = {slope:.5f}, "
#         f"intercept = {intercept:.5f}"
#     )


interaction_data = climate_data[
    [
        "mean_soh_change_per_cycle",
        "mean_dod",
        "climate_zone"
    ]
].dropna()

# print(interaction_data.shape)
# print(interaction_data["climate_zone"].value_counts())

interaction_model = smf.ols(
    "mean_soh_change_per_cycle ~ mean_dod * C(climate_zone)",
    data=interaction_data
).fit()

#print(interaction_model.summary())

full_interaction_model = smf.ols(
    """
    mean_soh_change_per_cycle
    ~ mean_dod
    + mean_charge_c_rate
    + mean_discharge_c_rate
    + C(climate_zone)
    + mean_dod:C(climate_zone)
    """,
    data=climate_data
).fit()

# print(full_interaction_model.summary())




# ===========================================================================
# SYNTHESIS
# ===========================================================================

# Step 1

climate_profile = (
    battery_data
    .groupby(["battery_id", "climate_zone"])
    .agg(
        mean_dod=("depth_of_discharge_pct", "mean"),
        mean_charge_c_rate=("charge_c_rate", "mean"),
        mean_discharge_c_rate=("discharge_c_rate", "mean"),
        mean_high_soc=("high_soc_exposure_fraction", "mean"),
        mean_low_soc=("low_soc_exposure_fraction", "mean"),
        mean_ambient_temp=("ambient_temp_c", "mean"),
        mean_pack_temp=("pack_temp_c", "mean"),
        mean_high_temp_hours=("cumulative_high_temp_hours", "mean"),
        mean_degradation=("soh_change_per_cycle", "mean"),
        mean_lifetime=("max_cycle", "first")
    )
    .reset_index()
)

climate_summary = (
    climate_profile
    .groupby("climate_zone")
    .agg(
        batteries=("battery_id", "count"),
        mean_dod=("mean_dod", "mean"),
        mean_charge_c_rate=("mean_charge_c_rate", "mean"),
        mean_discharge_c_rate=("mean_discharge_c_rate", "mean"),
        mean_high_soc=("mean_high_soc", "mean"),
        mean_low_soc=("mean_low_soc", "mean"),
        mean_ambient_temp=("mean_ambient_temp", "mean"),
        mean_pack_temp=("mean_pack_temp", "mean"),
        mean_high_temp_hours=("mean_high_temp_hours", "mean"),
        mean_degradation=("mean_degradation", "mean"),
        mean_lifetime=("mean_lifetime", "mean")
    )
    .round(3)
)

# print(climate_summary)

chemistry_climate = (
    battery_data
    .groupby(["battery_id", "chemistry", "climate_zone"])
    .agg(
        max_cycle=("max_cycle", "first"),
        mean_dod=("depth_of_discharge_pct", "mean"),
        mean_soh_change_per_cycle=("soh_change_per_cycle", "mean")
    )
    .reset_index()
)

chemistry_climate_summary = (
    chemistry_climate
    .groupby(["climate_zone", "chemistry"])
    .agg(
        batteries=("battery_id", "count"),
        mean_dod=("mean_dod", "mean"),
        mean_degradation=("mean_soh_change_per_cycle", "mean"),
        mean_lifetime=("max_cycle", "mean")
    )
    .round(3)
)

# print(chemistry_climate_summary)

# Within every chemistry, Nordic batteries show substantially faster average degradation than the same chemistry in Temperate or Equatorial climates.


battery_summary = (
    battery_data
    .groupby("battery_id")
    .agg(
        # Battery identity / metadata
        chemistry=("chemistry", "first"),
        manufacturer=("manufacturer", "first"),
        climate_zone=("climate_zone", "first"),
        usage_strategy=("usage_strategy", "first"),
        dataset_split=("dataset_split", "first"),

        # Lifecycle
        max_cycle=("max_cycle", "first"),
        initial_soh=("initial_soh", "first"),

        # Typical operating conditions
        mean_dod=("depth_of_discharge_pct", "mean"),
        mean_high_soc=("high_soc_exposure_fraction", "mean"),
        mean_low_soc=("low_soc_exposure_fraction", "mean"),
        mean_charge_c_rate=("charge_c_rate", "mean"),
        mean_discharge_c_rate=("discharge_c_rate", "mean"),

        # Temperature
        mean_ambient_temp=("ambient_temp_c", "mean"),
        mean_pack_temp=("pack_temp_c", "mean"),
        mean_pack_temp_rise=("pack_temp_rise_c", "mean"),
        mean_high_temp_hours=("cumulative_high_temp_hours", "mean"),

        # Degradation
        mean_soh_change_per_cycle=("soh_change_per_cycle", "mean"),
        mean_soh_change_per_hour=("soh_change_per_hour", "mean"),
        total_soh_degradation=("soh_degradation", "max")
    )
    .reset_index()
)

# print("Shape:", battery_summary.shape)
# print(battery_summary.head())


# Step 2

# print("Shape:", battery_summary.shape)
# print("Unique batteries:", battery_summary["battery_id"].nunique())
# print("Duplicate battery IDs:", battery_summary["battery_id"].duplicated().sum())
#
# print("\nMissing values:")
# print(battery_summary.isna().sum())
#
# print("\nKey variable ranges:")
# print(
#     battery_summary[
#         [
#             "max_cycle",
#             "initial_soh",
#             "mean_dod",
#             "mean_charge_c_rate",
#             "mean_discharge_c_rate",
#             "mean_soh_change_per_cycle",
#             "total_soh_degradation"
#         ]
#     ].describe().round(3)
# )


# Step 3

# group_summaries = {}
#
# for group_col in [
#     "climate_zone",
#     "usage_strategy",
#     "chemistry",
#     "manufacturer"
# ]:
#     summary = (
#         battery_summary
#         .groupby(group_col)
#         .agg(
#             batteries=("battery_id", "count"),
#             mean_lifetime=("max_cycle", "mean"),
#             median_lifetime=("max_cycle", "median"),
#             mean_degradation=("mean_soh_change_per_cycle", "mean")
#         )
#         .sort_values("mean_lifetime", ascending=False)
#         .round(3)
#     )
#
#     group_summaries[group_col] = summary
#
#     print(f"\n{'=' * 60}")
#     print(group_col.upper())
#     print(f"{'=' * 60}")
#     print(summary)


# Step 4

def eta_squared(data, group_col, value_col):
    df = data[[group_col, value_col]].dropna()

    grand_mean = df[value_col].mean()

    group_stats = (
        df.groupby(group_col)[value_col]
        .agg(["count", "mean"])
    )

    between_ss = (
        group_stats["count"]
        * (group_stats["mean"] - grand_mean) ** 2
    ).sum()

    total_ss = (
        (df[value_col] - grand_mean) ** 2
    ).sum()

    return between_ss / total_ss


factors = [
    "climate_zone",
    "usage_strategy",
    "chemistry",
    "manufacturer"
]

results = []

for factor in factors:
    results.append({
        "factor": factor,
        "eta2_max_cycle": eta_squared(
            battery_summary,
            factor,
            "max_cycle"
        ),
        "eta2_degradation": eta_squared(
            battery_summary,
            factor,
            "mean_soh_change_per_cycle"
        )
    })

eta_results = (
    pd.DataFrame(results)
    .sort_values("eta2_max_cycle", ascending=False)
    .round(4)
)

# print(eta_results)


# Step 5

# climate_order = [
#     "Equatorial",
#     "Temperate",
#     "Desert",
#     "Nordic"
# ]
#
# boxplot_data = [
#     battery_summary.loc[
#         battery_summary["climate_zone"] == climate,
#         "max_cycle"
#     ]
#     for climate in climate_order
# ]
#
# plt.figure(figsize=(9, 6))
#
# plt.boxplot(
#     boxplot_data,
#     tick_labels=climate_order
# )
#
# plt.title("Observed Maximum Cycle Count by Climate Zone")
# plt.xlabel("Climate Zone")
# plt.ylabel("Observed Maximum Cycle Count")
#
# plt.tight_layout()
# plt.show()

# climate_order = [
#     "Equatorial",
#     "Temperate",
#     "Desert",
#     "Nordic"
# ]
#
# boxplot_data = [
#     battery_summary.loc[
#         battery_summary["climate_zone"] == climate,
#         "mean_soh_change_per_cycle"
#     ]
#     for climate in climate_order
# ]
#
# plt.figure(figsize=(9, 6))
#
# plt.boxplot(
#     boxplot_data,
#     tick_labels=climate_order
# )
#
# plt.title("Mean SOH Degradation Rate by Climate Zone")
# plt.xlabel("Climate Zone")
# plt.ylabel("Mean SOH Change per Cycle")
#
# plt.tight_layout()
# plt.show()


# Step 6

# strategy_order = [
#     "Conservative",
#     "Balanced",
#     "Fast-Charge Heavy",
#     "Aggressive"
# ]
#
# boxplot_data = [
#     battery_summary.loc[
#         battery_summary["usage_strategy"] == strategy,
#         "max_cycle"
#     ]
#     for strategy in strategy_order
# ]
#
# plt.figure(figsize=(10, 6))
#
# plt.boxplot(
#     boxplot_data,
#     tick_labels=strategy_order
# )
#
# plt.title("Observed Maximum Cycle Count by Usage Strategy")
# plt.xlabel("Usage Strategy")
# plt.ylabel("Observed Maximum Cycle Count")
#
# plt.tight_layout()
# plt.show()


# Step 7

# strategy_order = [
#     "Conservative",
#     "Balanced",
#     "Fast-Charge Heavy",
#     "Aggressive"
# ]
#
# boxplot_data = [
#     battery_summary.loc[
#         battery_summary["usage_strategy"] == strategy,
#         "mean_soh_change_per_cycle"
#     ]
#     for strategy in strategy_order
# ]
#
# plt.figure(figsize=(10, 6))
#
# plt.boxplot(
#     boxplot_data,
#     tick_labels=strategy_order
# )
#
# plt.title("Mean SOH Degradation Rate by Usage Strategy")
# plt.xlabel("Usage Strategy")
# plt.ylabel("Mean SOH Change per Cycle")
#
# plt.tight_layout()
# plt.show()


# Step 8

# climate_order = [
#     "Equatorial",
#     "Temperate",
#     "Desert",
#     "Nordic"
# ]
#
# plt.figure(figsize=(10, 6))
#
# for climate in climate_order:
#     climate_subset = battery_summary[
#         battery_summary["climate_zone"] == climate
#     ]
#
#     plt.scatter(
#         climate_subset["mean_dod"],
#         climate_subset["mean_soh_change_per_cycle"],
#         label=climate
#     )
#
#     # Regression line
#     x = climate_subset["mean_dod"]
#     y = climate_subset["mean_soh_change_per_cycle"]
#
#     slope, intercept = np.polyfit(x, y, 1)
#
#     x_line = np.linspace(x.min(), x.max(), 100)
#     y_line = slope * x_line + intercept
#
#     plt.plot(
#         x_line,
#         y_line
#     )
#
# plt.title("Depth of Discharge vs. SOH Degradation Rate by Climate")
# plt.xlabel("Mean Depth of Discharge (%)")
# plt.ylabel("Mean SOH Change per Cycle")
# plt.legend(title="Climate Zone")
#
# plt.tight_layout()
# plt.show()


# Step 9

# climate_order = [
#     "Equatorial",
#     "Temperate",
#     "Desert",
#     "Nordic"
# ]
#
# chemistry_order = [
#     "LFP",
#     "NCA",
#     "NMC"
# ]
#
# fig, ax = plt.subplots(figsize=(10, 6))
#
# x = np.arange(len(climate_order))
# width = 0.25
#
# for i, chemistry in enumerate(chemistry_order):
#
#     values = []
#
#     for climate in climate_order:
#         value = chemistry_climate_summary.loc[
#             (chemistry_climate_summary.index.get_level_values("climate_zone") == climate) &
#             (chemistry_climate_summary.index.get_level_values("chemistry") == chemistry),
#             "mean_degradation"
#         ].iloc[0]
#
#         values.append(value)
#
#     ax.bar(
#         x + (i - 1) * width,
#         values,
#         width,
#         label=chemistry
#     )
#
# ax.set_title("Mean SOH Degradation by Chemistry and Climate")
# ax.set_xlabel("Climate Zone")
# ax.set_ylabel("Mean SOH Change per Cycle")
# ax.set_xticks(x)
# ax.set_xticklabels(climate_order)
# ax.legend(title="Chemistry")
#
# plt.tight_layout()
# plt.show()


# Step 10

# profile_variables = [
#     "mean_dod",
#     "mean_charge_c_rate",
#     "mean_discharge_c_rate",
#     "mean_high_soc",
#     "mean_ambient_temp",
#     "mean_high_temp_hours"
# ]
#
# profile_labels = [
#     "DoD",
#     "Charge C-rate",
#     "Discharge C-rate",
#     "High-SOC Exposure",
#     "Ambient Temperature",
#     "High-Temp Hours"
# ]
#
# profile_data = climate_profile.groupby("climate_zone")[
#     profile_variables
# ].mean()
#
# # Standardize each variable across climates
# profile_z = (
#     profile_data - profile_data.mean()
# ) / profile_data.std()
#
# climate_order = [
#     "Equatorial",
#     "Temperate",
#     "Desert",
#     "Nordic"
# ]
#
# plt.figure(figsize=(11, 6))
#
# for climate in climate_order:
#     plt.plot(
#         profile_labels,
#         profile_z.loc[climate],
#         marker="o",
#         label=climate
#     )
#
# plt.axhline(0, linestyle="--")
#
# plt.title("Standardized Operating Profiles by Climate Zone")
# plt.xlabel("Operating Variable")
# plt.ylabel("Standardized Value (z-score)")
# plt.legend(title="Climate Zone")
#
# plt.xticks(rotation=20)
#
# plt.tight_layout()
# plt.show()

# EDA Visualization Phase — Complete
# We now have a compact set of visual evidence covering the major findings:
# 1. Climate → observed maximum cycle
# Nordic is substantially lower than Equatorial, Temperate, and Desert.
# 2. Climate → degradation rate
# Nordic is substantially more negative, meaning faster degradation, with greater variation.
# 3. DoD → degradation by climate
# DoD is negatively associated with degradation in every climate, but the Nordic relationship is substantially steeper.
# 4. Chemistry × climate
# The Nordic degradation pattern appears across LFP, NCA, and NMC, so it isn't simply a chemistry-composition effect.
# 5. Climate operating profile
# Nordic isn't characterized by unusually aggressive DoD/C-rate/high-SOC behavior. Its most distinctive measured characteristic is its cold environment and absence of high-temperature exposure.

