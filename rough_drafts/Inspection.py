import pandas as pd

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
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
# READING THE DATASETS
# ===========================================================================

# print(battery_metadata)
# print(battery_observations)
# print(test_batteries)
# print(train_batteries)
# print(validation_batteries)




# ===========================================================================
# IDENTIFYING COLUMNS
# ===========================================================================

# metadata (7 columns)
# observation (31 columns)
# test (1 column)            --------
# train (1 column)                  | - "battery_id"
# validation (1 column)      --------




# ===========================================================================
# INFORMATION
# ===========================================================================

# Shape
# print(f"metadata shape: {battery_metadata.shape}")                   # (200, 7)
# print(f"observations shape: {battery_observations.shape}")           # (172779, 31)
# print(f"test_batteries shape: {test_batteries.shape}")               # (30, 1)
# print(f"train_batteries shape: {train_batteries.shape}")             # (140, 1)
# print(f"validation_batteries shape: {validation_batteries.shape}")   # (30, 1)

# DTypes
# print(battery_metadata.dtypes)
# print(battery_observations.dtypes)
# Note: battery_id is in String format in all the datasets

# Description
# print(battery_metadata.describe())
# print(battery_observations.describe())
# print(test_batteries.describe())
# print(train_batteries.describe())
# print(validation_batteries.describe())

# Info
# print(battery_metadata.info())
# print(battery_observations.info())
# print(test_batteries.info())
# print(train_batteries.info())
# print(validation_batteries.info())




# ===========================================================================
# CHECKING FOR NULLS
# ===========================================================================

# Metadata
# print(battery_metadata.isna())
# print(battery_metadata.isna().sum())
# print(battery_metadata.isna().mean() * 100)

# Observation
# print(battery_observations.isna())
# print(battery_observations.isna().sum())
# print(battery_observations.isna().mean() * 100)




# ===========================================================================
# INVESTIGATION
# ===========================================================================

# rul_grouped_by_battery_id = battery_observations.groupby("battery_id")["remaining_useful_cycles"].apply(lambda x: x.isna().mean() * 100)
# print(rul_grouped_by_battery_id)


battery_split = battery_metadata[
    ["battery_id", "dataset_split"]
]

# print(battery_split)

observations_with_split = battery_observations.merge(
    battery_split,
    on="battery_id",
    how="left"
)

# Remaining Useful Cycle
#
# ruc_grouped_by_dataset_split_mean = observations_with_split.groupby("dataset_split")["remaining_useful_cycles"].apply(lambda x : x.isna().mean() * 100)
# # print(ruc_grouped_by_dataset_split_mean)
#
# ruc_grouped_by_dataset_split_sum = observations_with_split.groupby("dataset_split")["remaining_useful_cycles"].apply(lambda x : x.isna().sum())
# # print(ruc_grouped_by_dataset_split_sum)
#
#
# # Remaining Useful EFC
#
# rue_grouped_by_dataset_split_mean = observations_with_split.groupby("dataset_split")["remaining_useful_efc"].apply(lambda x : x.isna().mean() * 100)
# # print(rue_grouped_by_dataset_split_mean)
#
# rue_grouped_by_dataset_split_sum = observations_with_split.groupby("dataset_split")["remaining_useful_efc"].apply(lambda x : x.isna().sum())
# # print(rue_grouped_by_dataset_split_sum)
#
# # The numbers match for both RUC and RUE
#
#
# # Pack Temperature in Celsius
#
# pack_temp_grouped_by_dataset_split_mean = observations_with_split.groupby("dataset_split")["pack_temp_c"].apply(lambda x : x.isna().mean() * 100)
# # print(pack_temp_grouped_by_dataset_split_mean)
#
# pack_temp_grouped_by_dataset_split_sum = observations_with_split.groupby("dataset_split")["pack_temp_c"].apply(lambda x : x.isna().sum())
# # print(pack_temp_grouped_by_dataset_split_sum)


# Further Inspection - Summaries

# ruc_summary = observations_with_split.groupby(["dataset_split", "battery_id"])["remaining_useful_cycles"].apply(lambda x : x.isna().mean() * 100)
ruc_summary = (
    observations_with_split.groupby(["dataset_split", "battery_id"])
    .agg(
        total=("remaining_useful_cycles", "size"),
        missing=("remaining_useful_cycles", lambda x: x.isna().sum()),
        percentage_of_missing_ruc=("remaining_useful_cycles", lambda x: x.isna().mean() * 100)
    )
)

# ruc_summary["Percentage_of_missing_ruc"] = ((ruc_summary["missing"] / ruc_summary["total"]) * 100)

# print(ruc_summary)

rue_summary = (
    observations_with_split.groupby(["dataset_split", "battery_id"])
    .agg(
        total=("remaining_useful_cycles", "size"),
        missing=("remaining_useful_cycles", lambda x: x.isna().sum()),
        percentage_of_missing_rue=("remaining_useful_cycles", lambda x: x.isna().mean() * 100)
    )
)

# print (rue_summary)

# print(
#     observations_with_split
#     .groupby(["battery_id"])["remaining_useful_cycles"]
#     .apply(lambda x: x.isna().any())
#     .value_counts()
# )
# False    171
# True      29
# So the 43,256 missing RUL observations aren't spread across all 200 batteries. They're concentrated in 29 batteries.




# ===========================================================================
# CHECKING FOR DUPLICATES AND UNIQUE VALUES
# ===========================================================================

# print(battery_metadata.duplicated().sum())         # 0
# print(battery_observations.duplicated().sum())     # 0

# print(battery_metadata["battery_id"].nunique())         # 200
# print(battery_observations["battery_id"].nunique())     # 200
# print(train_batteries.nunique())                          # 140
# print(validation_batteries.nunique())                     # 30
# print(test_batteries.nunique())                           # 30

# print(set(battery_metadata["battery_id"]) - set(battery_observations["battery_id"]))      # set()
# print(set(battery_observations["battery_id"]) - set(battery_metadata["battery_id"]))      # set()

# train_ids = set(train_batteries["battery_id"])
# validation_ids = set(validation_batteries["battery_id"])
# test_ids = set(test_batteries["battery_id"])
#
# print("Train ∩ Validation:", train_ids & validation_ids)            # set()
# print("Train ∩ Test:", train_ids & test_ids)                        # set()
# print("Validation ∩ Test:", validation_ids & test_ids)              # set()

# print(battery_metadata["dataset_split"].value_counts())       # (140, 30, 30) - Matches (Train, Validation, Test)

# Initial data profiling confirmed no duplicate records, complete battery-ID coverage across metadata and observations, and mutually exclusive train/validation/test battery partitions




# ===========================================================================
# INVESTIGATION
# ===========================================================================

batteries_with_missing_rul = (
    observations_with_split.groupby(["battery_id"])
    ["remaining_useful_cycles"]
    .apply(lambda x: x.isna().any())
)

batteries_with_missing_rul = batteries_with_missing_rul[batteries_with_missing_rul].index

# print(batteries_with_missing_rul)
#
# missing_rul_metadata = battery_metadata[battery_metadata["battery_id"].isin(batteries_with_missing_rul)]
#
# print(missing_rul_metadata)
#
#
# missing_rul_summary = (
#     observations_with_split[
#         observations_with_split["battery_id"].isin(batteries_with_missing_rul)
#     ]
#     .groupby("battery_id")
#     ["remaining_useful_cycles"]
#     .agg(
#         total="size",
#         missing=lambda x: x.isna().sum(),
#         pct_missing=lambda x: x.isna().mean() * 100
#     )
# )
#
# print(missing_rul_summary)

# All 29 Battery IDs have 100% missing values


# Further Investigation

battery_split_strategy = battery_metadata[["battery_id", "dataset_split", "usage_strategy"]]
observations_with_split_strategy = battery_observations.merge(
    battery_split_strategy,
    on="battery_id",
    how="left"
)

#print(battery_metadata.groupby("usage_strategy")["battery_id"].nunique())

# print(
#     battery_metadata[battery_metadata["usage_strategy"] == "Conservative"]
#     ["battery_id"].agg(
#         total="size",
#         present=lambda x: (~x.isin(batteries_with_missing_rul)).sum(),
#         missing=lambda x: x.isin(batteries_with_missing_rul).sum()
#     )
# )
#
# rul_availability_by_strategy = (
#     observations_with_split_strategy.groupby(["dataset_split", "usage_strategy", "battery_id"])
#     ["remaining_useful_cycles"]
#     .apply(lambda x: x.notna().all())
# )
#
# print(rul_availability_by_strategy)
#
# battery_rul_status = (
#     observations_with_split_strategy.groupby(["dataset_split", "usage_strategy", "battery_id"])
#     ["remaining_useful_cycles"]
#     .agg(
#         total_observations="size",
#         missing_rul=lambda x: x.isna().sum(),
#         rul_availability=lambda x: x.isna().sum() == 0
#     )
# )
#
# print(battery_rul_status)

# observations_per_battery = battery_observations.groupby("battery_id").size()
# print(observations_per_battery)
# print(observations_per_battery.describe())

# For teh 29 battery_ids, the observation counts are all extremely close to 1,500.
# Is ~1,500 observations actually the dataset's maximum observation horizon?


# Investigating Cycles

# print(battery_observations["cycle_index"].describe())
#
# print(
#     battery_observations.groupby(["battery_id"])
#     ["cycle_index"]
#     .agg(
#         ["min", "max", "count"]
#     )
# )

# The batteries with completely missing RUL appear to be batteries whose recorded lifecycle reaches the dataset's 1500-cycle boundary.

battery_summary = (
    observations_with_split_strategy.groupby("battery_id")
    .agg(
        max_cycle=("cycle_index", "max"),
        first_usage_strategy=("usage_strategy", "first"),
        missing_rul=("remaining_useful_cycles", lambda x: x.isna().all())
    )
)

# print(battery_summary["first_usage_strategy"].value_counts())
#
# print(
#     battery_summary.groupby("first_usage_strategy")
#     ["max_cycle"]
#     .agg(["min", "max", "count"])
# )
#
# print(
#     battery_summary.groupby("first_usage_strategy")
#     ["missing_rul"]
#     .sum()
# )
#
# print(
#     battery_summary[battery_summary["first_usage_strategy"] == "Conservative"].sort_values("max_cycle")
# )

# The 49 Conservative batteries split perfectly:
# 20 Conservative batteries → max_cycle < 1500 → RUL present
# 29 Conservative batteries → max_cycle = 1500 → RUL completely missing
#
# Conservative battery
#         │
#         ├── reaches < 1500 cycles
#         │       └── RUL available
#         │
#         └── reaches 1500 cycles
#                 └── RUL unavailable




# ===========================================================================
# FURTHER INVESTIGATION
# ===========================================================================

cycle_check = (
    battery_observations.groupby("battery_id")
    ["cycle_index"]
    .agg(
        max="max",
        min="min",
        total="count",
        unique="nunique",
        missing=lambda x: x.max() - x.min() + 1 - x.nunique()
    )
)

# print(cycle_check.sort_values("missing"))

# for battery_id in battery_observations["battery_id"].unique():
#
#     cycles = set(
#         battery_observations.loc[
#             battery_observations["battery_id"] == battery_id,
#             "cycle_index"
#         ]
#     )
#
#     expected_cycles = set(
#         range(min(cycles), max(cycles) + 1)
#     )
#
#     missing_cycles = sorted(expected_cycles - cycles)
#
#     print(battery_id, missing_cycles)

# numeric_ranges = battery_observations.describe().T[["min", "max"]]
#
# print(numeric_ranges)




# ===========================================================================
# FURTHER INVESTIGATION - CROSSTAB EXAMINATION
# ===========================================================================

# print(battery_observations["eol_reached"].value_counts())
# print()
# print(battery_observations["degradation_status"].value_counts())
#
# print()
#
# eol_rul_check = pd.crosstab(
#     battery_observations["eol_reached"],
#     battery_observations["remaining_useful_cycles"],
# )
# print(eol_rul_check)

# eol_rul_check = (
#     battery_observations.groupby("eol_reached")["remaining_useful_cycles"]
#     .agg(["count", "max", "min", "mean"])
# )
# print(eol_rul_check)
#
# print()
#
# eol_soh_check = (
#     battery_observations.groupby("eol_reached")["state_of_health_pct"]
#     .agg(["count", "max", "min", "mean"])
# )
# print(eol_soh_check)
#
# print()
#
# print(
#     pd.crosstab(
#         battery_observations["eol_reached"],
#         battery_observations["degradation_status"],
#     )
# )

# That's exactly the same split as before (129523, 43256).
# So we can test the relationship directly:
# eol_reached = True → RUL exists
# eol_reached = False → RUL is missing


# battery_example = (
#     battery_observations[
#         battery_observations["battery_id"] == "BAT-00001"
#     ][
#         ["cycle_index", "remaining_useful_cycles", "state_of_health_pct",
#          "eol_reached", "degradation_status"]
#     ]
#     .sort_values("cycle_index")
# )
#
# print(battery_example.head(50))
# print()
# print(battery_example.tail(50))

# So we have a pretty coherent lifecycle:
# Cycle increases → RUL decreases → SOH decreases → degradation becomes more severe → eventually RUL = 0 / Critical.


# battery_observations["calculated_rul"] = (
#     battery_observations.groupby("battery_id")["cycle_index"]
#     .transform("max")
#     - battery_observations["cycle_index"]
# )
#
# rul_check = (
#     battery_observations["remaining_useful_cycles"]
#     == battery_observations["calculated_rul"]
# )
#
# print(rul_check.value_counts())
#
# print()
#
# print(
#     battery_observations[
#         battery_observations["remaining_useful_cycles"].notna()
#     ][
#         ["remaining_useful_cycles", "calculated_rul"]
#     ]
#     .assign(
#         difference=lambda df:
#         df["remaining_useful_cycles"] - df["calculated_rul"]
#     )["difference"]
#     .value_counts()
# )
#
# battery_observations.drop(columns="calculated_rul", inplace=True)


# soc_check = battery_observations[
#     [
#         "soc_start_pct",
#         "soc_end_pct",
#         "depth_of_discharge_pct"
#     ]
# ].copy()
#
# soc_check["calculated_dod"] = (
#     soc_check["soc_start_pct"] -
#     soc_check["soc_end_pct"]
# )
#
# soc_check["dod_difference"] = (
#     soc_check["depth_of_discharge_pct"] -
#     soc_check["calculated_dod"]
# )
#
# print(soc_check["dod_difference"].describe())

# reported DoD−(SOCstart−SOCend)

# del soc_check


# print(
#     battery_observations[
#         [
#             "charge_c_rate",
#             "charge_current_a",
#             "discharge_c_rate",
#             "discharge_current_a"
#         ]
#     ].corr()
# )

# Current ≈ C-rate × Battery Capacity

# Charge C-rate and charge current: very strong positive relationship.
# Discharge C-rate and discharge current: very strong positive relationship.
# Charge and discharge variables themselves are only moderately related, which is perfectly reasonable because charging and discharging are separate operating behaviors.


# capacity_check = battery_observations.merge(
#     battery_metadata[["battery_id", "nominal_capacity_kwh"]],
#     on="battery_id",
#     how="left"
# )

# print(
#     capacity_check[
#         [
#             "battery_id",
#             "nominal_capacity_kwh",
#             "charge_c_rate",
#             "charge_current_a",
#             "discharge_c_rate",
#             "discharge_current_a"
#         ]
#     ].head(50)
# )

# C-rate ≈ Current / Capacity

# estimated_charge_current = (
#     capacity_check["nominal_capacity_kwh"] * 1000
#     / capacity_check["pack_voltage_mean_v"]
#     * capacity_check["charge_c_rate"]
# )
#
# capacity_check["calculated_charge_current_a"] = (
#     capacity_check["nominal_capacity_kwh"] * 1000
#     / capacity_check["pack_voltage_charge_v"]
#     * capacity_check["charge_c_rate"]
# )
#
# capacity_check["charge_current_difference"] = (
#     capacity_check["charge_current_a"]
#     - capacity_check["calculated_charge_current_a"]
# )
#
# print(
#     capacity_check["charge_current_difference"].describe()
# )
#
# print()
#
# capacity_check["charge_current_relative_error_pct"] = (
#     capacity_check["charge_current_difference"].abs()
#     / capacity_check["charge_current_a"]
#     * 100
# )
#
# print(
#     capacity_check["charge_current_relative_error_pct"].describe()
# )
#
# del capacity_check

# Not enough information to make an assessment yet


# voltage_check = battery_observations[
#     [
#         "pack_voltage_mean_v",
#         "pack_voltage_charge_v",
#         "pack_voltage_discharge_v"
#     ]
# ].copy()
#
# print(voltage_check.corr())

# Mean ↔ Charge: 0.9906
# Mean ↔ Discharge: 0.9906
# Charge ↔ Discharge: 0.9624
# Very close to each other in values

# voltage_check["mean_above_discharge"] = (
#     voltage_check["pack_voltage_mean_v"]
#     >= voltage_check["pack_voltage_discharge_v"]
# )
#
# voltage_check["mean_below_charge"] = (
#     voltage_check["pack_voltage_mean_v"]
#     <= voltage_check["pack_voltage_charge_v"]
# )
#
# print()
#
# print(
#     voltage_check[
#         ["mean_above_discharge", "mean_below_charge"]
#     ].value_counts()
# )

# Vdischarge ≤ Vmean ≤ Vcharge
#The three pack-voltage measurements are highly correlated and maintain a consistent ordering across all observations. No obvious voltage relationship violations were detected.

# del voltage_check


# energy_check = battery_observations[
#     [
#         "energy_discharged_kwh",
#         "discharge_current_a",
#         "discharge_duration_min",
#         "pack_voltage_discharge_v"
#     ]
# ].copy()
#
# energy_check["calculated_energy_kwh"] = (
#     energy_check["pack_voltage_discharge_v"]
#     * energy_check["discharge_current_a"]
#     * energy_check["discharge_duration_min"]
#     / 60
#     / 1000
# )
#
# energy_check["energy_difference_kwh"] = (
#     energy_check["energy_discharged_kwh"]
#     - energy_check["calculated_energy_kwh"]
# )
#
# print(
#     energy_check["energy_difference_kwh"].describe()
# )
#
# print()
#
# energy_check["energy_relative_error_pct"] = (
#     energy_check["energy_difference_kwh"].abs()
#     / energy_check["energy_discharged_kwh"]
#     * 100
# )
#
# print(
#     energy_check["energy_relative_error_pct"].describe()
# )
#
# del energy_check

# thermal_check = battery_observations[
#     [
#         "ambient_temp_c",
#         "pack_temp_c"
#     ]
# ].copy()
#
# print(
#     thermal_check.corr()
# )
#
# thermal_check["pack_ambient_difference_c"] = (
#     thermal_check["pack_temp_c"]
#     - thermal_check["ambient_temp_c"]
# )

# ambient_temp_c and pack_temp_c have a correlation of 0.999172 — almost perfectly positive.

# print()
#
# print(
#     thermal_check["pack_ambient_difference_c"].describe()
# )
#
# del thermal_check
#
# print()
#
# print(
#     battery_observations[
#         [
#             "pack_temp_c",
#             "cumulative_high_temp_hours"
#         ]
#     ].corr()
# )
#
# # The correlation is only 0.241, which is a weak positive relationship.
#
# print()
#
# thermal_check = battery_observations[
#     [
#         "battery_id",
#         "cycle_index",
#         "cumulative_high_temp_hours"
#     ]
# ].sort_values(
#     ["battery_id", "cycle_index"]
# ).copy()
#
# thermal_check["exposure_change"] = (
#     thermal_check
#     .groupby("battery_id")["cumulative_high_temp_hours"]
#     .diff()
# )
#
# print(
#     thermal_check["exposure_change"].describe()
# )
#
# print()
#
# print(
#     battery_observations.groupby("cooling_active")["pack_temp_c"]
#     .agg(["count", "mean", "min", "max"])
# )


# print(
#     battery_observations[
#         ["cycle_index", "state_of_health_pct"]
#     ].corr()
# )
#
# print()
#
# battery_00001 = battery_observations[
#     battery_observations["battery_id"] == "BAT-00001"
# ]
#
# print(
#     battery_00001[
#         ["cycle_index", "state_of_health_pct"]
#     ].corr()
# )


# battery_soh_correlation = (
#     battery_observations
#     .groupby("battery_id")
#     .apply(
#         lambda df: df["cycle_index"]
#         .corr(df["state_of_health_pct"])
#     )
# )
#
# print(battery_soh_correlation.describe())
#
# print()
#
# print(
#     battery_soh_correlation
#     .sort_values(ascending=False)
#     .head()
# )

# battery_00170 = battery_observations[
#     battery_observations["battery_id"] == "BAT-00170"
# ]
#
# print(
#     battery_00170[
#         ["cycle_index", "state_of_health_pct"]
#     ].describe()
# )
#
# print()
#
# print(
#     battery_00170[
#         [
#             "cycle_index",
#             "state_of_health_pct",
#             "degradation_status",
#             "eol_reached",
#             "remaining_useful_cycles"
#         ]
#     ].head(15)
# )
#
# print()
#
# print(
#     battery_00170[
#         [
#             "cycle_index",
#             "state_of_health_pct",
#             "degradation_status",
#             "eol_reached",
#             "remaining_useful_cycles"
#         ]
#     ].tail(15)
# )


# print(
#     battery_observations
#     .groupby("degradation_status")["state_of_health_pct"]
#     .agg(["count", "min", "mean", "median", "max"])
# )
#
# print()
#
# expected_status = pd.cut(
#     battery_observations["state_of_health_pct"],
#     bins=[-float("inf"), 70, 80, 90, float("inf")],
#     labels=["Critical", "Severe", "Moderate", "Normal"],
#     right=False
# )
#
# print(
#     (
#         expected_status
#         == battery_observations["degradation_status"]
#     ).value_counts()
# )

# Exact match across all 172,779 rows

# print(
#     battery_summary
#     .groupby("first_usage_strategy")["max_cycle"]
#     .agg(["count", "min", "mean", "median", "max"])
# )
#
# print()
#
# print(
#     observations_with_split_strategy
#     .groupby("usage_strategy")["state_of_health_pct"]
#     .agg(["count", "mean", "median", "min", "max"])
# )




# ===========================================================================
# FURTHER INVESTIGATION - TIMESTAMP EXAMINATION
# ===========================================================================

# print(battery_observations["timestamp"].head(20))
# print()
# print(battery_observations["timestamp"].tail(20))
#
# print()
#
# parsed_timestamps = pd.to_datetime(
#     battery_observations["timestamp"],
#     errors="coerce"
# )
#
# print(parsed_timestamps.isna().sum())

# timestamp_check = battery_observations.copy()
#
# timestamp_check["parsed_timestamp"] = pd.to_datetime(
#     timestamp_check["timestamp"]
# )
#
# timestamp_check = timestamp_check.sort_values(
#     ["battery_id", "cycle_index"]
# )
#
# timestamp_check["time_difference"] = (
#     timestamp_check
#     .groupby("battery_id")["parsed_timestamp"]
#     .diff()
# )
#
# print(timestamp_check["time_difference"].describe())
#
# print()
#
# timestamp_check["calculated_hours"] = (
#     timestamp_check["time_difference"].dt.total_seconds() / 3600
# )
#
# timestamp_check["hours_difference"] = (
#     timestamp_check["calculated_hours"]
#     - timestamp_check["time_since_previous_cycle_hours"]
# )
#
# print(timestamp_check["hours_difference"].describe())
#
# print()
#
# print(
#     timestamp_check["hours_difference"]
#     .abs()
#     .gt(1)
#     .sum()
# )
#
# print(
#     timestamp_check["hours_difference"]
#     .abs()
#     .gt(5)
#     .sum()
# )
#
# print(
#     timestamp_check["hours_difference"]
#     .abs()
#     .gt(24)
#     .sum()
# )
#
# print()
#
# print(
#     timestamp_check[
#         timestamp_check["hours_difference"].abs() > 24
#     ][[
#         "battery_id",
#         "cycle_index",
#         "timestamp",
#         "time_difference",
#         "time_since_previous_cycle_hours",
#         "hours_difference"
#     ]]
#     .sort_values("hours_difference", key=lambda x: x.abs(), ascending=False)
#     .head(20)
# )
#
# print()
#
# print(
#     timestamp_check[
#         (timestamp_check["battery_id"] == "BAT-00176") &
#         (timestamp_check["cycle_index"].between(1295, 1302))
#     ][[
#         "cycle_index",
#         "timestamp",
#         "time_difference",
#         "time_since_previous_cycle_hours"
#     ]]
# )
#
# print()
#
# timestamp_check["cycle_gap"] = (
#     timestamp_check
#     .groupby("battery_id")["cycle_index"]
#     .diff()
# )
#
# print(
#     timestamp_check[
#         timestamp_check["hours_difference"].abs() > 24
#     ][[
#         "battery_id",
#         "cycle_index",
#         "cycle_gap",
#         "hours_difference"
#     ]]["cycle_gap"].value_counts()
# )
#
# print()
#
# print(
#     timestamp_check[
#         (timestamp_check["hours_difference"].abs() > 5) &
#         (timestamp_check["hours_difference"].abs() <= 24)
#     ][[
#         "battery_id",
#         "cycle_index",
#         "cycle_gap",
#         "hours_difference"
#     ]]["cycle_gap"].value_counts()
# )

# Every single timestamp discrepancy greater than 5 hours occurs when one or more cycle observations are missing.

# del timestamp_check