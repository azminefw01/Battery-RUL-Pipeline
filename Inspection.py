import pandas as pd

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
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