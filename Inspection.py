import pandas as pd

# pd.set_option("display.max_rows", None)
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

#rul_grouped_by_battery_id = battery_observations.groupby("battery_id")["remaining_useful_cycles"].apply(lambda x: x.isna().mean() * 100)
# print(rul_grouped_by_battery_id)


battery_split = battery_metadata[
    ["battery_id", "dataset_split"]
]

# print(battery_split)

observations_with_split = battery_observations.merge(
    battery_split,
    on = "battery_id",
    how = "left"
)


# Remaining Useful Cycle

ruc_grouped_by_dataset_split_mean = observations_with_split.groupby("dataset_split")["remaining_useful_cycles"].apply(lambda x : x.isna().mean() * 100)
print(ruc_grouped_by_dataset_split_mean)

ruc_grouped_by_dataset_split_sum = observations_with_split.groupby("dataset_split")["remaining_useful_cycles"].apply(lambda x : x.isna().sum())
print(ruc_grouped_by_dataset_split_sum)


# Remaining Useful EFC

rue_grouped_by_dataset_split_mean = observations_with_split.groupby("dataset_split")["remaining_useful_efc"].apply(lambda x : x.isna().mean() * 100)
print(rue_grouped_by_dataset_split_mean)

rue_grouped_by_dataset_split_sum = observations_with_split.groupby("dataset_split")["remaining_useful_efc"].apply(lambda x : x.isna().sum())
print(rue_grouped_by_dataset_split_sum)

# The numbers match for both RUC and RUE


# Pack Temperature in Celsius

pack_temp_grouped_by_dataset_split_mean = observations_with_split.groupby("dataset_split")["pack_temp_c"].apply(lambda x : x.isna().mean() * 100)
print(pack_temp_grouped_by_dataset_split_mean)

pack_temp_grouped_by_dataset_split_sum = observations_with_split.groupby("dataset_split")["pack_temp_c"].apply(lambda x : x.isna().sum())
print(pack_temp_grouped_by_dataset_split_sum)