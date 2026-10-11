import pandas as pd

from rough_drafts.Cleaning import battery_data
from src.ingestion import (load_datasets)
from src.feature_engineering import add_degradation_rate_features

# Use a copy so the original data remains unchanged.
check_data = battery_data.copy()

check_data["timestamp"] = pd.to_datetime(check_data["timestamp"])
check_data = check_data.sort_values(["battery_id", "cycle_index"])

previous_timestamp = (
    check_data.groupby("battery_id")["timestamp"].shift(1)
)

check_data["expected_hours"] = (
    check_data["timestamp"] - previous_timestamp
).dt.total_seconds() / 3600

# Recalculate the feature using the updated function.
check_data = add_degradation_rate_features(check_data)

# Compare the function output with the independently calculated value.
valid_rows = check_data["expected_hours"].notna()

check_data["interval_difference"] = (
    check_data["time_since_previous_cycle_hours"]
    - check_data["expected_hours"]
)

print("Non-first observations:", int(valid_rows.sum()))
print(
    "Mismatches over 0.000001 hours:",
    int(
        (
            check_data.loc[valid_rows, "interval_difference"].abs()
            > 0.000001
        ).sum()
    ),
)
print(
    "Missing corrected intervals:",
    int(check_data.loc[valid_rows, "time_since_previous_cycle_hours"].isna().sum()),
)
print(
    "Non-positive corrected intervals:",
    int(
        (
            check_data.loc[valid_rows, "time_since_previous_cycle_hours"]
            <= 0
        ).sum()
    ),
)

import numpy as np

valid_rows = (
    check_data["soh_change"].notna()
    & check_data["time_since_previous_cycle_hours"].notna()
)

expected_rate = (
    check_data.loc[valid_rows, "soh_change"]
    / check_data.loc[valid_rows, "time_since_previous_cycle_hours"]
)

actual_rate = check_data.loc[valid_rows, "soh_change_per_hour"]

print(
    "Rate mismatches:",
    int(
        ~np.isclose(
            actual_rate.to_numpy(),
            expected_rate.to_numpy(),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        ).all()
    ),
)

print(
    "Infinite rates:",
    int(np.isinf(check_data["soh_change_per_hour"]).sum()),
)

print(
    "Missing rates:",
    int(check_data["soh_change_per_hour"].isna().sum()),
)