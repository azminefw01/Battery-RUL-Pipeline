import pandas as pd


def add_lifecycle_features(battery_data):
    battery_data = battery_data.copy()

    battery_data["max_cycle"] = (
        battery_data
        .groupby("battery_id")["cycle_index"]
        .transform("max")
    )

    battery_data["cycle_progress"] = (
        battery_data["cycle_index"]
        / battery_data["max_cycle"]
    )

    return battery_data


def engineer_features(battery_data):
    battery_data = add_lifecycle_features(battery_data)

    return battery_data