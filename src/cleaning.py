import pandas as pd


def clean_pack_temperature(battery_observations):
    battery_observations_clean = battery_observations.copy()

    battery_observations_clean = (
        battery_observations_clean
        .sort_values(["battery_id", "cycle_index"])
    )

    battery_observations_clean["pack_temp_c"] = (
        battery_observations_clean
        .groupby("battery_id")["pack_temp_c"]
        .transform(lambda x: x.interpolate())
    )

    return battery_observations_clean