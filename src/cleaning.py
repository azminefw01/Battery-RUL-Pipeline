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


def clean_timestamp(battery_observations):
    battery_observations_clean = battery_observations.copy()

    battery_observations_clean["timestamp"] = pd.to_datetime(
        battery_observations_clean["timestamp"]
    )

    return battery_observations_clean

def merge_metadata(battery_observations, battery_metadata):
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

    battery_data = battery_observations.merge(
        metadata_for_join,
        on="battery_id",
        how="left",
        validate="many_to_one"
    )

    return battery_data