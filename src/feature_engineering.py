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


def add_soh_features(battery_data):
    battery_data = battery_data.copy()

    battery_data = battery_data.sort_values(
        ["battery_id", "cycle_index"]
    )

    battery_group = battery_data.groupby("battery_id")

    battery_data["initial_soh"] = (
        battery_group["state_of_health_pct"]
        .transform("first")
    )

    battery_data["soh_degradation"] = (
        battery_data["initial_soh"]
        - battery_data["state_of_health_pct"]
    )

    battery_data["previous_soh"] = (
        battery_group["state_of_health_pct"]
        .shift(1)
    )

    battery_data["soh_change"] = (
        battery_data["state_of_health_pct"]
        - battery_data["previous_soh"]
    )

    battery_data["cycle_gap"] = (
        battery_group["cycle_index"]
        .diff()
    )

    return battery_data


def add_degradation_rate_features(battery_data):
    battery_data = battery_data.copy()

    battery_data = battery_data.sort_values(
        ["battery_id", "cycle_index"]
    )

    battery_group = battery_data.groupby("battery_id")

    # Recalculate elapsed time from consecutive observation timestamps.
    previous_timestamp = battery_group["timestamp"].shift(1)

    battery_data["time_since_previous_cycle_hours"] = (
        battery_data["timestamp"] - previous_timestamp
    ).dt.total_seconds() / 3600

    # Calculate SOH degradation rates using the corrected intervals.
    battery_data["soh_change_per_cycle"] = (
        battery_data["soh_change"] / battery_data["cycle_gap"]
    )

    battery_data["soh_change_per_hour"] = (
        battery_data["soh_change"]
        / battery_data["time_since_previous_cycle_hours"]
    )

    return battery_data


def add_efc_features(battery_data):
    battery_data = battery_data.copy()

    battery_group = battery_data.groupby("battery_id")

    battery_data["efc_change"] = (
        battery_group["equivalent_full_cycles"]
        .diff()
    )

    battery_data["efc_change_per_cycle"] = (
        battery_data["efc_change"]
        / battery_data["cycle_gap"]
    )

    return battery_data


def add_power_features(battery_data):
    battery_data = battery_data.copy()

    discharge_duration_hours = (
        battery_data["discharge_duration_min"] / 60
    )

    battery_data["average_discharge_power_kw"] = (
        battery_data["energy_discharged_kwh"]
        / discharge_duration_hours
    )

    battery_data["average_charge_power_kw"] = (
        battery_data["pack_voltage_charge_v"]
        * battery_data["charge_current_a"]
        / 1000
    )

    return battery_data


def add_temperature_features(battery_data):
    battery_data = battery_data.copy()

    battery_data["pack_temp_rise_c"] = (
        battery_data["pack_temp_c"]
        - battery_data["ambient_temp_c"]
    )

    return battery_data


def add_utilization_features(battery_data):
    battery_data = battery_data.copy()

    battery_data["discharge_utilization_pct"] = (
        battery_data["energy_discharged_kwh"]
        / battery_data["nominal_capacity_kwh"]
        * 100
    )

    total_operation_time = (
        battery_data["charge_duration_min"]
        + battery_data["discharge_duration_min"]
    )

    battery_data["charge_time_fraction"] = (
        battery_data["charge_duration_min"]
        / total_operation_time
        * 100
    )

    return battery_data


def engineer_features(battery_data):
    battery_data = add_lifecycle_features(battery_data)
    battery_data = add_soh_features(battery_data)
    battery_data = add_degradation_rate_features(battery_data)
    battery_data = add_efc_features(battery_data)
    battery_data = add_power_features(battery_data)
    battery_data = add_temperature_features(battery_data)
    battery_data = add_utilization_features(battery_data)

    return battery_data