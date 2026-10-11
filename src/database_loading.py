import pandas as pd

from src.database import get_connection


def load_battery_metadata(metadata_path):
    metadata = pd.read_csv(metadata_path)

    expected_columns = [
        "battery_id",
        "chemistry",
        "manufacturer",
        "climate_zone",
        "nominal_capacity_kwh",
        "usage_strategy",
        "dataset_split",
    ]

    missing_columns = set(expected_columns) - set(metadata.columns)

    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing_columns)}"
        )

    if metadata["battery_id"].isna().any():
        raise ValueError("Battery metadata contains missing battery IDs.")

    if metadata["battery_id"].duplicated().any():
        raise ValueError("Battery metadata contains duplicate battery IDs.")

    metadata = metadata[expected_columns].copy()

    # Normalize split labels for consistency.
    metadata["dataset_split"] = metadata["dataset_split"].str.lower()

    records = list(metadata.itertuples(index=False, name=None))

    insert_sql = """
        INSERT INTO battery_metadata (
            battery_id,
            chemistry,
            manufacturer,
            climate_zone,
            nominal_capacity_kwh,
            usage_strategy,
            dataset_split
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE
            chemistry = VALUES(chemistry),
            manufacturer = VALUES(manufacturer),
            climate_zone = VALUES(climate_zone),
            nominal_capacity_kwh = VALUES(nominal_capacity_kwh),
            usage_strategy = VALUES(usage_strategy),
            dataset_split = VALUES(dataset_split)
    """

    connection = get_connection()

    try:
        cursor = connection.cursor()
        cursor.executemany(insert_sql, records)
        connection.commit()
        cursor.close()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    return len(metadata)


def load_battery_observations(observations_path, batch_size=1000):
    observations = pd.read_csv(observations_path)

    expected_columns = [
        "battery_id",
        "timestamp",
        "cycle_index",
        "battery_age_days",
        "time_since_previous_cycle_hours",
        "equivalent_full_cycles",
        "soc_start_pct",
        "soc_end_pct",
        "depth_of_discharge_pct",
        "high_soc_exposure_fraction",
        "low_soc_exposure_fraction",
        "charge_c_rate",
        "discharge_c_rate",
        "charge_current_a",
        "discharge_current_a",
        "charge_duration_min",
        "discharge_duration_min",
        "energy_discharged_kwh",
        "ambient_temp_c",
        "pack_temp_c",
        "cumulative_high_temp_hours",
        "cooling_active",
        "pack_voltage_mean_v",
        "pack_voltage_charge_v",
        "pack_voltage_discharge_v",
        "state_of_health_pct",
        "eol_reached",
        "remaining_useful_cycles",
        "remaining_useful_efc",
        "degradation_status",
        "internal_resistance_mOhm",
    ]

    missing_columns = set(expected_columns) - set(observations.columns)

    if missing_columns:
        raise ValueError(
            f"Missing observation columns: {sorted(missing_columns)}"
        )

    observations = observations[expected_columns].copy()

    if observations["battery_id"].isna().any():
        raise ValueError("Observations contain missing battery IDs.")

    if observations["cycle_index"].isna().any():
        raise ValueError("Observations contain missing cycle indices.")

    if observations.duplicated(["battery_id", "cycle_index"]).any():
        raise ValueError("Duplicate battery-cycle observations detected.")

    observations["timestamp"] = pd.to_datetime(
        observations["timestamp"],
        errors="raise",
    )

    if observations["timestamp"].isna().any():
        raise ValueError("Observations contain missing timestamps.")

    # MySQL DATETIME(6) stores microseconds, not nanoseconds.
    observations["timestamp"] = observations["timestamp"].dt.floor("us")

    # Convert pandas missing values to Python None, which the connector
    # sends to MySQL as SQL NULL.
    records = []
    for row in observations.itertuples(index=False, name=None):
        converted_row = []
        for value in row:
            if pd.isna(value):
                converted_row.append(None)
            elif isinstance(value, pd.Timestamp):
                converted_row.append(value.to_pydatetime())
            else:
                converted_row.append(value)
        records.append(tuple(converted_row))

    columns_sql = ", ".join(f"`{column}`" for column in expected_columns)
    placeholders = ", ".join(["%s"] * len(expected_columns))

    insert_sql = f"""
        INSERT INTO battery_observations ({columns_sql})
        VALUES ({placeholders})
        ON DUPLICATE KEY UPDATE
            timestamp = VALUES(timestamp),
            battery_age_days = VALUES(battery_age_days),
            time_since_previous_cycle_hours =
                VALUES(time_since_previous_cycle_hours),
            equivalent_full_cycles = VALUES(equivalent_full_cycles),
            soc_start_pct = VALUES(soc_start_pct),
            soc_end_pct = VALUES(soc_end_pct),
            depth_of_discharge_pct = VALUES(depth_of_discharge_pct),
            high_soc_exposure_fraction = VALUES(high_soc_exposure_fraction),
            low_soc_exposure_fraction = VALUES(low_soc_exposure_fraction),
            charge_c_rate = VALUES(charge_c_rate),
            discharge_c_rate = VALUES(discharge_c_rate),
            charge_current_a = VALUES(charge_current_a),
            discharge_current_a = VALUES(discharge_current_a),
            charge_duration_min = VALUES(charge_duration_min),
            discharge_duration_min = VALUES(discharge_duration_min),
            energy_discharged_kwh = VALUES(energy_discharged_kwh),
            ambient_temp_c = VALUES(ambient_temp_c),
            pack_temp_c = VALUES(pack_temp_c),
            cumulative_high_temp_hours = VALUES(cumulative_high_temp_hours),
            cooling_active = VALUES(cooling_active),
            pack_voltage_mean_v = VALUES(pack_voltage_mean_v),
            pack_voltage_charge_v = VALUES(pack_voltage_charge_v),
            pack_voltage_discharge_v = VALUES(pack_voltage_discharge_v),
            state_of_health_pct = VALUES(state_of_health_pct),
            eol_reached = VALUES(eol_reached),
            remaining_useful_cycles = VALUES(remaining_useful_cycles),
            remaining_useful_efc = VALUES(remaining_useful_efc),
            degradation_status = VALUES(degradation_status),
            internal_resistance_mOhm = VALUES(internal_resistance_mOhm)
    """

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    connection = get_connection()

    try:
        cursor = connection.cursor()

        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            cursor.executemany(insert_sql, batch)

        connection.commit()
        cursor.close()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    return len(records)


def load_battery_processed_data(battery_data, batch_size=1000):
    expected_columns = [
        "battery_id",
        "timestamp",
        "cycle_index",
        "battery_age_days",
        "time_since_previous_cycle_hours",
        "equivalent_full_cycles",
        "soc_start_pct",
        "soc_end_pct",
        "depth_of_discharge_pct",
        "high_soc_exposure_fraction",
        "low_soc_exposure_fraction",
        "charge_c_rate",
        "discharge_c_rate",
        "charge_current_a",
        "discharge_current_a",
        "charge_duration_min",
        "discharge_duration_min",
        "energy_discharged_kwh",
        "ambient_temp_c",
        "pack_temp_c",
        "cumulative_high_temp_hours",
        "cooling_active",
        "pack_voltage_mean_v",
        "pack_voltage_charge_v",
        "pack_voltage_discharge_v",
        "state_of_health_pct",
        "eol_reached",
        "remaining_useful_cycles",
        "remaining_useful_efc",
        "degradation_status",
        "internal_resistance_mOhm",
        "chemistry",
        "manufacturer",
        "climate_zone",
        "nominal_capacity_kwh",
        "usage_strategy",
        "dataset_split",
        "max_cycle",
        "cycle_progress",
        "initial_soh",
        "soh_degradation",
        "previous_soh",
        "soh_change",
        "cycle_gap",
        "soh_change_per_cycle",
        "soh_change_per_hour",
        "efc_change",
        "efc_change_per_cycle",
        "average_discharge_power_kw",
        "average_charge_power_kw",
        "pack_temp_rise_c",
        "discharge_utilization_pct",
        "charge_time_fraction",
    ]

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    missing_columns = set(expected_columns) - set(battery_data.columns)
    if missing_columns:
        raise ValueError(
            f"Missing processed-data columns: {sorted(missing_columns)}"
        )

    data = battery_data[expected_columns].copy()

    if data[["battery_id", "timestamp", "cycle_index"]].isna().any().any():
        raise ValueError(
            "Processed data contains missing identifiers or timestamps."
        )

    if data.duplicated(["battery_id", "cycle_index"]).any():
        raise ValueError(
            "Duplicate battery-cycle keys found in processed data."
        )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], errors="raise"
    ).dt.floor("us")

    records = []
    for row in data.itertuples(index=False, name=None):
        converted_row = []
        for value in row:
            if pd.isna(value):
                converted_row.append(None)
            elif isinstance(value, pd.Timestamp):
                converted_row.append(value.to_pydatetime())
            else:
                converted_row.append(value)
        records.append(tuple(converted_row))

    columns_sql = ", ".join(f"`{column}`" for column in expected_columns)
    placeholders = ", ".join(["%s"] * len(expected_columns))

    update_columns = [
        column
        for column in expected_columns
        if column not in ("battery_id", "cycle_index")
    ]

    update_sql = ",\n        ".join(
        f"`{column}` = VALUES(`{column}`)"
        for column in update_columns
    )

    insert_sql = f"""
        INSERT INTO battery_processed_observations ({columns_sql})
        VALUES ({placeholders})
        ON DUPLICATE KEY UPDATE
        {update_sql}
    """

    connection = get_connection()

    try:
        cursor = connection.cursor()

        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            cursor.executemany(insert_sql, batch)

        connection.commit()
        cursor.close()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    return len(records)