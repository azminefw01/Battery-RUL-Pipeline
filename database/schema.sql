CREATE DATABASE IF NOT EXISTS battery_rul_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_0900_ai_ci;

USE battery_rul_db;

CREATE TABLE battery_metadata (
    battery_id VARCHAR(20) NOT NULL,
    chemistry VARCHAR(20) NOT NULL,
    manufacturer VARCHAR(100) NOT NULL,
    climate_zone VARCHAR(30) NOT NULL,
    nominal_capacity_kwh DOUBLE NOT NULL,
    usage_strategy VARCHAR(30) NOT NULL,
    dataset_split VARCHAR(20) NOT NULL,

    PRIMARY KEY (battery_id)
);

CREATE TABLE battery_observations (
    battery_id VARCHAR(20) NOT NULL,
    timestamp DATETIME(6) NOT NULL,
    cycle_index INT UNSIGNED NOT NULL,

    battery_age_days DOUBLE,
    time_since_previous_cycle_hours DOUBLE,
    equivalent_full_cycles DOUBLE,

    soc_start_pct DOUBLE,
    soc_end_pct DOUBLE,
    depth_of_discharge_pct DOUBLE,
    high_soc_exposure_fraction DOUBLE,
    low_soc_exposure_fraction DOUBLE,

    charge_c_rate DOUBLE,
    discharge_c_rate DOUBLE,
    charge_current_a DOUBLE,
    discharge_current_a DOUBLE,
    charge_duration_min DOUBLE,
    discharge_duration_min DOUBLE,
    energy_discharged_kwh DOUBLE,

    ambient_temp_c DOUBLE,
    pack_temp_c DOUBLE,
    cumulative_high_temp_hours DOUBLE,
    cooling_active TINYINT(1),

    pack_voltage_mean_v DOUBLE,
    pack_voltage_charge_v DOUBLE,
    pack_voltage_discharge_v DOUBLE,

    state_of_health_pct DOUBLE,
    eol_reached TINYINT(1) NOT NULL,
    remaining_useful_cycles DOUBLE,
    remaining_useful_efc DOUBLE,
    degradation_status VARCHAR(30),
    internal_resistance_mOhm DOUBLE,

    PRIMARY KEY (battery_id, cycle_index),

    CONSTRAINT fk_observations_battery
        FOREIGN KEY (battery_id)
        REFERENCES battery_metadata (battery_id)
);


CREATE TABLE battery_processed_observations (
    -- Observation identifiers
    battery_id VARCHAR(20) NOT NULL,
    timestamp DATETIME(6) NOT NULL,
    cycle_index INT UNSIGNED NOT NULL,

    -- Original observation measurements
    battery_age_days DOUBLE,
    time_since_previous_cycle_hours DOUBLE,
    equivalent_full_cycles DOUBLE,
    soc_start_pct DOUBLE,
    soc_end_pct DOUBLE,
    depth_of_discharge_pct DOUBLE,
    high_soc_exposure_fraction DOUBLE,
    low_soc_exposure_fraction DOUBLE,
    charge_c_rate DOUBLE,
    discharge_c_rate DOUBLE,
    charge_current_a DOUBLE,
    discharge_current_a DOUBLE,
    charge_duration_min DOUBLE,
    discharge_duration_min DOUBLE,
    energy_discharged_kwh DOUBLE,
    ambient_temp_c DOUBLE,
    pack_temp_c DOUBLE,
    cumulative_high_temp_hours DOUBLE,
    cooling_active TINYINT(1),
    pack_voltage_mean_v DOUBLE,
    pack_voltage_charge_v DOUBLE,
    pack_voltage_discharge_v DOUBLE,
    state_of_health_pct DOUBLE,
    eol_reached TINYINT(1),
    remaining_useful_cycles DOUBLE,
    remaining_useful_efc DOUBLE,
    degradation_status VARCHAR(30),
    internal_resistance_mOhm DOUBLE,

    -- Merged battery metadata
    chemistry VARCHAR(20),
    manufacturer VARCHAR(100),
    climate_zone VARCHAR(30),
    nominal_capacity_kwh DOUBLE,
    usage_strategy VARCHAR(30),
    dataset_split VARCHAR(20),

    -- Engineered features
    max_cycle INT UNSIGNED,
    cycle_progress DOUBLE,
    initial_soh DOUBLE,
    soh_degradation DOUBLE,
    previous_soh DOUBLE,
    soh_change DOUBLE,
    cycle_gap DOUBLE,
    soh_change_per_cycle DOUBLE,
    soh_change_per_hour DOUBLE,
    efc_change DOUBLE,
    efc_change_per_cycle DOUBLE,
    average_discharge_power_kw DOUBLE,
    average_charge_power_kw DOUBLE,
    pack_temp_rise_c DOUBLE,
    discharge_utilization_pct DOUBLE,
    charge_time_fraction DOUBLE,

    PRIMARY KEY (battery_id, cycle_index),

    CONSTRAINT fk_processed_battery
        FOREIGN KEY (battery_id)
        REFERENCES battery_metadata (battery_id)
);