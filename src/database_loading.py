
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