import pandas as pd

from sqlalchemy import create_engine, URL

from src.database import PROJECT_ROOT
import os
from dotenv import load_dotenv


load_dotenv(PROJECT_ROOT / ".env")


def load_model_data():
    connection_url = URL.create(
        drivername="mysql+mysqlconnector",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "3306")),
        database=os.getenv("DB_NAME"),
    )

    engine = create_engine(connection_url)

    try:
        query = """
            SELECT *
            FROM vw_rul_model_data
            ORDER BY battery_id, cycle_index
        """

        with engine.connect() as connection:
            model_data = pd.read_sql(query, connection)

    finally:
        engine.dispose()

    return model_data

def prepare_model_data(model_data):
    target_column = "remaining_useful_cycles"

    excluded_columns = [
        "battery_id",
        "timestamp",
        "dataset_split",
        target_column,
    ]

    X = model_data.drop(columns=excluded_columns)
    y = model_data[target_column]
    dataset_split = model_data["dataset_split"]
    battery_id = model_data["battery_id"]

    return X, y, dataset_split, battery_id