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