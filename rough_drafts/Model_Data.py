import pandas as pd

from src.database import get_connection


def load_model_data():
    connection = get_connection()

    try:
        query = """
            SELECT *
            FROM vw_rul_model_data
            ORDER BY battery_id, cycle_index
        """

        model_data = pd.read_sql(query, connection)

    finally:
        connection.close()

    return model_data