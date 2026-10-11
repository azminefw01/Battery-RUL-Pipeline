import unittest

from src.database import get_connection


class TestDatabaseConnection(unittest.TestCase):

    def test_connection_to_mysql(self):
        connection = get_connection()

        try:
            self.assertTrue(connection.is_connected())

            cursor = connection.cursor()
            cursor.execute("SELECT DATABASE(), VERSION()")
            database_name, mysql_version = cursor.fetchone()

            self.assertEqual(database_name, "battery_rul_db")

            print(f"Connected database: {database_name}")
            print(f"MySQL version: {mysql_version}")

            cursor.close()

        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()