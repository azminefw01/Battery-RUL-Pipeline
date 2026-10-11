from pathlib import Path

from main import process_battery_data
from src.database_loading import load_battery_processed_data


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "datasets"


def main():
    battery_data = process_battery_data(DATA_DIR)

    loaded_count = load_battery_processed_data(battery_data)

    print(f"Processed observation rows loaded: {loaded_count}")


if __name__ == "__main__":
    main()