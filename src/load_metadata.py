from pathlib import Path

from src.database_loading import load_battery_metadata


PROJECT_ROOT = Path(__file__).resolve().parent.parent
metadata_path = PROJECT_ROOT / "datasets" / "battery_metadata.csv"

loaded_count = load_battery_metadata(metadata_path)

print(f"Metadata rows processed: {loaded_count}")