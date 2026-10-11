from pathlib import Path

from src.database_loading import load_battery_observations


PROJECT_ROOT = Path(__file__).resolve().parent.parent
observations_path = (
    PROJECT_ROOT / "datasets" / "battery_observations.csv"
)

loaded_count = load_battery_observations(observations_path)

print(f"Observation rows processed: {loaded_count}")