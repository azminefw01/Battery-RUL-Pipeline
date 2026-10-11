from pathlib import Path
import pandas as pd

project_root = Path(__file__).resolve().parent.parent

observations_path = (
    project_root / "datasets" / "battery_observations.csv"
)

observations = pd.read_csv(observations_path)

print("Raw observations:", len(observations))
print(
    "Raw missing pack temperatures:",
    observations["pack_temp_c"].isna().sum()
)