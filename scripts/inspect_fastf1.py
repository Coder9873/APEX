
from pathlib import Path

import fastf1


# 1. Identify the APEX project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# 2. Configure FastF1 cache
CACHE_DIR = PROJECT_ROOT / "cache"

# Create the directory if it does not already exist
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Configure FastF1 to use this directory
fastf1.Cache.configure(cache_dir=str(CACHE_DIR))


# 3. Define where the dataset will be saved
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("APEX - FastF1 Data Inspection")
    print("=" * 40)

    # 4. Retrieve the 2024 Bahrain Grand Prix Race session
    print("\nRetrieving 2024 Bahrain GP data...")

    session = fastf1.get_session(2024, "Bahrain", "R")

    # 5. Load session data
    session.load(
        telemetry=False,
        weather=True,
        messages=False
    )

    # 6. Extract lap records
    laps = session.laps

    if laps.empty:
        raise RuntimeError("No lap data was retrieved.")

    # 7. Inspect the dataset
    print("\nDataset successfully loaded!")
    print(f"Total laps: {len(laps)}")
    print(f"Number of columns: {len(laps.columns)}")

    print("\nAvailable columns:")
    print(laps.columns.tolist())

    print("\nFirst 5 rows:")
    print(laps.head())

    print("\nMissing values per column:")
    print(laps.isnull().sum())

    # 8. Save the original retrieved lap data
    output_file = RAW_DATA_DIR / "2024_bahrain_race_laps.parquet"

    laps.to_parquet(output_file, index=False)

    print("\nDataset saved successfully!")
    print(f"Location: {output_file}")

    print("\nAPEX data inspection complete!")


if __name__ == "__main__":
    main()
