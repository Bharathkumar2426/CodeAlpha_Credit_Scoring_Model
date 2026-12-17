"""Inspect the raw UCI German Credit dataset (dataset ID 144)."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "credit_data.csv"


def inspect_dataset(data_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load and print a comprehensive inspection summary of the raw dataset."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {data_path}. Run load_data.py first."
        )

    df = pd.read_csv(data_path)

    print("=" * 55)
    print("CREDIT SCORING DATASET INSPECTION")
    print("=" * 55)
    print(f"\nDataset Shape: {df.shape}")
    print("\nFirst Five Records:")
    print(df.head())
    print("\nColumn Names:")
    print(df.columns.tolist())
    print("\nData Types:")
    print(df.dtypes)
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nDuplicate Records:", int(df.duplicated().sum()))
    print("\nStatistical Summary:")
    print(df.describe(include="all"))

    target = df.columns[-1]
    print(f"\nTarget Column: {target}")
    print("\nTarget Distribution:")
    print(df[target].value_counts().sort_index())
    return df


if __name__ == "__main__":
    inspect_dataset()
