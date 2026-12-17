"""Download and save the UCI German Credit dataset (dataset ID 144)."""

from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

DATASET_ID = 144
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "credit_data.csv"


def load_and_save_credit_data(
    dataset_id: int = DATASET_ID,
    output_path: Path = RAW_DATA_PATH,
) -> tuple[pd.DataFrame, list[str]]:
    """Fetch the UCI dataset, combine features and target, and save to CSV.

    Returns the combined DataFrame and the list of target column names.
    """
    dataset = fetch_ucirepo(id=dataset_id)
    features = dataset.data.features
    targets = dataset.data.targets

    if isinstance(targets, pd.Series):
        targets = targets.to_frame()

    df = pd.concat([features, targets], axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    return df, list(targets.columns)


def print_dataset_summary(df: pd.DataFrame, target_columns: list[str]) -> None:
    """Print the first five rows, shape, column names, and target distribution."""
    print("First 5 rows:")
    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print(df.head())

    print(f"\nDataset shape: {df.shape}")
    print(f"\nColumn names ({len(df.columns)}):")
    print(df.columns.tolist())

    print("\nTarget distribution:")
    for col in target_columns:
        counts = df[col].value_counts().sort_index()
        percentages = (df[col].value_counts(normalize=True).sort_index() * 100).round(2)
        summary = pd.DataFrame({"count": counts, "percentage (%)": percentages})
        print(f"Column '{col}':")
        print(summary)


def main() -> None:
    """Download the German Credit dataset, save it, and display a summary."""
    df, target_columns = load_and_save_credit_data()
    print(f"Saved dataset to: {RAW_DATA_PATH}")
    print_dataset_summary(df, target_columns)


if __name__ == "__main__":
    main()
