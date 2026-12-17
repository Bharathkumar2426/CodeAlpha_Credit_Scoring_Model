"""Preprocess the UCI German Credit dataset and persist splits and preprocessor."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "credit_data.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_data.pkl"
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor.pkl"


def preprocess_credit_data(
    raw_path: Path = RAW_DATA_PATH,
    processed_path: Path = PROCESSED_DATA_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
) -> dict:
    """Clean, split, encode, scale, and save the preprocessed credit dataset."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Run load_data.py first."
        )

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    preprocessor_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    print("Original dataset shape:", df.shape)

    df = df.drop_duplicates()
    print("After removing duplicates:", df.shape)

    X = df.drop("class", axis=1)
    y = df["class"].map({1: 0, 2: 1})
    if y.isna().any():
        raise ValueError("Unexpected target values found in 'class' column!")

    print("\nTarget distribution (0=Good Credit, 1=Bad Credit):")
    print(y.value_counts().sort_index())

    numerical_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    print("\nNumerical columns:", numerical_cols)
    print("\nCategorical columns:", categorical_cols)

    numerical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("num", numerical_pipeline, numerical_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nTraining records:", X_train.shape[0])
    print("Testing records:", X_test.shape[0])

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    processed_bundle = {
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train,
        "y_test": y_test,
    }

    joblib.dump(preprocessor, preprocessor_path)
    joblib.dump(processed_bundle, processed_path)

    print("\nPreprocessing completed successfully!")
    print("Processed training shape:", X_train_processed.shape)
    print("Processed testing shape:", X_test_processed.shape)
    return processed_bundle


if __name__ == "__main__":
    preprocess_credit_data()
