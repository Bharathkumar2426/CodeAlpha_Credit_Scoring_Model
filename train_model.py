"""Train baseline Logistic Regression and Random Forest credit scoring models."""

from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_data.pkl"
MODELS_DIR = PROJECT_ROOT / "models"
LOGISTIC_MODEL_PATH = MODELS_DIR / "logistic_model.pkl"
RF_MODEL_PATH = MODELS_DIR / "random_forest_model.pkl"


def train_models(processed_path: Path = PROCESSED_DATA_PATH) -> tuple:
    """Load preprocessed training data, fit baseline models, and save artifacts."""
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {processed_path}. Run preprocess_data.py first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    data = joblib.load(processed_path)
    X_train = data["X_train"]
    y_train = data["y_train"]

    print("=" * 50)
    print("CREDIT SCORING - MODEL TRAINING")
    print("=" * 50)
    print("\nTraining records:", X_train.shape[0])
    print("Training features:", X_train.shape[1])

    logistic_model = LogisticRegression(max_iter=2000, random_state=42)
    logistic_model.fit(X_train, y_train)
    joblib.dump(logistic_model, LOGISTIC_MODEL_PATH)

    random_forest_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        class_weight="balanced",
    )
    random_forest_model.fit(X_train, y_train)
    joblib.dump(random_forest_model, RF_MODEL_PATH)

    logistic_accuracy = logistic_model.score(X_train, y_train)
    rf_accuracy = random_forest_model.score(X_train, y_train)

    print("\n" + "=" * 50)
    print("TRAINING RESULTS")
    print("=" * 50)
    print(f"Logistic Regression Training Accuracy: {logistic_accuracy * 100:.2f}%")
    print(f"Random Forest Training Accuracy: {rf_accuracy * 100:.2f}%")
    print("\nBoth models saved successfully!")
    return logistic_model, random_forest_model


if __name__ == "__main__":
    train_models()
