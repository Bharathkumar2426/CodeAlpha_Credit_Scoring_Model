"""Evaluate saved credit scoring models and generate reports and visualizations."""

import json
from pathlib import Path
import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "credit_data.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_data.pkl"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

LOGISTIC_MODEL_PATH = MODELS_DIR / "logistic_model.pkl"
RF_MODEL_PATH = MODELS_DIR / "random_forest_model.pkl"

sns.set_theme(style="whitegrid")


def compute_metrics(model, X, y) -> dict[str, float]:
    """Compute classification metrics and ROC-AUC for a fitted classifier."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return {
        "Accuracy": float(accuracy_score(y, y_pred)),
        "Precision": float(precision_score(y, y_pred, zero_division=0)),
        "Recall": float(recall_score(y, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y, y_prob)),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray, model_name: str, output_path: Path
) -> None:
    """Save a formatted confusion matrix heatmap."""
    plt.figure(figsize=(6, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Good Credit (0)", "Bad Credit (1)"],
        yticklabels=["Good Credit (0)", "Bad Credit (1)"],
        annot_kws={"size": 13, "weight": "bold"},
    )
    plt.title(f"{model_name} - Confusion Matrix (Test Set)", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_individual_roc_plot(
    y_test, y_prob: np.ndarray, model_name: str, output_path: Path
) -> None:
    """Save an individual ROC curve figure."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    RocCurveDisplay.from_predictions(y_test, y_prob, name=model_name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_title(f"{model_name} - ROC Curve (Test Set)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def save_combined_roc_plot(roc_data: dict, output_path: Path) -> None:
    """Save combined ROC curves comparing all evaluated models."""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"Logistic Regression": "#1f77b4", "Random Forest": "#d97706"}
    for name, info in roc_data.items():
        ax.plot(
            info["fpr"],
            info["tpr"],
            linewidth=2.2,
            color=colors.get(name),
            label=f"{name} (AUC = {info['auc']:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6b7280", label="Random Chance (AUC = 0.50)")
    ax.set_title("ROC Curves Comparison (Test Set, n=200)", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def save_model_comparison_chart(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Save grouped bar chart comparing test performance across models."""
    melted = comparison_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    plt.figure(figsize=(8.5, 4.8))
    ax = sns.barplot(data=melted, x="Metric", y="Score", hue="Model", palette=["#1d4ed8", "#d97706"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Performance Comparison (Test Set)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_train_vs_test_chart(train_vs_test_df: pd.DataFrame, output_path: Path) -> None:
    """Save train vs test accuracy and ROC-AUC chart illustrating overfitting."""
    melted = train_vs_test_df.melt(
        id_vars=["Model", "Split"],
        value_vars=["Accuracy", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    melted["Series"] = melted["Model"] + " (" + melted["Split"] + ")"
    plt.figure(figsize=(8.5, 4.8))
    ax = sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Series",
        palette=["#1e3a8a", "#60a5fa", "#b45309", "#fbbf24"],
    )
    ax.set_ylim(0, 1.1)
    ax.set_title("Training vs Testing Performance (Overfitting Check)", fontsize=12, fontweight="bold")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
    plt.legend(title="", loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_class_distribution_chart(
    y_train, y_test, output_path: Path
) -> None:
    """Save class distribution chart across Full, Train, and Test splits."""
    y_full = pd.concat([pd.Series(y_train), pd.Series(y_test)], ignore_index=True)
    records = []
    for split_name, series in [("Full (1,000)", y_full), ("Train (800)", y_train), ("Test (200)", y_test)]:
        counts = pd.Series(series).value_counts().sort_index()
        records.append({"Split": split_name, "Class": "Good Credit (0)", "Count": int(counts.get(0, 0))})
        records.append({"Split": split_name, "Class": "Bad Credit (1)", "Count": int(counts.get(1, 0))})

    dist_df = pd.DataFrame(records)
    plt.figure(figsize=(7.5, 4.5))
    ax = sns.barplot(data=dist_df, x="Split", y="Count", hue="Class", palette=["#16a34a", "#dc2626"])
    ax.set_title("Stratified Credit Class Distribution (70% Good / 30% Bad)", fontsize=12, fontweight="bold")
    for container in ax.containers:
        ax.bar_label(container, padding=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def run_training_cv(models: dict, X_train, y_train, n_splits: int = 5) -> pd.DataFrame:
    """Run independent Stratified K-Fold CV strictly on training data."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    rows = []
    for name, model in models.items():
        fresh_model = clone(model)
        scores = cross_validate(fresh_model, X_train, y_train, cv=cv, scoring=scoring)
        rows.append(
            {
                "Model": name,
                "CV_Folds": n_splits,
                "CV_Accuracy_Mean": round(float(scores["test_accuracy"].mean()), 4),
                "CV_Precision_Mean": round(float(scores["test_precision"].mean()), 4),
                "CV_Recall_Mean": round(float(scores["test_recall"].mean()), 4),
                "CV_F1_Mean": round(float(scores["test_f1"].mean()), 4),
                "CV_ROC_AUC_Mean": round(float(scores["test_roc_auc"].mean()), 4),
                "CV_ROC_AUC_Std": round(float(scores["test_roc_auc"].std()), 4),
            }
        )
    return pd.DataFrame(rows)


def evaluate_models() -> dict:
    """Execute full Phase 3 evaluation without altering saved baseline models."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(f"Processed data not found at {PROCESSED_DATA_PATH}")
    if not LOGISTIC_MODEL_PATH.exists() or not RF_MODEL_PATH.exists():
        raise FileNotFoundError("Saved baseline models not found in models/.")

    data = joblib.load(PROCESSED_DATA_PATH)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    logistic_model = joblib.load(LOGISTIC_MODEL_PATH)
    rf_model = joblib.load(RF_MODEL_PATH)
    models = {
        "Logistic Regression": logistic_model,
        "Random Forest": rf_model,
    }

    print("=" * 60)
    print("CREDIT SCORING - COMPREHENSIVE MODEL EVALUATION")
    print("=" * 60)

    test_results = []
    train_vs_test_rows = []
    roc_data = {}
    confusion_matrices = {}
    report_sections = []
    overfitting_notes = {}

    for name, model in models.items():
        train_metrics = compute_metrics(model, X_train, y_train)
        test_metrics = compute_metrics(model, X_test, y_test)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        cls_report = classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Good Credit", "Bad Credit"],
            zero_division=0,
        )

        print(f"\n--- {name} ---")
        print(
            f"Train -> Acc: {train_metrics['Accuracy']*100:.2f}%, "
            f"ROC-AUC: {train_metrics['ROC-AUC']*100:.2f}%"
        )
        print(
            f"Test  -> Acc: {test_metrics['Accuracy']*100:.2f}%, "
            f"Prec: {test_metrics['Precision']*100:.2f}%, "
            f"Rec: {test_metrics['Recall']*100:.2f}%, "
            f"F1: {test_metrics['F1-Score']*100:.2f}%, "
            f"ROC-AUC: {test_metrics['ROC-AUC']*100:.2f}%"
        )
        print("\nClassification Report (Test Set):")
        print(cls_report)

        test_results.append({"Model": name, **test_metrics})
        train_vs_test_rows.append({"Model": name, "Split": "Train", **train_metrics})
        train_vs_test_rows.append({"Model": name, "Split": "Test", **test_metrics})

        acc_gap = round(train_metrics["Accuracy"] - test_metrics["Accuracy"], 4)
        auc_gap = round(train_metrics["ROC-AUC"] - test_metrics["ROC-AUC"], 4)
        overfitting_notes[name] = {
            "train_accuracy": round(train_metrics["Accuracy"], 4),
            "test_accuracy": round(test_metrics["Accuracy"], 4),
            "accuracy_gap": acc_gap,
            "train_roc_auc": round(train_metrics["ROC-AUC"], 4),
            "test_roc_auc": round(test_metrics["ROC-AUC"], 4),
            "roc_auc_gap": auc_gap,
            "assessment": (
                "High overfitting (unconstrained max_depth=None memorized training folds)"
                if acc_gap > 0.10
                else "Well generalized (minimal train-test gap)"
            ),
        }

        slug = name.lower().replace(" ", "_")
        save_confusion_matrix_plot(cm, name, OUTPUTS_DIR / f"{slug}_confusion_matrix.png")
        save_individual_roc_plot(y_test, y_prob, name, OUTPUTS_DIR / f"{slug}_roc_curve.png")

        roc_data[name] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": test_metrics["ROC-AUC"],
        }
        confusion_matrices[name] = cm.tolist()

        report_sections.append(
            f"{'=' * 60}\n{name.upper()}\n{'=' * 60}\n"
            f"Train Accuracy: {train_metrics['Accuracy']:.4f} | Train ROC-AUC: {train_metrics['ROC-AUC']:.4f}\n"
            f"Test  Accuracy: {test_metrics['Accuracy']:.4f} | Test  ROC-AUC: {test_metrics['ROC-AUC']:.4f}\n"
            f"Generalization Assessment: {overfitting_notes[name]['assessment']}\n\n"
            f"Test Classification Report:\n{cls_report}\n"
        )

    comparison_df = pd.DataFrame(test_results)
    train_vs_test_df = pd.DataFrame(train_vs_test_rows)
    cv_df = run_training_cv(models, X_train, y_train, n_splits=5)

    comparison_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)
    train_vs_test_df.to_csv(OUTPUTS_DIR / "train_vs_test_comparison.csv", index=False)
    cv_df.to_csv(OUTPUTS_DIR / "cv_validation_results.csv", index=False)
    (OUTPUTS_DIR / "classification_reports.txt").write_text(
        "\n".join(report_sections), encoding="utf-8"
    )

    save_combined_roc_plot(roc_data, OUTPUTS_DIR / "roc_curves_comparison.png")
    save_model_comparison_chart(comparison_df, OUTPUTS_DIR / "model_comparison_chart.png")
    save_train_vs_test_chart(train_vs_test_df, OUTPUTS_DIR / "train_vs_test_chart.png")
    save_class_distribution_chart(y_train, y_test, OUTPUTS_DIR / "class_distribution.png")

    summary = {
        "dataset": {
            "total_records": int(len(y_train) + len(y_test)),
            "train_records": int(len(y_train)),
            "test_records": int(len(y_test)),
            "original_attributes": 20,
            "processed_features": int(X_train.shape[1]),
        },
        "preferred_model": "Logistic Regression",
        "test_metrics": test_results,
        "train_vs_test": train_vs_test_rows,
        "cv_validation": cv_df.to_dict(orient="records"),
        "confusion_matrices": confusion_matrices,
        "roc_curves": roc_data,
        "overfitting_analysis": overfitting_notes,
    }
    (OUTPUTS_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("TEST SET MODEL COMPARISON")
    print("=" * 60)
    print(comparison_df.to_string(index=False))
    print("\n" + "=" * 60)
    print("INDEPENDENT 5-FOLD STRATIFIED CV ON TRAINING SET (n=800)")
    print("=" * 60)
    print(cv_df.to_string(index=False))
    print("\n" + "=" * 60)
    print("OVERFITTING ANALYSIS")
    print("=" * 60)
    for name, info in overfitting_notes.items():
        print(
            f"{name}: Train Acc={info['train_accuracy']*100:.2f}%, "
            f"Test Acc={info['test_accuracy']*100:.2f}%, "
            f"Gap={info['accuracy_gap']*100:.2f}% -> {info['assessment']}"
        )

    print("\nAll evaluation reports and charts saved to outputs/.")
    return summary


if __name__ == "__main__":
    evaluate_models()
