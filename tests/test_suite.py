"""Comprehensive Phase 8 automated test suite for Credit Scoring Model."""

import io
from pathlib import Path
import sys
import unittest
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from credit_utils import (
    FEATURE_ORDER,
    OUTPUTS_ROOT,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    SAMPLE_PROFILES,
    SECTIONS,
    generate_prediction_csv,
    generate_prediction_pdf,
    load_artifacts,
    predict_credit_risk,
    validate_applicant_input,
)


class TestCreditScoringSystem(unittest.TestCase):
    """Verify data, preprocessing, models, validation, exports, outputs, and Streamlit UI."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.artifacts = load_artifacts()
        cls.processed = joblib.load(PROCESSED_DATA_PATH)

    def test_01_dataset_loading(self) -> None:
        df = pd.read_csv(RAW_DATA_PATH)
        self.assertEqual(df.shape, (1000, 21))
        self.assertEqual(int(df.isnull().sum().sum()), 0)
        self.assertEqual(int(df.duplicated().sum()), 0)

    def test_02_preprocessing_consistency(self) -> None:
        prep = self.artifacts["preprocessor"]
        sample_df = pd.DataFrame([SAMPLE_PROFILES["Baseline / Median Applicant"]])[FEATURE_ORDER]
        transformed = prep.transform(sample_df)
        self.assertEqual(transformed.shape, (1, 61))
        self.assertEqual(self.processed["X_train"].shape, (800, 61))
        self.assertEqual(self.processed["X_test"].shape, (200, 61))

    def test_03_model_loading_and_baseline_metrics(self) -> None:
        X_test = self.processed["X_test"]
        y_test = self.processed["y_test"]

        lr = self.artifacts["models"]["Logistic Regression"]
        rf = self.artifacts["models"]["Random Forest"]

        lr_acc = accuracy_score(y_test, lr.predict(X_test))
        lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])
        rf_acc = accuracy_score(y_test, rf.predict(X_test))
        rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])

        self.assertAlmostEqual(lr_acc, 0.78, places=4)
        self.assertAlmostEqual(lr_auc, 0.8040476, places=4)
        self.assertAlmostEqual(rf_acc, 0.76, places=4)
        self.assertAlmostEqual(rf_auc, 0.7949405, places=4)

    def test_04_logistic_regression_prediction(self) -> None:
        res = predict_credit_risk(
            SAMPLE_PROFILES["Baseline / Median Applicant"],
            "Logistic Regression",
            self.artifacts["preprocessor"],
            self.artifacts["models"],
        )
        self.assertIn(res["prediction_code"], (0, 1))
        self.assertAlmostEqual(res["good_credit_prob"] + res["bad_credit_prob"], 100.0, delta=0.05)

    def test_05_random_forest_prediction(self) -> None:
        res = predict_credit_risk(
            SAMPLE_PROFILES["Baseline / Median Applicant"],
            "Random Forest",
            self.artifacts["preprocessor"],
            self.artifacts["models"],
        )
        self.assertIn(res["prediction_code"], (0, 1))
        self.assertAlmostEqual(res["good_credit_prob"] + res["bad_credit_prob"], 100.0, delta=0.05)

    def test_06_good_credit_prediction(self) -> None:
        res = predict_credit_risk(
            SAMPLE_PROFILES["Low-Risk Profile (Likely Good Credit)"],
            "Logistic Regression",
            self.artifacts["preprocessor"],
            self.artifacts["models"],
        )
        self.assertEqual(res["prediction_label"], "Good Credit")
        self.assertGreater(res["good_credit_prob"], 50.0)

    def test_07_bad_credit_prediction(self) -> None:
        res = predict_credit_risk(
            SAMPLE_PROFILES["High-Risk Profile (Likely Bad Credit)"],
            "Logistic Regression",
            self.artifacts["preprocessor"],
            self.artifacts["models"],
        )
        self.assertEqual(res["prediction_label"], "Bad Credit")
        self.assertGreater(res["bad_credit_prob"], 50.0)

    def test_08_valid_input_passes_validation_and_five_groups(self) -> None:
        self.assertEqual(len(SECTIONS), 5)
        ok, errs = validate_applicant_input(SAMPLE_PROFILES["Low-Risk Profile (Likely Good Credit)"])
        self.assertTrue(ok)
        self.assertEqual(errs, [])

    def test_09_invalid_input_handling(self) -> None:
        bad_range = dict(SAMPLE_PROFILES["Baseline / Median Applicant"])
        bad_range["Attribute2"] = 500
        bad_range["Attribute13"] = 12
        bad_range["Attribute1"] = "INVALID_CODE"
        ok, errs = validate_applicant_input(bad_range)
        self.assertFalse(ok)
        self.assertGreaterEqual(len(errs), 3)
        with self.assertRaises(ValueError):
            predict_credit_risk(
                bad_range,
                "Logistic Regression",
                self.artifacts["preprocessor"],
                self.artifacts["models"],
            )

    def test_10_missing_input_handling(self) -> None:
        incomplete = dict(SAMPLE_PROFILES["Baseline / Median Applicant"])
        del incomplete["Attribute5"]
        incomplete["Attribute1"] = None
        ok, errs = validate_applicant_input(incomplete)
        self.assertFalse(ok)
        self.assertEqual(len(errs), 2)
        with self.assertRaises(ValueError):
            predict_credit_risk(
                incomplete,
                "Logistic Regression",
                self.artifacts["preprocessor"],
                self.artifacts["models"],
            )

    def test_11_dashboard_charts_exist(self) -> None:
        for fname in [
            "model_comparison_chart.png",
            "class_distribution.png",
            "train_vs_test_chart.png",
            "model_comparison.csv",
            "train_vs_test_comparison.csv",
            "cv_validation_results.csv",
            "evaluation_summary.json",
        ]:
            path = OUTPUTS_ROOT / fname
            self.assertTrue(path.exists(), f"Missing output file: {path}")
            self.assertGreater(path.stat().st_size, 0)

    def test_12_confusion_matrices_exist(self) -> None:
        for fname in [
            "logistic_regression_confusion_matrix.png",
            "random_forest_confusion_matrix.png",
        ]:
            path = OUTPUTS_ROOT / fname
            self.assertTrue(path.exists(), f"Missing confusion matrix: {path}")
            self.assertGreater(path.stat().st_size, 1000)

    def test_13_roc_curves_exist(self) -> None:
        for fname in [
            "logistic_regression_roc_curve.png",
            "random_forest_roc_curve.png",
            "roc_curves_comparison.png",
        ]:
            path = OUTPUTS_ROOT / fname
            self.assertTrue(path.exists(), f"Missing ROC curve: {path}")
            self.assertGreater(path.stat().st_size, 1000)

    def test_14_pdf_csv_empty_history_and_streamlit_pages(self) -> None:
        empty_csv = generate_prediction_csv([])
        empty_df = pd.read_csv(io.BytesIO(empty_csv))
        self.assertIn("Prediction ID", empty_df.columns)
        self.assertEqual(len(empty_df), 0)

        res = predict_credit_risk(
            SAMPLE_PROFILES["Low-Risk Profile (Likely Good Credit)"],
            "Logistic Regression",
            self.artifacts["preprocessor"],
            self.artifacts["models"],
            prediction_id=1,
        )
        pdf_bytes = generate_prediction_pdf(res)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4"))
        self.assertIn(b"%%EOF", pdf_bytes)
        self.assertIn(b"xref", pdf_bytes)
        self.assertIn(b"GOOD CREDIT", pdf_bytes)
        self.assertNotIn(b"Attribute9", pdf_bytes)
        self.assertNotIn(b"Attribute20", pdf_bytes)

        csv_bytes = generate_prediction_csv([res])
        parsed = pd.read_csv(io.BytesIO(csv_bytes))
        self.assertEqual(len(parsed), 1)
        self.assertEqual(int(parsed.loc[0, "Prediction ID"]), 1)
        self.assertEqual(parsed.loc[0, "Prediction Result"], "Good Credit")

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"AppTest startup exception: {at.exception}")

        # Test Good Credit flow
        at.selectbox[1].set_value("Low-Risk Profile (Likely Good Credit)").run()
        at.button[0].click().run()
        at.button(key="FormSubmitter:credit_prediction_form-Predict Credit Risk").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["prediction_history"]), 1)
        self.assertEqual(at.session_state["prediction_history"][0]["prediction_label"], "Good Credit")

        # Test Bad Credit flow
        at.selectbox[1].set_value("High-Risk Profile (Likely Bad Credit)").run()
        at.button[0].click().run()
        at.button(key="FormSubmitter:credit_prediction_form-Predict Credit Risk").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["prediction_history"]), 2)
        self.assertEqual(at.session_state["prediction_history"][0]["prediction_label"], "Bad Credit")

        # Navigate across all remaining sidebar pages
        for page_name in [
            "📊 Analytics Dashboard",
            "🧠 Model Information",
            "🗂️ Dataset Information",
            "🔄 Project Methodology",
            "🕒 Prediction History",
        ]:
            at.sidebar.radio[0].set_value(page_name).run()
            self.assertFalse(at.exception, f"Page '{page_name}' exception: {at.exception}")

        # Clear history on Prediction History page
        at.button[0].click().run()
        self.assertEqual(len(at.session_state["prediction_history"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
