"""Shared utilities, verified UCI schema, validation, prediction, and report export."""

from datetime import datetime
import io
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "credit_data.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_data.pkl"
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor.pkl"
LOGISTIC_MODEL_PATH = PROJECT_ROOT / "models" / "logistic_model.pkl"
RF_MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_model.pkl"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
MODEL_COMPARISON_PATH = OUTPUTS_ROOT / "model_comparison.csv"
EVALUATION_SUMMARY_PATH = OUTPUTS_ROOT / "evaluation_summary.json"
TRAIN_VS_TEST_PATH = OUTPUTS_ROOT / "train_vs_test_comparison.csv"
CV_VALIDATION_PATH = OUTPUTS_ROOT / "cv_validation_results.csv"

FEATURE_ORDER = [f"Attribute{i}" for i in range(1, 21)]
SENSITIVE_DEMOGRAPHIC_ATTRS = {"Attribute9", "Attribute20"}

SECTIONS = [
    "1. Account and Credit Standing",
    "2. Personal and Employment Information",
    "3. Loan and Financial Details",
    "4. Housing and Existing Financial Commitments",
    "5. Other Applicant Information",
]

ATTRIBUTE_SCHEMA = {
    "Attribute1": {
        "label": "Checking Account Status",
        "section": "1. Account and Credit Standing",
        "type": "categorical",
        "tooltip": "Current status and balance tier of the applicant's existing checking account.",
        "options": {
            "A11": "Negative balance (< 0 DM)",
            "A12": "Low balance (0 to < 200 DM)",
            "A13": "Healthy balance (>= 200 DM / salary assignment)",
            "A14": "No checking account",
        },
        "default": "A14",
    },
    "Attribute2": {
        "label": "Loan Duration (Months)",
        "section": "3. Loan and Financial Details",
        "type": "numeric",
        "tooltip": "Requested repayment period in months (valid range: 4 to 72).",
        "min": 4,
        "max": 72,
        "default": 18,
        "step": 1,
    },
    "Attribute3": {
        "label": "Credit History",
        "section": "1. Account and Credit Standing",
        "type": "categorical",
        "tooltip": "Past repayment behavior across current and prior credit lines.",
        "options": {
            "A30": "No credits taken / all credits paid back duly",
            "A31": "All credits at this bank paid back duly",
            "A32": "Existing credits paid back duly till now",
            "A33": "Delay in paying off in the past",
            "A34": "Critical account / other credits existing elsewhere",
        },
        "default": "A32",
    },
    "Attribute4": {
        "label": "Loan Purpose",
        "section": "3. Loan and Financial Details",
        "type": "categorical",
        "tooltip": "Primary stated purpose for requesting the loan.",
        "options": {
            "A40": "Car (new)",
            "A41": "Car (used)",
            "A42": "Furniture / equipment",
            "A43": "Radio / television",
            "A44": "Domestic appliances",
            "A45": "Repairs",
            "A46": "Education",
            "A48": "Retraining",
            "A49": "Business",
            "A410": "Others",
        },
        "default": "A43",
    },
    "Attribute5": {
        "label": "Credit Amount (DM)",
        "section": "3. Loan and Financial Details",
        "type": "numeric",
        "tooltip": "Requested loan principal in Deutsche Marks (valid range: 250 to 25,000).",
        "min": 250,
        "max": 25000,
        "default": 2320,
        "step": 50,
    },
    "Attribute6": {
        "label": "Savings Account / Bonds",
        "section": "1. Account and Credit Standing",
        "type": "categorical",
        "tooltip": "Total savings account or bond holdings.",
        "options": {
            "A61": "Less than 100 DM",
            "A62": "100 to < 500 DM",
            "A63": "500 to < 1,000 DM",
            "A64": "1,000 DM or more",
            "A65": "Unknown / no savings account",
        },
        "default": "A61",
    },
    "Attribute7": {
        "label": "Employment Duration",
        "section": "2. Personal and Employment Information",
        "type": "categorical",
        "tooltip": "Length of tenure with the applicant's current employer.",
        "options": {
            "A71": "Unemployed",
            "A72": "Less than 1 year",
            "A73": "1 to < 4 years",
            "A74": "4 to < 7 years",
            "A75": "7 years or more",
        },
        "default": "A73",
    },
    "Attribute8": {
        "label": "Installment Rate (% of Disposable Income)",
        "section": "3. Loan and Financial Details",
        "type": "numeric",
        "tooltip": "Installment burden tier relative to disposable income (1 = lowest, 4 = highest).",
        "min": 1,
        "max": 4,
        "default": 3,
        "step": 1,
    },
    "Attribute9": {
        "label": "Personal Status & Sex",
        "section": "2. Personal and Employment Information",
        "type": "categorical",
        "tooltip": "Original UCI demographic category required by the trained model schema.",
        "options": {
            "A91": "Male: divorced / separated",
            "A92": "Female: divorced / separated / married",
            "A93": "Male: single",
            "A94": "Male: married / widowed",
        },
        "default": "A93",
    },
    "Attribute10": {
        "label": "Other Debtors / Guarantors",
        "section": "5. Other Applicant Information",
        "type": "categorical",
        "tooltip": "Presence of a co-applicant or financial guarantor on the loan.",
        "options": {
            "A101": "None",
            "A102": "Co-applicant",
            "A103": "Guarantor",
        },
        "default": "A101",
    },
    "Attribute11": {
        "label": "Present Residence Duration (Years Tier)",
        "section": "4. Housing and Existing Financial Commitments",
        "type": "numeric",
        "tooltip": "Duration at current residential address (tier 1 to 4).",
        "min": 1,
        "max": 4,
        "default": 3,
        "step": 1,
    },
    "Attribute12": {
        "label": "Property Ownership",
        "section": "4. Housing and Existing Financial Commitments",
        "type": "categorical",
        "tooltip": "Highest-ranking asset or collateral owned by the applicant.",
        "options": {
            "A121": "Real estate",
            "A122": "Building society savings / life insurance",
            "A123": "Car or other asset (not in savings)",
            "A124": "Unknown / no property",
        },
        "default": "A123",
    },
    "Attribute13": {
        "label": "Applicant Age (Years)",
        "section": "2. Personal and Employment Information",
        "type": "numeric",
        "tooltip": "Applicant age in years (valid range: 18 to 100).",
        "min": 18,
        "max": 100,
        "default": 33,
        "step": 1,
    },
    "Attribute14": {
        "label": "Other Installment Plans",
        "section": "4. Housing and Existing Financial Commitments",
        "type": "categorical",
        "tooltip": "Existing installment obligations with banks or retail stores.",
        "options": {
            "A141": "Bank",
            "A142": "Stores",
            "A143": "None",
        },
        "default": "A143",
    },
    "Attribute15": {
        "label": "Housing Type",
        "section": "4. Housing and Existing Financial Commitments",
        "type": "categorical",
        "tooltip": "Current residential housing arrangement.",
        "options": {
            "A151": "Rent",
            "A152": "Own",
            "A153": "For free",
        },
        "default": "A152",
    },
    "Attribute16": {
        "label": "Existing Credits at This Bank",
        "section": "4. Housing and Existing Financial Commitments",
        "type": "numeric",
        "tooltip": "Number of active credits held at this bank (1 to 4).",
        "min": 1,
        "max": 4,
        "default": 1,
        "step": 1,
    },
    "Attribute17": {
        "label": "Employment / Job Skill Level",
        "section": "2. Personal and Employment Information",
        "type": "categorical",
        "tooltip": "Applicant occupation and qualification level.",
        "options": {
            "A171": "Unemployed / unskilled (non-resident)",
            "A172": "Unskilled (resident)",
            "A173": "Skilled employee / official",
            "A174": "Management / self-employed / highly qualified",
        },
        "default": "A173",
    },
    "Attribute18": {
        "label": "Number of Dependents",
        "section": "5. Other Applicant Information",
        "type": "numeric",
        "tooltip": "Number of people financially liable to be maintained (1 or 2).",
        "min": 1,
        "max": 2,
        "default": 1,
        "step": 1,
    },
    "Attribute19": {
        "label": "Telephone Registration",
        "section": "5. Other Applicant Information",
        "type": "categorical",
        "tooltip": "Whether a telephone is registered under the applicant's name.",
        "options": {
            "A191": "None",
            "A192": "Yes, registered under customer's name",
        },
        "default": "A191",
    },
    "Attribute20": {
        "label": "Foreign Worker Status",
        "section": "5. Other Applicant Information",
        "type": "categorical",
        "tooltip": "Original UCI status field required by the trained model schema.",
        "options": {
            "A201": "Yes",
            "A202": "No",
        },
        "default": "A201",
    },
}

SAMPLE_PROFILES = {
    "Baseline / Median Applicant": {
        attr: meta["default"] for attr, meta in ATTRIBUTE_SCHEMA.items()
    },
    "Low-Risk Profile (Likely Good Credit)": {
        "Attribute1": "A14",
        "Attribute2": 12,
        "Attribute3": "A34",
        "Attribute4": "A43",
        "Attribute5": 1500,
        "Attribute6": "A64",
        "Attribute7": "A75",
        "Attribute8": 2,
        "Attribute9": "A93",
        "Attribute10": "A101",
        "Attribute11": 4,
        "Attribute12": "A121",
        "Attribute13": 42,
        "Attribute14": "A143",
        "Attribute15": "A152",
        "Attribute16": 1,
        "Attribute17": "A173",
        "Attribute18": 1,
        "Attribute19": "A192",
        "Attribute20": "A201",
    },
    "High-Risk Profile (Likely Bad Credit)": {
        "Attribute1": "A11",
        "Attribute2": 48,
        "Attribute3": "A30",
        "Attribute4": "A40",
        "Attribute5": 11500,
        "Attribute6": "A61",
        "Attribute7": "A72",
        "Attribute8": 4,
        "Attribute9": "A92",
        "Attribute10": "A101",
        "Attribute11": 2,
        "Attribute12": "A124",
        "Attribute13": 23,
        "Attribute14": "A141",
        "Attribute15": "A151",
        "Attribute16": 1,
        "Attribute17": "A172",
        "Attribute18": 1,
        "Attribute19": "A191",
        "Attribute20": "A201",
    },
}


def load_artifacts() -> dict:
    """Load preprocessing object, trained models, raw dataset, and evaluation outputs."""
    missing = [
        str(p)
        for p in [PREPROCESSOR_PATH, LOGISTIC_MODEL_PATH, RF_MODEL_PATH, RAW_DATA_PATH]
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(f"Required project file(s) missing: {', '.join(missing)}")

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    models = {
        "Logistic Regression": joblib.load(LOGISTIC_MODEL_PATH),
        "Random Forest": joblib.load(RF_MODEL_PATH),
    }
    raw_df = pd.read_csv(RAW_DATA_PATH)
    comparison_df = pd.read_csv(MODEL_COMPARISON_PATH) if MODEL_COMPARISON_PATH.exists() else pd.DataFrame()
    train_vs_test_df = pd.read_csv(TRAIN_VS_TEST_PATH) if TRAIN_VS_TEST_PATH.exists() else pd.DataFrame()
    cv_df = pd.read_csv(CV_VALIDATION_PATH) if CV_VALIDATION_PATH.exists() else pd.DataFrame()
    eval_summary = (
        json.loads(EVALUATION_SUMMARY_PATH.read_text(encoding="utf-8"))
        if EVALUATION_SUMMARY_PATH.exists()
        else {}
    )
    return {
        "preprocessor": preprocessor,
        "models": models,
        "raw_df": raw_df,
        "comparison_df": comparison_df,
        "train_vs_test_df": train_vs_test_df,
        "cv_df": cv_df,
        "eval_summary": eval_summary,
    }


def validate_applicant_input(user_input: dict) -> tuple[bool, list[str]]:
    """Validate completeness, types, ranges, and categorical codes for all 20 attributes."""
    errors: list[str] = []
    if not isinstance(user_input, dict):
        return False, ["Applicant input must be provided as a dictionary."]

    for attr in FEATURE_ORDER:
        schema = ATTRIBUTE_SCHEMA[attr]
        label = schema["label"]
        if attr not in user_input:
            errors.append(f"Missing required field: {label} ({attr}).")
            continue

        val = user_input[attr]
        if val is None or (isinstance(val, float) and np.isnan(val)):
            errors.append(f"Missing value for {label} ({attr}).")
            continue

        if schema["type"] == "numeric":
            if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
                errors.append(f"{label} ({attr}) must be a numeric value.")
                continue
            if not np.isfinite(float(val)):
                errors.append(f"{label} ({attr}) must be a finite number.")
                continue
            if float(val) < schema["min"] or float(val) > schema["max"]:
                errors.append(
                    f"{label} ({attr}) value {val} is outside allowed range "
                    f"[{schema['min']}, {schema['max']}]."
                )
        else:
            code = str(val).strip()
            if not code:
                errors.append(f"Missing selection for {label} ({attr}).")
            elif code not in schema["options"]:
                errors.append(
                    f"Invalid code '{code}' for {label} ({attr}). "
                    f"Allowed: {', '.join(schema['options'].keys())}."
                )

    return len(errors) == 0, errors


def _format_input_summary(user_input: dict, exclude_sensitive: bool = False) -> list[dict]:
    """Convert raw attribute dictionary into a human-readable summary list."""
    rows = []
    for attr in FEATURE_ORDER:
        if exclude_sensitive and attr in SENSITIVE_DEMOGRAPHIC_ATTRS:
            continue
        schema = ATTRIBUTE_SCHEMA[attr]
        raw_val = user_input[attr]
        if schema["type"] == "categorical":
            desc = schema["options"].get(str(raw_val), str(raw_val))
            display_val = f"{desc} ({raw_val})"
        else:
            display_val = str(int(raw_val)) if float(raw_val).is_integer() else str(raw_val)
        rows.append(
            {
                "Attribute": attr,
                "Section": schema["section"],
                "Field": schema["label"],
                "Input Value": display_val,
                "Code / Raw": str(raw_val),
            }
        )
    return rows


def _extract_top_drivers(
    model, preprocessor, processed_input, top_k: int = 5
) -> list[dict]:
    """Extract top model-specific explanatory drivers for a prediction."""
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        return []

    dense_vec = (
        processed_input.toarray()[0]
        if hasattr(processed_input, "toarray")
        else np.asarray(processed_input)[0]
    )

    drivers = []
    if hasattr(model, "coef_"):
        coefs = model.coef_[0]
        contributions = coefs * dense_vec
        for fname, contrib in zip(feature_names, contributions):
            if abs(contrib) < 1e-6:
                continue
            clean_name = fname.replace("num__", "").replace("cat__", "")
            attr_code = clean_name.split("_")[0]
            attr_label = ATTRIBUTE_SCHEMA.get(attr_code, {}).get("label", attr_code)
            drivers.append(
                {
                    "Feature": f"{attr_label} ({clean_name})",
                    "Impact": round(float(contrib), 4),
                    "Direction": "Increases Bad Risk" if contrib > 0 else "Supports Good Credit",
                }
            )
        drivers.sort(key=lambda item: abs(item["Impact"]), reverse=True)
        return drivers[:top_k]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        active_indices = np.where(np.abs(dense_vec) > 0)[0]
        for idx in active_indices:
            clean_name = feature_names[idx].replace("num__", "").replace("cat__", "")
            attr_code = clean_name.split("_")[0]
            attr_label = ATTRIBUTE_SCHEMA.get(attr_code, {}).get("label", attr_code)
            drivers.append(
                {
                    "Feature": f"{attr_label} ({clean_name})",
                    "Impact": round(float(importances[idx]), 4),
                    "Direction": "Key Split Feature",
                }
            )
        drivers.sort(key=lambda item: item["Impact"], reverse=True)
        return drivers[:top_k]

    return []


def predict_credit_risk(
    user_input: dict,
    model_name: str,
    preprocessor,
    models: dict,
    prediction_id: int | None = None,
) -> dict:
    """Validate applicant inputs, apply saved preprocessor, and return structured prediction."""
    is_valid, errors = validate_applicant_input(user_input)
    if not is_valid:
        raise ValueError(" | ".join(errors))

    if model_name not in models:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from {list(models.keys())}.")

    ordered_row = {attr: user_input[attr] for attr in FEATURE_ORDER}
    input_df = pd.DataFrame([ordered_row])

    processed_input = preprocessor.transform(input_df)
    model = models[model_name]

    prediction = int(model.predict(processed_input)[0])
    probabilities = model.predict_proba(processed_input)[0]
    good_prob = float(probabilities[0])
    bad_prob = float(probabilities[1])

    if bad_prob < 0.30:
        risk_tier = "Low Estimated Risk"
    elif bad_prob < 0.50:
        risk_tier = "Moderate Estimated Risk"
    else:
        risk_tier = "Elevated / High Estimated Risk"

    label = "Good Credit" if prediction == 0 else "Bad Credit"
    drivers = _extract_top_drivers(model, preprocessor, processed_input)

    return {
        "prediction_id": prediction_id or 1,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        "prediction_code": prediction,
        "prediction_label": label,
        "good_credit_prob": round(good_prob * 100, 2),
        "bad_credit_prob": round(bad_prob * 100, 2),
        "risk_tier": risk_tier,
        "drivers": drivers,
        "input_summary": _format_input_summary(ordered_row, exclude_sensitive=False),
        "report_input_summary": _format_input_summary(ordered_row, exclude_sensitive=True),
    }


def generate_prediction_csv(records: list[dict]) -> bytes:
    """Export one or more session prediction records to CSV without sensitive personal details."""
    if not records:
        empty_df = pd.DataFrame(
            columns=[
                "Prediction ID",
                "Timestamp",
                "Selected Model",
                "Prediction Result",
                "Good Credit Probability (%)",
                "Bad Credit Probability (%)",
                "Risk Tier",
            ]
        )
        return empty_df.to_csv(index=False).encode("utf-8")

    rows = []
    for idx, rec in enumerate(records, start=1):
        rows.append(
            {
                "Prediction ID": rec.get("prediction_id", idx),
                "Timestamp": rec.get("timestamp", ""),
                "Selected Model": rec.get("model_name", ""),
                "Prediction Result": rec.get("prediction_label", ""),
                "Good Credit Probability (%)": rec.get("good_credit_prob", 0.0),
                "Bad Credit Probability (%)": rec.get("bad_credit_prob", 0.0),
                "Risk Tier": rec.get("risk_tier", ""),
            }
        )

    df = pd.DataFrame(rows)
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def _escape_pdf_text(text: str) -> str:
    """Escape characters special to PDF literal strings and coerce to Latin-1 safe ASCII."""
    safe = text.encode("ascii", errors="replace").decode("ascii")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def generate_prediction_pdf(result: dict) -> bytes:
    """Generate a valid single-page PDF 1.4 report for an individual prediction."""
    pred_id = result.get("prediction_id", 1)
    lines: list[tuple[str, int, str]] = [
        ("AI-BASED CREDIT SCORING & RISK PREDICTION SYSTEM", 14, "F2"),
        (
            f"Prediction ID: #{pred_id}   |   Date & Time: {result['timestamp']}   |   "
            f"Model: {result['model_name']}",
            9,
            "F1",
        ),
        ("-" * 88, 9, "F1"),
        (f"PREDICTION RESULT: {result['prediction_label'].upper()}  ({result['risk_tier']})", 12, "F2"),
        (
            f"Good Credit Probability: {result['good_credit_prob']:.2f}%    |    "
            f"Bad Credit Probability: {result['bad_credit_prob']:.2f}%",
            10,
            "F1",
        ),
        (
            "Disclaimer: Educational ML estimate only. Not a guaranteed lending decision.",
            8,
            "F1",
        ),
        ("-" * 88, 9, "F1"),
        ("TOP INFLUENCING MODEL FACTORS", 11, "F2"),
    ]

    drivers = [
        drv
        for drv in result.get("drivers", [])
        if not any(f"({attr}_" in drv["Feature"] for attr in SENSITIVE_DEMOGRAPHIC_ATTRS)
    ]
    if drivers:
        for drv in drivers[:5]:
            lines.append(
                (f"  * {drv['Feature']}: {drv['Direction']} (weight={drv['Impact']:+.4f})", 9, "F1")
            )
    else:
        lines.append(("  * Non-demographic driver details unavailable for this prediction.", 9, "F1"))

    lines.append(("-" * 88, 9, "F1"))
    lines.append(("NON-SENSITIVE FINANCIAL & LOAN INPUT SUMMARY", 11, "F2"))

    summary_items = result.get("report_input_summary") or result.get("input_summary", [])
    for item in summary_items:
        val_str = item["Input Value"]
        if len(val_str) > 46:
            val_str = val_str[:43] + "..."
        lines.append((f"  {item['Attribute']:<11} {item['Field']:<38} : {val_str}", 8, "F1"))

    stream_cmds = ["BT"]
    y_pos = 760
    for text, font_size, font_id in lines:
        if y_pos < 42:
            break
        escaped = _escape_pdf_text(text)
        stream_cmds.append(f"/{font_id} {font_size} Tf")
        stream_cmds.append(f"1 0 0 1 42 {y_pos} Tm")
        stream_cmds.append(f"({escaped}) Tj")
        y_pos -= font_size + 5
    stream_cmds.append("ET")
    content_stream = "\n".join(stream_cmds).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n",
        (
            f"6 0 obj\n<< /Length {len(content_stream)} >>\nstream\n".encode("latin-1")
            + content_stream
            + b"\nendstream\nendobj\n"
        ),
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(pdf)
