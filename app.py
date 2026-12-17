"""Streamlit dashboard and prediction app for AI-Based Credit Scoring & Risk Prediction."""

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from credit_utils import (
    ATTRIBUTE_SCHEMA,
    FEATURE_ORDER,
    OUTPUTS_ROOT,
    SAMPLE_PROFILES,
    SECTIONS,
    generate_prediction_csv,
    generate_prediction_pdf,
    load_artifacts,
    predict_credit_risk,
)

PROJECT_TITLE = "AI-Based Credit Scoring & Risk Prediction System"

st.set_page_config(
    page_title=PROJECT_TITLE,
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.65rem;
        border-radius: 12px;
        margin-bottom: 1.15rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
    }
    .hero-kicker {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #93C5FD;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.68rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.25;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        color: #E2E8F0;
        font-size: 0.94rem;
    }
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #1E3A8A;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #334155;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 700;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.2rem;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.15rem;
    }
    .result-good {
        background-color: #ECFDF5;
        border: 1px solid #6EE7B7;
        border-left: 6px solid #059669;
        border-radius: 10px;
        padding: 1.1rem 1.35rem;
    }
    .result-bad {
        background-color: #FEF2F2;
        border: 1px solid #FCA5A5;
        border-left: 6px solid #DC2626;
        border-radius: 10px;
        padding: 1.1rem 1.35rem;
    }
    .preferred-badge {
        background-color: #EFF6FF;
        border: 1px solid #93C5FD;
        border-left: 5px solid #1D4ED8;
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        color: #1E293B;
        margin-bottom: 1rem;
    }
    .workflow-grid {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        align-items: center;
        margin: 0.9rem 0 1.2rem 0;
    }
    .workflow-step {
        background-color: #FFFFFF;
        border: 1px solid #BFDBFE;
        border-top: 3px solid #1E3A8A;
        border-radius: 8px;
        padding: 0.55rem 0.85rem;
        font-weight: 600;
        font-size: 0.86rem;
        color: #0F172A;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .workflow-arrow {
        color: #1D4ED8;
        font-weight: 700;
        font-size: 1.05rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 0.35rem 0.5rem;
        border-radius: 6px;
        margin-bottom: 0.15rem;
    }
    @media (max-width: 768px) {
        .hero-banner h1 { font-size: 1.32rem; }
        .kpi-value { font-size: 1.25rem; }
        .workflow-grid { flex-direction: column; align-items: stretch; }
        .workflow-arrow { text-align: center; }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

NAV_PAGES = [
    "💳 Credit Risk Predictor",
    "📊 Analytics Dashboard",
    "🧠 Model Information",
    "🗂️ Dataset Information",
    "🔄 Project Methodology",
    "🕒 Prediction History",
]


@st.cache_resource
def get_cached_artifacts() -> dict:
    """Load and cache trained models, preprocessor, dataset, and evaluation outputs."""
    return load_artifacts()


def init_session_state() -> None:
    """Initialize session state keys for form defaults and prediction history."""
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    if "prediction_counter" not in st.session_state:
        st.session_state["prediction_counter"] = 0
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None
    for attr, meta in ATTRIBUTE_SCHEMA.items():
        key = f"input_{attr}"
        if key not in st.session_state:
            st.session_state[key] = meta["default"]


def apply_sample_profile(profile_name: str) -> None:
    """Populate session input state from a verified sample profile."""
    profile = SAMPLE_PROFILES[profile_name]
    for attr, value in profile.items():
        st.session_state[f"input_{attr}"] = value


def render_page_header(page_title: str, subtitle: str) -> None:
    """Render a consistent header banner across all application pages."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-kicker">{PROJECT_TITLE}</div>
            <h1>{page_title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    """Render a clean styled KPI card."""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_bar(good_prob: float, bad_prob: float) -> None:
    """Render a horizontal stacked probability indicator chart."""
    fig, ax = plt.subplots(figsize=(7.5, 1.35))
    ax.barh(["Probability"], [good_prob], color="#059669", height=0.55, label=f"Good Credit ({good_prob:.2f}%)")
    ax.barh(
        ["Probability"],
        [bad_prob],
        left=[good_prob],
        color="#DC2626",
        height=0.55,
        label=f"Bad Credit ({bad_prob:.2f}%)",
    )
    ax.set_xlim(0, 100)
    ax.set_xlabel("Estimated Class Probability (%)")
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    if good_prob >= 15:
        ax.text(good_prob / 2, 0, f"Good: {good_prob:.1f}%", va="center", ha="center", color="white", fontweight="bold")
    if bad_prob >= 15:
        ax.text(good_prob + bad_prob / 2, 0, f"Bad: {bad_prob:.1f}%", va="center", ha="center", color="white", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.45), ncol=2, frameon=False)
    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def render_predictor_page(artifacts: dict) -> None:
    """Render the interactive Credit Risk Prediction page (Phases 5, 6, 7)."""
    render_page_header(
        "Credit Risk Predictor",
        "Complete the 20 verified applicant attributes below to estimate credit risk using the saved preprocessing pipeline.",
    )

    st.info(
        "Educational Machine Learning Estimate: Predictions indicate statistical pattern similarity to historical "
        "UCI German Credit records and are not a guaranteed lending decision."
    )

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.6, 1.8, 0.9])
    with ctrl_col1:
        selected_model = st.selectbox(
            "Select Prediction Model *",
            options=["Logistic Regression", "Random Forest"],
            index=0,
            help="Logistic Regression is the preferred baseline model (78.00% test accuracy, 80.40% ROC-AUC).",
        )
    with ctrl_col2:
        selected_profile = st.selectbox(
            "Quick-Fill Sample Applicant Profile",
            options=list(SAMPLE_PROFILES.keys()),
            index=0,
            help="Pre-fill the form with verified profiles for rapid testing and demonstration.",
        )
    with ctrl_col3:
        st.write("")
        st.write("")
        if st.button("Load Sample", width="stretch"):
            apply_sample_profile(selected_profile)
            st.toast(f"Loaded: {selected_profile}")

    st.caption("Fields marked with `*` are required for model scoring.")

    with st.form("credit_prediction_form"):
        user_input = {}
        for section in SECTIONS:
            st.subheader(section)
            section_attrs = [
                attr for attr in FEATURE_ORDER if ATTRIBUTE_SCHEMA[attr]["section"] == section
            ]
            col_left, col_right = st.columns(2)

            for idx, attr in enumerate(section_attrs):
                meta = ATTRIBUTE_SCHEMA[attr]
                target_col = col_left if idx % 2 == 0 else col_right
                state_key = f"input_{attr}"

                with target_col:
                    if meta["type"] == "numeric":
                        user_input[attr] = st.number_input(
                            f"{meta['label']} *",
                            min_value=int(meta["min"]),
                            max_value=int(meta["max"]),
                            step=int(meta["step"]),
                            key=state_key,
                            help=meta["tooltip"],
                        )
                    else:
                        codes = list(meta["options"].keys())
                        user_input[attr] = st.selectbox(
                            f"{meta['label']} *",
                            options=codes,
                            format_func=lambda c, opts=meta["options"]: f"{opts[c]} ({c})",
                            key=state_key,
                            help=meta["tooltip"],
                        )
            st.divider()

        submitted = st.form_submit_button(
            "Predict Credit Risk",
            type="primary",
            width="stretch",
        )

    if submitted:
        try:
            with st.spinner("Applying saved preprocessing pipeline and running inference..."):
                next_id = st.session_state["prediction_counter"] + 1
                result = predict_credit_risk(
                    user_input=user_input,
                    model_name=selected_model,
                    preprocessor=artifacts["preprocessor"],
                    models=artifacts["models"],
                    prediction_id=next_id,
                )
            st.session_state["prediction_counter"] = next_id
            st.session_state["last_prediction"] = result
            st.session_state["prediction_history"].insert(0, result)
        except ValueError as val_err:
            st.error(f"Input Validation Error: {val_err}")
        except Exception as exc:
            st.error(f"Prediction failed safely: {exc}")

    result = st.session_state.get("last_prediction")
    if result:
        st.subheader(f"Prediction Result (ID #{result['prediction_id']})")
        if result["prediction_code"] == 0:
            st.markdown(
                f"""
                <div class="result-good">
                    <h3 style="margin:0; color:#065F46;">GOOD CREDIT — {result['risk_tier']}</h3>
                    <p style="margin:0.35rem 0 0 0; color:#047857;">
                        Model: <strong>{result['model_name']}</strong> | Estimated Good Credit Probability:
                        <strong>{result['good_credit_prob']:.2f}%</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-bad">
                    <h3 style="margin:0; color:#991B1B;">BAD CREDIT — {result['risk_tier']}</h3>
                    <p style="margin:0.35rem 0 0 0; color:#B91C1C;">
                        Model: <strong>{result['model_name']}</strong> | Estimated Bad Credit Probability:
                        <strong>{result['bad_credit_prob']:.2f}%</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Predicted Class", result["prediction_label"], f"Model: {result['model_name']}")
        with m2:
            render_kpi_card("Good Credit Prob.", f"{result['good_credit_prob']:.2f}%", "Class 0 likelihood")
        with m3:
            render_kpi_card("Bad Credit Prob.", f"{result['bad_credit_prob']:.2f}%", "Class 1 default risk")
        with m4:
            render_kpi_card("Risk Indicator", result["risk_tier"].replace(" Estimated Risk", ""), result["timestamp"])

        st.write("")
        render_probability_bar(result["good_credit_prob"], result["bad_credit_prob"])

        st.caption(
            "Educational Disclaimer: These probabilities are uncalibrated classifier outputs based on historical "
            "UCI German Credit patterns and must not be used as a real or guaranteed lending decision."
        )

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            try:
                pdf_bytes = generate_prediction_pdf(result)
                st.download_button(
                    label="Download PDF Prediction Report",
                    data=pdf_bytes,
                    file_name=f"credit_report_{result['prediction_id']}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"PDF export unavailable: {exc}")
        with dl_col2:
            try:
                csv_bytes = generate_prediction_csv([result])
                st.download_button(
                    label="Download Prediction CSV Report",
                    data=csv_bytes,
                    file_name=f"credit_report_{result['prediction_id']}.csv",
                    mime="text/csv",
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"CSV export unavailable: {exc}")

        exp_col1, exp_col2 = st.columns([1, 1.2])
        with exp_col1:
            st.markdown("#### Key Influencing Model Drivers")
            if result["drivers"]:
                st.dataframe(pd.DataFrame(result["drivers"]), width="stretch", hide_index=True)
            else:
                st.write("No driver breakdown available for this model.")
        with exp_col2:
            st.markdown("#### Applicant Input Summary")
            summary_df = pd.DataFrame(result["input_summary"])[["Field", "Input Value", "Attribute"]]
            st.dataframe(summary_df, width="stretch", hide_index=True, height=280)


def render_dashboard_page(artifacts: dict) -> None:
    """Render the Financial Analytics & Model Evaluation Dashboard (Phase 4)."""
    render_page_header(
        "Analytics Dashboard",
        "Baseline test evaluation, interactive model comparisons, confusion matrices, ROC curves, and dataset distribution.",
    )

    eval_summary = artifacts["eval_summary"]
    comparison_df = artifacts["comparison_df"]
    train_vs_test_df = artifacts["train_vs_test_df"]
    raw_df = artifacts["raw_df"]
    dataset_info = eval_summary.get("dataset", {})

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Total Records", f"{dataset_info.get('total_records', len(raw_df)):,}", "UCI Dataset 144")
    with k2:
        render_kpi_card("Train Records", f"{dataset_info.get('train_records', 800):,}", "80% Stratified")
    with k3:
        render_kpi_card("Test Records", f"{dataset_info.get('test_records', 200):,}", "20% Held-out")
    with k4:
        render_kpi_card("Trained Models", "2", "LR & Random Forest")
    with k5:
        render_kpi_card("Preferred Model", "Logistic Reg.", "Baseline winner")
    with k6:
        render_kpi_card("Preferred Accuracy", "78.00%", "ROC-AUC: 80.40%")

    st.write("")
    if not comparison_df.empty:
        st.subheader("Baseline Model Performance (Test Set, n = 200)")
        st.markdown(
            """
            <div class="preferred-badge">
                <strong>Preferred Baseline: Logistic Regression</strong> — Selected based on stronger overall test
                performance (<strong>78.00% Accuracy</strong>, <strong>53.33% Recall</strong>,
                <strong>59.26% F1-Score</strong>, and <strong>80.40% ROC-AUC</strong>). While Random Forest achieves
                slightly higher Precision (<strong>67.65%</strong> vs. <strong>66.67%</strong>), it suffers from
                notably lower Recall (<strong>38.33%</strong> vs. <strong>53.33%</strong>) and F1-Score
                (<strong>48.94%</strong> vs. <strong>59.26%</strong>).
            </div>
            """,
            unsafe_allow_html=True,
        )

        for _, row in comparison_df.iterrows():
            badge = " (Preferred Baseline)" if row["Model"] == "Logistic Regression" else ""
            st.markdown(f"**{row['Model']}{badge}**")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Accuracy", f"{row['Accuracy'] * 100:.2f}%")
            c2.metric("Precision", f"{row['Precision'] * 100:.2f}%")
            c3.metric("Recall", f"{row['Recall'] * 100:.2f}%")
            c4.metric("F1-Score", f"{row['F1-Score'] * 100:.2f}%")
            c5.metric("ROC-AUC", f"{row['ROC-AUC'] * 100:.2f}%")

        st.subheader("Interactive Model Comparison")
        chart_col, table_col = st.columns([1.35, 1])
        with chart_col:
            melted = comparison_df.melt(
                id_vars="Model",
                value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                var_name="Metric",
                value_name="Score",
            )
            melted["Percent"] = (melted["Score"] * 100).round(2)
            bar_chart = (
                alt.Chart(melted)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Metric:N", sort=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"], title="Evaluation Metric"),
                    y=alt.Y("Percent:Q", scale=alt.Scale(domain=[0, 100]), title="Score (%)"),
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(domain=["Logistic Regression", "Random Forest"], range=["#1E3A8A", "#D97706"]),
                    ),
                    xOffset="Model:N",
                    tooltip=[
                        alt.Tooltip("Model:N"),
                        alt.Tooltip("Metric:N"),
                        alt.Tooltip("Percent:Q", title="Score (%)", format=".2f"),
                    ],
                )
                .properties(height=340, title="Model Comparison Across Evaluation Metrics (Test Set)")
            )
            st.altair_chart(bar_chart, width="stretch")

        with table_col:
            formatted = comparison_df.copy()
            for col in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
                formatted[col] = (formatted[col] * 100).map(lambda v: f"{v:.2f}%")
            st.markdown("**Model Comparison Table**")
            st.dataframe(formatted, width="stretch", hide_index=True)

            comp_png = OUTPUTS_ROOT / "model_comparison_chart.png"
            if comp_png.exists():
                st.image(str(comp_png), caption="Saved Baseline Comparison Chart", width="stretch")

    st.subheader("Confusion Matrices (Test Set, n = 200)")
    cm_col1, cm_col2 = st.columns(2)
    with cm_col1:
        lr_cm_path = OUTPUTS_ROOT / "logistic_regression_confusion_matrix.png"
        if lr_cm_path.exists():
            st.image(
                str(lr_cm_path),
                caption="Logistic Regression — Actual Class (rows) vs Predicted Class (columns)",
                width="stretch",
            )
    with cm_col2:
        rf_cm_path = OUTPUTS_ROOT / "random_forest_confusion_matrix.png"
        if rf_cm_path.exists():
            st.image(
                str(rf_cm_path),
                caption="Random Forest — Actual Class (rows) vs Predicted Class (columns)",
                width="stretch",
            )

    st.subheader("ROC Curves & Dataset Class Distribution")
    roc_col, dist_col = st.columns(2)
    with roc_col:
        roc_dict = eval_summary.get("roc_curves", {})
        if roc_dict:
            roc_rows = []
            for m_name, info in roc_dict.items():
                label = f"{m_name} (AUC = {info['auc']:.4f})"
                for fpr_v, tpr_v in zip(info["fpr"], info["tpr"]):
                    roc_rows.append({"FPR": float(fpr_v), "TPR": float(tpr_v), "Curve": label})
            roc_df = pd.DataFrame(roc_rows)
            diag_df = pd.DataFrame({"FPR": [0.0, 1.0], "TPR": [0.0, 1.0]})

            roc_line = (
                alt.Chart(roc_df)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("FPR:Q", title="False Positive Rate (1 - Specificity)", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("TPR:Q", title="True Positive Rate (Sensitivity)", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("Curve:N", title="Model ROC-AUC", scale=alt.Scale(range=["#1E3A8A", "#D97706"])),
                    tooltip=[
                        alt.Tooltip("Curve:N", title="Model"),
                        alt.Tooltip("FPR:Q", format=".3f"),
                        alt.Tooltip("TPR:Q", format=".3f"),
                    ],
                )
            )
            diag_line = (
                alt.Chart(diag_df)
                .mark_line(strokeDash=[5, 5], color="#64748B")
                .encode(x="FPR:Q", y="TPR:Q")
            )
            st.altair_chart(
                (roc_line + diag_line).properties(height=340, title="ROC Curves Comparison (Test Set)"),
                width="stretch",
            )
        else:
            roc_png = OUTPUTS_ROOT / "roc_curves_comparison.png"
            if roc_png.exists():
                st.image(str(roc_png), caption="Combined ROC Curves (Test Set)", width="stretch")

    with dist_col:
        class_counts = raw_df["class"].value_counts().sort_index()
        good_n = int(class_counts.get(1, 0))
        bad_n = int(class_counts.get(2, 0))
        total_n = good_n + bad_n

        d1, d2 = st.columns(2)
        with d1:
            render_kpi_card("Good Credit (Class 1 -> 0)", f"{good_n:,}", f"{(good_n / total_n * 100):.1f}% of dataset")
        with d2:
            render_kpi_card("Bad Credit (Class 2 -> 1)", f"{bad_n:,}", f"{(bad_n / total_n * 100):.1f}% of dataset")

        dist_png = OUTPUTS_ROOT / "class_distribution.png"
        if dist_png.exists():
            st.image(str(dist_png), caption="Class Distribution Across Full, Train & Test Splits", width="stretch")

    if not train_vs_test_df.empty:
        st.subheader("Training vs Testing Generalization (Overfitting Diagnostics)")
        tvt1, tvt2 = st.columns([1.2, 1])
        with tvt1:
            disp_tvt = train_vs_test_df.copy()
            for col in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
                disp_tvt[col] = (disp_tvt[col] * 100).map(lambda v: f"{v:.2f}%")
            st.dataframe(disp_tvt, width="stretch", hide_index=True)
            st.warning(
                "Overfitting Note: Random Forest (`max_depth=None`) reaches 100.00% on training data but drops "
                "24.00% on test accuracy (76.00%). Logistic Regression shows minimal generalization gap (0.37%)."
            )
        with tvt2:
            tvt_png = OUTPUTS_ROOT / "train_vs_test_chart.png"
            if tvt_png.exists():
                st.image(str(tvt_png), caption="Train vs Test Accuracy & ROC-AUC", width="stretch")


def render_model_info_page(artifacts: dict) -> None:
    """Render the Model Information page (Phase 6D)."""
    render_page_header(
        "Model Information",
        "Algorithms, hyperparameters, training/testing sizes, baseline selection rationale, and model limitations.",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Training Dataset Size", "800", "Stratified 80% split")
    with k2:
        render_kpi_card("Testing Dataset Size", "200", "Stratified 20% split")
    with k3:
        render_kpi_card("Processed Features", "61", "7 numeric + 54 one-hot")
    with k4:
        render_kpi_card("Preferred Baseline", "Logistic Reg.", "78.00% Acc / 80.40% AUC")

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Logistic Regression (Preferred Baseline)")
        st.markdown(
            """
            - **How It Works:** Linear classifier modeling the log-odds of Bad Credit (`1`) vs. Good Credit (`0`) with L2 regularization.
            - **Artifact & Params:** `models/logistic_model.pkl` (`max_iter=2000`, `C=1.0`, `random_state=42`).
            - **Baseline Test Metrics:** Accuracy `78.00%`, Precision `66.67%`, Recall `53.33%`, F1-Score `59.26%`, ROC-AUC `80.40%`.
            - **Why Preferred:** Highest ROC-AUC (`80.40%`), higher Bad Credit Recall (`53.33%` vs. `38.33%`), and `0.37%` train-test gap.
            """
        )
    with c2:
        st.markdown("### Random Forest Classifier")
        st.markdown(
            """
            - **How It Works:** Ensemble of `200` bootstrap decision trees averaging class probabilities across non-linear splits.
            - **Artifact & Params:** `models/random_forest_model.pkl` (`n_estimators=200`, `max_depth=None`, `class_weight="balanced"`, `random_state=42`).
            - **Baseline Test Metrics:** Accuracy `76.00%`, Precision `67.65%`, Recall `38.33%`, F1-Score `48.94%`, ROC-AUC `79.49%`.
            - **Generalization Note:** Unconstrained tree depth (`max_depth=None`) overfits the `800` training samples (`100.00%` train accuracy).
            """
        )

    cv_df = artifacts["cv_df"]
    if not cv_df.empty:
        st.subheader("Independent 5-Fold Stratified Cross-Validation (Training Split Only, n = 800)")
        st.dataframe(cv_df, width="stretch", hide_index=True)

    st.subheader("Model Limitations")
    st.markdown(
        """
        - **Sample Size (`1,000` records):** Small tabular sample introduces cross-fold variance (`±5.34%` ROC-AUC std).
        - **Historical Vintage (`1994`):** Financial amounts are denominated in Deutsche Marks (`DM`) and reflect historical credit profiles.
        - **Threshold & Calibration:** Default `0.50` threshold limits minority-class Recall under `70/30` class imbalance; scores are uncalibrated.
        - **Demographic Attributes:** `Attribute9` (personal status/sex) and `Attribute20` (foreign worker) exist in the UCI schema and require fairness review before production use.
        """
    )


def render_dataset_info_page(artifacts: dict) -> None:
    """Render the Dataset Information page (Phase 6E)."""
    render_page_header(
        "Dataset Information",
        "UCI Statlog (German Credit Data, ID 144) — attributes, class balance, split details, and preprocessing summary.",
    )

    raw_df = artifacts["raw_df"]
    class_counts = raw_df["class"].value_counts().sort_index()
    good_n = int(class_counts.get(1, 0))
    bad_n = int(class_counts.get(2, 0))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Dataset Source", "UCI ID 144", "Statlog German Credit")
    with c2:
        render_kpi_card("Total Records", f"{raw_df.shape[0]:,}", f"{int(raw_df.duplicated().sum())} duplicates, {int(raw_df.isnull().sum().sum())} missing")
    with c3:
        render_kpi_card("Features", "20 -> 61", "7 numeric, 13 categorical")
    with c4:
        render_kpi_card("Target Classes", f"{good_n} / {bad_n}", "Good (0): 70% | Bad (1): 30%")

    st.subheader("Preprocessing & Split Overview")
    st.markdown(
        """
        - **Target Encoding:** Original UCI `class = 1` (Good Credit) → `0`; `class = 2` (Bad Credit) → `1`.
        - **Train/Test Split:** Stratified `80/20` split (`800` training / `200` testing, `random_state=42`) performed **before** fitting transformers.
        - **Numerical Pipeline (`7` features):** `SimpleImputer(strategy="median")` + `StandardScaler()`.
        - **Categorical Pipeline (`13` features):** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` (`54` binary columns).
        """
    )

    st.subheader("Verified 20-Attribute Schema")
    schema_rows = [
        {
            "Attribute": attr,
            "Group": meta["section"],
            "Field Name": meta["label"],
            "Type": meta["type"].title(),
            "Description": meta["tooltip"],
        }
        for attr, meta in ATTRIBUTE_SCHEMA.items()
    ]
    st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

    st.subheader("Raw Dataset Preview (First 10 Rows)")
    st.dataframe(raw_df.head(10), width="stretch")


def render_methodology_page() -> None:
    """Render the Project Methodology page with visual workflow diagram (Phase 6F)."""
    render_page_header(
        "Project Methodology",
        "End-to-end Machine Learning architecture from UCI data ingestion to validated Streamlit prediction.",
    )

    st.subheader("End-to-End Machine Learning Workflow")
    st.markdown(
        """
        <div class="workflow-grid">
            <div class="workflow-step">1. Dataset</div><span class="workflow-arrow">→</span>
            <div class="workflow-step">2. Data Inspection</div><span class="workflow-arrow">→</span>
            <div class="workflow-step">3. Data Cleaning</div><span class="workflow-arrow">→</span>
            <div class="workflow-step">4. Preprocessing</div><span class="workflow-arrow">→</span>
            <div class="workflow-step">5. Train/Test Split</div><span class="workflow-arrow">→</span>
            <div class="workflow-step">6. Model Training</div><span class="workflow-arrow">→</span>
            <div class="workflow-step">7. Model Evaluation</div><span class="workflow-arrow">→</span>
            <div class="workflow-step">8. Credit Risk Prediction</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stages = [
        ("1. Dataset (`load_data.py`)", "Downloads UCI Statlog German Credit (`id=144`) via `ucimlrepo` and saves `data/raw/credit_data.csv` (`1,000 × 21`)."),
        ("2. Data Inspection (`inspect_data.py`)", "Audits shapes, dtypes, missing values (`0`), duplicate rows (`0`), summary statistics, and `70/30` class balance."),
        ("3. Data Cleaning (`preprocess_data.py`)", "Deduplicates rows and maps target `class` (`1 → 0`, `2 → 1`) with strict label verification."),
        ("4. Train/Test Split & 5. Preprocessing (`preprocess_data.py`)", "Performs stratified `80/20` split (`800`/`200`) BEFORE fitting `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`), preventing data leakage and producing `61` features."),
        ("6. Model Training (`train_model.py`)", "Fits `LogisticRegression(max_iter=2000)` and `RandomForestClassifier(n_estimators=200, class_weight='balanced')` on training data only."),
        ("7. Model Evaluation (`evaluate_model.py`)", "Computes Train/Test metrics, Confusion Matrices, ROC Curves, Classification Reports, and independent 5-fold CV on training data."),
        ("8. Credit Risk Prediction (`app.py` + `credit_utils.py`)", "Validates user inputs, applies `models/preprocessor.pkl`, runs inference, logs in-memory session history, and exports PDF/CSV reports."),
    ]
    for title, desc in stages:
        st.markdown(f"- **{title}:** {desc}")


def render_history_page() -> None:
    """Render session-state prediction history and CSV export (Phase 6A-B)."""
    render_page_header(
        "Prediction History",
        "In-memory session prediction log (never written to disk or external databases).",
    )

    history = st.session_state.get("prediction_history", [])
    if not history:
        st.info("No predictions recorded in this session yet. Submit an application on the Credit Risk Predictor page.")
        return

    good_count = sum(1 for item in history if item["prediction_code"] == 0)
    bad_count = len(history) - good_count
    avg_bad_prob = sum(item["bad_credit_prob"] for item in history) / len(history)

    h1, h2, h3, h4 = st.columns(4)
    with h1:
        render_kpi_card("Total Predictions", str(len(history)))
    with h2:
        render_kpi_card("Good Credit", str(good_count))
    with h3:
        render_kpi_card("Bad Credit", str(bad_count))
    with h4:
        render_kpi_card("Avg. Bad Risk Prob.", f"{avg_bad_prob:.2f}%")

    st.write("")
    history_rows = [
        {
            "Prediction ID": item.get("prediction_id", idx),
            "Timestamp": item["timestamp"],
            "Selected Model": item["model_name"],
            "Prediction Result": item["prediction_label"],
            "Good Credit Prob (%)": item["good_credit_prob"],
            "Bad Credit Prob (%)": item["bad_credit_prob"],
        }
        for idx, item in enumerate(history, start=1)
    ]
    st.dataframe(pd.DataFrame(history_rows), width="stretch", hide_index=True)

    b1, b2 = st.columns(2)
    with b1:
        st.download_button(
            label="Download Prediction History (CSV)",
            data=generate_prediction_csv(history),
            file_name="credit_prediction_history.csv",
            mime="text/csv",
            width="stretch",
        )
    with b2:
        if st.button("Clear Session History", width="stretch"):
            st.session_state["prediction_history"] = []
            st.rerun()


def main() -> None:
    """Entry point for the Credit Scoring Streamlit application."""
    init_session_state()

    try:
        artifacts = get_cached_artifacts()
    except Exception as exc:
        st.error(f"Failed to load required model or dataset artifacts: {exc}")
        st.stop()

    with st.sidebar:
        st.title("💳 Credit Scoring AI")
        st.caption("UCI Statlog German Credit • ML Project")
        selected_page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            index=0,
        )
        st.divider()
        st.markdown("**Active Baseline Summary**")
        st.write("Preferred: `Logistic Regression`")
        st.write("Test Accuracy: `78.00%` | AUC: `80.40%`")
        st.write(f"Session Predictions: `{len(st.session_state['prediction_history'])}`")
        st.caption("Privacy: Session history stays in memory only and is never saved to disk.")

    if selected_page == "💳 Credit Risk Predictor":
        render_predictor_page(artifacts)
    elif selected_page == "📊 Analytics Dashboard":
        render_dashboard_page(artifacts)
    elif selected_page == "🧠 Model Information":
        render_model_info_page(artifacts)
    elif selected_page == "🗂️ Dataset Information":
        render_dataset_info_page(artifacts)
    elif selected_page == "🔄 Project Methodology":
        render_methodology_page()
    elif selected_page == "🕒 Prediction History":
        render_history_page()


if __name__ == "__main__":
    main()
