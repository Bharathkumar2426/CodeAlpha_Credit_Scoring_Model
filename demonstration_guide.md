# Final Demonstration & Verification Guide
## AI-Based Credit Scoring and Risk Prediction System

---

## 1. Exact Commands to Run the Project

Activate or invoke the project virtual environment directly from `D:\COLLEGE\Project\Credit_Scoring_Model`:

```powershell
# 1. Inspect raw dataset
.\.venv\Scripts\python.exe inspect_data.py

# 2. Run comprehensive model evaluation & generate all dashboard charts/reports
.\.venv\Scripts\python.exe evaluate_model.py

# 3. Run automated test suite (data, preprocessing, models, validation, PDF/CSV, Streamlit AppTest)
.\.venv\Scripts\python.exe tests\test_suite.py

# 4. Launch the Streamlit application
.\.venv\Scripts\python.exe -m streamlit run app.py
```

*(Note: `models/preprocessor.pkl`, `models/logistic_model.pkl`, `models/random_forest_model.pkl`, and `data/processed/processed_data.pkl` are already pre-generated and verified; do not overwrite them unless intentionally retraining.)*

---

## 2. Live Application Demonstration Workflow (10-Point Walkthrough)

1. **Problem Being Solved:** Explain how lenders balance approval growth against default losses by estimating credit default probability from applicant profiles.
2. **Dataset Used:** Open the **Dataset Information** page in the sidebar to show the UCI Statlog German Credit dataset (`ID 144`, `1,000` records, `20` attributes, `70%` Good / `30%` Bad target balance, `0` missing values).
3. **Data Preprocessing:** Open **Project Methodology** to walk through deduplication, `class` mapping (`1 -> 0`, `2 -> 1`), stratified `80/20` split (`800` train / `200` test) before fitting `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`), yielding `61` features saved in `models/preprocessor.pkl`.
4. **Model Training:** Open **Model Information** to compare **Logistic Regression** (`max_iter=2000`) and **Random Forest** (`n_estimators=200, max_depth=None, class_weight="balanced"`), plus independent 5-fold CV on the training split.
5. **Model Comparison & Overfitting:** Switch to **Analytics Dashboard** to highlight why Logistic Regression is preferred (`78.00%` accuracy, `80.40%` ROC-AUC, `53.33%` Bad Credit recall, `0.37%` train-test gap) versus Random Forest (`76.00%` accuracy, `79.49%` ROC-AUC, `38.33%` recall, `24.00%` overfitting gap).
6. **Credit Risk Prediction (Live Demo):** Return to **Credit Risk Predictor**:
   - Select **Low-Risk Profile (Likely Good Credit)** -> click **Load Sample** -> click **Predict Credit Risk** -> observe **GOOD CREDIT**, probability bar, key model drivers, and download PDF/CSV report.
   - Select **High-Risk Profile (Likely Bad Credit)** -> click **Load Sample** -> click **Predict Credit Risk** -> observe **BAD CREDIT** classification and elevated default probability.
   - Switch model dropdown to **Random Forest** and re-score to compare model behavior.
7. **Dashboard Visualizations:** Show the Model Comparison bar chart, Class Distribution chart, side-by-side Confusion Matrices, Combined ROC Curves, and Train-vs-Test Overfitting chart.
8. **Session History & Privacy:** Open **Prediction History** to verify in-memory logging of both predictions, export full history to CSV, and note zero disk persistence of applicant inputs.
9. **Project Limitations:** Discuss historical 1994 German Credit vintage (`DM`), `1,000`-row sample size, uncalibrated scores, and demographic attributes (`Attribute9`, `Attribute20`).
10. **Future Improvements:** Highlight threshold tuning using cost matrices, regularized/tuned gradient boosting, probability calibration, and fairness auditing.

---

## 3. Sample Prediction Test Cases

| Test Case | Profile Selection | Model | Expected Outcome | Purpose |
|---|---|---|---|---|
| **TC-1** | `Low-Risk Profile (Likely Good Credit)` | `Logistic Regression` | `Good Credit` (Good Prob > 80%) | Verify low-risk applicant approval signal (`A14`, `A34`, `A64`, `12` mo, `1,500` DM) |
| **TC-2** | `High-Risk Profile (Likely Bad Credit)` | `Logistic Regression` | `Bad Credit` (Bad Prob > 75%) | Verify high-risk default detection (`A11`, `A30`, `A61`, `48` mo, `11,500` DM) |
| **TC-3** | `Baseline / Median Applicant` | `Random Forest` | Valid prediction + Good/Bad probs sum to `100%` | Verify secondary model parity through identical `preprocessor.pkl` |
| **TC-4** | Out-of-range duration (`500`) or invalid code (`INVALID`) | Either | Validation error raised cleanly | Verify numerical bounds and categorical validation |

---

## 4. Dashboard & Screenshot Capture Checklist

### Dashboard Verification Checklist
- [ ] Sidebar shows all 6 navigation pages and active baseline summary
- [ ] KPI cards display `1,000` Total, `800 / 200` Split, `2` Models, `Logistic Reg.`, `78.00% / 80.40%`
- [ ] All 6 evaluation charts render cleanly without clipping
- [ ] Good Credit and Bad Credit predictions render distinct styled cards and probability bar
- [ ] PDF and CSV downloads produce valid, non-empty files
- [ ] Session Prediction History updates after each prediction and exports CSV

### Recommended Screenshots for Internship Submission
1. `01_predictor_form.png` — Applicant form sections with human-readable dropdown labels
2. `02_good_credit_result.png` — Good Credit result card, probability bar, drivers, and download buttons
3. `03_bad_credit_result.png` — Bad Credit result card on high-risk sample
4. `04_dashboard_overview.png` — KPI cards, metric comparison table, and model comparison chart
5. `05_confusion_matrices_roc.png` — Side-by-side confusion matrices and combined ROC curve
6. `06_prediction_history.png` — Session prediction history table and CSV export
