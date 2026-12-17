# AI-Based Credit Scoring and Risk Prediction System — Technical Project Report

---

## 1. Abstract

Credit risk assessment is a core operational challenge for financial institutions, requiring accurate discrimination between creditworthy borrowers and high-risk applicants. This internship project implements an end-to-end **AI-Based Credit Scoring and Risk Prediction System** built in Python using Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Joblib, and Streamlit on the **UCI Statlog (German Credit Data)** dataset (Dataset ID `144`, `1,000` records, `20` attributes). Following leakage-free preprocessing (`ColumnTransformer` with median/mode imputation, `StandardScaler`, and `OneHotEncoder` expanding `20` attributes to `61` features across a stratified `800`/`200` train/test split), two classification models were trained and evaluated: **Logistic Regression** and **Random Forest**. On the held-out `200`-record test set, Logistic Regression achieved **78.00% Accuracy**, **66.67% Precision**, **53.33% Recall**, **59.26% F1-Score**, and **80.40% ROC-AUC** with a minimal `0.37%` train-test accuracy gap, outperforming the unconstrained Random Forest baseline (`76.00%` Accuracy, `79.49%` ROC-AUC, `24.00%` train-test overfitting gap). The finalized system exposes a multi-page Streamlit financial analytics dashboard and real-time credit scoring interface featuring verified UCI attribute mappings, strict input validation, session prediction history, and downloadable PDF and CSV reports.

---

## 2. Introduction

Lending institutions evaluate loan applications to balance credit growth against default losses. Traditional rule-based underwriting relies on manual checklists and rigid scorecards that can be slow, inconsistent, and difficult to audit. Machine learning models learn statistical relationships across historical applicant profiles—such as checking account status, loan duration, credit amount, credit history, savings, employment tenure, and collateral—to produce reproducible probability estimates of default risk. This project delivers both a reproducible ML training/evaluation pipeline and an interactive decision-support web application designed for transparent internship demonstration.

---

## 3. Problem Statement

Given `20` historical financial, loan, employment, and demographic attributes for a loan applicant, the task is to formulate a binary classification system that predicts whether an applicant represents **Good Credit** (`class 1` mapped to `0`) or **Bad Credit / Default Risk** (`class 2` mapped to `1`), while addressing:
1. Mixed numerical (`7`) and categorical (`13`) features requiring consistent encoding between training and live inference.
2. Class imbalance (`70%` Good Credit vs. `30%` Bad Credit), where raw accuracy alone is insufficient and ROC-AUC, Recall, Precision, and F1-Score are critical.
3. Overfitting risk on small tabular datasets (`1,000` records).
4. Usability gaps when raw categorical codes (`A11`–`A202`) are exposed directly to end users without descriptions or validation.

---

## 4. Objectives

- Ingest and inspect the UCI Statlog German Credit dataset (`id=144`) reliably in Python.
- Build a leakage-free preprocessing pipeline (`models/preprocessor.pkl`) applied identically during training, evaluation, and live Streamlit inference.
- Train, preserve, and benchmark **Logistic Regression** and **Random Forest** models across Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, ROC Curves, and Train-vs-Test generalization checks.
- Deliver a clean, multi-page Streamlit financial analytics dashboard and interactive prediction console with validated human-readable inputs, probability visualization, session prediction history, and PDF/CSV report exports.
- Document architecture, verified empirical results, limitations, and demonstration workflows for technical review.

---

## 5. Existing System

In conventional or manual credit evaluation workflows:
- Underwriters review paper or spreadsheet forms manually against static heuristics.
- Legacy scripts often lack unified preprocessing artifacts, leading to training-serving skew or data leakage when scalers/encoders are fitted before train/test splitting.
- Initial project prototypes frequently expose raw UCI codes (`A11`, `A43`, `A152`) without domain labels, range checks, reporting exports, or model generalization diagnostics.

---

## 6. Proposed System

The proposed **AI-Based Credit Scoring and Risk Prediction System** resolves these issues through:
- **Unified Leakage-Free Pipeline:** Stratified `80/20` splitting prior to fitting `ColumnTransformer`, persisted in `models/preprocessor.pkl`.
- **Comparative Evaluation & Overfitting Diagnostics:** Automated generation of test metrics (`outputs/model_comparison.csv`), train-vs-test comparison (`outputs/train_vs_test_comparison.csv`), independent 5-fold training cross-validation (`outputs/cv_validation_results.csv`), classification reports, confusion matrices, and ROC curves.
- **Professional Streamlit Application (`app.py` + `credit_utils.py`):**
  - Six-page sidebar navigation (`Credit Risk Predictor`, `Analytics Dashboard`, `Model Information`, `Dataset Information`, `Project Methodology`, `Prediction History`).
  - Human-readable dropdown labels mapped internally to exact UCI codes (`A11`–`A202`).
  - Strict schema/range validation, probability bar visualization, model driver explanations, in-memory session history, and one-click PDF & CSV report downloads.

---

## 7. Dataset Details

- **Source:** UCI Machine Learning Repository — Statlog (German Credit Data), Dataset ID `144` (fetched via `ucimlrepo`).
- **Saved Raw File:** `data/raw/credit_data.csv`
- **Total Records:** `1,000` (`0` duplicate rows, `0` missing values)
- **Train / Test Split:** Stratified `80/20` split (`random_state=42`):
  - **Training Set:** `800` records (`560` Good Credit / `240` Bad Credit)
  - **Testing Set:** `200` records (`140` Good Credit / `60` Bad Credit)
- **Target Encoding:**
  - UCI `class = 1` (Good Credit) → `0` (`700` records, `70.0%`)
  - UCI `class = 2` (Bad Credit) → `1` (`300` records, `30.0%`)
- **Feature Dimensionality:** `20` original attributes (`7` numerical + `13` categorical) → `61` processed features after one-hot encoding and scaling.

---

## 8. Dataset Attributes

| Attribute | Field Description | Type | Values / Range |
|---|---|---|---|
| `Attribute1` | Status of existing checking account | Categorical | `A11` (<0 DM), `A12` (0–<200 DM), `A13` (>=200 DM), `A14` (none) |
| `Attribute2` | Duration in months | Numerical (int) | `4` to `72` months |
| `Attribute3` | Credit history | Categorical | `A30` to `A34` |
| `Attribute4` | Purpose of loan | Categorical | `A40`–`A46`, `A48`–`A410` (10 categories present) |
| `Attribute5` | Credit amount | Numerical (int) | `250` to `18,424` DM |
| `Attribute6` | Savings account / bonds | Categorical | `A61` (<100 DM) to `A65` (unknown/none) |
| `Attribute7` | Present employment since | Categorical | `A71` (unemployed) to `A75` (>=7 yrs) |
| `Attribute8` | Installment rate (% of disposable income) | Numerical (int) | `1` to `4` |
| `Attribute9` | Personal status and sex | Categorical | `A91` to `A94` |
| `Attribute10` | Other debtors / guarantors | Categorical | `A101` (none), `A102` (co-applicant), `A103` (guarantor) |
| `Attribute11` | Present residence since | Numerical (int) | `1` to `4` |
| `Attribute12` | Property ownership | Categorical | `A121` (real estate) to `A124` (unknown/none) |
| `Attribute13` | Age in years | Numerical (int) | `19` to `75` years in raw dataset |
| `Attribute14` | Other installment plans | Categorical | `A141` (bank), `A142` (stores), `A143` (none) |
| `Attribute15` | Housing type | Categorical | `A151` (rent), `A152` (own), `A153` (for free) |
| `Attribute16` | Number of existing credits at this bank | Numerical (int) | `1` to `4` |
| `Attribute17` | Job / skill classification | Categorical | `A171` to `A174` |
| `Attribute18` | Number of dependents | Numerical (int) | `1` to `2` |
| `Attribute19` | Telephone registration | Categorical | `A191` (none), `A192` (registered) |
| `Attribute20` | Foreign worker status | Categorical | `A201` (yes), `A202` (no) |

---

## 9. Data Preprocessing

Implemented in `preprocess_data.py`:
1. **Deduplication & Target Mapping:** Drops duplicate rows (`0` found) and maps `class` (`1 → 0`, `2 → 1`) with validation for unexpected labels.
2. **Stratified Train/Test Split First:** Splits `X, y` into `80%` train (`800`) and `20%` test (`200`) using `stratify=y, random_state=42` prior to fitting any transformer to eliminate data leakage.
3. **Numerical Pipeline (`7` features):** `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
4. **Categorical Pipeline (`13` features):** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`, expanding to `54` binary indicator columns (`7 + 54 = 61` total features).
5. **Persistence:** Saves `models/preprocessor.pkl` and `data/processed/processed_data.pkl`.

---

## 10. Machine Learning Algorithms

### 10.1 Logistic Regression (Preferred Baseline)
- **Configuration:** `LogisticRegression(max_iter=2000, random_state=42)` (L2-regularized linear classifier).
- **Strengths:** High interpretability via linear log-odds coefficients, strong resistance to overfitting on `800` training samples, and well-ordered probability rankings (`80.40%` ROC-AUC).

### 10.2 Random Forest Classifier
- **Configuration:** `RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42, class_weight="balanced")`.
- **Characteristics:** Ensemble of `200` bootstrap decision trees capturing non-linear feature interactions. Because `max_depth=None` imposes no tree depth constraint, it memorizes the training set (`100.00%` training accuracy) and suffers a generalization gap on the held-out test set.

---

## 11. System Architecture

```text
+-----------------------+      +------------------------+      +-------------------------+
| UCI Dataset (ID 144)  | ---> | load_data.py           | ---> | data/raw/credit_data.csv|
+-----------------------+      +------------------------+      +-------------------------+
                                                                            |
                                                                            v
+-----------------------+      +------------------------+      +-------------------------+
| models/               | <--- | preprocess_data.py     | <--- | inspect_data.py         |
|  - preprocessor.pkl   |      | (80/20 Stratified)     |      | (EDA & Quality Checks)  |
+-----------------------+      +------------------------+      +-------------------------+
            |                               |
            |                               v
            |                  +------------------------+      +-------------------------+
            |                  | data/processed/        | ---> | train_model.py          |
            |                  |  - processed_data.pkl  |      | -> logistic_model.pkl   |
            |                  +------------------------+      | -> random_forest_model.pkl|
            |                               |                  +-------------------------+
            |                               v                               |
            |                  +------------------------+                   |
            |                  | evaluate_model.py      | <-----------------+
            |                  | -> outputs/*.csv, *.png|
            |                  +------------------------+
            |                               |
            v                               v
+---------------------------------------------------------------------------------------+
| Streamlit Application (app.py + credit_utils.py)                                      |
|  - Validated Prediction Form (20 UCI attrs)  - Analytics Dashboard & Charts           |
|  - Good/Bad Probabilities + Drivers          - Session History + PDF/CSV Downloads    |
+---------------------------------------------------------------------------------------+
```

---

## 12. Implementation Methodology

1. **Data Ingestion (`load_data.py`):** Programmatically fetches UCI dataset `144`, combines features and target, and exports `data/raw/credit_data.csv`.
2. **Inspection (`inspect_data.py`):** Prints shape, dtypes, missing values, duplicates, summary statistics, and target distribution.
3. **Preprocessing (`preprocess_data.py`):** Fits `ColumnTransformer` strictly on `X_train` and exports `models/preprocessor.pkl` and `data/processed/processed_data.pkl`.
4. **Model Training (`train_model.py`):** Fits Logistic Regression and Random Forest on `X_train, y_train` and saves `.pkl` artifacts in `models/`.
5. **Evaluation (`evaluate_model.py`):** Evaluates both saved models on Train and Test splits, computes independent 5-fold stratified CV on `X_train`, and exports CSV/JSON reports and PNG charts to `outputs/`.
6. **Application & Utilities (`credit_utils.py`, `app.py`):** Implements verified attribute mappings, input validation, feature driver extraction, session state history, PDF/CSV export, and a 6-page Streamlit financial dashboard.

---

## 13. Model Evaluation

### 13.1 Held-Out Test Set Performance (`n = 200`, `140` Good / `60` Bad)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression (Preferred)** | **78.00%** | 66.67% | **53.33%** | **59.26%** | **80.40%** |
| Random Forest | 76.00% | **67.65%** | 38.33% | 48.94% | 79.49% |

### 13.2 Training vs. Testing Performance (Overfitting Analysis)

| Model | Split | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | Train (`n=800`) | 78.38% | 69.59% | 49.58% | 57.91% | 83.29% |
| Logistic Regression | Test (`n=200`) | 78.00% | 66.67% | 53.33% | 59.26% | 80.40% |
| Random Forest | Train (`n=800`) | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Random Forest | Test (`n=200`) | 76.00% | 67.65% | 38.33% | 48.94% | 79.49% |

### 13.3 Independent 5-Fold Stratified Cross-Validation on Training Set (`n = 800`)

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC (Mean ± Std) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 73.75% | 58.33% | 43.33% | 49.40% | 77.08% ± 5.34% |
| Random Forest | 75.12% | 58.98% | 56.67% | 57.63% | 79.26% ± 4.06% |

### 13.4 Confusion Matrices (Test Set, `n = 200`)
- **Logistic Regression:** `[[124, 16], [28, 32]]` (True Good: `124`, False Bad: `16`, False Good: `28`, True Bad: `32`)
- **Random Forest:** `[[129, 11], [37, 23]]` (True Good: `129`, False Bad: `11`, False Good: `37`, True Bad: `23`)

---

## 14. Results and Discussion

- **Preferred Baseline Selection:** Logistic Regression outperforms Random Forest on the held-out test set across Accuracy (`78.00%` vs. `76.00%`), Recall (`53.33%` vs. `38.33%`), F1-Score (`59.26%` vs. `48.94%`), and ROC-AUC (`80.40%` vs. `79.49%`). In credit risk scoring, catching high-risk defaults (Recall on Bad Credit) is operationally critical: Logistic Regression identifies `32` of `60` defaults versus `23` of `60` for Random Forest.
- **Overfitting Diagnosis:** Random Forest exhibits a `24.00%` accuracy drop from Train (`100.00%`) to Test (`76.00%`) and a `20.51%` ROC-AUC drop (`100.00%` to `79.49%`), caused by `max_depth=None` memorizing noise across `61` sparse one-hot encoded features on `800` rows. Logistic Regression exhibits a `0.37%` accuracy gap (`78.38%` train vs. `78.00%` test), confirming strong generalization.

---

## 15. Dashboard Functionality

The Streamlit web application (`app.py`) provides six integrated modules:
1. **Credit Risk Predictor:** Model switcher (`Logistic Regression` / `Random Forest`), sample applicant profile loader, 4-section form with human-readable descriptions and tooltips, strict validation, Good/Bad credit probability cards, stacked probability bar chart, top model driver breakdown, applicant summary table, and downloadable PDF & CSV reports.
2. **Analytics Dashboard:** Dataset & model KPIs, test metrics comparison cards/table, model comparison bar chart, class distribution chart, side-by-side confusion matrices, combined ROC curves, and train-vs-test generalization charts.
3. **Model Information:** Model hyperparameters, baseline selection rationale, and 5-fold CV validation metrics.
4. **Dataset Information:** UCI Statlog German Credit metadata, class distribution summary, full 20-attribute schema table, and raw dataset preview.
5. **Project Methodology:** Step-by-step ML workflow and leakage-prevention architecture.
6. **Prediction History:** In-memory session prediction table, summary KPIs, full-history CSV export, and clear-history control.

---

## 16. Screenshots Placeholders

- **[Screenshot 1: Credit Risk Predictor — Input Form & Sample Loader]** (`[Insert screenshot of Predictor Form]`)
- **[Screenshot 2: Credit Risk Predictor — Good Credit Prediction, Probability Bar & PDF/CSV Downloads]** (`[Insert screenshot of Good Credit Output]`)
- **[Screenshot 3: Credit Risk Predictor — Bad Credit Prediction & Key Drivers]** (`[Insert screenshot of Bad Credit Output]`)
- **[Screenshot 4: Analytics Dashboard — KPIs, Metrics & Model Comparison Chart]** (`[Insert screenshot of Analytics Overview]`)
- **[Screenshot 5: Analytics Dashboard — Confusion Matrices & Combined ROC Curves]** (`[Insert screenshot of Confusion Matrices & ROC]`)
- **[Screenshot 6: Session Prediction History & Export Table]** (`[Insert screenshot of Prediction History Page]`)

---

## 17. Limitations

- **Historical Dataset Vintage & Currency:** UCI German Credit (`1994`) uses Deutsche Marks (`DM`) and historical demographic categories (e.g., `Attribute9` personal status/sex, `Attribute20` foreign worker) that require fairness review and re-calibration before real-world lending use.
- **Sample Size:** `1,000` total records (`200` test records) introduces variance across folds (`±5.34%` ROC-AUC std in 5-fold CV).
- **Default Probability Threshold & Calibration:** Standard `0.50` classification threshold limits Bad Credit recall (`53.33%`) under `70/30` class imbalance; probabilities are uncalibrated model scores.
- **Unconstrained Tree Baseline:** The preserved Random Forest baseline (`max_depth=None`) overfits training data.

---

## 18. Future Enhancements

- **Hyperparameter Tuning & Regularization:** Tune constrained Random Forest (`max_depth`, `min_samples_leaf`), Gradient Boosting / XGBoost, and Logistic Regression `C`/`class_weight` using nested cross-validation without leaking test data.
- **Cost-Sensitive Threshold Optimization:** Tune decision thresholds using the UCI German Credit cost matrix (false negative default cost = 5× false positive cost).
- **Probability Calibration & Fairness Auditing:** Apply Platt scaling / isotonic calibration and remove or audit sensitive demographic attributes (`Attribute9`, `Attribute20`) for regulatory compliance.
- **Batch Scoring & REST API:** Expose a FastAPI scoring endpoint alongside batch CSV scoring inside Streamlit.

---

## 19. Conclusion

The **AI-Based Credit Scoring and Risk Prediction System** successfully fulfills all technical and functional requirements for an internship-ready Machine Learning project. The pipeline preserves verified baseline metrics (**Logistic Regression: 78.00% Accuracy, 80.40% ROC-AUC**), diagnoses Random Forest overfitting quantitatively, maintains strict training-serving preprocessing parity via `models/preprocessor.pkl`, passes automated unit and Streamlit UI integration tests, and delivers a clean, auditable Streamlit financial analytics dashboard with PDF and CSV reporting.
