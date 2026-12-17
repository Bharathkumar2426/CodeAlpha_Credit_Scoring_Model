# AI-Based Credit Scoring & Risk Prediction System

An end-to-end machine learning credit risk assessment system and interactive Streamlit web application built on the **UCI Statlog (German Credit Data)** dataset.

## Live Deployment

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://codealphacreditscoringmodel-ycxunkpsd3jk3vaihygy3e.streamlit.app/)

- **Live App URL:** https://codealphacreditscoringmodel-ycxunkpsd3jk3vaihygy3e.streamlit.app/
- **Repository:** https://github.com/Bharathkumar2426/CodeAlpha_Credit_Scoring_Model

---

## Features

- **Real-Time Credit Risk Predictor:** Interactive 20-attribute applicant form with human-readable UCI category labels, sample applicant profiles, strict input validation, and probability breakdown.
- **Analytics Dashboard:** Visualizes class distribution, model comparison, confusion matrices, ROC curves, and train-vs-test generalization diagnostics.
- **Model & Dataset Explorer:** Inspects feature engineering, preprocessing pipeline details, and UCI Statlog dataset attributes.
- **Session Prediction History & Exports:** Tracks predictions in-session and supports one-click **PDF** and **CSV** report downloads.

---

## Dataset & Pipeline

- **Dataset:** UCI Machine Learning Repository — Statlog (German Credit Data), Dataset ID `144` (`1,000` records, `20` attributes: `7` numerical + `13` categorical, `0` missing values).
- **Target:** Binary classification — Good Credit (`0`, `70%`) vs. Bad Credit / Default Risk (`1`, `30%`).
- **Preprocessing (`models/preprocessor.pkl`):** Stratified `80/20` train/test split (`800` / `200`) prior to fitting a `ColumnTransformer` with median/mode imputation, `StandardScaler`, and `OneHotEncoder` (`20` attributes expanded to `61` features).

---

## Model Performance (Held-Out Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | **78.00%** | 66.67% | **53.33%** | **59.26%** | **80.40%** |
| Random Forest | 76.00% | **67.65%** | 38.33% | 48.94% | 79.49% |

---

## Project Structure

```text
CodeAlpha_Credit_Scoring_Model/
├── .streamlit/
│   └── config.toml             # Streamlit theme & server configuration
├── data/
│   ├── raw/credit_data.csv     # Raw UCI German Credit dataset
│   └── processed/              # Preprocessed train/test artifacts
├── models/
│   ├── preprocessor.pkl        # Fitted ColumnTransformer pipeline
│   ├── logistic_model.pkl      # Trained Logistic Regression model
│   └── random_forest_model.pkl # Trained Random Forest model
├── outputs/                    # Evaluation metrics, reports, and plots
├── tests/
│   └── test_suite.py           # Automated unit & integration tests
├── app.py                      # Streamlit web application entrypoint
├── credit_utils.py             # Shared schema, validation, inference & export helpers
├── load_data.py                # Dataset ingestion script
├── inspect_data.py             # Exploratory data inspection script
├── preprocess_data.py          # Preprocessing & train/test split script
├── train_model.py              # Model training script
├── evaluate_model.py           # Model evaluation & chart generation script
├── project_report.md           # Full technical project report
├── demonstration_guide.md      # Walkthrough & demo guide
└── requirements.txt            # Python dependencies
```

---

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/Bharathkumar2426/CodeAlpha_Credit_Scoring_Model.git
   cd CodeAlpha_Credit_Scoring_Model
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Run the test suite**
   ```bash
   python tests/test_suite.py
   ```

4. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```
