# Telco Customer Churn Prediction

An end-to-end machine learning solution that predicts telecom customer churn and provides actionable retention recommendations through an interactive Streamlit web application.

## Business Problem

Customer acquisition in the telecom industry is significantly more expensive than customer retention. Identifying customers who are likely to cancel their subscriptions allows retention teams to intervene proactively with targeted incentives—such as contract upgrades, payment method switches, or service bundles—before revenue is lost.

## Dataset Summary

- **Source:** Telco Customer Churn dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Raw Records:** 7,043 rows, 21 columns
- **Cleaned Records:** **7,032 records** (11 rows with missing `TotalCharges` removed; `customerID` dropped)
- **Features:** 19 raw input features (4 numerical: `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`; 15 categorical)
- **Target Distribution:** ~73.5% Non-Churn (`0`) vs. ~26.5% Churn (`1`)
- **Train / Test Split:** 80% / 20% stratified split (5,625 training / 1,407 test records)

## Exploratory Data Analysis Insights

- **Contract Type:** Month-to-month customers churn at a much higher rate than customers on 1-year or 2-year contracts.
- **Tenure:** Newer customers (especially within the first 12 months) are significantly more likely to churn.
- **Internet Service:** Fiber optic subscribers exhibit higher churn compared to DSL or no-internet customers, often linked to higher monthly charges and lack of add-on support services.
- **Payment Method:** Customers paying via Electronic check show noticeably higher churn than those enrolled in automatic bank transfers or credit card payments.

## Model Benchmarking

Models were evaluated using Stratified Cross-Validation on the preprocessed training set:

| Model | Mean ROC-AUC | Mean F1-Score |
|-------|--------------|---------------|
| Logistic Regression | 0.8461 | 0.5964 |
| XGBoost | 0.8291 | 0.5620 |
| Random Forest | 0.8271 | 0.5573 |
| KNN | 0.8160 | 0.5816 |
| SVM | 0.8011 | 0.5582 |

After hyperparameter tuning with `RandomizedSearchCV` (including `scale_pos_weight` to handle class imbalance), **Tuned XGBoost** achieved a cross-validated F1-Score of **0.6360** (vs. **0.6328** for Tuned Logistic Regression) and was selected for the final pipeline (`models/churn_prediction_pipeline.pkl`).

## Final Test Results (Tuned XGBoost)

Evaluated on the held-out test set (1,407 records):

- **ROC-AUC:** `0.8404`
- **Churn Recall (Class 1):** `82%`
- **Churn F1-Score (Class 1):** `0.62`
- **Overall Accuracy:** `73%`

## Top Churn Drivers

1. **Contract Type** (Month-to-month contracts carry the highest churn risk)
2. **Internet Service** (Fiber optic service)
3. **Payment Method** (Electronic check)
4. **Tenure** (Short customer tenure)

## Project Structure

```text
01-Telco-Customer-Churn-Prediction/
├── notebooks/
│   └── Customer_Churn_Prediction.ipynb
├── models/
│   └── churn_prediction_pipeline.pkl
├── app.py
├── requirements.txt
└── README.md
```

## How to Run Locally

1. Navigate to the project directory:
   ```bash
   cd 01-Telco-Customer-Churn-Prediction
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
