# Credit Card Fraud Detection

An end-to-end imbalanced classification solution detecting fraudulent credit card transactions using `RobustScaler`, `SMOTE`, and a Tuned `XGBoost` pipeline, featuring real-time `TreeSHAP` log-odds attribution, threshold sensitivity tuning, batch CSV screening, and an interactive Streamlit web application.

## Dataset Summary

- **Source:** European Cardholder Credit Card Fraud dataset (`creditcard.csv`)
- **Total Records:** `284,807` transactions, `31` columns (`0` missing values)
- **Features (`30`):** `Time`, anonymized PCA components `V1`–`V28`, and `Amount`
- **Class Imbalance:** `284,315` Normal (`99.827%`) vs. `492` Fraud (`0.173%`)
- **Train / Test Split:** 80% / 20% stratified split (`227,845` train with `394` frauds / `56,962` test with `98` frauds)

## Preprocessing & Imbalance Handling

- **Feature Scaling:** `ColumnTransformer` applies `RobustScaler` to `['Time', 'Amount']` while passing `V1`–`V28` through unchanged.
- **Oversampling Inside Cross-Validation & Pipeline:** `imblearn.pipeline.Pipeline` wraps `SMOTE` so synthetic minority samples are generated strictly on training folds during `.fit()` and bypassed automatically during `.predict()` / `.predict_proba()`.

## Model Benchmarking (3-Fold Stratified Cross-Validation)

| Model | Mean F1-Score | Mean PR-AUC |
|-------|---------------|-------------|
| 1. Baseline LR (No SMOTE) | 0.7404 | 0.7537 |
| 2. SMOTE + Logistic Regression (`sampling_strategy=0.5`) | 0.1885 | 0.7515 |
| 3. SMOTE + XGBoost (`sampling_strategy=0.5`) | 0.4527 | 0.8201 |

Tuning `SMOTE(sampling_strategy=0.1)` with `XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1)` yielded the deployed pipeline (`models/credit_card_fraud_pipeline.pkl`).

## Final Test Results (SMOTE 0.1 + Tuned XGBoost)

Evaluated on the held-out test set (`56,962` transactions, `98` frauds):

- **ROC-AUC:** `0.9782`
- **PR-AUC (Precision-Recall AUC):** `0.8673`
- **Fraud Recall (Class 1):** `87%` (`0.87`)
- **Fraud Precision (Class 1):** `70%` (`0.70`)
- **Fraud F1-Score (Class 1):** `0.78`
- **Overall Accuracy:** `1.00`

## Project Structure

```text
04-Credit-Card-Fraud-Detection/
├── .streamlit/
│   └── config.toml
├── notebooks/
│   └── Credit_Card_Fraud.ipynb
├── models/
│   └── credit_card_fraud_pipeline.pkl
├── app.py
├── requirements.txt
└── README.md
```

## How to Run Locally

1. Navigate to the project directory:
   ```bash
   cd 04-Credit-Card-Fraud-Detection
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
