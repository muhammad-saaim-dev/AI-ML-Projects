# Titanic Survival Prediction

An end-to-end classification solution predicting passenger survival on the RMS Titanic using a Tuned Random Forest pipeline, exact decision-path feature attributions, what-if cabin interventions, batch manifest scoring, and an interactive Streamlit web application.

## Dataset Summary

- **Source:** Seaborn Titanic dataset (`sns.load_dataset('titanic')`)
- **Raw Records:** `891` passengers, `15` columns
- **Cleaned Features:** `8` input features after dropping redundant/high-null columns (`deck`, `embark_town`, `alive`, `class`, `who`, `adult_male`, `alone`) and engineering `FamilySize`:
  - **Numerical (`5`):** `age`, `fare`, `sibsp`, `parch`, `FamilySize` (`sibsp + parch + 1`)
  - **Categorical (`3`):** `pclass`, `sex`, `embarked`
- **Missing Values Handled Inside Pipeline:** `age` (177 missing → median imputation) and `embarked` (2 missing → most-frequent imputation)
- **Target Distribution:** `61.62%` Did Not Survive (`0`) vs. `38.38%` Survived (`1`)
- **Train / Test Split:** 80% / 20% stratified split (`712` training / `179` test passengers)

## Preprocessing Pipeline

- **Numerical Pipeline:** `SimpleImputer(strategy='median')` → `StandardScaler()`
- **Categorical Pipeline:** `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(drop='first', handle_unknown='ignore')`
- Combined via `ColumnTransformer` inside a Scikit-Learn `Pipeline` (`models/titanic_survival_pipeline.pkl`).

## Model Benchmarking (5-Fold Stratified Cross-Validation)

| Model | Mean Accuracy | Mean ROC-AUC |
|-------|---------------|--------------|
| Random Forest | 0.8006 | 0.8672 |
| Logistic Regression | 0.8034 | 0.8525 |
| SVM | 0.8202 | 0.8475 |
| Decision Tree | 0.8118 | 0.8429 |
| KNN | 0.7824 | 0.8364 |

After `GridSearchCV` hyperparameter tuning (`scoring='roc_auc'`), **Tuned Random Forest** (`max_depth=5`, `min_samples_split=5`, `n_estimators=100`) achieved a CV ROC-AUC of **`0.8783`** (vs. **`0.8606`** for Tuned SVM) and was exported to `models/titanic_survival_pipeline.pkl`.

## Final Test Results (Tuned Random Forest)

Evaluated on the held-out test set (`179` passengers):

- **ROC-AUC:** `0.8430`
- **Overall Accuracy:** `81%` (`0.81`)
- **Survived (Class 1, n=69):** Precision `0.86`, Recall `0.61`, F1-Score `0.71`
- **Did Not Survive (Class 0, n=110):** Precision `0.79`, Recall `0.94`, F1-Score `0.86`

## Project Structure

```text
03-Titanic-Survival-Prediction/
├── .streamlit/
│   └── config.toml
├── notebooks/
│   └── Titanic_survival_prediction.ipynb
├── models/
│   └── titanic_survival_pipeline.pkl
├── app.py
├── requirements.txt
└── README.md
```

## How to Run Locally

1. Navigate to the project directory:
   ```bash
   cd 03-Titanic-Survival-Prediction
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
