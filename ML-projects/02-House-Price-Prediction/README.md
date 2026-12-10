# California House Price Prediction

An end-to-end regression solution predicting median house values across California census districts with a Tuned XGBoost pipeline, TreeSHAP dollar attribution, geospatial visualization, and an interactive Streamlit web application.

## Dataset Summary

- **Source:** California Housing dataset (`sklearn.datasets.fetch_california_housing`)
- **Total Records:** **20,640 California districts** (no missing values)
- **Raw Features (8):** `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`
- **Target:** `MedHouseVal` (median district house value in `$100,000` units, capped at `$500,000`)
- **Train / Test Split:** 80% / 20% (`16,512` training / `4,128` test districts)

## Preprocessing & Feature Engineering

- **Scaling Pipeline:** The saved Scikit-Learn pipeline (`models/house_price_pipeline.pkl`) applies `StandardScaler` prior to regression (`RobustScaler` is also available in the notebook imports for outlier-heavy experimentation).
- **Dynamic Housing Ratios (`app.py`):** Computes key density and layout indicators on every query:
  - `RoomsPerHousehold = AveRooms / AveOccup`
  - `BedroomsRatio = AveBedrms / AveRooms`
  - `PopulationPerHousehold = Population / AveOccup`
- The prediction adapter inspects `model.feature_names_in_` so `app.py` works seamlessly with both the 8-feature saved pipeline and 11-feature engineered pipelines.

## Model Comparison (5-Fold Cross-Validation)

| Model | Mean R² | Mean RMSE (`$100k`) | Mean RMSE (USD) |
|-------|---------|---------------------|-----------------|
| XGBoost | 0.8282 | 0.4791 | $47,910 |
| Random Forest | 0.8047 | 0.5109 | $51,090 |
| Linear Regression | 0.6115 | 0.7205 | $72,050 |
| Ridge Regression | 0.6115 | 0.7205 | $72,050 |
| Lasso Regression | 0.6078 | 0.7239 | $72,390 |

## Final Test Results (Tuned XGBoost)

After hyperparameter tuning via `RandomizedSearchCV` (`n_estimators=200`, `max_depth=7`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`), evaluated on the held-out test set (`4,128` districts):

- **R²:** `0.8487`
- **Adjusted R²:** `0.8484`
- **RMSE:** `0.4453` (`$44,529`)
- **MAE:** `0.2922` (`$29,216`)

## Project Structure

```text
02-House-Price-Prediction/
├── .streamlit/
│   └── config.toml
├── notebooks/
│   └── House_Price_Prediction.ipynb
├── models/
│   └── house_price_pipeline.pkl
├── app.py
├── requirements.txt
└── README.md
```

## How to Run Locally

1. Navigate to the project directory:
   ```bash
   cd 02-House-Price-Prediction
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
