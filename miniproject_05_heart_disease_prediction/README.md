# ❤️ Mini Project 5: Heart Disease Classification & Streamlit Web App

Welcome to **Mini Project 5** of my AI/ML roadmap! In this project, I developed an end-to-end Machine Learning solution for predicting heart disease risk based on clinical patient indicators, culminating in an interactive **Streamlit** web application.

---

## 💡 The Dataset: Heart Disease Clinical Records (`heart.csv`)
The dataset includes 918 patient observations with 11 clinical features predicting the presence of heart disease:
- `Age`: Age of the patient (18 - 100 years)
- `Sex`: Gender (`M`, `F`)
- `ChestPainType`: Type of chest pain (`ATA` - Atypical Angina, `NAP` - Non-Anginal Pain, `ASY` - Asymptomatic, `TA` - Typical Angina)
- `RestingBP`: Resting blood pressure (mm Hg)
- `Cholesterol`: Serum cholesterol level (mg/dL)
- `FastingBS`: Fasting blood sugar (`1` if > 120 mg/dL, `0` otherwise)
- `RestingECG`: Resting electrocardiogram (`Normal`, `ST`, `LVH`)
- `MaxHR`: Maximum heart rate achieved (60 - 220 bpm)
- `ExerciseAngina`: Exercise-induced angina (`Y` / `N`)
- `Oldpeak`: Numeric ST depression measured in depression
- `ST_Slope`: Slope of peak exercise ST segment (`Up`, `Flat`, `Down`)
- `HeartDisease`: Target classification label (`1` = Heart Disease, `0` = Normal)

---

## 🔬 Pipeline Architecture & Workflow

1. **Exploratory Data Analysis & Preprocessing (`Heart.ipynb`):**
   - Inspection of distributions, missing values, and outlier boundaries.
   - Categorical feature encoding via One-Hot Encoding (`pd.get_dummies(..., drop_first=True)`).
   - Numerical feature normalization using Scikit-Learn's `StandardScaler`.
2. **Model Training & Evaluation:**
   - Evaluated multiple classifiers with fine-tuning.
   - Selected **K-Nearest Neighbors (KNN)** model serialized via `joblib`.
3. **Artifact Serialization:**
   - `KNN_heart.pkl`: Trained model for classification inference.
   - `scaler.pkl`: Fitted `StandardScaler` ensuring training/test parity.
   - `columns.pkl`: Ordered feature column blueprint ensuring robust dummy alignment.
4. **Interactive Deployment (`app.py`):**
   - Real-time Streamlit web interface with responsive sliders and select inputs.
   - Cached model artifact loading (`@st.cache_resource`) for sub-millisecond inference.
   - Outputs predicted class alongside confidence probability.

---

## 🛠️ Project Structure

```
miniproject_05_heart_disease_prediction/
├── app.py                 # Streamlit web application
├── KNN_heart.pkl          # Trained K-Nearest Neighbors model
├── scaler.pkl             # Fitted StandardScaler object
├── columns.pkl            # Expected feature column blueprint
├── heart.csv              # Source clinical dataset
├── Heart.ipynb            # Model training & experimentation notebook
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

---

## 🚀 How to Run Locally

1. **Navigate to this project folder:**
   ```bash
   cd miniproject_05_heart_disease_prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```
   *(or `python -m streamlit run app.py`)*

4. The application will open automatically in your browser at `http://localhost:8501`.
