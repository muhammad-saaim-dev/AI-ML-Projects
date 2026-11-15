from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")

# Load models and preprocessing objects (cached for efficiency)
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / 'KNN_heart.pkl')
    scaler = joblib.load(BASE_DIR / 'scaler.pkl')
    expected_columns = joblib.load(BASE_DIR / 'columns.pkl')
    return model, scaler, expected_columns

model, scaler, expected_columns = load_artifacts()

st.title("❤️ Heart Disease Prediction")
st.markdown("Provide the following patient details to predict heart disease risk:")

# User inputs
age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ["M", "F"])
chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1], format_func=lambda x: "Yes (> 120 mg/dL)" if x == 1 else "No (<= 120 mg/dL)")
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.slider("Max Heart Rate", 60, 220, 150)
exercise_angina = st.selectbox("Exercise-Induced Angina", ["N", "Y"])
oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0, step=0.1)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

st.markdown("---")

if st.button("🔍 Predict Heart Disease", use_container_width=True):
    # 1. Create Raw Dataframe
    raw_input = {
        'Age': age,
        'Sex': sex,
        'ChestPainType': chest_pain,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'RestingECG': resting_ecg,
        'MaxHR': max_hr,
        'ExerciseAngina': exercise_angina,
        'Oldpeak': oldpeak,
        'ST_Slope': st_slope
    }
    raw_df = pd.DataFrame([raw_input])

    # 2. One-Hot Encoding and column alignment with expected training features
    encoded_df = pd.get_dummies(raw_df)
    ready_df = encoded_df.reindex(columns=expected_columns, fill_value=0)

    # 3. Scale using fitted StandardScaler
    scaled_features = scaler.transform(ready_df)

    # 4. Predict using KNN Model
    prediction = model.predict(scaled_features)[0]
    probabilities = model.predict_proba(scaled_features)[0]

    # 5. Display Results
    st.subheader("Result:")
    if prediction == 1:
        st.error(f"⚠️ **High Risk:** The model predicts **Heart Disease** (Probability: {probabilities[1]*100:.1f}%)")
    else:
        st.success(f"✅ **Normal:** The model predicts **No Heart Disease** (Probability: {probabilities[0]*100:.1f}%)")
