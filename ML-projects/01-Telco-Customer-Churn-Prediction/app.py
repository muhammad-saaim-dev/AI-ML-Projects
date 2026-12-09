from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Telco Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "churn_prediction_pipeline.pkl"

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


@st.cache_resource
def load_model(path: Path):
    """Load and cache the trained Scikit-Learn churn prediction pipeline."""
    return joblib.load(path)


def get_retention_recommendations(row: dict) -> list[str]:
    """Return tailored retention actions for high-risk customers."""
    recommendations = []
    if row["Contract"] == "Month-to-month":
        recommendations.append(
            "Offer a **1-year or 2-year contract upgrade** with a 10–15% loyalty discount."
        )
    if row["PaymentMethod"] == "Electronic check":
        recommendations.append(
            "Incentivize switching to **automatic payment** (Bank transfer or Credit card) with a one-time bill credit."
        )
    if row["InternetService"] == "Fiber optic" and (
        row["TechSupport"] == "No" or row["OnlineSecurity"] == "No"
    ):
        recommendations.append(
            "Bundle **Tech Support** and **Online Security** at a promotional rate to improve service stickiness."
        )
    if row["tenure"] <= 12:
        recommendations.append(
            "Schedule a **proactive customer success check-in** during the first-year onboarding window."
        )
    if not recommendations:
        recommendations.append(
            "Provide a **personalized loyalty credit** or plan optimization review to reduce monthly bill friction."
        )
    return recommendations


def main():
    st.title("📊 Telco Customer Churn Prediction")
    st.markdown(
        "Predict whether a telecom customer is at **High Risk** or **Low Risk** of churning "
        "using a tuned XGBoost classification pipeline, and get actionable retention strategies."
    )

    if not MODEL_PATH.exists():
        st.error(f"Model file not found at `{MODEL_PATH}`.")
        st.stop()

    try:
        model = load_model(MODEL_PATH)
    except Exception as exc:
        st.error(
            f"Failed to load model pipeline: {exc}\n\n"
            "Ensure `scikit-learn==1.6.1` and `xgboost` from `requirements.txt` are installed."
        )
        st.stop()

    with st.form("churn_prediction_form"):
        col_demo, col_acct, col_serv = st.columns(3, gap="large")

        with col_demo:
            st.subheader("👤 Demographics")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
            )
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        with col_acct:
            st.subheader("💳 Account Info")
            tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=0.0, max_value=500.0, value=70.0, step=1.0
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=20000.0,
                value=float(round(monthly_charges * max(tenure, 1), 2)),
                step=10.0,
            )

        with col_serv:
            st.subheader("📡 Services")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No", "Yes", "No phone service"]
            )
            internet_service = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            online_security = st.selectbox(
                "Online Security", ["No", "Yes", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["No", "Yes", "No internet service"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["No", "Yes", "No internet service"]
            )
            tech_support = st.selectbox(
                "Tech Support", ["No", "Yes", "No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["No", "Yes", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["No", "Yes", "No internet service"]
            )

        submitted = st.form_submit_button(
            "Predict Churn Risk", type="primary", use_container_width=True
        )

    if submitted:
        input_data = {
            "gender": str(gender),
            "SeniorCitizen": int(senior_citizen),
            "Partner": str(partner),
            "Dependents": str(dependents),
            "tenure": int(tenure),
            "PhoneService": str(phone_service),
            "MultipleLines": str(multiple_lines),
            "InternetService": str(internet_service),
            "OnlineSecurity": str(online_security),
            "OnlineBackup": str(online_backup),
            "DeviceProtection": str(device_protection),
            "TechSupport": str(tech_support),
            "StreamingTV": str(streaming_tv),
            "StreamingMovies": str(streaming_movies),
            "Contract": str(contract),
            "PaperlessBilling": str(paperless_billing),
            "PaymentMethod": str(payment_method),
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
        }

        input_df = pd.DataFrame([input_data], columns=FEATURE_COLUMNS)
        input_df["SeniorCitizen"] = input_df["SeniorCitizen"].astype("int64")
        input_df["tenure"] = input_df["tenure"].astype("int64")
        input_df["MonthlyCharges"] = input_df["MonthlyCharges"].astype("float64")
        input_df["TotalCharges"] = input_df["TotalCharges"].astype("float64")

        prediction = int(model.predict(input_df)[0])
        churn_prob = float(model.predict_proba(input_df)[0][1])

        st.divider()
        st.subheader("Prediction Result")

        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            if prediction == 1:
                st.error("⚠️ **High Risk of Churn**")
            else:
                st.success("✅ **Low Risk of Churn**")
            st.metric("Churn Probability", f"{churn_prob * 100:.1f}%")
            st.progress(min(max(churn_prob, 0.0), 1.0))

        with res_col2:
            if prediction == 1:
                st.markdown("#### 🎯 Recommended Retention Actions")
                for rec in get_retention_recommendations(input_data):
                    st.markdown(f"- {rec}")
            else:
                st.markdown("#### 💡 Customer Retention Outlook")
                st.markdown(
                    "- Customer shows low likelihood of churning. Maintain engagement with "
                    "periodic loyalty perks or annual plan check-ins."
                )


if __name__ == "__main__":
    main()
