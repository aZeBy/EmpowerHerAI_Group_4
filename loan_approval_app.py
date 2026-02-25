import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Loan Approval System", layout="centered")

st.title("🏦 Loan Approval Prediction System")
st.markdown("### AI-Powered Loan Approval Based on Applicant Profile")

feature_columns = [
    "id",
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "person_home_ownership_OTHER",
    "person_home_ownership_OWN",
    "person_home_ownership_RENT",
    "loan_intent_EDUCATION",
    "loan_intent_HOMEIMPROVEMENT",
    "loan_intent_MEDICAL",
    "loan_intent_PERSONAL",
    "loan_intent_VENTURE",
    "loan_grade_B",
    "loan_grade_C",
    "loan_grade_D",
    "loan_grade_E",
    "loan_grade_F",
    "loan_grade_G",
    "cb_person_default_on_file_Y",
]

col1, col2 = st.columns(2)

inputs = {}

with col1:
    st.subheader("Applicant Details")
    person_age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
    person_income = st.number_input(
        "Annual Income ($)", min_value=0, value=50000, step=1000
    )
    person_emp_length = st.number_input(
        "Employment Length (years)", min_value=0, max_value=50, value=5, step=1
    )

    st.subheader("Loan Details")
    loan_amnt = st.number_input("Loan Amount ($)", min_value=0, value=10000, step=500)
    loan_int_rate = st.number_input(
        "Interest Rate (%)", min_value=0.0, max_value=30.0, value=10.0, step=0.1
    )
    loan_percent_income = st.number_input(
        "Loan as % of Income", min_value=0.0, max_value=1.0, value=0.2, step=0.01
    )
    cb_person_cred_hist_length = st.number_input(
        "Credit History Length (years)", min_value=0, max_value=50, value=5, step=1
    )

with col2:
    st.subheader("Home Ownership")
    home_ownership = st.selectbox(
        "Home Ownership", ["MORTGAGE", "RENT", "OWN", "OTHER"]
    )

    st.subheader("Loan Intent")
    loan_intent = st.selectbox(
        "Loan Intent",
        [
            "DEBTCONSOLIDATION",
            "EDUCATION",
            "HOMEIMPROVEMENT",
            "MEDICAL",
            "PERSONAL",
            "VENTURE",
        ],
    )

    st.subheader("Credit Details")
    loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])
    cb_default = st.selectbox("Previous Default", ["No", "Yes"])

inputs = {
    "id": 0,
    "person_age": person_age,
    "person_income": person_income,
    "person_emp_length": person_emp_length,
    "loan_amnt": loan_amnt,
    "loan_int_rate": loan_int_rate,
    "loan_percent_income": loan_percent_income,
    "cb_person_cred_hist_length": cb_person_cred_hist_length,
    "person_home_ownership_OTHER": 1 if home_ownership == "OTHER" else 0,
    "person_home_ownership_OWN": 1 if home_ownership == "OWN" else 0,
    "person_home_ownership_RENT": 1 if home_ownership == "RENT" else 0,
    "loan_intent_EDUCATION": 1 if loan_intent == "EDUCATION" else 0,
    "loan_intent_HOMEIMPROVEMENT": 1 if loan_intent == "HOMEIMPROVEMENT" else 0,
    "loan_intent_MEDICAL": 1 if loan_intent == "MEDICAL" else 0,
    "loan_intent_PERSONAL": 1 if loan_intent == "PERSONAL" else 0,
    "loan_intent_VENTURE": 1 if loan_intent == "VENTURE" else 0,
    "loan_grade_B": 1 if loan_grade == "B" else 0,
    "loan_grade_C": 1 if loan_grade == "C" else 0,
    "loan_grade_D": 1 if loan_grade == "D" else 0,
    "loan_grade_E": 1 if loan_grade == "E" else 0,
    "loan_grade_F": 1 if loan_grade == "F" else 0,
    "loan_grade_G": 1 if loan_grade == "G" else 0,
    "cb_person_default_on_file_Y": 1 if cb_default == "Yes" else 0,
}

st.markdown("---")

if st.button("📋 Check Loan Approval", type="primary", use_container_width=True):
    input_df = pd.DataFrame([inputs])[feature_columns]

    try:
        dt_model = joblib.load("decision_tree_model.joblib")
        rf_model = joblib.load("random_tree_model.joblib")

        dt_prediction = dt_model.predict(input_df)
        rf_prediction = rf_model.predict(input_df)

        dt_proba = dt_model.predict_proba(input_df)[0]
        rf_proba = rf_model.predict_proba(input_df)[0]

        st.subheader("Prediction Results")

        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.markdown("### Decision Tree")
            if dt_prediction[0] == 0:
                st.success("✅ APPROVED")
            else:
                st.error("❌ DEFAULT (Not Approved)")
            st.write(f"Confidence: {max(dt_proba) * 100:.1f}%")

        with res_col2:
            st.markdown("### Random Forest")
            if rf_prediction[0] == 0:
                st.success("✅ APPROVED")
            else:
                st.error("❌ DEFAULT (Not Approved)")
            st.write(f"Confidence: {max(rf_proba) * 100:.1f}%")

        if dt_prediction[0] == rf_prediction[0]:
            if dt_prediction[0] == 0:
                st.info("Both models agree: **Loan Approved!**")
            else:
                st.warning("Both models agree: **High Risk of Default**")
        else:
            st.warning("Models disagree. Please review carefully.")

        with st.expander("See input summary"):
            st.dataframe(input_df.T, use_container_width=True)

    except FileNotFoundError as e:
        st.error(f"Model file not found: {e}")
    except Exception as e:
        st.error(f"Error loading models: {e}")

st.markdown("---")
st.markdown(
    """
<div style='text-align: center; color: gray;'>
    <small>Models: Decision Tree & Random Forest | Target: 0=Approved, 1=Default</small>
</div>
""",
    unsafe_allow_html=True,
)
