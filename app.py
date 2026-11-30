import streamlit as st
import requests
import pandas as pd
import joblib
import subprocess
import sys
import time

model = joblib.load("best_income_model.joblib")

# Start FastAPI in the background
@st.cache_resource
def start_api():
    process = subprocess.Popen([
        sys.executable, "-m", "uvicorn",
        "api:app",
        "--host", "127.0.0.1",
        "--port", "8000"
    ])

    time.sleep(3)
    return process

api_process = start_api()

st.title("Adult Income Prediction")
st.write("Enter the person's information to predict their income category.")

with st.form("income_form"):

    st.subheader("Personal Information")

    age = st.number_input("Age", min_value=17, max_value=100, value=39)

    workclass = st.selectbox(
        "Workclass",
        ["Private", "Self-emp-not-inc", "Self-emp-inc",
         "Federal-gov", "Local-gov", "State-gov",
         "Without-pay", "Never-worked"]
    )

    fnlwgt = st.number_input("Final Weight (fnlwgt)", min_value=1, value=77516)

    education_num = st.number_input(
        "Education Number", min_value=1, max_value=16, value=13
    )

    marital_status = st.selectbox(
        "Marital Status",
        ["Married-civ-spouse", "Divorced", "Never-married",
         "Separated", "Widowed", "Married-spouse-absent",
         "Married-AF-spouse"]
    )

    occupation = st.selectbox(
        "Occupation",
        ["Tech-support", "Craft-repair", "Other-service",
         "Sales", "Exec-managerial", "Prof-specialty",
         "Handlers-cleaners", "Machine-op-inspct",
         "Adm-clerical", "Farming-fishing", "Transport-moving",
         "Priv-house-serv", "Protective-serv", "Armed-Forces"]
    )

    relationship = st.selectbox(
        "Relationship",
        ["Wife", "Own-child", "Husband", "Not-in-family",
         "Other-relative", "Unmarried"]
    )

    race = st.selectbox(
        "Race",
        ["White", "Black", "Asian-Pac-Islander",
         "Amer-Indian-Eskimo", "Other"]
    )

    sex = st.selectbox("Sex", ["Male", "Female"])

    capital_gain = st.number_input("Capital Gain", min_value=0, value=0)

    capital_loss = st.number_input("Capital Loss", min_value=0, value=0)

    hours_per_week = st.number_input(
        "Hours per Week", min_value=1, max_value=100, value=40
    )

    native_country = st.selectbox(
        "Native Country",
        ["United-States", "Mexico", "Philippines", "Germany",
         "Canada", "India", "England", "Cuba", "Jamaica",
         "China", "South", "Italy", "Puerto-Rico", "Other"]
    )

    submit = st.form_submit_button("Predict Income")

if submit:
    input_data = {
        "age": age,
        "workclass": workclass,
        "fnlwgt": fnlwgt,
        "education_num": education_num,
        "marital_status": marital_status,
        "occupation": occupation,
        "relationship": relationship,
        "race": race,
        "sex": sex,
        "capital_gain": capital_gain,
        "capital_loss": capital_loss,
        "hours_per_week": hours_per_week,
        "native_country": native_country
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=input_data
        )

        if response.status_code == 200:
            result = response.json()["prediction"]

            st.success(f"Predicted Income Category: {result}")

        else:
            st.error("Prediction failed. Please check the API.")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to FastAPI. Make sure the API server is running.")

st.subheader("Model Performance")

results = pd.read_csv("comparison_results.csv")

st.write("### Logistic Regression")

lr = results[results["Model"] == "Logistic Regression"].iloc[0]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{lr['Accuracy'] * 100:.2f}%")
col2.metric("Precision", f"{lr['Precision'] * 100:.2f}%")
col3.metric("Recall", f"{lr['Recall'] * 100:.2f}%")
col4.metric("F1 Score", f"{lr['F1 Score'] * 100:.2f}%")


st.write("### TPOT AutoML")

tpot = results[results["Model"] == "TPOT"].iloc[0]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{tpot['Accuracy'] * 100:.2f}%")
col2.metric("Precision", f"{tpot['Precision'] * 100:.2f}%")
col3.metric("Recall", f"{tpot['Recall'] * 100:.2f}%")
col4.metric("F1 Score", f"{tpot['F1 Score'] * 100:.2f}%")

st.subheader("Top 5 Important Features")

feature_names = model.named_steps["preprocessor"].get_feature_names_out()

coefficients = model.named_steps["classifier"].coef_[0]

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": abs(coefficients)
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
).head(5)

st.dataframe(importance, hide_index=True)

st.bar_chart(
    importance.set_index("Feature")
)
