import streamlit as st
import joblib
import pandas as pd


# Load saved model and encoders
data = joblib.load("models/credit_card_model.pkl")

model = data["model"]
encoders = data["encoders"]


st.title("💳 Credit Card Approval Prediction")

st.write("Enter applicant details")


# ---------------- USER INPUTS ----------------

ID = st.number_input("ID", value=500000)


CODE_GENDER = st.selectbox(
    "Gender",
    ["M", "F"]
)


FLAG_OWN_CAR = st.selectbox(
    "Own Car?",
    ["Y", "N"]
)


FLAG_OWN_REALTY = st.selectbox(
    "Own Realty?",
    ["Y", "N"]
)


CNT_CHILDREN = st.number_input(
    "Number of Children",
    min_value=0
)


AMT_INCOME_TOTAL = st.number_input(
    "Annual Income",
    min_value=0,
    value=50000
)


NAME_INCOME_TYPE = st.selectbox(
    "Income Type",
    [
        "Working",
        "Commercial associate",
        "Pensioner",
        "State servant",
        "Student"
    ]
)


NAME_EDUCATION_TYPE = st.selectbox(
    "Education",
    [
        "Secondary / secondary special",
        "Higher education",
        "Incomplete higher",
        "Lower secondary",
        "Academic degree"
    ]
)


NAME_FAMILY_STATUS = st.selectbox(
    "Family Status",
    [
        "Married",
        "Single / not married",
        "Civil marriage",
        "Separated",
        "Widow"
    ]
)


NAME_HOUSING_TYPE = st.selectbox(
    "Housing Type",
    [
        "House / apartment",
        "With parents",
        "Rented apartment",
        "Municipal apartment",
        "Office apartment",
        "Co-op apartment"
    ]
)


age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=30
)


DAYS_BIRTH = -(age * 365)


DAYS_EMPLOYED = st.number_input(
    "Days Employed",
    value=-1000
)


FLAG_MOBIL = st.selectbox(
    "Mobile Available",
    [1, 0]
)


FLAG_WORK_PHONE = st.selectbox(
    "Work Phone",
    [1, 0]
)


FLAG_PHONE = st.selectbox(
    "Phone",
    [1, 0]
)


FLAG_EMAIL = st.selectbox(
    "Email",
    [1, 0]
)


OCCUPATION_TYPE = st.text_input(
    "Occupation Type",
    "Laborers"
)


CNT_FAM_MEMBERS = st.number_input(
    "Family Members",
    min_value=1,
    value=2
)



# ---------------- PREDICTION ----------------

if st.button("Predict"):


    input_data = pd.DataFrame({

        "ID": [ID],

        "CODE_GENDER": [CODE_GENDER],

        "FLAG_OWN_CAR": [FLAG_OWN_CAR],

        "FLAG_OWN_REALTY": [FLAG_OWN_REALTY],

        "CNT_CHILDREN": [CNT_CHILDREN],

        "AMT_INCOME_TOTAL": [AMT_INCOME_TOTAL],

        "NAME_INCOME_TYPE": [NAME_INCOME_TYPE],

        "NAME_EDUCATION_TYPE": [NAME_EDUCATION_TYPE],

        "NAME_FAMILY_STATUS": [NAME_FAMILY_STATUS],

        "NAME_HOUSING_TYPE": [NAME_HOUSING_TYPE],

        "DAYS_BIRTH": [DAYS_BIRTH],

        "DAYS_EMPLOYED": [DAYS_EMPLOYED],

        "FLAG_MOBIL": [FLAG_MOBIL],

        "FLAG_WORK_PHONE": [FLAG_WORK_PHONE],

        "FLAG_PHONE": [FLAG_PHONE],

        "FLAG_EMAIL": [FLAG_EMAIL],

        "OCCUPATION_TYPE": [OCCUPATION_TYPE],

        "CNT_FAM_MEMBERS": [CNT_FAM_MEMBERS]

    })


    # Encode categorical columns using saved encoders

    for column, encoder in encoders.items():

        if column in input_data.columns:

            input_data[column] = encoder.transform(
                input_data[column]
            )


    prediction = model.predict(input_data)


    if prediction[0] == 1:

        st.success("✅ Credit Card Approved")

    else:

        st.error("❌ Credit Card Rejected")