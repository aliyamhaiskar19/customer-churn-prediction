# ==========================================
# CUSTOMER CHURN PREDICTION WEB APP
# ==========================================

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("Churn_Modelling.csv")

# ==========================================
# DATA CLEANING
# ==========================================

df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, inplace=True)

# ==========================================
# ENCODE DATA
# ==========================================

geo_encoder = LabelEncoder()
df['Geography'] = geo_encoder.fit_transform(df['Geography'])

gender_encoder = LabelEncoder()
df['Gender'] = gender_encoder.fit_transform(df['Gender'])

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df.drop('Exited', axis=1)
y = df['Exited']

# ==========================================
# TRAIN MODEL
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# STREAMLIT UI
# ==========================================

st.title("💳 Customer Churn Prediction App")

st.write("Enter customer details below:")

# User Inputs
credit_score = st.number_input("Credit Score", 300, 900, 600)

geography = st.selectbox(
    "Geography",
    ["France", "Germany", "Spain"]
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

age = st.slider("Age", 18, 100, 30)

tenure = st.slider("Tenure", 0, 10, 5)

balance = st.number_input("Balance", 0.0, 300000.0, 50000.0)

num_products = st.slider("Number of Products", 1, 4, 1)

has_card = st.selectbox(
    "Has Credit Card",
    [0, 1]
)

active_member = st.selectbox(
    "Is Active Member",
    [0, 1]
)

salary = st.number_input(
    "Estimated Salary",
    0.0,
    200000.0,
    50000.0
)

# ==========================================
# ENCODE USER INPUT
# ==========================================

geo_value = geo_encoder.transform([geography])[0]
gender_value = gender_encoder.transform([gender])[0]

# ==========================================
# PREDICTION
# ==========================================

if st.button("Predict Churn"):

    input_data = pd.DataFrame({
        'CreditScore': [credit_score],
        'Geography': [geo_value],
        'Gender': [gender_value],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_products],
        'HasCrCard': [has_card],
        'IsActiveMember': [active_member],
        'EstimatedSalary': [salary]
    })

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠ Customer Will Churn")
    else:
        st.success("✅ Customer Will Stay")