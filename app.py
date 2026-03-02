# app.py

import streamlit as st
import pandas as pd
import os

from src.preprocessing import preprocess_data
from src.train import train_linear_regression
from src.utils import load_model, save_model

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write("Fill in the house details below to predict the price.")

st.divider()

# --------------------------------------------------
# Load or Train Model
# --------------------------------------------------
model_path = "models/linear_regression.pkl"

if os.path.exists(model_path):
    model = load_model(model_path)
else:
    X_train, X_test, y_train, y_test, feature_names = preprocess_data()
    model = train_linear_regression(X_train, y_train)
    save_model(model, model_path)

# --------------------------------------------------
# Manual Input Form
# --------------------------------------------------

with st.form("prediction_form"):

    st.subheader("🏗️ Property Details")

    GrLivArea = st.number_input("Above Ground Living Area (sq ft)", min_value=300, max_value=6000, value=1500)
    BedroomAbvGr = st.slider("Number of Bedrooms", 1, 10, 3)
    TotRmsAbvGrd = st.slider("Total Rooms Above Ground", 2, 15, 6)
    GarageCars = st.slider("Garage Capacity (cars)", 0, 5, 2)
    GarageArea = st.number_input("Garage Area (sq ft)", min_value=0, max_value=1500, value=400)
    OverallQual = st.slider("Overall Quality (1-10)", 1, 10, 5)
    OverallCond = st.slider("Overall Condition (1-10)", 1, 10, 5)
    YearBuilt = st.number_input("Year Built", min_value=1900, max_value=2025, value=2000)
    YearRemodAdd = st.number_input("Year Remodeled", min_value=1950, max_value=2025, value=2005)
    LotArea = st.number_input("Lot Area (sq ft)", min_value=500, max_value=50000, value=8000)

    # If your model uses encoded neighborhoods,
    # better to use dropdown BEFORE encoding.
    Neighborhood = st.selectbox(
        "Neighborhood",
        [
            "NAmes", "CollgCr", "OldTown", "Edwards", "Somerst",
            "Gilbert", "NridgHt", "Sawyer", "NWAmes", "SawyerW"
        ]
    )

    submit = st.form_submit_button("Predict Price")

# --------------------------------------------------
# Prediction
# --------------------------------------------------

if submit:

    # Create input dataframe
    input_data = {
        "GrLivArea": GrLivArea,
        "BedroomAbvGr": BedroomAbvGr,
        "TotRmsAbvGrd": TotRmsAbvGrd,
        "GarageCars": GarageCars,
        "GarageArea": GarageArea,
        "OverallQual": OverallQual,
        "OverallCond": OverallCond,
        "YearBuilt": YearBuilt,
        "YearRemodAdd": YearRemodAdd,
        "LotArea": LotArea,
        "Neighborhood": Neighborhood
    }

    input_df = pd.DataFrame([input_data])

    # IMPORTANT:
    # You must apply same preprocessing as training
    _, _, _, _, feature_names = preprocess_data()

    # Apply preprocessing manually if needed
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    prediction = model.predict(input_df)[0]

    st.divider()

    st.success(f"🏷️ Estimated House Price: ${prediction:,.2f}")
