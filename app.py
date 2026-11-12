
import streamlit as st
import pandas as pd
import joblib

# Load trained model
package = joblib.load("concrete_strength_model.joblib")

model = package["model"]
features = package["input_features"]
model_features = package["model_features"]
training_ranges = package["training_ranges"]

# Application title
st.title("Concrete Compressive Strength Predictor")

st.write(
    "Predict the compressive strength of concrete "
    "using its mix proportions and curing age."
)

st.subheader("Enter Concrete Mix Proportions")

# User inputs
cement = st.number_input("Cement (kg/m³)", min_value=0.0, value=350.0)
slag = st.number_input("Blast Furnace Slag (kg/m³)", min_value=0.0, value=100.0)
fly_ash = st.number_input("Fly Ash (kg/m³)", min_value=0.0, value=0.0)
water = st.number_input("Water (kg/m³)", min_value=0.0, value=180.0)
sp = st.number_input("Superplasticizer (kg/m³)", min_value=0.0, value=5.0)
coarse = st.number_input("Coarse Aggregate (kg/m³)", min_value=0.0, value=1000.0)
fine = st.number_input("Fine Aggregate (kg/m³)", min_value=0.0, value=750.0)
age = st.number_input("Curing Age (days)", min_value=1, value=28)

# Prediction button
if st.button("Predict Compressive Strength"):

    total_binder = cement + slag + fly_ash

    if cement <= 0 or total_binder <= 0:
        st.error("Cement and total binder must be greater than zero.")

    else:

        # Calculate engineered features
        input_data = {
            "Cement (kg/m3)": cement,
            "Blast Furnace Slag (kg/m3)": slag,
            "Fly Ash (kg/m3)": fly_ash,
            "Water (kg/m3)": water,
            "Superplasticizer (kg/m3)": sp,
            "Coarse Aggregate (kg/m3)": coarse,
            "Fine Aggregate (kg/m3)": fine,
            "Age (day)": age,

            "Total Binder (kg/m3)": total_binder,
            "SCM (kg/m3)": slag + fly_ash,
            "Total Aggregate (kg/m3)": coarse + fine,
            "W_C": water / cement,
            "W_B": water / total_binder,
            "Slag_Binder": slag / total_binder,
            "FlyAsh_Binder": fly_ash / total_binder,
            "SP_Binder": sp / total_binder,
            "Aggregate_Binder": (coarse + fine) / total_binder
        }

        # Arrange features in training order
        input_df = pd.DataFrame([input_data])
        input_df = input_df[model_features]

        # Predict
        prediction = model.predict(input_df)[0]

        st.success(
            f"Predicted Compressive Strength: {prediction:.2f} MPa"
        )

        # Check training ranges
        warnings = []

        for feature in features:
            value = input_data[feature]

            minimum = training_ranges[feature]["min"]
            maximum = training_ranges[feature]["max"]

            if value < minimum or value > maximum:
                warnings.append(feature)

        if warnings:
            st.warning(
                "Some inputs are outside the training-data ranges: "
                + ", ".join(warnings)
            )

        st.caption(
            "Research prototype only. Predictions require "
            "experimental verification and should not be used "
            "as the sole basis for industrial mix design."
        )
