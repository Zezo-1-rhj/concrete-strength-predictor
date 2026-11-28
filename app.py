
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Concrete Strength Predictor",
    page_icon="🏗️",
    layout="centered"
)

st.title("🏗️ Concrete Compressive Strength Predictor")

st.write(
    "Predict the compressive strength of concrete "
    "using its mix proportions and curing age."
)

st.info(
    "This application uses a HistGradientBoosting "
    "regression model trained on the Zenodo concrete dataset."
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    package = joblib.load("final_concrete_strength_model.joblib")
    return package

package = load_model()

model = package["model"]
model_features = package["features"]

# --------------------------------------------------
# USER INPUTS
# --------------------------------------------------

st.header("Enter Concrete Mix Properties")

col1, col2 = st.columns(2)

with col1:
    cement = st.number_input(
        "Cement (kg/m³)", min_value=0.0, value=300.0
    )

    slag = st.number_input(
        "Blast Furnace Slag (kg/m³)", min_value=0.0, value=100.0
    )

    fly_ash = st.number_input(
        "Fly Ash (kg/m³)", min_value=0.0, value=50.0
    )

    water = st.number_input(
        "Water (kg/m³)", min_value=0.0, value=180.0
    )

with col2:
    superplasticizer = st.number_input(
        "Superplasticizer (kg/m³)", min_value=0.0, value=5.0
    )

    coarse_aggregate = st.number_input(
        "Coarse Aggregate (kg/m³)", min_value=0.0, value=1000.0
    )

    fine_aggregate = st.number_input(
        "Fine Aggregate (kg/m³)", min_value=0.0, value=700.0
    )

    age = st.number_input(
        "Age (days)", min_value=1, value=28, step=1
    )

# --------------------------------------------------
# FEATURE ENGINEERING AND PREDICTION
# --------------------------------------------------

if st.button("Predict Compressive Strength", type="primary"):

    total_binder = cement + slag + fly_ash

    if cement <= 0 or total_binder <= 0:
        st.error(
            "Cement and total binder must be greater than zero."
        )

    else:

        input_data = {
            "Cement": cement,
            "Blast_Furnace_Slag": slag,
            "Fly_Ash": fly_ash,
            "Water": water,
            "Superplasticizer": superplasticizer,
            "Coarse_Aggregate": coarse_aggregate,
            "Fine_Aggregate": fine_aggregate,
            "Age": age,

            "Total_Binder": total_binder,
            "Total_SCM": slag + fly_ash,
            "Total_Aggregate": coarse_aggregate + fine_aggregate,
            "Water_Cement_Ratio": water / cement,
            "Water_Binder_Ratio": water / total_binder
        }

        input_df = pd.DataFrame(
            [input_data],
            columns=model_features
        )

        prediction = model.predict(input_df)[0]

        st.success("Prediction completed!")

        st.metric(
            label="Predicted Compressive Strength",
            value=f"{prediction:.2f} MPa"
        )

        st.caption(
            "This is a model prediction, not a laboratory test result."
        )

# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

with st.expander("About the Model"):

    st.write("**Algorithm:** HistGradientBoostingRegressor")

    st.write("**Training dataset:** Zenodo")

    st.write("**Input features:** 13 (8 original + 5 engineered)")

    st.write("**Test-set performance:**")

    st.write("- MAE: 12.6391 MPa")
    st.write("- RMSE: 15.6031 MPa")
    st.write("- R²: 0.4260")

    st.caption(
        "Performance values represent the matched Zenodo-only "
        "test evaluation from the project."
    )
