import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="House Price Predictor", layout="wide")

st.title("🏠 House Price Prediction App")
st.write("Enter the property details below to estimate the market value.")
st.divider()

# --- Input Fields Organized in Columns ---
col1, col2, col3 = st.columns(3)

with col1:
    bedrooms = st.number_input("Number of bedrooms", min_value=0, step=1, value=3)
    bathrooms = st.number_input("Number of bathrooms", min_value=0.0, step=0.5, value=2.0)
    living_area = st.number_input("Living area (sqft)", min_value=0, value=2000)
    lot_area = st.number_input("Lot area (sqft)", min_value=0, value=5000)
    floors = st.number_input("Number of floors", min_value=1.0, step=0.5, value=1.0)

with col2:
    waterfront = st.selectbox("Waterfront present", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    views = st.number_input("Number of views", min_value=0, max_value=4, step=1, value=0)
    condition = st.slider("Condition of the house", 1, 5, 3)
    grade = st.slider("Grade of the house", 1, 13, 7)

with col3:
    house_age = st.number_input("House Age", min_value=0, value=20)
    renovation = st.number_input("Years since renovation", min_value=0, value=0)
    airport_dist = st.number_input("Distance from airport", min_value=0, value=15)
    schools = st.number_input("Number of schools nearby", min_value=0, value=3)

st.divider()

# --- Prediction Logic ---

# Load the pre-trained model
try:
    model = joblib.load("house_predication.pkl")
except FileNotFoundError:
    st.error("Model file 'house_predication.pkl' not found. Please ensure it is in the same directory.")
    st.stop()

# IMPORTANT: The order of this list must match the order the model was trained on
X = [
    bedrooms, bathrooms, living_area, lot_area, 
    floors, waterfront, views, condition, grade, 
    house_age, renovation, airport_dist, schools
]

if st.button("Predict Price", type="primary"):
    # Convert to 2D array for the model
    X_array = np.array([X])
    
    prediction = model.predict(X_array)
    
    # Formatting the output as currency
    st.success(f"### Predicted Price: ${prediction[0]:,.2f}")
else:
    st.info("Adjust the features and click 'Predict' to see the result.")