import streamlit as st
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor

# Page settings
st.set_page_config(page_title="House Price Predictor", page_icon="🏠")


# Train the model once and remember it
@st.cache_resource
def train_model():
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X, y)
    return model


# Title and intro
st.title("🏠 House Price Predictor")
st.write(
    "Enter the details of an area in California and the model will "
    "estimate the median house price. Built with a Random Forest model "
    "trained on the California Housing dataset."
)

# Load the model
with st.spinner("Loading model... the first load can take a minute."):
    model = train_model()

# Input sliders
st.subheader("Enter area details")

med_inc = st.slider("Median income (in $10,000s)", 0.5, 15.0, 3.5, 0.1)
house_age = st.slider("Median house age (years)", 1, 52, 25)
ave_rooms = st.slider("Average rooms per house", 1.0, 10.0, 5.0, 0.1)
ave_bedrms = st.slider("Average bedrooms per house", 0.5, 5.0, 1.0, 0.1)
population = st.slider("Population of the area", 100, 10000, 1500, 50)
ave_occup = st.slider("Average people per house", 1.0, 10.0, 3.0, 0.1)
latitude = st.slider("Latitude", 32.5, 42.0, 36.0, 0.01)
longitude = st.slider("Longitude", -124.3, -114.3, -119.0, 0.01)

# Predict button
if st.button("Predict price"):
    input_df = pd.DataFrame(
        [[med_inc, house_age, ave_rooms, ave_bedrms,
          population, ave_occup, latitude, longitude]],
        columns=["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                 "Population", "AveOccup", "Latitude", "Longitude"],
    )
    prediction = model.predict(input_df)[0]
    st.success(f"Estimated price: ${prediction * 100000:,.0f}")

st.caption("Note: This is a learning project, not real financial advice.")
