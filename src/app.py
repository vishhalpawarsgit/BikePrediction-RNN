## Simple streamlit app to predict bike rental counts using a pre-trained model
## Streamlit is an open-source app framework which allows you to create interactive web applications with minimal effort.

import streamlit as st

from predict import predict, predict_from_array
from preprocess import load_data, FEATURES

## Page configuration for the Streamlit app

st.set_page_config(
    page_title="Bike Rental Prediction",
    page_icon="🚴",
    layout="wide"
)

## Title
st.title("Bike Rental Prediction App 🚴")
### Description
st.write(
    """
    This app predicts the number of bike rentals for the next day based on the last 7 days of data.
    The model is trained on historical bike rental data and uses a Recurrent Neural Network (RNN) for prediction.
    You need to provide the last 7 days of data for the following features:
    - Temperature (temp)
    - Feels Like Temperature (atemp)
    - Humidity (hum)
    - Windspeed (windspeed)
    The app will then predict the bike rental count for the next day based on the provided data.
    """
)

## load the dataset to display the last 7 days of data for user reference
df = load_data()

## Show the last 7 days of data for user reference
st.subheader("Last 7 Days of Data")
st.dataframe(df[FEATURES].tail(7))


## Prediction section

if st.button("Predict Bike Rentals for the Next Day"):
    latest = df[FEATURES].tail(7).values  ## get the last 7 days of data for prediction

    ## convert into numpy array and reshape to (7, number_of_features)
    input_data = latest.reshape((7, -1))  ## reshape to (7, number_of_features)

    ## Call the trained model to make a prediction based on the last 7 days of data
    prediction = predict_from_array(input_data)

    ## Display the prediction result
    st.subheader("Predicted Bike Rental Count for the Next Day")
    st.metric(
        "Predicted Bike Rentals", 
        f"{prediction:,.0f}")

## Explanation section

st.subheader("How the Prediction Works")
st.write(
    """
    The prediction is made using a Recurrent Neural Network (RNN) model that has been trained on historical bike rental data.
    The model takes the last 7 days of data as input and predicts the bike rental count for the next day.
    The features used for prediction include temperature, feels like temperature, humidity, and windspeed.
    The model has been trained to capture the temporal patterns in the data and make accurate predictions based on past observations.
    """
)