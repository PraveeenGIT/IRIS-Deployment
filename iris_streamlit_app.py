# iris_streamlit_app.py

import streamlit as st
import numpy as np
import joblib

# Load the model
model = joblib.load('best_iris_classifier.pkl')
species_names = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']

st.title("🌸 Iris Flower Predictor")
st.write("Enter the flower's measurements to classify its species:")

# Input sliders for features
sepal_length = st.slider('Sepal Length (cm)', 4.0, 8.0, 5.1)
sepal_width = st.slider('Sepal Width (cm)', 2.0, 4.5, 3.5)
petal_length = st.slider('Petal Length (cm)', 1.0, 7.0, 1.4)
petal_width = st.slider('Petal Width (cm)', 0.1, 2.5, 0.2)

# Predict button
if st.button("Predict"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(features)[0]
    predicted_species = species_names[prediction]
    st.success(f"Predicted Species: **{predicted_species}**")
