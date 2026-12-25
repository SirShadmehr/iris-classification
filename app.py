"""Small interactive demo for the trained Iris classifier."""

from pathlib import Path

import pandas as pd
import streamlit as st
import joblib

MODEL_PATH = Path("models/iris_svm_pipeline.joblib")
FEATURE_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

st.set_page_config(page_title="Iris Classifier", page_icon="🌸")
st.title("🌸 Iris Flower Classifier")
st.write("Enter the flower measurements to predict its species.")

if not MODEL_PATH.is_file():
    st.warning("Model file not found. Train the model first with the command in the README.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.number_input("Sepal length (cm)", min_value=0.1, value=5.1, step=0.1)
        sepal_width = st.number_input("Sepal width (cm)", min_value=0.1, value=3.5, step=0.1)
    with col2:
        petal_length = st.number_input("Petal length (cm)", min_value=0.1, value=1.4, step=0.1)
        petal_width = st.number_input("Petal width (cm)", min_value=0.1, value=0.2, step=0.1)
    submitted = st.form_submit_button("Predict species")

if submitted:
    sample = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=FEATURE_COLUMNS,
    )
    prediction = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]
    st.success(f"Predicted species: **{prediction}**")
    st.subheader("Model confidence scores")
    st.bar_chart(pd.Series(probabilities, index=model.classes_, name="Probability"))
