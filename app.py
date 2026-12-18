import streamlit as st
from PIL import Image

from scripts.predict import available_models, predict

st.title("🛰️ Top-View Scene Classifier")

models = available_models()
if not models:
    st.error("No checkpoints found in outputs/checkpoints/")
    st.stop()

model_name = st.selectbox("Choose a model", models)
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file)
    st.image(image, use_container_width=True)
    if st.button("Predict", type="primary"):
        st.success(f"Prediction: **{predict(image, model_name)}**")