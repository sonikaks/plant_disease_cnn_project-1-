"""Streamlit interface for Plant Disease Detection."""
from pathlib import Path
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("models/plant_disease_cnn.keras")
CLASS_PATH = Path("models/class_names.json")

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="centered")
st.title("🌿 Plant Disease Detection")
st.write("Upload a clear image of a plant leaf to get a CNN-based prediction.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    st.warning("Model files are missing. First prepare the dataset and train the CNN.")
    st.code("python split_dataset.py\npython train.py")
    st.stop()

class_names = json.loads(CLASS_PATH.read_text(encoding="utf-8"))
uploaded_file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded leaf image", use_container_width=True)
    if st.button("Detect Disease", type="primary"):
        model = load_model()
        resized = image.resize((128, 128))
        array = np.asarray(resized, dtype=np.float32)
        array = np.expand_dims(array, axis=0)
        probabilities = model.predict(array, verbose=0)[0]
        index = int(np.argmax(probabilities))
        label = class_names[index]
        confidence = float(probabilities[index]) * 100
        st.success(f"Prediction: **{label.replace('_', ' ')}**")
        st.metric("Model confidence", f"{confidence:.2f}%")
        st.caption("This is an educational image-classification demo, not professional agricultural diagnosis.")
        top_indices = np.argsort(probabilities)[::-1][:3]
        st.subheader("Top predictions")
        for i in top_indices:
            st.write(f"{class_names[i].replace('_', ' ')} — {probabilities[i]*100:.2f}%")
