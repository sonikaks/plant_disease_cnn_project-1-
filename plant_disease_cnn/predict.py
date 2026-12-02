"""Predict plant disease from one image."""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf

MODEL_PATH = Path("models/plant_disease_cnn.keras")
CLASS_PATH = Path("models/class_names.json")

def predict_image(image_path):
    if not MODEL_PATH.exists() or not CLASS_PATH.exists():
        raise FileNotFoundError("Train the model first by running: python train.py")
    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = json.loads(CLASS_PATH.read_text(encoding="utf-8"))
    image = tf.keras.utils.load_img(image_path, target_size=(128, 128))
    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)
    probabilities = model.predict(image_array, verbose=0)[0]
    index = int(np.argmax(probabilities))
    return class_names[index], float(probabilities[index]), probabilities

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to leaf image")
    args = parser.parse_args()
    label, confidence, _ = predict_image(args.image)
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")
