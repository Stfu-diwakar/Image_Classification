import os

import gdown
import keras
import numpy as np
import streamlit as st
from PIL import Image

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

st.set_page_config(page_title="Cats vs Dogs Classifier", layout="centered")

MODEL_PATH = "cats_vs_dogs_cnn.keras"

MODEL_URL = "https://drive.google.com/uc?id=1uHxsyYwzjSmsuYMt7H4EHaHT-tSNa2Wc"


@st.cache_resource
def load_model():
    try:
        if not os.path.exists(MODEL_PATH):
            st.info("📥 Downloading model... (only first time)")
            gdown.download(MODEL_URL, MODEL_PATH, quiet=False)

        model = keras.models.load_model(MODEL_PATH, compile=False)
        return model

    except Exception as e:
        st.error("❌ Error loading model")
        st.exception(e)
        return None


model = load_model()

st.title("🐱🐶 Cats vs Dogs Image Classification")
st.write(
    "Upload an image and the model will predict whether it's a **Cat** or a **Dog**."
)

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    try:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_column_width=True)

        img = img.resize((150, 150))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)

        if prediction[0][0] > 0.5:
            st.success("🐶 Dog")
        else:
            st.success("🐱 Cat")

    except Exception as e:
        st.error("❌ Error during prediction")
        st.exception(e)
