import sys
from unittest.mock import MagicMock

# --- FORCE HEADLESS MODE ---
# This fakes the desktop interface elements completely before Orange can look for them.
class DummyQt(MagicMock):
    __version__ = "5.15.10"
    PYQT_VERSION_STR = "5.15.10"

dummy_mock = DummyQt()
sys.modules['PyQt5'] = dummy_mock
sys.modules['PyQt5.QtCore'] = dummy_mock
sys.modules['PyQt5.QtGui'] = dummy_mock
sys.modules['PyQt5.QtWidgets'] = dummy_mock
sys.modules['AnyQt'] = dummy_mock
sys.modules['AnyQt.QtCore'] = dummy_mock
sys.modules['AnyQt.QtGui'] = dummy_mock
sys.modules['AnyQt.QtWidgets'] = dummy_mock
# ----------------------------

import os
import numpy as np
import pickle
from PIL import Image
import streamlit as st
import gdown
import Orange  # Ensures Orange modules are mapped out for the unpickler

st.set_page_config(page_title="Vegetable Classifier", page_icon="🥦")
st.title("🥦 Vegetable Classifier Web App")

@st.cache_resource
def load_model():
    model_path = "vegetable_model.pkcls"
    if not os.path.exists(model_path):
        with st.spinner("Downloading AI Model (120MB)... Please wait!"):
            FILE_ID = "1k0bn3-lEQ4YOLUXLBSRJToAU6Un5Yjwo"
            download_url = f"https://drive.google.com/uc?id={FILE_ID}"
            gdown.download(download_url, model_path, quiet=False)
            
    with open(model_path, "rb") as f:
        return pickle.load(f)

try:
    model = load_model()
    st.success("System: Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model file: {e}")
    st.stop()

uploaded_file = st.file_uploader("Upload a vegetable image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    temp_filename = "temp_prediction_image.jpg"
    try:
        image = Image.open(uploaded_file)
        rgb_image = image.convert("RGB")
        resized_image = rgb_image.resize((227, 227))
        resized_image.save(temp_filename, "JPEG")
        st.image(image, caption="Uploaded Image File", use_container_width=True)

        with st.spinner("Extracting SqueezeNet features..."):
            import orangecontrib.imageanalytics.image_embedder as embedding
            embedder = embedding.ImageEmbedder(model="squeezenet")
            features = embedder([temp_filename])
            flat_features = np.array(features).reshape(1, -1)
            
            raw_skl_model = model.skl_model
            prediction_array = raw_skl_model.predict(flat_features)
            prediction_index = int(prediction_array[0])
            predicted_class = model.domain.class_var.values[prediction_index]

            st.success(f"### 🎯 Prediction: **{predicted_class}**")
    except Exception as e:
        st.error(f"An error occurred: {e}")
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
