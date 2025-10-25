import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import os
from src.grad_cam import generate_gradcam_heatmap  # assumes you have this
from tensorflow.keras.preprocessing import image as keras_image
# src/train.py
from .model import build_model
from .dataloader import make_tf_dataset
from .utils import load_labels_csv, train_val_split

# --- Page Setup ---
st.set_page_config(page_title="AI Glaucoma Detection - Drishti", page_icon="🩺", layout="wide")

# --- Custom CSS Styling ---
st.markdown("""
    <style>
    body { background-color: #0f111a; color: white; }
    .stApp { background-color: #0f111a; }
    .main-title {
        text-align: center; font-size: 2.5em; font-weight: bold;
        color: #00c8ff; margin-top: 10px;
    }
    .sub-title {
        text-align: center; color: #a0a0a0; font-size: 1.1em; margin-bottom: 40px;
    }
    .result-box {
        background-color: #1b2130; border-radius: 20px; padding: 30px;
        text-align: center; box-shadow: 0 0 20px rgba(0,0,0,0.4);
    }
    hr { border: 1px solid #333; margin: 40px 0; }
    </style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("<div class='main-title'>🩺 AI-Based Glaucoma Detection (Drishti-GS)</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Upload a retinal fundus image to detect early signs of glaucoma using AI</div>", unsafe_allow_html=True)

# --- Load Model ---
MODEL_PATH = os.path.join("checkpoints", "best_model.h5")
if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found. Please train the model and save it to checkpoints/best_model.h5")
    st.stop()

model = tf.keras.models.load_model(MODEL_PATH)

# --- Upload Section ---
uploaded_file = st.file_uploader("📁 Upload a Retinal Fundus Image", type=["jpg", "jpeg", "png", "tif"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    # --- Preprocess ---
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # --- Predict ---
    with st.spinner("🔍 Analyzing image..."):
        preds = model.predict(img_array)
        prob = float(preds[0][0])
        label = "Glaucoma Detected 👁️" if prob > 0.5 else "Normal Eye ✅"
        color = "#ff4b4b" if prob > 0.5 else "#00e676"

    # --- Result Box ---
    with col2:
        st.markdown(f"""
            <div class='result-box'>
                <h2 style='color:{color};'>{label}</h2>
                <h4>Prediction Confidence: {prob*100:.2f}%</h4>
            </div>
        """, unsafe_allow_html=True)
        st.progress(prob if prob > 0.5 else 1 - prob)

    # --- Grad-CAM Visualization ---
    st.markdown("<hr>", unsafe_allow_html=True)
    st.subheader("🧠 Model Focus Visualization (Grad-CAM)")
    heatmap = generate_gradcam_heatmap(model, img_array, last_conv_layer_name=None)

    # overlay Grad-CAM
    orig = np.array(image.resize((224, 224)))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(orig, 0.6, heatmap_colored, 0.4, 0)

    st.image(superimposed_img, caption="Grad-CAM Heatmap Overlay", use_container_width=True)

# --- Footer ---
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    "<center>👁️ Developed by <b>Akshatha Kamath</b> | AI Glaucoma Detection using Drishti-GS Dataset</center>",
    unsafe_allow_html=True
)
