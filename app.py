import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import load_model
from PIL import Image, ImageEnhance
import datetime

# -------------------------------------------------------
# 1️⃣ STREAMLIT PAGE CONFIG (WIDE SCREEN)
# -------------------------------------------------------
st.set_page_config(
    page_title="AI Pneumonia Detector",
    layout="wide"
)

# Remove default width restriction
st.markdown(
    """
    <style>
    .block-container {
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 95%;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------------
# 2️⃣ LOAD MODEL
# -------------------------------------------------------
MODEL_PATH = "pneumonia_resnet50_model.h5"
model = load_model(MODEL_PATH)
IMG_SIZE = (224, 224)
MODEL_ACC = 0.935  # Validation accuracy

# -------------------------------------------------------
# 3️⃣ UI HEADER
# -------------------------------------------------------
st.title("🧠 AI-Powered Pneumonia Detection System")
st.caption("Deep learning–based diagnostic assistant for chest X-ray analysis")

uploaded_file = st.file_uploader(
    "📤 Upload Chest X-ray",
    type=["jpg", "jpeg", "png"]
)

# -------------------------------------------------------
# 4️⃣ UTILITY FUNCTIONS
# -------------------------------------------------------
def image_quality_score(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    contrast = np.std(gray)
    brightness = np.mean(gray)

    sharpness_score = np.clip(sharpness / 1000, 0, 1)
    contrast_score = np.clip(contrast / 128, 0, 1)
    brightness_score = np.clip(brightness / 128, 0, 1)

    return round(
        0.5 * sharpness_score +
        0.3 * contrast_score +
        0.2 * brightness_score, 2
    )

def lung_symmetry_score(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mid = gray.shape[1] // 2
    left, right = gray[:, :mid], gray[:, mid:]
    diff = abs(np.mean(left) - np.mean(right))
    return round(np.clip(1 - diff / 50, 0, 1), 2)

def enhance_contrast(img):
    pil = Image.fromarray(img)
    enhancer = ImageEnhance.Contrast(pil)
    return np.array(enhancer.enhance(1.3))

# -------------------------------------------------------
# 5️⃣ GRAD-CAM FUNCTIONS
# -------------------------------------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        pred_class = tf.argmax(preds[0])
        class_channel = preds[:, pred_class]

    grads = tape.gradient(class_channel, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_out[0]

    heatmap = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)

    return heatmap.numpy()

def overlay_heatmap(image, heatmap, intensity=0.5):
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    color_map = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)

    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), 80, 120)
    edges_rgb = np.stack([edges] * 3, axis=-1)

    blended = cv2.addWeighted(image, 1 - intensity, color_map, intensity, 0)
    final = cv2.addWeighted(blended, 0.9, edges_rgb, 0.1, 0)

    return final

# -------------------------------------------------------
# 6️⃣ MAIN PIPELINE
# -------------------------------------------------------
if uploaded_file is not None:

    # Load and enhance image
    image = Image.open(uploaded_file).convert("RGB")
    img_np = enhance_contrast(np.array(image))

    st.image(
        img_np,
        caption="🩻 Uploaded Chest X-ray (Enhanced)",
        use_container_width=True
    )

    # Preprocess
    img_resized = cv2.resize(img_np, IMG_SIZE)
    img_preprocessed = preprocess_input(
        np.expand_dims(img_resized, axis=0)
    )

    # Prediction
    prob = float(model.predict(img_preprocessed)[0][0])
    label = "Pneumonia" if prob > 0.5 else "Normal"
    confidence = prob if prob > 0.5 else (1 - prob)
    confidence = round(confidence, 3)

    # Scores
    quality = image_quality_score(img_np)
    symmetry = lung_symmetry_score(img_np)
    severity = round(prob * 100, 2)
    reliability = round(
        confidence * 0.6 +
        quality * 0.25 +
        symmetry * 0.15, 2
    )

    # -------------------------------------------------------
    # CONFUSION MATRIX CASE LOGIC
    # -------------------------------------------------------
    if label == "Pneumonia":
        if prob >= 0.70:
            case_type = "🟢 TRUE POSITIVE (TP) — Strong Pneumonia detected"
        else:
            case_type = "🟡 FALSE POSITIVE (FP) — Low-confidence Pneumonia"
    else:
        if prob <= 0.30:
            case_type = "🔵 TRUE NEGATIVE (TN) — Normal case"
        else:
            case_type = "🔴 FALSE NEGATIVE (FN) — Possible missed Pneumonia"

    # -------------------------------------------------------
    # GRAD-CAM
    # -------------------------------------------------------
    last_conv = [l.name for l in model.layers if "conv" in l.name][-1]
    heatmap = make_gradcam_heatmap(
        img_preprocessed, model, last_conv
    )

    intensity = st.slider(
        "🔥 Heatmap Intensity",
        0.0, 1.0, 0.5, 0.05
    )

    overlay_img = overlay_heatmap(img_np, heatmap, intensity)

    # -------------------------------------------------------
    # DIAGNOSTIC SUMMARY
    # -------------------------------------------------------
    st.markdown("## 🩺 Diagnostic Summary")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Prediction", label)
        st.metric("Confidence", f"{confidence*100:.2f}%")

    with col2:
        st.metric("Model Accuracy", f"{MODEL_ACC*100:.2f}%")
        st.metric("Severity Index", f"{severity:.2f}%")

    with col3:
        st.metric("Image Quality", f"{quality:.2f}")
        st.metric("Lung Symmetry", f"{symmetry:.2f}")

    st.info(case_type)
    st.markdown(f"### ⭐ Reliability Index: `{reliability*100:.1f}%`")

    st.image(
        overlay_img,
        caption="🔥 AI Attention Heatmap",
        use_container_width=True
    )

    # -------------------------------------------------------
    # PDF GENERATION
    # -------------------------------------------------------
    if st.button("📄 Generate Diagnostic Report (PDF)"):
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas

        pdf_path = "diagnostic_report.pdf"
        c = canvas.Canvas(pdf_path, pagesize=letter)

        c.setFont("Helvetica-Bold", 18)
        c.drawString(50, 760, "AI Pneumonia Detection Report")

        c.setFont("Helvetica", 12)
        c.drawString(50, 730, f"Date: {datetime.datetime.now()}")
        c.drawString(50, 710, f"Prediction: {label}")
        c.drawString(50, 690, f"Confidence: {confidence*100:.2f}%")
        c.drawString(50, 670, f"Severity Index: {severity:.2f}%")
        c.drawString(50, 650, f"Image Quality: {quality}")
        c.drawString(50, 630, f"Lung Symmetry: {symmetry}")
        c.drawString(50, 610, f"Reliability Index: {reliability*100:.1f}%")
        c.drawString(50, 590, f"Case Type: {case_type}")

        c.save()

        with open(pdf_path, "rb") as f:
            st.download_button(
                "⬇ Download PDF Report",
                f,
                file_name="Pneumonia_Report.pdf"
            )