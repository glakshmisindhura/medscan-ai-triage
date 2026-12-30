import hashlib
import io
import numpy as np
import pydicom
import streamlit as st
import torch
import torchxrayvision as xrv
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

st.set_page_config(page_title="MedScan AI: Clinical X-Ray Triage", layout="wide")

@st.cache_resource
def load_medical_model():
    # Disable op_threshs plateau so Grad-CAM gradients flow cleanly
    model = xrv.models.DenseNet(weights="densenet121-res224-all", op_threshs=None)
    model.eval()
    return model

model = load_medical_model()

def process_uploaded_file(uploaded_file):
    if uploaded_file.name.lower().endswith(".dcm"):
        ds = pydicom.dcmread(io.BytesIO(uploaded_file.getvalue()))
        raw_id = str(getattr(ds, "PatientID", "UNKNOWN"))
        safe_id = hashlib.sha256(raw_id.encode()).hexdigest()[:10]
        meta = {
            "Safe Patient ID (Anonymized)": safe_id,
            "Age": str(getattr(ds, "PatientAge", "N/A")),
            "Sex": str(getattr(ds, "PatientSex", "N/A")),
            "Modality": str(getattr(ds, "Modality", "DX")),
        }
        pixels = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            pixels = np.max(pixels) - pixels
        p_min, p_max = pixels.min(), pixels.max()
        if p_max > p_min:
            pixels = ((pixels - p_min) / (p_max - p_min)) * 255.0
        gray_img = Image.fromarray(pixels.astype(np.uint8)).resize((224, 224)).convert("L")
    else:
        meta = {
            "Safe Patient ID (Anonymized)": "ANONYMIZED_UPLOAD",
            "Age": "N/A",
            "Sex": "N/A",
            "Modality": "Chest X-Ray",
        }
        gray_img = Image.open(uploaded_file).resize((224, 224)).convert("L")

    img_np = np.array(gray_img, dtype=np.float32)
    xrv_norm = xrv.datasets.normalize(img_np, maxval=255, reshape=True)
    input_tensor = torch.from_numpy(xrv_norm).unsqueeze(0)
    rgb_preview = gray_img.convert("RGB")
    return rgb_preview, input_tensor, meta

st.title("MedScan AI: Real Chest X-Ray Triage & Explainability")
st.markdown("Powered by **DenseNet-121 (`TorchXRayVision`)** trained on clinical chest X-ray datasets, with automated DICOM de-identification and **Grad-CAM** localization.")
st.warning("**Educational & Engineering Prototype Only:** Intended strictly for technical demonstration on anonymized chest X-rays—never use for real clinical diagnosis.")

uploaded_file = st.file_uploader("Upload Frontal Chest X-Ray (.dcm, .png, .jpg)", type=["dcm", "png", "jpg", "jpeg"])

if uploaded_file is not None:
    rgb_preview, input_tensor, meta = process_uploaded_file(uploaded_file)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.sigmoid(logits)[0].numpy()

    results = dict(zip(model.pathologies, probs))
    target_conditions = ["Pneumonia", "Consolidation", "Edema", "Effusion", "Cardiomegaly", "Atelectasis"]
    filtered_scores = {k: float(results[k]) for k in target_conditions if k in results}

    top_condition = max(filtered_scores, key=filtered_scores.get)
    top_prob = filtered_scores[top_condition]
    top_index = list(model.pathologies).index(top_condition)

    if top_prob > 0.70:
        triage, badge = "HIGH RISK (Urgent Priority)", "🔴"
    elif top_prob >= 0.45:
        triage, badge = "UNCERTAIN (Radiologist Review)", "🟡"
    else:
        triage, badge = "LOW RISK / NORMAL", "🟢"

    # Target the final denseblock layer cleanly
    cam = GradCAM(model=model, target_layers=[model.features.denseblock4.denselayer16])
    grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(top_index)])[0]
    rgb_float = np.array(rgb_preview, dtype=np.float32) / 255.0
    heatmap_overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Top Finding: {top_condition}", f"{top_prob:.1%}")
    c2.metric("Clinical Triage Status", f"{badge} {triage}")
    c3.metric("Anonymized ID", meta["Safe Patient ID (Anonymized)"])

    st.subheader("Pathology Risk Breakdown")
    st.bar_chart(filtered_scores)

    with st.expander("View De-Identified DICOM Metadata"):
        st.json(meta)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Standardized Chest X-Ray (224x224)")
        st.image(rgb_preview, width="stretch")
    with col_right:
        st.subheader(f"Grad-CAM Focus ({top_condition})")
        st.image(heatmap_overlay, width="stretch")
else:
    st.info("Upload an anonymized frontal chest X-ray (`.dcm`, `.png`, or `.jpg`) to inspect multi-disease risk scores and Grad-CAM heatmaps.")
