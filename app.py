import hashlib
import io
import numpy as np
import pydicom
import streamlit as st
import timm
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

st.set_page_config(page_title="MedScan AI Triage", layout="wide")

@st.cache_resource
def load_ai_model():
    model = timm.create_model("densenet121", pretrained=True, num_classes=2)
    model.eval()
    return model

model = load_ai_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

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
        p_min, p_max = pixels.min(), pixels.max()
        if p_max > p_min:
            pixels = ((pixels - p_min) / (p_max - p_min)) * 255.0
        clean_img = Image.fromarray(pixels.astype(np.uint8)).resize((224, 224)).convert("RGB")
    else:
        meta = {
            "Safe Patient ID (Anonymized)": "STANDARD_IMAGE",
            "Age": "N/A",
            "Sex": "N/A",
            "Modality": "X-Ray",
        }
        clean_img = Image.open(uploaded_file).resize((224, 224)).convert("RGB")
    return clean_img, meta

st.title("MedScan AI: Automated Clinical Triage & Explainability")
st.markdown("Upload a raw **DICOM (`.dcm`)** or **X-Ray (`.png`/`.jpg`)** scan to run real-time HIPAA anonymization, DenseNet-121 risk scoring, and Grad-CAM visual localization.")

uploaded_file = st.file_uploader("Upload Medical Scan (.dcm, .png, .jpg)", type=["dcm", "png", "jpg", "jpeg"])

if uploaded_file is not None:
    clean_img, meta = process_uploaded_file(uploaded_file)
    input_tensor = transform(clean_img).unsqueeze(0)

    # Run prediction
    with torch.no_grad():
        probs = torch.softmax(model(input_tensor), dim=1)[0]
        disease_prob = probs[1].item()

    if disease_prob > 0.80:
        triage, badge = "HIGH RISK (Urgent Priority)", "🔴"
    elif disease_prob >= 0.35:
        triage, badge = "UNCERTAIN (Radiologist Review)", "🟡"
    else:
        triage, badge = "NORMAL (Routine Queue)", "🟢"

    # Generate Grad-CAM with gradients enabled
    cam = GradCAM(model=model, target_layers=[model.features.denseblock4])
    grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(1)])[0]
    rgb_float = np.array(clean_img, dtype=np.float32) / 255.0
    heatmap_overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Disease Probability", f"{disease_prob:.2%}")
    c2.metric("Clinical Triage Status", f"{badge} {triage}")
    c3.metric("Anonymized ID", meta["Safe Patient ID (Anonymized)"])

    with st.expander("View De-Identified DICOM Metadata"):
        st.json(meta)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Cleaned Scan (224x224)")
        st.image(clean_img, width="stretch")
    with col_right:
        st.subheader("Grad-CAM Attention Heatmap")
        st.image(heatmap_overlay, width="stretch")
else:
    st.info("Upload any `.dcm` file from your `raw_scans/` folder or any chest X-ray image to test the live pipeline.")
