MedScan AI — Chest X-Ray Triage & Grad-CAM App

A web app that takes chest X-ray scans (.dcm, .png, or .jpg), strips patient details for privacy, predicts common thoracic conditions, and highlights the area of concern using Grad-CAM heatmaps.
Live Demo: https://medscan-ai-triage-cnka9ujmtyhwnvfevjjzzy.streamlit.app/

What It Does:
• DICOM Privacy Cleaning: Reads .dcm medical files with pydicom, removes patient names, and hashes patient IDs using SHA-256 before processing.
• Multi-Modality Routing: Supports frontal chest X-rays using TorchXRayVision (DenseNet-121 trained on public chest X-ray datasets), along with placeholder routes for bone X-rays and brain MRI slices.
• Visual Explainability (Grad-CAM): Generates a heatmap overlay showing which region of the scan influenced the prediction.
• Clinician Review & Export: Lets a reviewer confirm or override the suggested finding and download the session log as a CSV file.

Tools Used:
• Python, PyTorch, TorchXRayVision, timm
• pydicom, NumPy, Pandas, Pillow
• pytorch-grad-cam, Streamlit

How to Run Locally

bash
pip install -r requirements.txt
streamlit run app.py
Use code with caution.
Note: This is an educational/portfolio project built on public datasets and is not intended for real medical diagnosis.
