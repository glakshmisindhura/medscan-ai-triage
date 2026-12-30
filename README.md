# MedScan AI: Automated Clinical Triage & Explainability Pipeline

An end-to-end medical imaging data engineering and deep learning triage application that ingests raw DICOM (`.dcm`) scans, enforces privacy anonymization, scores clinical risk with DenseNet-121, and generates visual Grad-CAM heatmaps.

**Live App:** PASTE-YOUR-STREAMLIT-URL-HERE

---

## Architecture & Workflow
1. **Bronze Layer (Raw Ingestion & De-Identification):** Parses raw medical DICOM (`.dcm`) files via `pydicom`, strips sensitive patient identifiers (`PatientName`, `PatientID`), and replaces IDs with salted SHA-256 hashes.
2. **Silver Layer (Standardization):** Normalizes 16-bit medical pixel intensities into standardized `224x224` RGB tensors and logs structured metadata.
3. **Gold Layer (AI Triage & Explainability):** Runs inference using a **DenseNet-121** backbone (`timm`), routes scans into three clinical priority queues (`HIGH RISK`, `UNCERTAIN`, `NORMAL`), and generates **Grad-CAM** attention heatmaps highlighting key image regions.
4. **Live Web Interface:** Interactive **Streamlit** application supporting real-time `.dcm`, `.png`, and `.jpg` uploads.

## Tech Stack
* **Data Engineering & Medical Formats:** Python, `pydicom`, NumPy, Pandas, SHA-256 Anonymization
* **Deep Learning & Explainability:** PyTorch, `timm` (DenseNet-121), `pytorch-grad-cam`
* **Deployment & UI:** Streamlit, GitHub, Streamlit Community Cloud
