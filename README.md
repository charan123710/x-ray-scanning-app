# RadixAI — Medical X-Ray Diagnostic & PACS Workstation

**RadixAI** is a clinical-grade medical imaging application designed for rapid radiograph scanning, multi-modality anomaly detection, Grad-CAM attention heatmapping, and DICOM PACS viewing.

---

## 🌟 Key Features

### 1. Multi-Modality AI Diagnostic Engine
- **Chest Radiographs (CXR)**: Detects Lobar Pneumonia / Alveolar Consolidation, Pleural Effusion, Cardiomegaly (CTR calculation), Pulmonary Nodules, and Pneumothorax.
- **Orthopedic / Skeletal**: Cortical discontinuity & acute fracture line delineation, bone displacement step-offs, and osteopenia metrics.
- **Dental Imaging (Bitewing / OPG)**: Interproximal enamel/dentin caries (cavity) detection and impacted third molar identification.
- **Abdominal Plain Film (KUB)**: Radio-opaque densities (renal/ureteral calculi/stones) and bowel gas distension assessment.

### 2. Grad-CAM Attention Heatmaps
- Interactive heatmap layer with smooth alpha blending slider ($0\%$ to $100\%$).
- False-color medical color palettes: **Jet**, **Turbo**, **Inferno**, and **Viridis**.
- Pinpoints the exact focal coordinates that drove the diagnostic classification.

### 3. Professional Radiology Canvas & Tools
- **Pan & Zoom**: Smooth navigation with cursor-centered zoom ($15\%$ to $600\%$) and fit-to-screen.
- **Calibrated Digital Calipers**: Click and drag to measure anatomic structures with calibrated real-world millimeter ($\text{mm}$) distance readouts based on pixel spacing tags.
- **Split-Screen Comparison**: Drag the interactive slider to view before-and-after side-by-side comparison between the raw radiograph and the enhanced/AI overlay view.
- **Digital Windowing & Leveling**: Adjust Window Center (Brightness) and Window Width (Contrast) dynamically.
- **Medical Filters**: One-click CLAHE (Contrast Limited Adaptive Histogram Equalization), Bone Invert (Negative/Positive toggle), and Laplacian Edge Sharpening.

### 4. Full DICOM 3.0 Support
- Native parsing of `.dcm` files via `pydicom` with Rescale Slope/Intercept calibration and MONOCHROME1/2 handling.
- Integrated **DICOM Tag Inspector** modal displaying clinical header attributes (Patient ID, KVP, Exposure Time, Tube Current, Photometric Interpretation, etc.).

### 5. Automated Clinical Report Generation
- Radiologist-style structured impression with findings, quantitative metrics, and recommended follow-up actions.
- Integrated **Print to PDF** functionality for accredited clinical documentation.

---

## 🚀 Quick Start

### 1. Launch the Application
Run the launcher script to start the backend server and automatically open the application in your browser:

```powershell
python run.py
```

Or run directly with Uvicorn:
```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open your browser to: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## 📁 Pre-Loaded Clinical Cases
The application includes pre-loaded sample datasets in the left sidebar for instant testing:
1. **Chest CXR**: Acute Lobar Pneumonia
2. **Orthopedic**: Forearm Radial Bone Fracture
3. **Chest CXR**: Clear / Normal Examination
4. **Dental Bitewing**: Occlusal Caries & Third Molar Impaction
5. **Hospital DICOM File**: Clinical study `.dcm` file with full DICOM metadata

You can also click **Upload Scan** to inspect your own DICOM (`.dcm`), PNG, JPEG, or WEBP radiographs.
