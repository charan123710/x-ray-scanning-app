"""
FastAPI application for AI X-ray Scanning, Radiograph Analysis,
and DICOM Medical PACS Viewing.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.dicom_handler import process_uploaded_scan
from core.image_filters import (
    apply_clahe,
    apply_invert,
    apply_sharpen,
    apply_window_level,
    apply_pseudocolor,
    image_to_base64,
    base64_to_image,
)
from core.analyzer import analyze_scan

app = FastAPI(
    title="RadixAI - Medical X-ray Diagnostic Suite",
    description="Full-stack AI Radiograph Examination, DICOM PACS Viewer & Diagnostic Report Generator",
    version="2.0.0",
)

# Enable CORS for local development flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "samples"

# Mount static files directory
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AnalyzeRequest(BaseModel):
    image_base64: str
    metadata: Optional[Dict[str, Any]] = None
    modality: Optional[str] = "auto"
    colormap: Optional[str] = "JET"


class FilterRequest(BaseModel):
    image_base64: str
    clahe: bool = False
    clip_limit: float = 2.5
    invert: bool = False
    sharpen: bool = False
    sharpen_strength: float = 1.2
    window_width: Optional[float] = None
    window_center: Optional[float] = None
    pseudocolor: str = "NONE"


@app.get("/")
def serve_index():
    """Serve main diagnostic workstation UI."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Workstation UI index.html not found.")
    return FileResponse(str(index_file))


@app.get("/api/health")
def health():
    return {"status": "operational", "system": "RadixAI Medical Imaging Engine v2.0"}


@app.get("/api/samples")
def list_sample_cases():
    """List pre-loaded clinical demonstration cases."""
    samples = [
        {
            "id": "chest_pneumonia",
            "title": "Chest CXR: Acute Lobar Pneumonia",
            "modality": "Chest (CXR)",
            "description": "Dense right lower lobe alveolar consolidation with air bronchograms",
            "filename": "chest_pneumonia.png",
            "badge": "High Urgency",
            "badge_color": "red",
        },
        {
            "id": "bone_fracture",
            "title": "Orthopedic: Forearm Radial Fracture",
            "modality": "Orthopedic / Extremity",
            "description": "Diaphyseal cortical break with subtle angular displacement",
            "filename": "bone_fracture.png",
            "badge": "Acute Trauma",
            "badge_color": "amber",
        },
        {
            "id": "chest_normal",
            "title": "Chest CXR: Clear / Normal Examination",
            "modality": "Chest (CXR)",
            "description": "Normal cardiopulmonary structures, sharp costophrenic angles",
            "filename": "chest_normal.png",
            "badge": "Routine",
            "badge_color": "emerald",
        },
        {
            "id": "dental_caries",
            "title": "Dental Bitewing: Molar Caries & Impaction",
            "modality": "Dental",
            "description": "Interproximal enamel-dentin lesion and angulated third molar",
            "filename": "dental_caries.png",
            "badge": "Clinical Dental",
            "badge_color": "blue",
        },
        {
            "id": "dicom_case",
            "title": "DICOM Clinical Study (.dcm file)",
            "modality": "DICOM (CR)",
            "description": "Genuine hospital DICOM PACS file with full metadata header tags",
            "filename": "study_chest_radiograph.dcm",
            "badge": "Real DICOM",
            "badge_color": "purple",
        },
    ]
    return {"samples": samples}


@app.get("/api/sample/{sample_id}")
def load_sample_case(sample_id: str):
    """Load and parse sample case file."""
    mapping = {
        "chest_pneumonia": "chest_pneumonia.png",
        "bone_fracture": "bone_fracture.png",
        "chest_normal": "chest_normal.png",
        "dental_caries": "dental_caries.png",
        "dicom_case": "study_chest_radiograph.dcm",
    }
    filename = mapping.get(sample_id)
    if not filename:
        raise HTTPException(status_code=404, detail="Sample case ID not found.")

    file_path = SAMPLES_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File {filename} not found.")

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    img, metadata = process_uploaded_scan(file_bytes, filename=filename)
    b64 = image_to_base64(img)

    return {
        "success": True,
        "filename": filename,
        "image_base64": b64,
        "metadata": metadata,
    }


@app.post("/api/upload")
async def upload_radiograph(file: UploadFile = File(...)):
    """Handle upload of DICOM (.dcm) or standard radiograph images (PNG/JPG/WEBP)."""
    try:
        data = await file.read()
        if len(data) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded.")

        img, metadata = process_uploaded_scan(data, filename=file.filename or "uploaded_scan")
        b64 = image_to_base64(img)

        return {
            "success": True,
            "filename": file.filename,
            "image_base64": b64,
            "metadata": metadata,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error parsing medical image: {str(e)}")


@app.post("/api/analyze")
def run_diagnostic_analysis(req: AnalyzeRequest):
    """Run AI diagnostic analysis, compute metrics, detect conditions, and render attention heatmap."""
    try:
        img = base64_to_image(req.image_base64)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image data.")

        metadata = req.metadata or {}
        analysis = analyze_scan(
            image=img,
            metadata=metadata,
            requested_modality=req.modality or "auto",
            colormap=req.colormap or "JET",
        )
        return analysis
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Diagnostic analysis failed: {str(e)}")


@app.post("/api/apply-filter")
def apply_image_filter(req: FilterRequest):
    """Apply client-selected digital image enhancement filters."""
    try:
        img = base64_to_image(req.image_base64)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image data.")

        # Window/Level
        if req.window_width is not None and req.window_center is not None:
            img = apply_window_level(img, req.window_width, req.window_center)

        # CLAHE
        if req.clahe:
            img = apply_clahe(img, clip_limit=req.clip_limit)

        # Invert
        if req.invert:
            img = apply_invert(img)

        # Sharpen
        if req.sharpen:
            img = apply_sharpen(img, strength=req.sharpen_strength)

        # Pseudo-color
        if req.pseudocolor and req.pseudocolor.upper() != "NONE":
            img = apply_pseudocolor(img, colormap=req.pseudocolor)

        b64 = image_to_base64(img)
        return {"success": True, "image_base64": b64}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Filter processing error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
