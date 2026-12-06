"""
Direct unit and integration test for RadixAI modules.
Tests DICOM processing, image filters, sample loading, and AI diagnostic analysis.
"""

import os
from pathlib import Path
from core.dicom_handler import process_uploaded_scan
from core.image_filters import (
    apply_clahe,
    apply_invert,
    apply_sharpen,
    apply_window_level,
    apply_pseudocolor,
    image_to_base64,
)
from core.analyzer import analyze_scan

def run_tests():
    samples_dir = Path("static/samples")

    # 1. Test DICOM file processing
    dicom_path = samples_dir / "study_chest_radiograph.dcm"
    assert dicom_path.exists(), "DICOM sample file missing"
    with open(dicom_path, "rb") as f:
        dicom_bytes = f.read()

    img, metadata = process_uploaded_scan(dicom_bytes, filename="study_chest_radiograph.dcm")
    assert img is not None and img.size > 0, "Failed to decode DICOM pixel data"
    assert metadata["is_dicom"] is True, "Metadata should indicate is_dicom=True"
    print(f" [OK] DICOM parser verified: {metadata['patient_name']}, {metadata['modality']}, {metadata['image_size']}")

    # 2. Test Standard PNG Sample
    png_path = samples_dir / "chest_pneumonia.png"
    assert png_path.exists(), "PNG sample file missing"
    with open(png_path, "rb") as f:
        png_bytes = f.read()

    png_img, png_meta = process_uploaded_scan(png_bytes, filename="chest_pneumonia.png")
    assert png_img is not None, "Failed to decode PNG image"
    print(f" [OK] Standard radiograph parser verified: {png_img.shape}")

    # 3. Test Image Filters
    clahe_img = apply_clahe(png_img)
    assert clahe_img.shape == png_img.shape, "CLAHE shape mismatch"
    inverted_img = apply_invert(png_img)
    assert inverted_img.shape == png_img.shape, "Invert shape mismatch"
    sharpened_img = apply_sharpen(png_img)
    assert sharpened_img.shape == png_img.shape, "Sharpen shape mismatch"
    pseudo_img = apply_pseudocolor(png_img, colormap="JET")
    assert len(pseudo_img.shape) == 3, "Pseudocolor should produce 3-channel image"
    print(" [OK] Image filtering pipeline verified (CLAHE, Invert, Sharpen, Colormap)")

    # 4. Test AI Diagnostic Analysis Engine
    analysis = analyze_scan(png_img, png_meta, requested_modality="chest", colormap="JET")
    assert "primary_diagnosis" in analysis, "Analysis missing primary diagnosis"
    assert "heatmap_base64" in analysis, "Analysis missing Grad-CAM heatmap"
    assert len(analysis["conditions"]) > 0, "No conditions evaluated"
    assert len(analysis["bounding_boxes"]) > 0, "Bounding boxes should be detected"
    print(f" [OK] AI Diagnostic Analysis verified: '{analysis['primary_diagnosis']}' (Urgency: {analysis['urgency']})")
    print(f"     Conditions: {[c['name'] + ': ' + str(c['probability']) + '%' for c in analysis['conditions'][:3]]}")

    # 5. Test Orthopedic Fracture Analysis
    fracture_path = samples_dir / "bone_fracture.png"
    with open(fracture_path, "rb") as f:
        fx_bytes = f.read()
    fx_img, fx_meta = process_uploaded_scan(fx_bytes, filename="bone_fracture.png")
    fx_analysis = analyze_scan(fx_img, fx_meta, requested_modality="orthopedic", colormap="TURBO")
    assert "Fracture" in fx_analysis["primary_diagnosis"] or fx_analysis["urgency"] == "HIGH", "Fracture not detected"
    print(f" [OK] Orthopedic Fracture Analysis verified: '{fx_analysis['primary_diagnosis']}'")

    print("\n>>> ALL 5 TEST SUITES PASSED! RADIX-AI ENGINE IS FULLY OPERATIONAL. <<<")

if __name__ == "__main__":
    run_tests()
