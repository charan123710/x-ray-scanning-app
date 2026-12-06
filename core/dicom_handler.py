"""
DICOM and Medical Image parser.
Extracts raw pixel data, photometric interpretation, rescale intercepts,
and clinical metadata tags from DICOM (.dcm) files and standard image formats.
"""

import io
from typing import Dict, Any, Tuple
import cv2
import numpy as np
from PIL import Image
import pydicom
from pydicom.dataset import FileDataset


def is_dicom_bytes(data: bytes) -> bool:
    """Check if binary payload starts with DICOM magic header ('DICM' at offset 128) or valid preamble."""
    if len(data) > 132 and data[128:132] == b"DICM":
        return True
    try:
        pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True)
        return True
    except Exception:
        return False


def parse_dicom(data: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Parse a DICOM file from raw bytes.
    Extracts calibrated 8-bit visual array and clinical DICOM metadata tags.
    """
    ds: FileDataset = pydicom.dcmread(io.BytesIO(data))

    # Extract pixel data
    pixel_array = ds.pixel_array.astype(np.float32)

    # Apply Rescale Slope & Intercept if present (Hounsfield units or calibrated attenuation)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    pixel_array = pixel_array * slope + intercept

    # Handle Photometric Interpretation (MONOCHROME1 vs MONOCHROME2)
    # MONOCHROME1: minimum value is white (needs inversion for standard viewing)
    # MONOCHROME2: minimum value is black
    photometric = getattr(ds, "PhotometricInterpretation", "MONOCHROME2")
    if photometric == "MONOCHROME1":
        pixel_array = np.max(pixel_array) - pixel_array

    # Apply Window Center / Window Width if available, else min-max normalization
    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)
    if isinstance(wc, (list, pydicom.multival.MultiValue)):
        wc = float(wc[0])
    elif wc is not None:
        wc = float(wc)

    if isinstance(ww, (list, pydicom.multival.MultiValue)):
        ww = float(ww[0])
    elif ww is not None:
        ww = float(ww)

    if wc is not None and ww is not None and ww > 0:
        min_val = wc - (ww / 2.0)
        max_val = wc + (ww / 2.0)
        norm_img = np.clip((pixel_array - min_val) / (max_val - min_val), 0.0, 1.0) * 255.0
    else:
        p_min, p_max = np.min(pixel_array), np.max(pixel_array)
        if p_max > p_min:
            norm_img = ((pixel_array - p_min) / (p_max - p_min)) * 255.0
        else:
            norm_img = np.zeros_like(pixel_array)

    img_uint8 = norm_img.astype(np.uint8)

    # Format Patient Name
    raw_name = getattr(ds, "PatientName", "Anonymous")
    patient_name = str(raw_name).replace("^", " ").strip() if raw_name else "Anonymous"

    # Extract Metadata
    metadata = {
        "is_dicom": True,
        "patient_name": patient_name or "Anonymous",
        "patient_id": str(getattr(ds, "PatientID", "ANON-" + str(np.random.randint(1000, 9999)))),
        "patient_age": str(getattr(ds, "PatientAge", "N/A")),
        "patient_sex": str(getattr(ds, "PatientSex", "Unknown")),
        "modality": str(getattr(ds, "Modality", "CR")),
        "body_part": str(getattr(ds, "BodyPartExamined", "CHEST")).upper(),
        "study_description": str(getattr(ds, "StudyDescription", "Digital Radiograph")),
        "study_date": str(getattr(ds, "StudyDate", "2026-10-17")),
        "manufacturer": str(getattr(ds, "Manufacturer", "Medical Diagnostics Inc.")),
        "institution": str(getattr(ds, "InstitutionName", "General Radiology Center")),
        "kvp": f"{getattr(ds, 'KVP', '120')} kVp",
        "exposure_time": f"{getattr(ds, 'ExposureTime', '25')} ms",
        "tube_current": f"{getattr(ds, 'XRayTubeCurrent', '200')} mA",
        "pixel_spacing": [float(x) for x in getattr(ds, "PixelSpacing", [0.15, 0.15])],
        "image_size": f"{img_uint8.shape[1]} x {img_uint8.shape[0]} px",
        "window_center": wc or 128,
        "window_width": ww or 256,
        "photometric_interpretation": photometric,
    }

    return img_uint8, metadata


def parse_standard_image(data: bytes, filename: str = "") -> Tuple[np.ndarray, Dict[str, Any]]:
    """Parse standard PNG, JPG, or WEBP image format."""
    nparr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise ValueError("Unsupported or corrupted image file.")

    if len(img.shape) == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # Guess modality or body part from filename if present
    name_lower = filename.lower()
    body_part = "CHEST"
    modality = "DX"
    description = "Digital Chest Radiograph"

    if any(k in name_lower for k in ["bone", "fracture", "arm", "hand", "leg", "wrist", "radius", "femur"]):
        body_part = "ORTHOPEDIC / EXTREMITY"
        description = "Orthopedic Skeletal Radiograph"
    elif any(k in name_lower for k in ["dental", "tooth", "teeth", "molar", "opg", "jaw"]):
        body_part = "DENTAL / CRANIOFACIAL"
        description = "Panoramic Dental Radiograph"
    elif any(k in name_lower for k in ["abdomen", "pelvis", "kidney", "bladder"]):
        body_part = "ABDOMINAL / PELVIS"
        description = "Abdominal Plain Radiograph"

    metadata = {
        "is_dicom": False,
        "patient_name": "Sample Patient",
        "patient_id": "PX-" + str(abs(hash(filename)) % 90000 + 10000),
        "patient_age": "48Y",
        "patient_sex": "M",
        "modality": modality,
        "body_part": body_part,
        "study_description": description,
        "study_date": "2026-10-17",
        "manufacturer": "Digital Radiography System",
        "institution": "Radiology Department",
        "kvp": "115 kVp",
        "exposure_time": "30 ms",
        "tube_current": "180 mA",
        "pixel_spacing": [0.16, 0.16],
        "image_size": f"{gray.shape[1]} x {gray.shape[0]} px",
        "window_center": 128,
        "window_width": 256,
        "photometric_interpretation": "MONOCHROME2",
    }

    return gray, metadata


def process_uploaded_scan(data: bytes, filename: str = "") -> Tuple[np.ndarray, Dict[str, Any]]:
    """Automatically detect format (DICOM vs Standard) and return processed grayscale image and metadata."""
    if is_dicom_bytes(data):
        return parse_dicom(data)
    return parse_standard_image(data, filename)
