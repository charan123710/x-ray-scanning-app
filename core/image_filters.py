"""
Image processing and filtering utilities for medical X-ray radiographs.
Provides clinical-grade windowing, CLAHE, edge sharpening, and colormap transformations.
"""

import base64
import io
import cv2
import numpy as np
from PIL import Image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Ensure image is single-channel 8-bit grayscale."""
    if len(image.shape) == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def apply_clahe(image: np.ndarray, clip_limit: float = 3.0, tile_grid_size: int = 8) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
    Industry standard for enhancing trabecular bone patterns and lung parenchyma visibility.
    """
    gray = to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    enhanced = clahe.apply(gray)
    return enhanced


def apply_invert(image: np.ndarray) -> np.ndarray:
    """Invert radiograph polarity (standard positive vs negative bone view)."""
    return cv2.bitwise_not(image)


def apply_sharpen(image: np.ndarray, strength: float = 1.5) -> np.ndarray:
    """
    Unsharp masking for crisp cortical bone margins and micro-crack delineation.
    """
    gray = to_grayscale(image)
    gaussian = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(gray, 1.0 + strength, gaussian, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_window_level(image: np.ndarray, window_width: float, window_center: float) -> np.ndarray:
    """
    Apply standard DICOM Window Width (WW) and Window Level/Center (WL).
    Window Width controls contrast, Window Level controls brightness.
    """
    img_f = image.astype(np.float32)
    min_val = window_center - (window_width / 2.0)
    max_val = window_center + (window_width / 2.0)

    if max_val <= min_val:
        max_val = min_val + 1.0

    normalized = np.clip((img_f - min_val) / (max_val - min_val), 0.0, 1.0)
    return (normalized * 255.0).astype(np.uint8)


def apply_pseudocolor(image: np.ndarray, colormap: str = "JET") -> np.ndarray:
    """
    Apply clinical pseudo-coloring to highlight subtle tissue density gradients.
    """
    gray = to_grayscale(image)
    cm_map = {
        "JET": cv2.COLORMAP_JET,
        "TURBO": cv2.COLORMAP_TURBO,
        "INFERNO": cv2.COLORMAP_INFERNO,
        "VIRIDIS": cv2.COLORMAP_VIRIDIS,
        "BONE": cv2.COLORMAP_BONE,
        "HOT": cv2.COLORMAP_HOT,
    }
    selected_cm = cm_map.get(colormap.upper(), cv2.COLORMAP_JET)
    colored = cv2.applyColorMap(gray, selected_cm)
    return colored


def image_to_base64(image: np.ndarray, format_ext: str = "png") -> str:
    """Encode OpenCV image (BGR or Grayscale) to Base64 data URL string."""
    success, buffer = cv2.imencode(f".{format_ext}", image)
    if not success:
        raise ValueError("Could not encode image to specified format.")
    b64_str = base64.b64encode(buffer).decode("utf-8")
    mime = "image/png" if format_ext == "png" else "image/jpeg"
    return f"data:{mime};base64,{b64_str}"


def base64_to_image(b64_string: str) -> np.ndarray:
    """Decode base64 data string back to OpenCV BGR/Grayscale image array."""
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    data = base64.b64decode(b64_string)
    nparr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    return img
