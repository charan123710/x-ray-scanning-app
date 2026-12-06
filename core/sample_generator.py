"""
Synthesizes high-fidelity medical sample X-rays and genuine DICOM files
for instant out-of-the-box demonstration of the diagnostic scanning pipeline.
"""

import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid


def create_chest_xray(has_pathology: bool = False) -> np.ndarray:
    """Generate realistic chest radiograph simulation with ribcage, lungs, heart, and spine."""
    width, height = 640, 640
    # Base background (ambient radiation / body soft tissue)
    img = np.full((height, width), 40, dtype=np.uint8)

    # Soft tissue contour (thorax outline)
    cv2.ellipse(img, (width // 2, height // 2 + 30), (int(width * 0.44), int(height * 0.46)), 0, 0, 360, 65, -1)

    # Spine column
    cv2.rectangle(img, (width // 2 - 22, 40), (width // 2 + 22, height - 30), 110, -1)
    # Vertebral bodies horizontal bands
    for y in range(60, height - 40, 28):
        cv2.line(img, (width // 2 - 25, y), (width // 2 + 25, y), 135, 3)

    # Clavicles (collar bones)
    cv2.ellipse(img, (int(width * 0.30), 110), (90, 16), -12, 0, 360, 140, -1)
    cv2.ellipse(img, (int(width * 0.70), 110), (90, 16), 12, 0, 360, 140, -1)

    # Lung fields (radiolucent = darker air pockets)
    # Right Hemithorax (Patient's right = Left on image)
    right_lung_pts = np.array([
        [int(width * 0.22), 120],
        [int(width * 0.40), 150],
        [int(width * 0.42), 480],
        [int(width * 0.38), 530],
        [int(width * 0.12), 520],
        [int(width * 0.14), 220],
    ], dtype=np.int32)
    cv2.fillPoly(img, [right_lung_pts], 20)

    # Left Hemithorax (Patient's left = Right on image)
    left_lung_pts = np.array([
        [int(width * 0.78), 120],
        [int(width * 0.60), 150],
        [int(width * 0.58), 440],
        [int(width * 0.64), 530],
        [int(width * 0.88), 520],
        [int(width * 0.86), 220],
    ], dtype=np.int32)
    cv2.fillPoly(img, [left_lung_pts], 20)

    # Mediastinum & Cardiac silhouette (Heart on patient left = image right)
    cv2.ellipse(img, (int(width * 0.54), int(height * 0.62)), (115, 95), 25, 0, 360, 105, -1)
    # Aortic knob
    cv2.circle(img, (int(width * 0.53), 220), 32, 100, -1)

    # Rib cage arches (posterior and anterior ribs)
    for i, ry in enumerate(range(160, 520, 38)):
        # Right ribs
        cv2.ellipse(img, (int(width * 0.26), ry), (110, 22), -15, 0, 360, 75 + (i * 3), 4)
        # Left ribs
        cv2.ellipse(img, (int(width * 0.74), ry), (110, 22), 15, 0, 360, 75 + (i * 3), 4)

    # Diaphragm domes
    cv2.ellipse(img, (int(width * 0.26), 550), (120, 55), 0, 180, 360, 120, -1)
    cv2.ellipse(img, (int(width * 0.74), 560), (120, 50), 0, 180, 360, 120, -1)

    # If pathology requested: simulate Right Lower Lobe Pneumonia Consolidation
    if has_pathology:
        # Patchy dense consolidation in the right base (image right / patient left or vice versa)
        for _ in range(120):
            rx = int(np.random.normal(int(width * 0.72), 32))
            ry = int(np.random.normal(int(height * 0.62), 35))
            rr = np.random.randint(8, 26)
            alpha_val = np.random.randint(110, 175)
            cv2.circle(img, (rx, ry), rr, alpha_val, -1)

        # Blunting of right costophrenic angle
        cv2.ellipse(img, (int(width * 0.84), 530), (55, 35), 0, 0, 360, 115, -1)

    # Add realistic radiographic scatter & Gaussian texture
    img = cv2.GaussianBlur(img, (7, 7), 2.0)
    noise = np.random.normal(0, 4.0, (height, width)).astype(np.float32)
    final_img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return final_img


def create_bone_fracture_xray() -> np.ndarray:
    """Generate realistic orthopedic radiograph with forearm radius/ulna acute fracture."""
    width, height = 500, 700
    img = np.full((height, width), 25, dtype=np.uint8)

    # Soft tissue limb shadow
    cv2.ellipse(img, (width // 2, height // 2), (160, 340), 0, 0, 360, 60, -1)

    # Radius bone (lateral shaft)
    # Cortical wall left
    cv2.line(img, (170, 40), (175, 660), 220, 18)
    cv2.line(img, (225, 40), (220, 660), 220, 18)
    # Medullary canal (cancellous bone interior)
    cv2.rectangle(img, (180, 40), (218, 660), 140, -1)

    # Ulna bone (medial shaft)
    cv2.line(img, (280, 40), (285, 660), 220, 14)
    cv2.line(img, (325, 40), (320, 660), 220, 14)
    cv2.rectangle(img, (290, 40), (318, 660), 135, -1)

    # Trabecular bone texture
    for y in range(50, 650, 6):
        cv2.line(img, (180, y), (216, y), np.random.randint(120, 160), 1)
        cv2.line(img, (290, y), (316, y), np.random.randint(120, 160), 1)

    # Fracture line across the Radius at y = 350-380
    fx_pts = np.array([
        [160, 345],
        [190, 360],
        [210, 355],
        [235, 375]
    ], dtype=np.int32)
    # Sharp dark radiolucent fracture gap
    cv2.polylines(img, [fx_pts], False, 20, 5)

    # Bone displacement step-off
    cv2.circle(img, (168, 345), 6, 25, -1)
    cv2.circle(img, (230, 375), 6, 25, -1)

    # Localized soft tissue hematoma/swelling
    cv2.ellipse(img, (150, 360), (45, 60), 0, 0, 360, 80, -1)

    # Smoothing and radiographic noise
    img = cv2.GaussianBlur(img, (5, 5), 1.2)
    noise = np.random.normal(0, 3.5, (height, width)).astype(np.float32)
    final_img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return final_img


def create_dental_xray() -> np.ndarray:
    """Generate dental bitewing/panoramic radiograph with tooth crowns, roots, and caries."""
    width, height = 750, 480
    img = np.full((height, width), 35, dtype=np.uint8)

    # Alveolar bone crest
    cv2.rectangle(img, (40, 240), (width - 40, height - 30), 130, -1)

    # Teeth array (Molars and premolars)
    teeth_centers = [120, 240, 370, 510, 640]
    for i, cx in enumerate(teeth_centers):
        # Tooth Crown (Dense white enamel)
        cv2.ellipse(img, (cx, 190), (45, 55), 0, 0, 360, 235, -1)
        # Dentin body
        cv2.ellipse(img, (cx, 210), (36, 42), 0, 0, 360, 185, -1)
        # Pulp chamber (dark internal space)
        cv2.ellipse(img, (cx, 215), (14, 25), 0, 0, 360, 65, -1)

        # Roots embedded in alveolar bone
        # Mesial root
        cv2.ellipse(img, (cx - 18, 310), (16, 75), 5, 0, 360, 185, -1)
        cv2.line(img, (cx - 18, 240), (cx - 18, 375), 55, 3)  # Root canal
        # Distal root
        cv2.ellipse(img, (cx + 18, 310), (16, 75), -5, 0, 360, 185, -1)
        cv2.line(img, (cx + 18, 240), (cx + 18, 375), 55, 3)  # Root canal

    # Add Caries (Cavity) on Molar #3 at cx = 370
    # Radiolucent interproximal defect breaking through enamel and dentin
    cv2.circle(img, (335, 185), 15, 45, -1)
    cv2.ellipse(img, (342, 192), (12, 18), 30, 0, 360, 55, -1)

    # Impacted third molar at right border
    cv2.ellipse(img, (685, 270), (42, 50), -65, 0, 360, 220, -1)

    # Blur and grain
    img = cv2.GaussianBlur(img, (5, 5), 1.2)
    noise = np.random.normal(0, 3.5, (height, width)).astype(np.float32)
    final_img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return final_img


def create_sample_dicom(dest_path: str, image_array: np.ndarray, patient_name: str = "CONNER^SARAH", study_desc: str = "CHEST PA"):
    """Create a standardized medical DICOM (.dcm) file with clinical header tags."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.ComputedRadiographyImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta

    ds.PatientName = patient_name
    ds.PatientID = "RAD-" + str(np.random.randint(10000, 99999))
    ds.PatientBirthDate = "19780512"
    ds.PatientSex = "F"
    ds.PatientAge = "048Y"
    ds.StudyDate = "20261017"
    ds.StudyTime = "084500"
    ds.Modality = "CR"
    ds.BodyPartExamined = "CHEST"
    ds.StudyDescription = study_desc
    ds.Manufacturer = "Siemens Healthineers"
    ds.InstitutionName = "Advanced Medical Imaging Center"
    ds.KVP = "120"
    ds.ExposureTime = "25"
    ds.XRayTubeCurrent = "250"
    ds.Rows, ds.Columns = image_array.shape
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.WindowCenter = 128
    ds.WindowWidth = 256
    ds.RescaleIntercept = "0"
    ds.RescaleSlope = "1"
    ds.PixelSpacing = [0.143, 0.143]
    ds.PixelData = image_array.tobytes()

    ds.is_little_endian = True
    ds.is_implicit_VR = False

    ds.save_as(dest_path, write_like_original=False)


def generate_all_samples(samples_dir: str):
    """Generate all demo medical datasets into target folder."""
    os.makedirs(samples_dir, exist_ok=True)

    # 1. Normal Chest
    normal_cxr = create_chest_xray(has_pathology=False)
    cv2.imwrite(os.path.join(samples_dir, "chest_normal.png"), normal_cxr)

    # 2. Pneumonia Chest
    pneumonia_cxr = create_chest_xray(has_pathology=True)
    cv2.imwrite(os.path.join(samples_dir, "chest_pneumonia.png"), pneumonia_cxr)

    # 3. Bone Fracture
    fracture_img = create_bone_fracture_xray()
    cv2.imwrite(os.path.join(samples_dir, "bone_fracture.png"), fracture_img)

    # 4. Dental Caries
    dental_img = create_dental_xray()
    cv2.imwrite(os.path.join(samples_dir, "dental_caries.png"), dental_img)

    # 5. Genuine DICOM file
    dicom_path = os.path.join(samples_dir, "study_chest_radiograph.dcm")
    create_sample_dicom(dicom_path, pneumonia_cxr, patient_name="CONNER^SARAH", study_desc="CHEST PA & LATERAL")


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "static" / "samples"
    generate_all_samples(str(out_dir))
    print(f"Sample library successfully generated in {out_dir}")
