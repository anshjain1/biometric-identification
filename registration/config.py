from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

# ============================================================
# INPUT DATA
# ============================================================

DATASET_DIR = DATA_DIR / "dataset"

INCOMING_UPLOADS_DIR = DATA_DIR / "incoming_uploads"

# Incoming uploads are divided by image type
FACE_UPLOADS_DIR = INCOMING_UPLOADS_DIR / "face"

MUZZLE_UPLOADS_DIR = INCOMING_UPLOADS_DIR / "muzzle"

# ============================================================
# MODEL PATHS
# ============================================================

MUZZLE_MODEL_PATH = (
    MODEL_DIR
    / "muzzle_detection"
    / "best_reconstructed.pt"
)

# ============================================================
# OUTPUT PATHS
# ============================================================

# Common output for both cropped face images
# and directly copied muzzle images
PROCESSED_MUZZLES_DIR = OUTPUT_DIR / "processed_muzzles"

# Detection previews generated only for face images
MUZZLE_DETECTIONS_DIR = OUTPUT_DIR / "muzzle_detections"

NORMALIZED_MUZZLES_DIR = OUTPUT_DIR / "normalized_muzzles"

QUALITY_REPORTS_DIR = OUTPUT_DIR / "quality_reports"

REGISTRATION_REPORTS_DIR = OUTPUT_DIR / "registration_reports"

# Images that pass image quality checks
QUALITY_ACCEPTED_DIR = OUTPUT_DIR / "quality_accepted"

# Images that fail image quality checks
QUALITY_REJECTED_DIR = OUTPUT_DIR / "quality_rejected"

# ============================================================
# MUZZLE DETECTION SETTINGS
# ============================================================

MUZZLE_CONFIDENCE_THRESHOLD = 0.5

YOLO_CONFIDENCE = 0.001


# ============================================================
# IMAGE QUALITY SETTINGS
# ============================================================

MIN_BRIGHTNESS = 50
MAX_BRIGHTNESS = 200
MIN_BLURNESS = 100

MIN_WIDTH = 256
MIN_HEIGHT = 256

MIN_ASPECT_RATIO = 0.5
MAX_ASPECT_RATIO = 2.0


TRACKING_REPORTS_DIR = REGISTRATION_REPORTS_DIR
IMAGE_TRACKING_FILENAME = "image_tracking.json"
REGISTRATION_SUMMARY_FILENAME = "summary.json"

SUPPORTED_IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
)

# ============================================================
# NORMALIZATION
# ============================================================

NORMALIZED_MUZZLES_DIR = OUTPUT_DIR / "normalized_muzzles"

NORMALIZATION_WIDTH = 480
NORMALIZATION_HEIGHT = 320

NORMALIZATION_JPEG_QUALITY = 90
NORMALIZATION_PADDING_VALUE = 0


# ============================================================
# BIOMETRIC QUALITY CLASSIFICATION
# ============================================================

MUZZLE_CLASSIFIER_PATH = (
    MODEL_DIR / "muzzle_classification" / "muzzle_classifier.keras"
)

BIOMETRIC_QUALITY_ACCEPTED_DIR = (
    OUTPUT_DIR / "biometric_quality_accepted"
)

BIOMETRIC_QUALITY_REJECTED_DIR = (
    OUTPUT_DIR / "biometric_quality_rejected"
)

BIOMETRIC_QUALITY_THRESHOLD = 0.5

# ============================================================
# DATASET MERGE SETTINGS
# ============================================================

DATASET_TRAIN_RATIO = 14
DATASET_VAL_RATIO = 3

EMBEDDING_OUTPUT_DIR = MODEL_DIR / "embedding"

# ============================================================
# SVM TRAINING
# ============================================================

SVM_OUTPUT_DIR = OUTPUT_DIR / "svm"