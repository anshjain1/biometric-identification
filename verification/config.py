from pathlib import Path

# ============================================================
# BASE DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
# ============================================================
# REFERENCE DATASET
# ============================================================

DATASET_DIR = BASE_DIR / "data" / "dataset" / "train"
# ============================================================
# REGISTRATION ARTIFACT DIRECTORIES
# ============================================================

EMBEDDING_DIR = MODEL_DIR / "embedding"
SVM_DIR = OUTPUT_DIR / "svm"

# ============================================================
# PREPROCESSING MODEL PATHS
# ============================================================

MUZZLE_MODEL_PATH = (
    MODEL_DIR
    / "muzzle_detection"
    / "best_reconstructed.pt"
)

BIOMETRIC_CLASSIFIER_PATH = (
    MODEL_DIR
    / "muzzle_classification"
    / "muzzle_classifier.keras"
)

# ============================================================
# VERIFICATION OUTPUT DIRECTORIES
# ============================================================

VERIFICATION_OUTPUT_DIR = OUTPUT_DIR / "verification"

VERIFICATION_TEMP_DIR = (
    VERIFICATION_OUTPUT_DIR / "temporary"
)

VERIFICATION_REPORTS_DIR = (
    VERIFICATION_OUTPUT_DIR / "reports"
)

# ============================================================
# IMAGE SETTINGS
# Keep these consistent with registration.
# ============================================================

SUPPORTED_IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)

# ============================================================
# MUZZLE DETECTION SETTINGS
# ============================================================

MUZZLE_CONFIDENCE_THRESHOLD = 0.5
YOLO_CONFIDENCE = 0.001

# ============================================================
# IMAGE QUALITY SETTINGS
# Same values as registration/config.py
# ============================================================

MIN_BRIGHTNESS = 50
MAX_BRIGHTNESS = 200

MIN_BLURNESS = 100

MIN_WIDTH = 256
MIN_HEIGHT = 256

MIN_ASPECT_RATIO = 0.5
MAX_ASPECT_RATIO = 2.0

# ============================================================
# NORMALIZATION SETTINGS
# Same values as registration/config.py
# ============================================================

NORMALIZATION_WIDTH = 480
NORMALIZATION_HEIGHT = 320

NORMALIZATION_JPEG_QUALITY = 90
NORMALIZATION_PADDING_VALUE = 0

# ============================================================
# BIOMETRIC QUALITY SETTINGS
# ============================================================

BIOMETRIC_QUALITY_THRESHOLD = 0.5

# ============================================================
# SVM SETTINGS
# ============================================================

# The actual T_sep is loaded automatically from
# the selected registration's chosen_tsep.json.

# Number of top SVM candidates to retain for future VLM use.
SVM_TOP_K = 5