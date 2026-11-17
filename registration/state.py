from typing import TypedDict, List, Dict, Any


class RegistrationState(TypedDict, total=False):

    # ========================================================
    # INPUT PATHS
    # ========================================================

    incoming_uploads_dir: str

    face_uploads_dir: str

    muzzle_uploads_dir: str

    dataset_dir: str

    # ========================================================
    # MODEL PATHS
    # ========================================================

    muzzle_model_path: str

    # ========================================================
    # OUTPUT PATHS
    # ========================================================

    processed_muzzles_dir: str

    muzzle_detections_dir: str

    normalized_muzzles_dir: str

    quality_reports_dir: str

    registration_reports_dir: str

    # ========================================================
    # MUZZLE DETECTION SETTINGS
    # ========================================================

    muzzle_confidence_threshold: float

    yolo_confidence: float

    # ========================================================
    # MUZZLE PROCESSING RESULTS
    # ========================================================

    muzzle_cropping_results: Dict[str, Any]

    processed_images: List[str]

    muzzle_cropping_status: str

    # ========================================================
    # PIPELINE STATUS AND ERRORS
    # ========================================================

    errors: List[str]

    registration_status: str



    # ========================================================
    # IMAGE QUALITY CHECK
    # ========================================================

    # IMAGE QUALITY OUTPUT PATHS
    quality_accepted_dir: str
    quality_rejected_dir: str

    # IMAGE QUALITY SETTINGS
    min_brightness: float
    max_brightness: float
    min_blurness: float
    min_width: int
    min_height: int
    min_aspect_ratio: float
    max_aspect_ratio: float

    # IMAGE QUALITY RESULTS
    image_quality_results: Dict[str, Any]
    quality_accepted_images: List[str]
    quality_rejected_images: List[Dict[str, Any]]
    image_quality_status: str

    registration_id: str
    registration_run_dir: str
    tracking_report_path: str

    image_tracking: Dict[str, Any]

    incoming_image_records: List[Dict[str, Any]]

    processed_image_map: List[Dict[str, Any]]


    # ========================================================
    # NORMALIZATION SETTINGS
    # ========================================================

    normalization_width: int
    normalization_height: int
    normalization_jpeg_quality: int
    normalization_padding_value: int

    # ========================================================
    # NORMALIZATION RESULTS
    # ========================================================

    normalized_muzzles_dir: str

    normalization_results: Dict[str, Any]

    normalized_images: List[str]

    normalization_status: str

    # Biometric quality classification
    muzzle_classifier_path: str

    biometric_quality_accepted_dir: str
    biometric_quality_rejected_dir: str

    biometric_quality_threshold: float

    biometric_quality_results: Dict[str, Any]
    biometric_quality_accepted_images: List[str]
    biometric_quality_rejected_images: List[str]

    biometric_quality_status: str


    # Dataset merge
    dataset_train_ratio: int
    dataset_val_ratio: int

    dataset_merge_results: Dict[str, Any]
    dataset_merge_added_images: List[str]
    dataset_merge_skipped_images: List[Dict[str, Any]]
    dataset_merge_status: str

    dataset_merge_new_cattle_ids: List[str]
    dataset_merge_new_cattle_count: int

    embedding_training_status: str
    embedding_training_results: Dict[str, Any]

    # ========================================================
    # SVM TRAINING
    # ========================================================

    svm_training_status: str

    svm_training_results: Dict[str, Any]