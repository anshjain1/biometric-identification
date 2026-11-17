from typing import TypedDict, List, Dict, Any, Optional


class VerificationState(TypedDict, total=False):

    # ========================================================
    # INPUT
    # ========================================================

    input_image_path: str
    input_type: str

    # "face" or "muzzle"
    artifact_loading_status: str
    # ========================================================
    # SELECTED REGISTRATION
    # ========================================================

    registration_id: str

    embedding_model_path: str
    class_mapping_path: str

    svm_model_path: str
    idx_to_class_path: str

    chosen_tsep_path: str
    chosen_tsep: float

    # ========================================================
    # PREPROCESSING MODEL PATHS
    # ========================================================

    muzzle_model_path: str
    biometric_classifier_path: str

    # ========================================================
    # TEMPORARY IMAGE PATHS
    # ========================================================

    verification_temp_dir: str

    cropped_muzzle_path: str
    quality_checked_image_path: str
    normalized_image_path: str

    # ========================================================
    # PREPROCESSING SETTINGS
    # ========================================================

    muzzle_confidence_threshold: float
    yolo_confidence: float

    min_brightness: float
    max_brightness: float

    min_blurness: float

    min_width: int
    min_height: int

    min_aspect_ratio: float
    max_aspect_ratio: float

    normalization_width: int
    normalization_height: int

    normalization_jpeg_quality: int
    normalization_padding_value: int

    biometric_quality_threshold: float

    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    input_validation_status: str

    # ========================================================
    # MUZZLE PREPROCESSING
    # ========================================================

    muzzle_preprocessing_status: str
    muzzle_preprocessing_result: Dict[str, Any]

    # ========================================================
    # IMAGE QUALITY
    # ========================================================

    image_quality_status: str
    image_quality_result: Dict[str, Any]

    # ========================================================
    # NORMALIZATION
    # ========================================================

    normalization_status: str
    normalization_result: Dict[str, Any]

    # ========================================================
    # BIOMETRIC QUALITY
    # ========================================================

    biometric_quality_status: str
    biometric_quality_result: Dict[str, Any]

    # ========================================================
    # EMBEDDING
    # ========================================================

    query_embedding: Any
    embedding_status: str

    # ========================================================
    # SVM PREDICTION
    # ========================================================

    svm_scores: List[float]

    svm_candidates: List[Dict[str, Any]]

    predicted_cattle_id: Optional[str]

    top1_score: Optional[float]
    top2_score: Optional[float]

    score_margin: Optional[float]

    svm_status: str
    svm_prediction: Optional[str]

    # ========================================================
    # FINAL VERIFICATION
    # ========================================================

    verification_status: str

    verification_result: Optional[str]

    verification_method: str

    verification_confidence: Optional[float]

    # ========================================================
    # FUTURE VLM FALLBACK
    # ========================================================

    vlm_candidates: List[Dict[str, Any]]

    vlm_result: Optional[str]

    vlm_status: str
    vlm_reference_a_path: Optional[str]
    vlm_reference_b_path: Optional[str]

    vlm_reason: Optional[str]

    # ========================================================
    # ERRORS
    # ========================================================

    errors: List[str]