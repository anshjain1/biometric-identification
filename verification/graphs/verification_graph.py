from pathlib import Path
import logging

from langgraph.graph import StateGraph, END

from verification.state import VerificationState
from verification.artifacts import get_latest_registration_artifacts
from verification.nodes.vlm_fallback import (
    vlm_fallback_node,
)
from verification.config import (
    MUZZLE_MODEL_PATH,
    BIOMETRIC_CLASSIFIER_PATH,
    VERIFICATION_TEMP_DIR,

    MUZZLE_CONFIDENCE_THRESHOLD,
    YOLO_CONFIDENCE,

    MIN_BRIGHTNESS,
    MAX_BRIGHTNESS,
    MIN_BLURNESS,

    MIN_WIDTH,
    MIN_HEIGHT,

    MIN_ASPECT_RATIO,
    MAX_ASPECT_RATIO,

    NORMALIZATION_WIDTH,
    NORMALIZATION_HEIGHT,
    NORMALIZATION_JPEG_QUALITY,
    NORMALIZATION_PADDING_VALUE,

    BIOMETRIC_QUALITY_THRESHOLD,
)

from verification.nodes.input_validation import (
    input_validation_node,
)

from verification.nodes.muzzle_preprocessing import (
    muzzle_preprocessing_node,
)

from verification.nodes.image_quality import (
    image_quality_node,
)

from verification.nodes.normalization import (
    normalization_node,
)

from verification.nodes.biometric_quality import (
    biometric_quality_node,
)

from verification.nodes.embedding_extraction import (
    embedding_extraction_node,
)

from verification.nodes.svm_prediction import (
    svm_prediction_node,
)


logger = logging.getLogger(__name__)


# ============================================================
# LOAD REGISTRATION ARTIFACTS
# ============================================================

def load_registration_artifacts_node(state: VerificationState):
    """
    Select the latest complete registration and load
    its artifact paths into the verification state.
    """

    print("\n========== LOAD REGISTRATION ARTIFACTS ==========")

    try:

        artifacts = get_latest_registration_artifacts()

        print(
            "Selected registration:",
            artifacts["registration_id"],
        )

        return {
            "registration_id": artifacts["registration_id"],

            "embedding_model_path": (
                artifacts["embedding_model_path"]
            ),

            "class_mapping_path": (
                artifacts["class_mapping_path"]
            ),

            "svm_model_path": (
                artifacts["svm_model_path"]
            ),

            "idx_to_class_path": (
                artifacts["idx_to_class_path"]
            ),

            "chosen_tsep_path": (
                artifacts["chosen_tsep_path"]
            ),

            "chosen_tsep": artifacts["chosen_tsep"],

            "muzzle_model_path": str(
                MUZZLE_MODEL_PATH
            ),

            "biometric_classifier_path": str(
                BIOMETRIC_CLASSIFIER_PATH
            ),

            "verification_temp_dir": str(
                VERIFICATION_TEMP_DIR
            ),

            "muzzle_confidence_threshold": (
                MUZZLE_CONFIDENCE_THRESHOLD
            ),

            "yolo_confidence": YOLO_CONFIDENCE,

            "min_brightness": MIN_BRIGHTNESS,
            "max_brightness": MAX_BRIGHTNESS,
            "min_blurness": MIN_BLURNESS,

            "min_width": MIN_WIDTH,
            "min_height": MIN_HEIGHT,

            "min_aspect_ratio": MIN_ASPECT_RATIO,
            "max_aspect_ratio": MAX_ASPECT_RATIO,

            "normalization_width": NORMALIZATION_WIDTH,
            "normalization_height": NORMALIZATION_HEIGHT,

            "normalization_jpeg_quality": (
                NORMALIZATION_JPEG_QUALITY
            ),

            "normalization_padding_value": (
                NORMALIZATION_PADDING_VALUE
            ),

            "biometric_quality_threshold": (
                BIOMETRIC_QUALITY_THRESHOLD
            ),

            "artifact_loading_status": "completed",

        }

    except Exception as exc:

        error_message = (
            f"Registration artifact loading failed: {exc}"
        )

        logger.exception(error_message)

        return {
            "artifact_loading_status": "failed",
            "verification_status": "failed",
            "verification_result": None,

            "errors": (
                list(state.get("errors", []))
                + [error_message]
            ),
        }


# ============================================================
# ROUTING HELPERS
# ============================================================

def route_after_artifacts(state: VerificationState):

    if state.get("artifact_loading_status") == "completed":
        return "input_validation"

    return "failed"


def route_after_input_validation(state: VerificationState):

    if state.get("input_validation_status") == "completed":
        return "muzzle_preprocessing"

    return "failed"


def route_after_muzzle_preprocessing(state: VerificationState):

    if state.get("muzzle_preprocessing_status") == "completed":
        return "image_quality"

    return "failed"


def route_after_image_quality(state: VerificationState):

    if state.get("image_quality_status") == "completed":
        return "normalization"

    return "failed"


def route_after_normalization(state: VerificationState):

    if state.get("normalization_status") == "completed":
        return "biometric_quality"

    return "failed"


def route_after_biometric_quality(state: VerificationState):

    if state.get("biometric_quality_status") == "completed":
        return "embedding_extraction"

    return "failed"


def route_after_embedding(state: VerificationState):

    if state.get("embedding_status") == "completed":
        return "svm_prediction"

    return "failed"


# def route_after_svm(state: VerificationState):

#     status = state.get("verification_status")

#     if status == "accepted":
#         return "accepted"

#     if status == "ambiguous":
#         return "vlm_fallback"

#     return "failed"

def route_after_svm(state: VerificationState):

    status = state.get("verification_status")

    if status == "accepted":
        return "accepted"

    if status == "ambiguous":
        return "ambiguous"

    return "failed"
# ============================================================
# BUILD VERIFICATION GRAPH
# ============================================================

def build_verification_graph():

    builder = StateGraph(VerificationState)

    # --------------------------------------------------------
    # REGISTER NODES
    # --------------------------------------------------------

    builder.add_node(
        "load_registration_artifacts",
        load_registration_artifacts_node,
    )

    builder.add_node(
        "input_validation",
        input_validation_node,
    )

    builder.add_node(
        "muzzle_preprocessing",
        muzzle_preprocessing_node,
    )

    builder.add_node(
        "image_quality",
        image_quality_node,
    )

    builder.add_node(
        "normalization",
        normalization_node,
    )

    builder.add_node(
        "biometric_quality",
        biometric_quality_node,
    )

    builder.add_node(
        "embedding_extraction",
        embedding_extraction_node,
    )

    builder.add_node(
        "svm_prediction",
        svm_prediction_node,
    )

    builder.add_node(
        "vlm_fallback",
        vlm_fallback_node,
    )

    # --------------------------------------------------------
    # ENTRY POINT
    # --------------------------------------------------------

    builder.set_entry_point(
        "load_registration_artifacts"
    )

    # --------------------------------------------------------
    # CONDITIONAL ROUTING
    # --------------------------------------------------------

    builder.add_conditional_edges(
        "load_registration_artifacts",
        route_after_artifacts,
        {
            "input_validation": "input_validation",
            "failed": END,
        },
    )

    builder.add_conditional_edges(
        "input_validation",
        route_after_input_validation,
        {
            "muzzle_preprocessing": "muzzle_preprocessing",
            "failed": END,
        },
    )

    builder.add_conditional_edges(
        "muzzle_preprocessing",
        route_after_muzzle_preprocessing,
        {
            "image_quality": "image_quality",
            "failed": END,
        },
    )

    builder.add_conditional_edges(
        "image_quality",
        route_after_image_quality,
        {
            "normalization": "normalization",
            "failed": END,
        },
    )

    builder.add_conditional_edges(
        "normalization",
        route_after_normalization,
        {
            "biometric_quality": "biometric_quality",
            "failed": END,
        },
    )

    builder.add_conditional_edges(
        "biometric_quality",
        route_after_biometric_quality,
        {
            "embedding_extraction": "embedding_extraction",
            "failed": END,
        },
    )

    builder.add_conditional_edges(
        "embedding_extraction",
        route_after_embedding,
        {
            "svm_prediction": "svm_prediction",
            "failed": END,
        },
    )

    # builder.add_conditional_edges(
    #     "svm_prediction",
    #     route_after_svm,
    #     {
    #         "accepted": END,
    #         "vlm_fallback": "vlm_fallback",
    #         "failed": END,
    #     },
    # )

    # builder.add_edge(
    #     "vlm_fallback",
    #     END,
    # )
    builder.add_conditional_edges(
        "svm_prediction",
        route_after_svm,
        {
            "accepted": END,
            "ambiguous": END,
            "failed": END,
        },
    )

    # --------------------------------------------------------
    # COMPILE
    # --------------------------------------------------------

    return builder.compile()


# ============================================================
# COMPILED GRAPH
# ============================================================

verification_graph = build_verification_graph()


# ============================================================
# RUN VERIFICATION
# ============================================================

def run_verification(
    input_image_path: str,
    input_type: str,
):
    """
    Run verification for one image.

    input_type:
        "face"   -> YOLO muzzle detection is performed.
        "muzzle" -> YOLO detection is skipped.
    """

    input_image_path = str(
        Path(input_image_path).resolve()
    )

    initial_state: VerificationState = {
        "input_image_path": input_image_path,
        "input_type": input_type,

        "errors": [],

        "verification_status": "running",
        "verification_result": None,

        "verification_method": "not_started",
        "verification_confidence": None,

        "vlm_status": "not_started",
    }

    print("\n")
    print("=" * 65)
    print("                 CATTLE VERIFICATION")
    print("=" * 65)

    print("Input image:", input_image_path)
    print("Input type:", input_type)

    try:

        result = verification_graph.invoke(
            initial_state
        )

        print("\n========== VERIFICATION SUMMARY ==========")

        print(
            "Registration ID:",
            result.get("registration_id"),
        )

        print(
            "Verification status:",
            result.get("verification_status"),
        )

        print(
            "Verification result:",
            result.get("verification_result"),
        )

        print(
            "Verification method:",
            result.get("verification_method"),
        )

        print(
            "Score margin:",
            result.get("score_margin"),
        )

        print(
            "Errors:",
            len(result.get("errors", [])),
        )

        print("=" * 65)

        return result

    except Exception as exc:

        logger.exception(
            "Verification graph execution failed."
        )

        return {
            "verification_status": "failed",
            "verification_result": None,
            "verification_method": "none",
            "errors": [str(exc)],
        }