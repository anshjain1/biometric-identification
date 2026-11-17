import csv
import json
import logging
import time

from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

# IMPORTANT: Import Triton before the verification graph.
import triton  # noqa: F401

from sklearn.metrics import confusion_matrix

from verification.graphs.verification_graph import run_verification


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

TRAIN_DATASET_DIR = PROJECT_DIR / "data" / "dataset" / "train"
TEST_DATASET_DIR = PROJECT_DIR / "data" / "dataset" / "test"

REPORT_ROOT = (
    PROJECT_DIR / "outputs" / "verification" / "evaluation"
)

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp",
}

INPUT_TYPE = "muzzle"

SPECIAL_LABELS = [
    "NOT_FOUND",
    "INCONCLUSIVE",
    "FAILED",
    "OTHER",
]

# The graph advances only when a stage returns exactly "completed".
PIPELINE_STAGES = [
    ("artifact_loading_status", "Artifact loading"),
    ("input_validation_status", "Input validation"),
    ("muzzle_preprocessing_status", "Muzzle preprocessing"),
    ("image_quality_status", "Image quality"),
    ("normalization_status", "Normalization"),
    ("biometric_quality_status", "Biometric quality"),
    ("embedding_status", "Embedding extraction"),
]

SUCCESS_STATUS = "completed"

STAGE_RESULT_FIELDS = {
    "Artifact loading": [],
    "Input validation": [],
    "Muzzle preprocessing": ["muzzle_preprocessing_result"],
    "Image quality": ["image_quality_result"],
    "Normalization": ["normalization_result"],
    "Biometric quality": ["biometric_quality_result"],
    "Embedding extraction": [],
}


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================
# ID NORMALIZATION
# ============================================================

def normalize_id(value):
    """Normalize numeric-looking cattle IDs (001, 1, 1.0 -> 1)."""
    if value is None:
        return None

    value = str(value).strip()
    if not value:
        return None

    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (ValueError, TypeError):
        pass

    return value


# ============================================================
# DATASET DISCOVERY
# ============================================================

def discover_registered_ids():
    if not TRAIN_DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Training directory not found: {TRAIN_DATASET_DIR}"
        )

    return {
        normalize_id(folder.name)
        for folder in TRAIN_DATASET_DIR.iterdir()
        if folder.is_dir()
    }


def discover_test_images():
    if not TEST_DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Test directory not found: {TEST_DATASET_DIR}"
        )

    samples = []

    cattle_folders = sorted(
        [folder for folder in TEST_DATASET_DIR.iterdir() if folder.is_dir()],
        key=lambda folder: folder.name,
    )

    for cattle_folder in cattle_folders:
        for image_path in sorted(
            cattle_folder.rglob("*"),
            key=lambda image: str(image).lower(),
        ):
            if (
                image_path.is_file()
                and image_path.suffix.lower() in SUPPORTED_EXTENSIONS
            ):
                samples.append({
                    "image_path": str(image_path.resolve()),
                    "ground_truth": cattle_folder.name,
                    "normalized_actual_id": normalize_id(cattle_folder.name),
                })

    return samples


# ============================================================
# GRAPH STATE / RESULT NORMALIZATION
# ============================================================

def extract_graph_state(result):
    if not isinstance(result, dict):
        raise TypeError("Verification result must be a dictionary.")

    if isinstance(result.get("final_state"), dict):
        return result["final_state"]

    if isinstance(result.get("state"), dict):
        return result["state"]

    return result


def normalize_prediction(state):
    raw_status = state.get("verification_status", "failed")
    status = str(raw_status).strip().lower()

    method = str(state.get("verification_method", "unknown"))
    result = state.get("verification_result")

    if status == "accepted" and result is not None:
        return str(result), "accepted", method

    if status in {"ambiguous", "inconclusive", "not_sure"}:
        return "INCONCLUSIVE", "ambiguous", method

    if status in {"not_found", "not-found"}:
        return "NOT_FOUND", "not_found", method

    if status in {"failed", "rejected", "rejected_quality"}:
        return "FAILED", status, method

    return "OTHER", status, method


# ============================================================
# STAGE-WISE REJECTION ANALYSIS
# ============================================================

def get_stage_status(state, field):
    value = state.get(field)
    if value is None:
        return None
    return str(value).strip().lower()


def get_stage_reason(state, stage_name, errors):
    reasons = []

    for field in STAGE_RESULT_FIELDS.get(stage_name, []):
        result = state.get(field)

        if isinstance(result, dict):
            # The actual quality nodes use rejection_reasons.
            rejection_reasons = result.get("rejection_reasons")
            if rejection_reasons:
                if isinstance(rejection_reasons, (list, tuple)):
                    reasons.extend(str(item) for item in rejection_reasons)
                else:
                    reasons.append(str(rejection_reasons))

            for key in (
                "reason",
                "message",
                "error",
                "failure_reason",
                "details",
            ):
                value = result.get(key)
                if value:
                    reasons.append(f"{key}: {value}")

        elif isinstance(result, str) and result.strip():
            reasons.append(result.strip())

    # Node errors are appended in execution order. Include them as
    # supporting information when the stage result has no reason.
    if not reasons:
        reasons.append(
            f"{stage_name} returned a non-success status."
        )

    # Avoid duplicate reason strings while preserving order.
    return " | ".join(dict.fromkeys(reasons))


def analyze_rejection_stage(state, final_status):
    """
    Determine the first pipeline stage that did not complete.

    Missing statuses are NOT treated as successful. If a status is
    missing before any explicit failure, the result is classified as
    unknown rather than guessing which stage rejected the image.
    """
    errors = state.get("errors", [])
    if not isinstance(errors, list):
        errors = [str(errors)]

    last_completed_stage = "None"

    for field, stage_name in PIPELINE_STAGES:
        stage_status = get_stage_status(state, field)

        if stage_status == SUCCESS_STATUS:
            last_completed_stage = stage_name
            continue

        if stage_status is None:
            return {
                "rejection_stage": "Unknown",
                "rejection_reason": (
                    f"Missing status for {stage_name}; "
                    "the returned state does not identify the stopping stage."
                ),
                "last_completed_stage": last_completed_stage,
                "previous_checks_passed": False,
                "rejection_type": "unknown_stage_status",
            }

        # A status other than completed stops this graph's route.
        if stage_status == "rejected":
            rejection_type = "quality_rejection"
        elif stage_status == "failed":
            rejection_type = "stage_failure"
        else:
            rejection_type = "stage_not_completed"

        return {
            "rejection_stage": stage_name,
            "rejection_reason": get_stage_reason(
                state, stage_name, errors
            ),
            "last_completed_stage": last_completed_stage,
            "previous_checks_passed": False,
            "rejection_type": rejection_type,
        }

    # All preprocessing and embedding stages explicitly completed.
    # If the VLM was invoked, attribute its unresolved result to the fallback
    # stage rather than incorrectly labelling it as an unknown pipeline stage.
    vlm_status = str(
        first_state_value(
            state, ("vlm_status", "vlm_fallback_status", "fallback_status"), ""
        )
    ).strip().lower()
    vlm_decision = str(
        first_state_value(
            state,
            (
                "vlm_decision",
                "vlm_result",
                "vlm_label",
                "vlm_response",
                "vlm_choice",
            ),
            "",
        )
    ).strip().upper()
    vlm_was_invoked = (
        vlm_status not in {"", "pending", "not_started", "not_run", "skipped"}
        or vlm_decision not in {"", "PENDING", "NONE"}
        or "vlm" in str(state.get("verification_method", "")).lower()
    )

    if vlm_was_invoked and final_status in {
        "not_found", "not-found", "rejected_unknown", "inconclusive",
        "not_sure", "ambiguous", "failed", "error"
    }:
        return {
            "rejection_stage": "VLM fallback",
            "rejection_reason": (
                f"VLM fallback did not produce an accepted cattle identity "
                f"(decision={vlm_decision or 'unknown'}, status={vlm_status or 'unknown'})."
            ),
            "last_completed_stage": "Embedding extraction",
            "previous_checks_passed": True,
            "rejection_type": "vlm_unresolved",
        }

    if final_status == "ambiguous":
        return {
            "rejection_stage": "SVM prediction",
            "rejection_reason": "SVM prediction was ambiguous.",
            "last_completed_stage": "Embedding extraction",
            "previous_checks_passed": True,
            "rejection_type": "svm_ambiguous",
        }

    if final_status == "failed":
        return {
            "rejection_stage": "SVM prediction",
            "rejection_reason": (
                "SVM prediction failed after all preceding stages completed."
            ),
            "last_completed_stage": "Embedding extraction",
            "previous_checks_passed": True,
            "rejection_type": "svm_failed",
        }

    if final_status in {"rejected", "rejected_quality"}:
        return {
            "rejection_stage": "Unknown",
            "rejection_reason": (
                "Final state reports rejection, but no stage status identifies it."
            ),
            "last_completed_stage": "Embedding extraction",
            "previous_checks_passed": False,
            "rejection_type": "unknown_rejection",
        }

    return {
        "rejection_stage": "Unknown",
        "rejection_reason": (
            "Could not determine the rejection stage from returned state."
        ),
        "last_completed_stage": last_completed_stage,
        "previous_checks_passed": False,
        "rejection_type": "unknown",
    }


# ============================================================
# SVM CANDIDATES
# ============================================================

def get_actual_id_rank(candidates, actual_id):
    actual_id = normalize_id(actual_id)

    for rank, candidate in enumerate(candidates, start=1):
        if not isinstance(candidate, dict):
            continue

        candidate_id = normalize_id(candidate.get("cattle_id"))
        if candidate_id == actual_id:
            return rank

    return None


def serialize_candidates(candidates):
    serializable = []

    for rank, candidate in enumerate(candidates, start=1):
        if not isinstance(candidate, dict):
            continue

        serializable.append({
            "rank": rank,
            "cattle_id": candidate.get("cattle_id"),
            "score": candidate.get("score"),
            "class_index": candidate.get("class_index"),
        })

    return json.dumps(serializable, default=str)




# ============================================================
# SVM / VLM EXTENSIONS
# ============================================================

def first_state_value(state, keys, default=None):
    """Return the first present, non-None state value."""
    for key in keys:
        value = state.get(key)
        if value is not None:
            return value
    return default



def get_vlm_information(state, candidates):
    """
    Extract the current A/B VLM response and resolve it to a cattle ID.

    VLM decision:
      A       -> first VLM candidate
      B       -> second VLM candidate
      NEITHER -> no registered candidate matches
      NOT_SURE -> inconclusive

    The actual cattle ID is stored separately from the decision.
    """

    vlm_status = first_state_value(
        state,
        ("vlm_status", "vlm_fallback_status", "fallback_status"),
    )

    # Current VLM node returns A, B, NEITHER, or NOT_SURE.
    decision = first_state_value(
        state,
        (
            "vlm_decision",
            "vlm_result",
            "vlm_label",
            "vlm_response",
            "vlm_choice",
        ),
    )

    # Do NOT treat vlm_result as a cattle ID.
    selected_id = first_state_value(
        state,
        (
            "vlm_selected_cattle_id",
            "selected_cattle_id",
            "fallback_cattle_id",
        ),
    )

    decision_text = (
        str(decision).strip().upper()
        if decision is not None else ""
    )

    # Resolve A/B using the exact candidate order used by the VLM node.
    if selected_id is None and decision_text in {"A", "B"}:

        vlm_candidates = state.get("vlm_candidates")

        source_candidates = (
            vlm_candidates
            if isinstance(vlm_candidates, list) and len(vlm_candidates) >= 2
            else candidates
        )

        candidate_index = 0 if decision_text == "A" else 1

        if candidate_index < len(source_candidates):
            candidate = source_candidates[candidate_index]

            if isinstance(candidate, dict):
                selected_id = candidate.get("cattle_id")

    method = str(
        state.get("verification_method", "")
    ).strip().lower()

    status_text = str(vlm_status or "").strip().lower()

    invoked = (
        status_text not in {
            "", "pending", "not_started", "not_run", "skipped"
        }
        or "vlm" in method
        or decision_text not in {"", "PENDING", "NONE"}
        or selected_id is not None
    )

    return {
        "invoked": bool(invoked),
        "status": vlm_status,
        "decision": decision,
        "selected_id": normalize_id(selected_id),
        "error": first_state_value(
            state,
            ("vlm_error", "vlm_failure_reason", "fallback_error"),
        ),
    }

def classify_vlm_outcome(vlm, actual_id, is_registered):
    if not vlm["invoked"]:
        return "not_invoked"

    decision = str(vlm["decision"] or "").strip().upper().replace(" ", "_")
    selected_id = vlm["selected_id"]

    if selected_id is not None:
        # An unregistered test animal must never count as a valid match:
        # every emitted registered cattle ID is a false identification.
        if not is_registered:
            return "incorrect_match"
        return "correct_match" if selected_id == actual_id else "incorrect_match"

    if decision in {"NEITHER", "NOT_FOUND"}:
        return "correct_rejection" if not is_registered else "incorrect_rejection"

    if decision in {"NOT_SURE", "INCONCLUSIVE", "UNCERTAIN"}:
        return "inconclusive"

    status = str(vlm["status"] or "").strip().lower()
    if status in {"failed", "error"} or vlm["error"]:
        return "error"
    if status in {"not_found", "rejected", "neither"}:
        return "correct_rejection" if not is_registered else "incorrect_rejection"
    if status in {"inconclusive", "not_sure", "ambiguous"}:
        return "inconclusive"
    return "unclassified"


def get_svm_snapshot(state, candidates, vlm):
    """
    Read the pre-fallback SVM result.

    For a valid baseline, the SVM node should preserve:
      svm_verification_status
      svm_prediction (or svm_verification_result)
    If those are absent, the live verification_status is used only when
    the VLM was not invoked. This avoids presenting a VLM result as SVM.
    """
    svm_status = first_state_value(
        state,
        ("svm_verification_status", "svm_status", "svm_prediction_status"),
    )
    svm_prediction = first_state_value(
        state,
        (
            "svm_prediction",
            "svm_prediction_id",
            "svm_verification_result",
            "svm_result",
        ),
    )

    if svm_status is None and not vlm["invoked"]:
        svm_status = state.get("verification_status")
    if svm_prediction is None and not vlm["invoked"]:
        svm_prediction = state.get("verification_result")

    svm_status = str(svm_status).strip().lower() if svm_status is not None else "unknown"
    svm_prediction = normalize_id(svm_prediction)

    top_candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
    if svm_prediction is None and svm_status == "accepted":
        svm_prediction = normalize_id(top_candidate.get("cattle_id"))

    return svm_status, svm_prediction


def classify_final_status(status):
    status = str(status or "failed").strip().lower()
    if status == "accepted":
        return "accepted"
    if status in {"not_found", "not-found", "rejected_unknown", "neither"}:
        return "not_found"
    if status in {"ambiguous", "inconclusive", "not_sure", "not_sure_vlm"}:
        return "ambiguous"
    if status in {"failed", "rejected", "rejected_quality", "error"}:
        return status
    return status



# ============================================================
# SINGLE IMAGE VERIFICATION
# ============================================================

def verify_single_image(sample, index, total, registered_ids):
    image_path = sample["image_path"]
    ground_truth = sample["ground_truth"]
    actual_id = sample["normalized_actual_id"]
    is_registered = actual_id in registered_ids

    logger.info(
        "[%d/%d] %s | Actual=%s | Registered=%s",
        index, total, Path(image_path).name, ground_truth, is_registered,
    )

    start_time = time.perf_counter()

    try:
        graph_result = run_verification(
            input_image_path=image_path,
            input_type=INPUT_TYPE,
        )

        elapsed = time.perf_counter() - start_time
        state = extract_graph_state(graph_result)

        # Debug the actual graph state for the first image.
        if index == 1:
            logger.info("========== GRAPH STATE DEBUG ==========")
            logger.info("Returned state keys: %s", list(state.keys()))

            for field, stage_name in PIPELINE_STAGES:
                logger.info(
                    "%s (%s): %s",
                    stage_name,
                    field,
                    state.get(field, "MISSING"),
                )

            logger.info("=======================================")

        prediction, status, method = normalize_prediction(state)

        predicted_id = (
            normalize_id(prediction) if status == "accepted" else prediction
        )

        candidates = state.get("svm_candidates", [])
        if not isinstance(candidates, list):
            candidates = []

        top_candidate = candidates[0] if candidates else {}
        if not isinstance(top_candidate, dict):
            top_candidate = {}

        actual_rank = get_actual_id_rank(candidates, actual_id)

        vlm = get_vlm_information(state, candidates)
        vlm_outcome = classify_vlm_outcome(vlm, actual_id, is_registered)
        svm_status, svm_prediction = get_svm_snapshot(state, candidates, vlm)

        # The final state is the graph's post-fallback decision.
        final_status = classify_final_status(state.get("verification_status", status))
        final_prediction_raw = state.get("verification_result", prediction)
        if final_status == "accepted" and final_prediction_raw is not None:
            final_prediction = normalize_id(final_prediction_raw)
        elif final_status in {"not_found", "rejected_unknown"}:
            final_prediction = "NOT_FOUND"
        elif final_status in {"ambiguous", "inconclusive", "not_sure"}:
            final_prediction = "INCONCLUSIVE"
        else:
            final_prediction = "FAILED" if final_status in {
                "failed", "rejected", "rejected_quality", "error"
            } else str(final_prediction_raw or "OTHER")

        final_is_correct = (
            final_status == "accepted" and final_prediction == actual_id
        )

        if status == "accepted":
            rejection = {
                "rejection_stage": "Accepted",
                "rejection_reason": "Verification successful.",
                "last_completed_stage": "SVM prediction",
                "previous_checks_passed": True,
                "rejection_type": "none",
            }
        else:
            rejection = analyze_rejection_stage(state, status)

        # Eligibility requires explicit completion of every preceding
        # stage and an ambiguous SVM decision.
        # Preserve the original SVM Top-K denominator even when VLM later
        # resolves the image as accepted / NOT_FOUND / NOT_SURE.
        all_pre_svm_stages_completed = all(
            get_stage_status(state, field) == SUCCESS_STATUS
            for field, _ in PIPELINE_STAGES
        )
        eligible_for_top_k = (
            is_registered
            and svm_status == "ambiguous"
            and all_pre_svm_stages_completed
        )

        top2 = bool(
            eligible_for_top_k
            and actual_rank is not None
            and actual_rank <= 2
        )
        top5 = bool(
            eligible_for_top_k
            and actual_rank is not None
            and actual_rank <= 5
        )

        errors = state.get("errors", [])
        if not isinstance(errors, list):
            errors = [str(errors)]

        record = {
            "image_path": image_path,
            "image_name": Path(image_path).name,
            "actual_id": ground_truth,
            "normalized_actual_id": actual_id,
            "is_registered": is_registered,
            "predicted_id": predicted_id,
            "verification_status": status,
            "verification_method": method,
            "is_correct": bool(
                status == "accepted"
                and normalize_id(predicted_id) == actual_id
            ),
            "elapsed_seconds": round(elapsed, 4),

            "rejection_stage": rejection["rejection_stage"],
            "rejection_reason": rejection["rejection_reason"],
            "last_completed_stage": rejection["last_completed_stage"],
            "previous_checks_passed": rejection["previous_checks_passed"],
            "rejection_type": rejection["rejection_type"],

            **{
                field: state.get(field, "not_reached")
                for field, _ in PIPELINE_STAGES
            },

            "score_margin": state.get("score_margin"),
            "verification_confidence": state.get(
                "verification_confidence"
            ),
            "svm_top_candidate": top_candidate.get("cattle_id"),
            "svm_top_score": top_candidate.get("score"),
            "svm_candidate_count": len(candidates),
            "svm_candidates": serialize_candidates(candidates),
            "svm_status": svm_status,
            "svm_prediction": svm_prediction,
            "svm_is_correct": bool(
                svm_status == "accepted" and svm_prediction == actual_id
            ),
            "svm_actual_id_rank": actual_rank,

            "vlm_invoked": vlm["invoked"],
            "vlm_status": vlm["status"],
            "vlm_decision": vlm["decision"],
            "vlm_selected_cattle_id": vlm["selected_id"],
            "vlm_outcome": vlm_outcome,
            "vlm_error": vlm["error"],

            "final_prediction": final_prediction,
            "final_status": final_status,
            "final_is_correct": bool(final_is_correct),

            "eligible_for_top_k": eligible_for_top_k,
            "actual_id_rank": actual_rank if eligible_for_top_k else None,
            "actual_id_in_top2": top2,
            "actual_id_in_top5": top5,

            "errors": " | ".join(str(error) for error in errors),
        }

        logger.info(
            "Status=%s | Stage=%s | Prediction=%s | "
            "EligibleTopK=%s | Rank=%s | Time=%.2fs",
            status,
            record["rejection_stage"],
            predicted_id,
            eligible_for_top_k,
            record["actual_id_rank"],
            elapsed,
        )

        return record

    except Exception as exc:
        elapsed = time.perf_counter() - start_time
        logger.exception("Verification failed: %s", image_path)

        return {
            "image_path": image_path,
            "image_name": Path(image_path).name,
            "actual_id": ground_truth,
            "normalized_actual_id": actual_id,
            "is_registered": is_registered,
            "predicted_id": "FAILED",
            "verification_status": "failed",
            "verification_method": "exception",
            "is_correct": False,
            "elapsed_seconds": round(elapsed, 4),

            "rejection_stage": "Graph execution",
            "rejection_reason": str(exc),
            "last_completed_stage": "Unknown",
            "previous_checks_passed": False,
            "rejection_type": "graph_error",

            **{field: "unknown" for field, _ in PIPELINE_STAGES},

            "score_margin": None,
            "verification_confidence": None,
            "svm_top_candidate": None,
            "svm_top_score": None,
            "svm_candidate_count": 0,
            "svm_candidates": "[]",
            "svm_status": "unknown",
            "svm_prediction": None,
            "svm_is_correct": False,
            "svm_actual_id_rank": None,

            "vlm_invoked": False,
            "vlm_status": None,
            "vlm_decision": None,
            "vlm_selected_cattle_id": None,
            "vlm_outcome": "not_invoked",
            "vlm_error": str(exc),

            "final_prediction": "FAILED",
            "final_status": "failed",
            "final_is_correct": False,

            "eligible_for_top_k": False,
            "actual_id_rank": None,
            "actual_id_in_top2": False,
            "actual_id_in_top5": False,
            "errors": str(exc),
        }


# ============================================================
# METRIC HELPERS
# ============================================================

def percentage(numerator, denominator):
    return round((numerator / denominator) * 100, 4) if denominator else 0.0


def count_by_status(records, field):
    return dict(Counter(str(record.get(field, "missing")) for record in records))



def calculate_vlm_group_metrics(group_records):
    """
    Summarize VLM decisions for one group of SVM-ambiguous images.

    A selected cattle ID is counted separately from a no-ID response.
    NEITHER and NOT_SURE are reported independently; errors and other
    unclassified responses remain visible rather than being merged.
    """
    outcomes = Counter(r.get("vlm_outcome", "unclassified") for r in group_records)
    decisions = Counter(
        str(r.get("vlm_decision") or "MISSING").strip().upper()
        for r in group_records
    )

    selected_id_records = [
        r for r in group_records
        if normalize_id(r.get("vlm_selected_cattle_id")) is not None
    ]
    no_id_records = [
        r for r in group_records
        if normalize_id(r.get("vlm_selected_cattle_id")) is None
    ]

    neither_count = sum(
        str(r.get("vlm_decision") or "").strip().upper()
        in {"NEITHER", "NOT_FOUND"}
        for r in group_records
    )
    not_sure_count = sum(
        str(r.get("vlm_decision") or "").strip().upper()
        in {"NOT_SURE", "INCONCLUSIVE", "UNCERTAIN"}
        for r in group_records
    )

    total = len(group_records)
    return {
        "svm_ambiguous_images_sent_to_vlm": total,
        "vlm_selected_an_id": len(selected_id_records),
        "vlm_did_not_select_an_id": len(no_id_records),
        "correct_id_selected": outcomes["correct_match"],
        "incorrect_id_selected": outcomes["incorrect_match"],
        "neither_responses": neither_count,
        "not_sure_responses": not_sure_count,
        "error_responses": outcomes["error"],
        "unclassified_responses": outcomes["unclassified"],
        "other_no_id_responses": max(
            0, len(no_id_records) - neither_count - not_sure_count
            - outcomes["error"] - outcomes["unclassified"]
        ),
        "outcome_counts": dict(outcomes),
        "decision_counts": dict(decisions),
        "correct_id_rate_percentage": percentage(
            outcomes["correct_match"], total
        ),
        "incorrect_id_rate_percentage": percentage(
            outcomes["incorrect_match"], total
        ),
        "no_id_rate_percentage": percentage(len(no_id_records), total),
        "note": (
            "Counts include only images whose preserved pre-VLM SVM status "
            "is ambiguous and for which VLM invocation was detected."
        ),
    }


def calculate_svm_baseline_metrics(records, registered_ids):
    """
    Calculate the core identification metrics from the preserved pre-VLM
    SVM result. Records without a known SVM status are excluded from the
    SVM denominators and reported separately.
    """
    known = [r for r in records if r.get("svm_status") != "unknown"]
    unknown_count = len(records) - len(known)

    accepted = [r for r in known if r.get("svm_status") == "accepted"]
    correct = [r for r in accepted if r.get("svm_is_correct")]
    incorrect = [r for r in accepted if not r.get("svm_is_correct")]
    non_accepted = [r for r in known if r.get("svm_status") != "accepted"]

    registered = [r for r in known if r["is_registered"]]
    unregistered = [r for r in known if not r["is_registered"]]

    registered_accepted = [
        r for r in registered if r.get("svm_status") == "accepted"
    ]
    registered_correct = [
        r for r in registered_accepted if r.get("svm_is_correct")
    ]
    registered_incorrect = [
        r for r in registered_accepted if not r.get("svm_is_correct")
    ]
    unregistered_accepted = [
        r for r in unregistered if r.get("svm_status") == "accepted"
    ]
    unregistered_non_accepted = [
        r for r in unregistered if r.get("svm_status") != "accepted"
    ]

    return {
        "images_with_known_svm_status": len(known),
        "images_without_preserved_svm_status": unknown_count,
        "overall": {
            "accepted": len(accepted),
            "correct_accepted": len(correct),
            "incorrect_accepted": len(incorrect),
            "non_accepted": len(non_accepted),
            "correct_identification_rate_percentage": percentage(
                len(correct), len(known)
            ),
            "coverage_percentage": percentage(len(accepted), len(known)),
            "accuracy_among_accepted_percentage": percentage(
                len(correct), len(accepted)
            ),
        },
        "registered_performance": {
            "known_registered_images": len(registered),
            "accepted": len(registered_accepted),
            "correctly_accepted": len(registered_correct),
            "incorrectly_accepted": len(registered_incorrect),
            "not_accepted": len(registered) - len(registered_accepted),
            "accuracy_among_accepted_registered_percentage": percentage(
                len(registered_correct), len(registered_accepted)
            ),
            "correct_identification_rate_over_known_registered_percentage":
                percentage(len(registered_correct), len(registered)),
            "registered_image_rejection_rate_percentage": percentage(
                len(registered) - len(registered_accepted), len(registered)
            ),
        },
        "unregistered_performance": {
            "known_unregistered_images": len(unregistered),
            "accepted_false_acceptances": len(unregistered_accepted),
            "not_accepted_correct_rejections": len(unregistered_non_accepted),
            "false_acceptance_rate_percentage": percentage(
                len(unregistered_accepted), len(unregistered)
            ),
            "correct_rejection_rate_percentage": percentage(
                len(unregistered_non_accepted), len(unregistered)
            ),
        },
        "svm_status_counts": dict(Counter(
            str(r.get("svm_status", "unknown")) for r in known
        )),
        "denominator_note": (
            "SVM-only metrics use images with a known preserved pre-VLM SVM "
            "status. If SVM fields are missing for VLM-invoked images, those "
            "images are excluded and counted in images_without_preserved_svm_status."
        ),
    }


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(records, registered_ids):
    total = len(records)

    registered = [r for r in records if r["is_registered"]]
    unregistered = [r for r in records if not r["is_registered"]]

    accepted = [r for r in records if r["verification_status"] == "accepted"]
    non_accepted = [
        r for r in records if r["verification_status"] != "accepted"
    ]

    correct_accepted = [r for r in accepted if r["is_correct"]]
    incorrect_accepted = [r for r in accepted if not r["is_correct"]]

    registered_accepted = [
        r for r in registered if r["verification_status"] == "accepted"
    ]
    registered_correct = [r for r in registered_accepted if r["is_correct"]]
    registered_incorrect = [
        r for r in registered_accepted if not r["is_correct"]
    ]
    registered_rejected = [
        r for r in registered if r["verification_status"] != "accepted"
    ]

    unregistered_accepted = [
        r for r in unregistered if r["verification_status"] == "accepted"
    ]
    unregistered_rejected = [
        r for r in unregistered if r["verification_status"] != "accepted"
    ]

    # Top-K denominator is ONLY eligible registered ambiguous samples.
    eligible = [r for r in records if r["eligible_for_top_k"]]
    top2_count = sum(bool(r["actual_id_in_top2"]) for r in eligible)
    top5_count = sum(bool(r["actual_id_in_top5"]) for r in eligible)
    not_in_top5 = len(eligible) - top5_count

    # Stage breakdown of all non-accepted images, split by registration.
    stage_counts = Counter(r["rejection_stage"] for r in non_accepted)
    stage_registered = Counter(
        r["rejection_stage"] for r in registered_rejected
    )
    stage_unregistered = Counter(
        r["rejection_stage"] for r in unregistered_rejected
    )

    stage_details = defaultdict(Counter)
    for record in non_accepted:
        group = "registered" if record["is_registered"] else "unregistered"
        stage_details[record["rejection_stage"]][group] += 1

    # Counts for each pipeline status, including "not_reached"/"unknown".
    pipeline_status_counts = {
        stage_name: count_by_status(records, field)
        for field, stage_name in PIPELINE_STAGES
    }

    rejection_reasons = defaultdict(Counter)
    for record in non_accepted:
        rejection_reasons[record["rejection_stage"]][
            record["rejection_reason"]
        ] += 1

    rejection_type_counts = Counter(
        r["rejection_type"] for r in non_accepted
    )
    registered_rejection_type_counts = Counter(
        r["rejection_type"] for r in registered_rejected
    )
    unregistered_rejection_type_counts = Counter(
        r["rejection_type"] for r in unregistered_rejected
    )

    status_counts = Counter(r["verification_status"] for r in records)

    timings = [r["elapsed_seconds"] for r in records]

    # VLM fallback metrics.
    vlm_records = [r for r in records if r.get("vlm_invoked")]
    vlm_outcomes = Counter(r.get("vlm_outcome", "unclassified") for r in vlm_records)
    vlm_decisions = Counter(
        str(r.get("vlm_decision") or "MISSING").strip().upper()
        for r in vlm_records
    )
    vlm_registered = [r for r in vlm_records if r["is_registered"]]
    vlm_unregistered = [r for r in vlm_records if not r["is_registered"]]

    # SVM-only baseline and the exact cohort sent to VLM.
    svm_baseline = calculate_svm_baseline_metrics(records, registered_ids)
    svm_known = [r for r in records if r.get("svm_status") != "unknown"]
    svm_accepted = [r for r in svm_known if r.get("svm_status") == "accepted"]
    svm_correct_accepted = [
        r for r in svm_accepted if r.get("svm_is_correct")
    ]
    svm_ambiguous = [
        r for r in svm_known if r.get("svm_status") == "ambiguous"
    ]
    svm_top2 = sum(
        r.get("svm_actual_id_rank") is not None
        and r["svm_actual_id_rank"] <= 2
        for r in svm_ambiguous if r["is_registered"]
    )
    svm_top5 = sum(
        r.get("svm_actual_id_rank") is not None
        and r["svm_actual_id_rank"] <= 5
        for r in svm_ambiguous if r["is_registered"]
    )

    vlm_ambiguous_records = [
        r for r in records
        if r.get("vlm_invoked") and r.get("svm_status") == "ambiguous"
    ]
    vlm_registered_ambiguous = [
        r for r in vlm_ambiguous_records if r["is_registered"]
    ]
    vlm_unregistered_ambiguous = [
        r for r in vlm_ambiguous_records if not r["is_registered"]
    ]

    final_accepted = [r for r in records if r.get("final_status") == "accepted"]
    final_correct_accepted = [r for r in final_accepted if r.get("final_is_correct")]
    final_incorrect_accepted = [r for r in final_accepted if not r.get("final_is_correct")]
    final_unregistered_accepted = [
        r for r in unregistered if r.get("final_status") == "accepted"
    ]

    # Normalize BOTH actual and predicted labels. Include all registered
    # IDs so a prediction for a registered class absent from this test split
    # is still a valid confusion-matrix column.
    actual_labels = sorted({
        r["normalized_actual_id"] for r in records
    })
    identity_labels = sorted(set(actual_labels) | set(registered_ids))
    confusion_labels = identity_labels + [
        label for label in SPECIAL_LABELS if label not in identity_labels
    ]

    y_true = [r["normalized_actual_id"] for r in records]
    y_pred = [
        (
            normalize_id(r["predicted_id"])
            if r["verification_status"] == "accepted"
            else r["predicted_id"]
        )
        for r in records
    ]

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=confusion_labels,
    )

    correct_all_registered = len(registered_correct)
    stage_status_complete = [
        all(
            str(r.get(field, "")).strip().lower() == SUCCESS_STATUS
            for field, _ in PIPELINE_STAGES
        )
        for r in records
    ]

    complete_stage_records = sum(stage_status_complete)
    return {
        "dataset": {
            "total_images": total,
            "total_test_cattle_ids": len(actual_labels),
            "registered_cattle_ids_in_training": len(registered_ids),
            "registered_cattle_ids_in_test": len({
                r["normalized_actual_id"] for r in registered
            }),
            "unregistered_cattle_ids_in_test": len({
                r["normalized_actual_id"] for r in unregistered
            }),
            "registered_images": len(registered),
            "unregistered_images": len(unregistered),
        },

        "overall": {
            "accepted": len(accepted),
            "correct_accepted": len(correct_accepted),
            "incorrect_accepted": len(incorrect_accepted),
            "non_accepted": len(non_accepted),
            "correct_identifications": sum(bool(r["is_correct"]) for r in records),
            "overall_correct_identification_rate_percentage": percentage(
                sum(bool(r["is_correct"]) for r in records), total
            ),
            "coverage_percentage": percentage(len(accepted), total),
            "accuracy_among_accepted_percentage": percentage(
                len(correct_accepted), len(accepted)
            ),
        },

        "registered_performance": {
            "total_registered_images": len(registered),
            "accepted": len(registered_accepted),
            "correctly_accepted": len(registered_correct),
            "incorrectly_accepted": len(registered_incorrect),
            "not_accepted": len(registered_rejected),
            "accuracy_among_accepted_registered_percentage": percentage(
                len(registered_correct), len(registered_accepted)
            ),
            "correct_identification_rate_over_all_registered_percentage": percentage(
                correct_all_registered, len(registered)
            ),
            "registered_image_rejection_rate_percentage": percentage(
                len(registered_rejected), len(registered)
            ),
        },

        "unregistered_performance": {
            "total_unregistered_images": len(unregistered),
            "accepted_false_acceptances": len(unregistered_accepted),
            "not_accepted_correct_rejections": len(unregistered_rejected),
            "false_acceptance_rate_percentage": percentage(
                len(unregistered_accepted), len(unregistered)
            ),
            "correct_rejection_rate_percentage": percentage(
                len(unregistered_rejected), len(unregistered)
            ),
        },

        "registered_ambiguous_top_k": {
            "eligible_registered_ambiguous_images": len(eligible),
            "actual_id_in_top2_count": top2_count,
            "actual_id_in_top2_percentage_of_eligible": percentage(
                top2_count, len(eligible)
            ),
            "actual_id_in_top5_count": top5_count,
            "actual_id_in_top5_percentage_of_eligible": percentage(
                top5_count, len(eligible)
            ),
            "actual_id_not_in_top5_count": not_in_top5,
            "actual_id_not_in_top5_percentage_of_eligible": percentage(
                not_in_top5, len(eligible)
            ),
            "note": (
                "Top-K includes only registered images with all preceding "
                "stages explicitly completed and final SVM status ambiguous. "
                "Top-2 is a subset of Top-5."
            ),
        },

        "stage_wise_rejections": {
            "total_non_accepted_images": len(non_accepted),
            "counts_all": dict(stage_counts),
            "counts_registered": dict(stage_registered),
            "counts_unregistered": dict(stage_unregistered),
            "registered_rejection_type_counts": dict(
                registered_rejection_type_counts
            ),
            "unregistered_rejection_type_counts": dict(
                unregistered_rejection_type_counts
            ),
            "all_rejection_type_counts": dict(rejection_type_counts),
            "details": {
                stage: dict(counts)
                for stage, counts in stage_details.items()
            },
            "reasons": {
                stage: dict(reasons)
                for stage, reasons in rejection_reasons.items()
            },
        },
        "stage_status_diagnostics": {
            "images_with_all_seven_stages_completed": complete_stage_records,
            "images_missing_or_not_completing_all_stages": (
                total - complete_stage_records
            ),
            "stage_status_completeness_percentage": percentage(
                complete_stage_records, total
            ),
        },

        "pipeline_status_counts": pipeline_status_counts,
        "final_status_counts": dict(status_counts),

        "timing": {
            "average_seconds_per_image": (
                round(float(np.mean(timings)), 4) if timings else 0
            ),
            "minimum_seconds_per_image": (
                round(float(np.min(timings)), 4) if timings else 0
            ),
            "maximum_seconds_per_image": (
                round(float(np.max(timings)), 4) if timings else 0
            ),
            "total_seconds": round(float(sum(timings)), 4),
        },

        "confusion_matrix": {
            "labels": confusion_labels,
            "values": matrix.tolist(),
        },

        # New end-to-end metrics. Original SVM metrics above remain intact.
        "svm_only_baseline": {
            **svm_baseline,
            "svm_accepted": len(svm_accepted),
            "svm_correct_accepted": len(svm_correct_accepted),
            "svm_incorrect_accepted": len(svm_accepted) - len(svm_correct_accepted),
            "svm_ambiguous": len(svm_ambiguous),
            "svm_accuracy_among_accepted_percentage": percentage(
                len(svm_correct_accepted), len(svm_accepted)
            ),
            "registered_ambiguous_actual_id_in_top2_count": svm_top2,
            "registered_ambiguous_actual_id_in_top5_count": svm_top5,
            "note": (
                "The full SVM-only metrics use the pre-VLM status/prediction "
                "snapshot. Preserve svm_verification_status and svm_prediction "
                "in the SVM node before VLM changes final verification fields."
            ),
        },
        "vlm_fallback": {
            "invoked_images": len(vlm_records),
            "not_invoked_images": total - len(vlm_records),
            "registered_invocations": len(vlm_registered),
            "unregistered_invocations": len(vlm_unregistered),
            "svm_ambiguous_images_sent_to_vlm": len(vlm_ambiguous_records),
            "registered_svm_ambiguous_sent_to_vlm":
                calculate_vlm_group_metrics(vlm_registered_ambiguous),
            "unregistered_svm_ambiguous_sent_to_vlm":
                calculate_vlm_group_metrics(vlm_unregistered_ambiguous),
            "outcome_counts": dict(vlm_outcomes),
            "decision_counts": dict(vlm_decisions),
            "correct_match_count": vlm_outcomes["correct_match"],
            "incorrect_match_count": vlm_outcomes["incorrect_match"],
            "correct_rejection_count": vlm_outcomes["correct_rejection"],
            "incorrect_rejection_count": vlm_outcomes["incorrect_rejection"],
            "inconclusive_count": vlm_outcomes["inconclusive"],
            "error_count": vlm_outcomes["error"],
            "unclassified_count": vlm_outcomes["unclassified"],
            "correct_match_rate_percentage": percentage(
                vlm_outcomes["correct_match"], len(vlm_records)
            ),
            "incorrect_match_rate_percentage": percentage(
                vlm_outcomes["incorrect_match"], len(vlm_records)
            ),
            "inconclusive_rate_percentage": percentage(
                vlm_outcomes["inconclusive"], len(vlm_records)
            ),
            "note": (
                "The registered/unregistered VLM breakdowns above include only "
                "images with a preserved SVM status of ambiguous and a detected "
                "VLM invocation. A selected ID is separated from NEITHER, "
                "NOT_SURE, errors, and unclassified no-ID responses."
            ),
        },
        "end_to_end_final_performance": {
            "final_accepted": len(final_accepted),
            "final_correct_accepted": len(final_correct_accepted),
            "final_incorrect_accepted": len(final_incorrect_accepted),
            "final_false_acceptances_on_unregistered": len(final_unregistered_accepted),
            "final_correct_identification_rate_percentage": percentage(
                sum(bool(r.get("final_is_correct")) for r in records), total
            ),
            "final_coverage_percentage": percentage(len(final_accepted), total),
            "final_accuracy_among_accepted_percentage": percentage(
                len(final_correct_accepted), len(final_accepted)
            ),
        },
    }


# ============================================================
# FILE SAVING
# ============================================================

def save_csv(path, records):
    if not records:
        # Still create an empty file with a useful message/header.
        path.write_text("", encoding="utf-8")
        return

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)


def save_confusion_matrix(path, metrics):
    labels = metrics["confusion_matrix"]["labels"]
    matrix = metrics["confusion_matrix"]["values"]

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Actual / Predicted"] + labels)
        for label, row in zip(labels, matrix):
            writer.writerow([label] + row)


# ============================================================
# HUMAN-READABLE REPORTS
# ============================================================

def write_section(file, title, values):
    file.write(f"\n{title}\n")
    file.write("-" * 80 + "\n")
    for key, value in values.items():
        file.write(f"{key}: {value}\n")


def save_text_report(path, metrics):
    with open(path, "w", encoding="utf-8") as file:
        file.write("=" * 80 + "\n")
        file.write("OPEN-SET CATTLE VERIFICATION EVALUATION\n")
        file.write("=" * 80 + "\n")

        write_section(file, "DATASET", metrics["dataset"])
        write_section(file, "OVERALL PERFORMANCE", metrics["overall"])
        write_section(
            file, "REGISTERED CATTLE PERFORMANCE",
            metrics["registered_performance"],
        )
        write_section(
            file, "UNREGISTERED CATTLE PERFORMANCE",
            metrics["unregistered_performance"],
        )
        write_section(
            file, "REGISTERED AMBIGUOUS TOP-K",
            metrics["registered_ambiguous_top_k"],
        )
        write_section(
            file, "STAGE-WISE REJECTIONS",
            metrics["stage_wise_rejections"],
        )
        write_section(
            file,
            "STAGE STATUS DIAGNOSTICS",
            metrics["stage_status_diagnostics"],
        )
        write_section(
            file, "PIPELINE STATUS COUNTS",
            metrics["pipeline_status_counts"],
        )
        write_section(
            file, "FINAL STATUS COUNTS",
            metrics["final_status_counts"],
        )
        write_section(file, "TIMING", metrics["timing"])
        write_section(file, "SVM-ONLY BASELINE", metrics["svm_only_baseline"])
        write_section(file, "VLM FALLBACK", metrics["vlm_fallback"])
        write_section(
            file, "END-TO-END FINAL PERFORMANCE",
            metrics["end_to_end_final_performance"],
        )

        file.write("\nDETAILED REJECTION REASONS\n")
        file.write("-" * 80 + "\n")
        for stage, reasons in metrics["stage_wise_rejections"]["reasons"].items():
            file.write(f"\n{stage}\n")
            for reason, count in reasons.items():
                file.write(f"  {count} image(s): {reason}\n")

        file.write("\nCONFUSION MATRIX\n")
        file.write("-" * 80 + "\n")
        file.write("Rows = actual identities; columns = predicted identities.\n\n")

        labels = metrics["confusion_matrix"]["labels"]
        matrix = metrics["confusion_matrix"]["values"]

        file.write(
            "Actual / Predicted".ljust(20)
            + " ".join(str(label).rjust(10) for label in labels)
            + "\n"
        )
        for label, row in zip(labels, matrix):
            file.write(
                str(label).ljust(20)
                + " ".join(str(value).rjust(10) for value in row)
                + "\n"
            )


def save_stage_report(path, metrics):
    data = metrics["stage_wise_rejections"]

    all_stages = [stage for _, stage in PIPELINE_STAGES] + [
        "SVM prediction",
        "VLM fallback",
        "Graph execution",
        "Unknown",
    ]

    with open(path, "w", encoding="utf-8") as file:
        file.write("=" * 90 + "\n")
        file.write("STAGE-WISE REJECTION REPORT\n")
        file.write("=" * 90 + "\n\n")
        file.write(
            f"Total non-accepted images: {data['total_non_accepted_images']}\n\n"
        )

        file.write(
            f"{'Stage':30}{'Total':>10}"
            f"{'Registered':>15}{'Unregistered':>17}\n"
        )
        file.write("-" * 75 + "\n")

        for stage in all_stages:
            total_count = data["counts_all"].get(stage, 0)
            registered_count = data["counts_registered"].get(stage, 0)
            unregistered_count = data["counts_unregistered"].get(stage, 0)

            file.write(
                f"{stage:30}{total_count:>10}"
                f"{registered_count:>15}{unregistered_count:>17}\n"
            )

        file.write("\nREJECTION TYPES\n")
        file.write("-" * 75 + "\n")
        file.write(
            f"All: {data['all_rejection_type_counts']}\n"
            f"Registered: {data['registered_rejection_type_counts']}\n"
            f"Unregistered: {data['unregistered_rejection_type_counts']}\n"
        )

        file.write("\nREJECTION REASONS\n")
        file.write("-" * 75 + "\n")
        for stage, reasons in data["reasons"].items():
            file.write(f"\n{stage}\n")
            for reason, count in reasons.items():
                file.write(f"  {count}: {reason}\n")


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n" + "=" * 80)
    print("OPEN-SET CATTLE VERIFICATION EVALUATION")
    print("=" * 80)

    registered_ids = discover_registered_ids()
    samples = discover_test_images()

    if not samples:
        raise RuntimeError("No test images found.")

    print("\nDATASET")
    print("Registered cattle IDs in training:", len(registered_ids))
    print("Test images:", len(samples))
    print(
        "Test cattle IDs:",
        len({sample["normalized_actual_id"] for sample in samples}),
    )

    print("\nStarting verification...\n")

    records = []
    for index, sample in enumerate(samples, start=1):
        records.append(
            verify_single_image(
                sample=sample,
                index=index,
                total=len(samples),
                registered_ids=registered_ids,
            )
        )

    print("\nCalculating metrics...")
    metrics = calculate_metrics(records, registered_ids)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = REPORT_ROOT / f"evaluation_{timestamp}"
    report_dir.mkdir(parents=True, exist_ok=True)

    save_csv(report_dir / "image_results.csv", records)

    rejected_records = [
        r for r in records if r["verification_status"] != "accepted"
    ]
    save_csv(report_dir / "rejected_images.csv", rejected_records)

    eligible_ambiguous = [
        r for r in records if r["eligible_for_top_k"]
    ]
    save_csv(
        report_dir / "registered_ambiguous_images.csv",
        eligible_ambiguous,
    )

    save_csv(
        report_dir / "vlm_invoked_images.csv",
        [r for r in records if r.get("vlm_invoked")],
    )
    save_csv(
        report_dir / "vlm_registered_ambiguous_images.csv",
        [
            r for r in records
            if r.get("vlm_invoked")
            and r.get("svm_status") == "ambiguous"
            and r["is_registered"]
        ],
    )
    save_csv(
        report_dir / "vlm_unregistered_ambiguous_images.csv",
        [
            r for r in records
            if r.get("vlm_invoked")
            and r.get("svm_status") == "ambiguous"
            and not r["is_registered"]
        ],
    )
    save_csv(
        report_dir / "vlm_incorrect_matches.csv",
        [r for r in records if r.get("vlm_outcome") == "incorrect_match"],
    )
    save_csv(
        report_dir / "incorrect_final_acceptances.csv",
        [
            r for r in records
            if r.get("final_status") == "accepted" and not r.get("final_is_correct")
        ],
    )

    save_confusion_matrix(report_dir / "confusion_matrix.csv", metrics)
    save_json(report_dir / "metrics.json", metrics)
    save_text_report(report_dir / "evaluation_report.txt", metrics)
    save_stage_report(
        report_dir / "stage_wise_rejection_report.txt",
        metrics,
    )

    # A compact stage-by-stage CSV, including zero-count stages.
    stage_rows = []
    stage_data = metrics["stage_wise_rejections"]
    for _, stage_name in PIPELINE_STAGES:
        stage_rows.append({
            "stage": stage_name,
            "total_non_accepted": stage_data["counts_all"].get(stage_name, 0),
            "registered_non_accepted": stage_data["counts_registered"].get(stage_name, 0),
            "unregistered_non_accepted": stage_data["counts_unregistered"].get(stage_name, 0),
        })
    for stage_name in ("SVM prediction", "VLM fallback", "Graph execution", "Unknown"):
        stage_rows.append({
            "stage": stage_name,
            "total_non_accepted": stage_data["counts_all"].get(stage_name, 0),
            "registered_non_accepted": stage_data["counts_registered"].get(stage_name, 0),
            "unregistered_non_accepted": stage_data["counts_unregistered"].get(stage_name, 0),
        })
    save_csv(report_dir / "stage_wise_rejection_counts.csv", stage_rows)

    print("\n" + "=" * 80)
    print("OPEN-SET EVALUATION COMPLETED")
    print("=" * 80)

    sections = [
        ("OVERALL", metrics["overall"]),
        ("REGISTERED PERFORMANCE", metrics["registered_performance"]),
        ("UNREGISTERED PERFORMANCE", metrics["unregistered_performance"]),
        ("REGISTERED AMBIGUOUS TOP-K", metrics["registered_ambiguous_top_k"]),
        ("SVM-ONLY BASELINE", metrics["svm_only_baseline"]),
        ("VLM FALLBACK", metrics["vlm_fallback"]),
        (
            "REGISTERED SVM-AMBIGUOUS VLM BREAKDOWN",
            metrics["vlm_fallback"]["registered_svm_ambiguous_sent_to_vlm"],
        ),
        (
            "UNREGISTERED SVM-AMBIGUOUS VLM BREAKDOWN",
            metrics["vlm_fallback"]["unregistered_svm_ambiguous_sent_to_vlm"],
        ),
        ("END-TO-END FINAL PERFORMANCE", metrics["end_to_end_final_performance"]),
    ]

    for title, values in sections:
        print(f"\n{title}\n" + "-" * 80)
        for key, value in values.items():
            print(f"{key}: {value}")

    print("\nSTAGE-WISE NON-ACCEPTED COUNTS")
    print("-" * 80)
    for stage in (
        [name for _, name in PIPELINE_STAGES]
        + ["SVM prediction", "VLM fallback", "Graph execution", "Unknown"]
    ):
        print(
            f"{stage}: {stage_data['counts_all'].get(stage, 0)} "
            f"(registered: {stage_data['counts_registered'].get(stage, 0)}, "
            f"unregistered: {stage_data['counts_unregistered'].get(stage, 0)})"
        )

    print("\nFINAL STATUS COUNTS")
    for key, value in metrics["final_status_counts"].items():
        print(f"{key}: {value}")

    print("\nTIMING")
    for key, value in metrics["timing"].items():
        print(f"{key}: {value}")

    print("\nREPORT DIRECTORY:")
    print(report_dir.resolve())

    print("\nGENERATED FILES:")
    for output_file in sorted(report_dir.iterdir()):
        print(" ", output_file.name)

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
