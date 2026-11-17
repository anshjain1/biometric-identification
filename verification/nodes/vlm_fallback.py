from pathlib import Path
import logging

from verification.config import (
    DATASET_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
)

from verification.vlm_fallback import compare_candidates


logger = logging.getLogger(__name__)


# ============================================================
# FIND REFERENCE IMAGE
# ============================================================

def find_reference_image(cattle_id):
    """
    Dynamically find a reference image belonging
    to a particular cattle ID.
    """

    cattle_id = str(cattle_id)

    # Prevent invalid directory traversal
    if Path(cattle_id).name != cattle_id:
        raise ValueError(
            f"Invalid cattle ID: {cattle_id}"
        )

    cattle_dir = DATASET_DIR / cattle_id

    if not cattle_dir.is_dir():
        raise FileNotFoundError(
            f"Reference directory not found: {cattle_dir}"
        )

    reference_images = sorted(
        [
            path
            for path in cattle_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ],
        key=lambda path: path.name.lower(),
    )

    if not reference_images:
        raise FileNotFoundError(
            f"No reference images found for cattle ID {cattle_id}"
        )

    # Initial implementation: deterministic first image
    selected_image = reference_images[0]

    print(
        f"Reference selected for {cattle_id}: "
        f"{selected_image.name}"
    )

    return str(selected_image.resolve())


# ============================================================
# VLM FALLBACK NODE
# ============================================================

def vlm_fallback_node(state):

    print("\n========== VLM FALLBACK ==========")

    try:

        # ----------------------------------------------------
        # QUERY IMAGE
        # ----------------------------------------------------

        query_image_path = (
            state.get("cropped_muzzle_path")
            or state.get("normalized_image_path")
        )

        if not query_image_path:
            raise ValueError(
                "Query muzzle image path is missing."
            )

        if not Path(query_image_path).is_file():
            raise FileNotFoundError(
                f"Query image not found: {query_image_path}"
            )

        # ----------------------------------------------------
        # GET TOP TWO SVM CANDIDATES
        # ----------------------------------------------------

        candidates = state.get(
            "vlm_candidates",
            [],
        )

        if len(candidates) < 2:
            raise ValueError(
                "VLM requires two SVM candidates."
            )

        candidate_a = candidates[0]
        candidate_b = candidates[1]

        cattle_id_a = str(
            candidate_a["cattle_id"]
        )

        cattle_id_b = str(
            candidate_b["cattle_id"]
        )

        print("Competitor A:", cattle_id_a)
        print("Competitor B:", cattle_id_b)

        # ----------------------------------------------------
        # FIND REFERENCE IMAGES
        # ----------------------------------------------------

        reference_a = find_reference_image(
            cattle_id_a
        )

        reference_b = find_reference_image(
            cattle_id_b
        )

        # ----------------------------------------------------
        # CALL VLM
        # ----------------------------------------------------

        print("\nCalling Ollama Qwen3-VL...")

        vlm_output = compare_candidates(
            query_image_path=query_image_path,
            competitor_a_path=reference_a,
            competitor_b_path=reference_b,
        )

        decision = vlm_output["decision"]

        reason = vlm_output["reason"]

        print("\nVLM Decision:", decision)
        print("VLM Reason:", reason)

        # ----------------------------------------------------
        # MAP DECISION TO CATTLE ID
        # ----------------------------------------------------

        if decision == "A":

            final_status = "accepted"
            final_result = cattle_id_a

        elif decision == "B":

            final_status = "accepted"
            final_result = cattle_id_b

        elif decision == "NEITHER":

            final_status = "not_found"
            final_result = None

        else:

            final_status = "inconclusive"
            final_result = None

        # ----------------------------------------------------
        # RETURN STATE
        # ----------------------------------------------------

        return {

            "vlm_status": "completed",

            # Original VLM decision: A, B, NEITHER, NOT_SURE
            "vlm_result": decision,
            "vlm_decision": decision,

            # Actual cattle ID selected by the VLM
            "vlm_selected_cattle_id": (
                final_result if decision in {"A", "B"} else None
            ),

            "vlm_reason": reason,

            "vlm_reference_a_path": reference_a,
            "vlm_reference_b_path": reference_b,

            "verification_status": final_status,
            "verification_result": final_result,

            "verification_method": "svm_vlm",

            # VLM does not provide calibrated confidence.
            "verification_confidence": None,


        }

    except Exception as exc:

        error_message = (
            f"VLM fallback failed: {exc}"
        )

        logger.exception(error_message)

        return {

            "vlm_status": "failed",

            "vlm_result": None,

            "verification_status": "failed",

            "verification_result": None,

            "verification_method": "svm_vlm_failed",

            "verification_confidence": None,

            "errors": (
                list(state.get("errors", []))
                + [error_message]
            ),
        }

# ============================================================
# VLM FALLBACK NODE - TOP 5
# ============================================================

# def vlm_fallback_node(state):

#     print("\n========== VLM FALLBACK ==========")

#     try:

#         # ----------------------------------------------------
#         # QUERY IMAGE
#         # ----------------------------------------------------

#         query_image_path = (
#             state.get("cropped_muzzle_path")
#             or state.get("normalized_image_path")
#         )

#         if not query_image_path:
#             raise ValueError(
#                 "Query muzzle image path is missing."
#             )

#         if not Path(query_image_path).is_file():
#             raise FileNotFoundError(
#                 f"Query image not found: {query_image_path}"
#             )

#         # ----------------------------------------------------
#         # GET TOP FIVE SVM CANDIDATES
#         # ----------------------------------------------------

#         candidates = state.get("vlm_candidates", [])

#         if len(candidates) < 5:
#             raise ValueError(
#                 f"VLM requires five candidates, "
#                 f"but received {len(candidates)}."
#             )

#         candidates = candidates[:5]

#         print("\nSVM TOP-5 CANDIDATES")

#         for rank, candidate in enumerate(candidates, start=1):

#             print(
#                 f"Rank {rank}: "
#                 f"{candidate['cattle_id']} "
#                 f"(Score: {candidate['score']:.6f})"
#             )

#         # ----------------------------------------------------
#         # FIND REFERENCE IMAGES
#         # ----------------------------------------------------

#         reference_images = []

#         for candidate in candidates:

#             cattle_id = str(candidate["cattle_id"])

#             reference_path = find_reference_image(
#                 cattle_id
#             )

#             reference_images.append(reference_path)

#         # ----------------------------------------------------
#         # CALL VLM
#         # ----------------------------------------------------

#         print("\nCalling Ollama Qwen3-VL...")
#         print("Comparing query against five candidates.")

#         vlm_output = compare_candidates(
#             query_image_path=query_image_path,
#             candidate_paths=reference_images,
#         )

#         decision = vlm_output["decision"]
#         reason = vlm_output["reason"]

#         print("\nVLM Decision:", decision)
#         print("VLM Reason:", reason)

#         # ----------------------------------------------------
#         # MAP DECISION TO CATTLE ID
#         # ----------------------------------------------------

#         candidate_decisions = {
#             f"C{i}": i - 1
#             for i in range(1, 6)
#         }

#         selected_rank = None
#         selected_cattle_id = None

#         if decision in candidate_decisions:

#             selected_index = candidate_decisions[decision]

#             selected_rank = selected_index + 1

#             selected_cattle_id = str(
#                 candidates[selected_index]["cattle_id"]
#             )

#             final_status = "accepted"
#             final_result = selected_cattle_id

#         elif decision == "NEITHER":

#             final_status = "not_found"
#             final_result = None

#         else:

#             final_status = "inconclusive"
#             final_result = None

#         # ----------------------------------------------------
#         # RETURN STATE
#         # ----------------------------------------------------

#         return {

#             "vlm_status": "completed",

#             "vlm_result": decision,

#             "vlm_reason": reason,

#             "vlm_reference_paths": reference_images,

#             "vlm_selected_rank": selected_rank,

#             "vlm_selected_cattle_id": selected_cattle_id,

#             "verification_status": final_status,

#             "verification_result": final_result,

#             "verification_method": "svm_vlm_top5",

#             "verification_confidence": None,

#         }

#     except Exception as exc:

#         error_message = (
#             f"VLM fallback failed: {exc}"
#         )

#         logger.exception(error_message)

#         return {

#             "vlm_status": "failed",

#             "vlm_result": None,

#             "verification_status": "failed",

#             "verification_result": None,

#             "verification_method": "svm_vlm_failed",

#             "verification_confidence": None,

#             "errors": (
#                 list(state.get("errors", []))
#                 + [error_message]
#             ),
#         }