from pathlib import Path

from registration.nodes.image_quality import check_image_quality

from verification.config import (
    MIN_BRIGHTNESS,
    MAX_BRIGHTNESS,
    MIN_BLURNESS,
    MIN_WIDTH,
    MIN_HEIGHT,
    MIN_ASPECT_RATIO,
    MAX_ASPECT_RATIO,
)


def image_quality_node(state):

    errors = list(state.get("errors", []))

    image_path = Path(
        state["cropped_muzzle_path"]
    )

    try:

        result = check_image_quality(
            image_path=image_path,

            min_brightness=state.get(
                "min_brightness",
                MIN_BRIGHTNESS
            ),

            max_brightness=state.get(
                "max_brightness",
                MAX_BRIGHTNESS
            ),

            min_blurness=state.get(
                "min_blurness",
                MIN_BLURNESS
            ),

            min_width=state.get(
                "min_width",
                MIN_WIDTH
            ),

            min_height=state.get(
                "min_height",
                MIN_HEIGHT
            ),

            min_aspect_ratio=state.get(
                "min_aspect_ratio",
                MIN_ASPECT_RATIO
            ),

            max_aspect_ratio=state.get(
                "max_aspect_ratio",
                MAX_ASPECT_RATIO
            ),
        )

        # ----------------------------------------------------
        # Reject poor-quality images
        # ----------------------------------------------------

        if not result["passed"]:

            reasons = result["rejection_reasons"]

            error_message = (
                "Image quality check failed: "
                + ", ".join(reasons)
            )

            errors.append(error_message)

            return {
                "image_quality_result": result,
                "image_quality_status": "rejected",
                "verification_status": "rejected_quality",
                "errors": errors,
            }

        # ----------------------------------------------------
        # Image passed quality check
        # ----------------------------------------------------

        return {
            "quality_checked_image_path": str(
                image_path.resolve()
            ),

            "image_quality_result": result,

            "image_quality_status": "completed",

            "errors": errors,
        }

    except Exception as exc:

        errors.append(
            f"Image quality processing failed: {exc}"
        )

        return {
            "image_quality_status": "failed",
            "verification_status": "failed",
            "errors": errors,
        }