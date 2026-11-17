from pathlib import Path

from registration.nodes.normalization import normalize_image

from verification.config import (
    NORMALIZATION_WIDTH,
    NORMALIZATION_HEIGHT,
    NORMALIZATION_JPEG_QUALITY,
    NORMALIZATION_PADDING_VALUE,
)


def normalization_node(state):

    errors = list(state.get("errors", []))

    input_path = Path(
        state["quality_checked_image_path"]
    )

    temp_dir = Path(
        state["verification_temp_dir"]
    )

    output_path = temp_dir / "normalized_muzzle.jpg"

    try:

        # ----------------------------------------------------
        # Normalize using registration preprocessing
        # ----------------------------------------------------

        result = normalize_image(
            image_path=input_path,

            output_path=output_path,

            target_width=state.get(
                "normalization_width",
                NORMALIZATION_WIDTH
            ),

            target_height=state.get(
                "normalization_height",
                NORMALIZATION_HEIGHT
            ),

            jpeg_quality=state.get(
                "normalization_jpeg_quality",
                NORMALIZATION_JPEG_QUALITY
            ),

            padding_value=state.get(
                "normalization_padding_value",
                NORMALIZATION_PADDING_VALUE
            ),
        )

        return {
            "normalized_image_path": result["output_path"],

            "normalization_result": result,

            "normalization_status": "completed",

            "errors": errors,
        }

    except Exception as exc:

        errors.append(
            f"Image normalization failed: {exc}"
        )

        return {
            "normalization_status": "failed",
            "verification_status": "failed",
            "errors": errors,
        }