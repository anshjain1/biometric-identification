from pathlib import Path

from verification.config import (
    SUPPORTED_IMAGE_EXTENSIONS,
    MUZZLE_MODEL_PATH,
)


def input_validation_node(state):

    errors = list(state.get("errors", []))

    image_path = state.get("input_image_path")
    input_type = state.get("input_type")

    # --------------------------------------------------------
    # Validate input image path
    # --------------------------------------------------------

    if not image_path:

        errors.append("Input image path was not provided.")

    else:

        image_path = Path(image_path)

        if not image_path.exists():

            errors.append(
                f"Input image does not exist: {image_path}"
            )

        elif not image_path.is_file():

            errors.append(
                f"Input path is not a file: {image_path}"
            )

        elif image_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:

            errors.append(
                f"Unsupported image format: {image_path.suffix}"
            )

    # --------------------------------------------------------
    # Validate input type
    # --------------------------------------------------------

    if input_type not in ("face", "muzzle"):

        errors.append(
            "Invalid input_type. Expected 'face' or 'muzzle'."
        )

    # --------------------------------------------------------
    # Validate YOLO model only for face images
    # --------------------------------------------------------

    if input_type == "face":

        if not MUZZLE_MODEL_PATH.is_file():

            errors.append(
                f"Muzzle detection model not found: "
                f"{MUZZLE_MODEL_PATH}"
            )

    # --------------------------------------------------------
    # Return state
    # --------------------------------------------------------

    if errors:

        return {
            "input_validation_status": "failed",
            "errors": errors,
            "verification_status": "failed",
        }

    return {
        "input_image_path": str(image_path.resolve()),
        "input_type": input_type,
        "input_validation_status": "completed",
        "errors": errors,
    }