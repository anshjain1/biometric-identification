from pathlib import Path

from registration.nodes.biometric_quality import (
    load_biometric_classifier,
    classify_image,
)

from verification.config import (
    BIOMETRIC_CLASSIFIER_PATH,
    BIOMETRIC_QUALITY_THRESHOLD,
)


def biometric_quality_node(state):

    errors = list(state.get("errors", []))

    image_path = Path(
        state["normalized_image_path"]
    )

    model_path = Path(
        state.get(
            "biometric_classifier_path",
            str(BIOMETRIC_CLASSIFIER_PATH)
        )
    )

    threshold = state.get(
        "biometric_quality_threshold",
        BIOMETRIC_QUALITY_THRESHOLD
    )

    try:

        # ----------------------------------------------------
        # Load trained classifier
        # ----------------------------------------------------

        model = load_biometric_classifier(
            model_path
        )

        # ----------------------------------------------------
        # Classify normalized muzzle image
        # ----------------------------------------------------

        result = classify_image(
            model=model,
            image_path=image_path,
            threshold=threshold,
        )

        # ----------------------------------------------------
        # Reject BAD images
        # ----------------------------------------------------

        if result["quality"] == "BAD":

            error_message = (
                "Biometric quality check failed. "
                f"GOOD probability: "
                f"{result['good_probability']:.4f}"
            )

            errors.append(error_message)

            return {
                "biometric_quality_result": result,

                "biometric_quality_status": "rejected",

                "verification_status": "rejected_quality",

                "errors": errors,
            }

        # ----------------------------------------------------
        # GOOD image
        # ----------------------------------------------------

        return {
            "biometric_quality_result": result,

            "biometric_quality_status": "completed",

            "verification_status": "preprocessing_completed",

            "errors": errors,
        }

    except Exception as exc:

        errors.append(
            f"Biometric quality processing failed: {exc}"
        )

        return {
            "biometric_quality_status": "failed",

            "verification_status": "failed",

            "errors": errors,
        }