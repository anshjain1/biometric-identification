import shutil
from pathlib import Path

from registration.config import (
    MUZZLE_CLASSIFIER_PATH,
    BIOMETRIC_QUALITY_ACCEPTED_DIR,
    BIOMETRIC_QUALITY_REJECTED_DIR,
    BIOMETRIC_QUALITY_THRESHOLD,
)

from registration.tracking.tracker import (
    update_image_stage,
    update_artifact,
    get_image_id_by_artifact_path,
    save_tracking,
)


# ============================================================
# MODEL LOADING
# ============================================================

def load_biometric_classifier(model_path):
    """Load the trained biometric quality classifier."""

    import tensorflow as tf

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Biometric classifier not found: {model_path}"
        )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )
# ============================================================
# IMAGE CLASSIFICATION
# ============================================================

def classify_image(model, image_path, threshold=0.5):
    import tensorflow as tf
    """
    Predict whether a normalized muzzle image is GOOD or BAD.

    Classifier output:
        1 = GOOD
        0 = BAD

    The input image is already normalized to 480 x 320.
    Therefore, no resizing is performed here.
    """

    image_path = Path(image_path)

    image_bytes = tf.io.read_file(str(image_path))

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image = tf.cast(image, tf.float32)

    # Add batch dimension: (320, 480, 3) -> (1, 320, 480, 3)
    image = tf.expand_dims(image, axis=0)

    # Model already contains EfficientNetV2 preprocessing.
    prediction = model(image, training=False)

    good_probability = float(prediction.numpy().reshape(-1)[0])
    bad_probability = 1.0 - good_probability

    if good_probability >= threshold:
        quality = "GOOD"
    else:
        quality = "BAD"

    return {
        "quality": quality,
        "good_probability": good_probability,
        "bad_probability": bad_probability,
        "threshold": threshold,
    }


# ============================================================
# TRACKING HELPER
# ============================================================

def record_biometric_result(
    tracking_data,
    tracking_path,
    image_id,
    result,
    input_path,
    output_path,
    model_path,
):
    """Record the biometric classification result for one image."""

    quality = result["quality"]

    if quality == "GOOD":
        stage_status = "accepted"
        current_status = "biometric_quality_accepted"
        artifact_name = "biometric_quality_accepted"
    else:
        stage_status = "rejected"
        current_status = "rejected"
        artifact_name = "biometric_quality_rejected"

    details = {
        "input": str(Path(input_path).resolve()),
        "output": str(Path(output_path).resolve()),
        "prediction": quality,
        "good_probability": result["good_probability"],
        "bad_probability": result["bad_probability"],
        "threshold": result["threshold"],
        "model_path": str(Path(model_path).resolve()),
        "rejection_reason": (
            "Classifier predicted BAD"
            if quality == "BAD"
            else None
        ),
    }

    update_image_stage(
        tracking_data,
        tracking_path,
        image_id,
        stage_name="biometric_quality",
        status=stage_status,
        details=details,
        current_status=current_status,
        save=False,
    )

    update_artifact(
        tracking_data,
        tracking_path,
        image_id,
        artifact_name,
        output_path,
        save=False,
    )

    # BAD images must not proceed to dataset merging.
    if quality == "BAD":
        update_image_stage(
            tracking_data,
            tracking_path,
            image_id,
            stage_name="dataset_merge",
            status="skipped",
            details={
                "reason": "Image rejected by biometric quality classifier"
            },
            current_status="rejected",
            save=False,
        )


# ============================================================
# MAIN BIOMETRIC QUALITY NODE
# ============================================================

def biometric_quality_node(state):
    """
    Classify normalized muzzle images as GOOD or BAD.

    GOOD images:
        outputs/biometric_quality_accepted/

    BAD images:
        outputs/biometric_quality_rejected/
    """

    print("\n========== BIOMETRIC QUALITY CHECK ==========")

    normalized_images = state.get("normalized_images", [])

    model_path = Path(
        state.get(
            "muzzle_classifier_path",
            MUZZLE_CLASSIFIER_PATH
        )
    )

    accepted_dir = Path(
        state.get(
            "biometric_quality_accepted_dir",
            BIOMETRIC_QUALITY_ACCEPTED_DIR
        )
    )

    rejected_dir = Path(
        state.get(
            "biometric_quality_rejected_dir",
            BIOMETRIC_QUALITY_REJECTED_DIR
        )
    )

    threshold = state.get(
        "biometric_quality_threshold",
        BIOMETRIC_QUALITY_THRESHOLD
    )

    normalized_dir = Path(
        state.get(
            "normalized_muzzles_dir",
            "outputs/normalized_muzzles"
        )
    )

    tracking_data = state.get("image_tracking", {})
    tracking_path = state.get("tracking_report_path")

    accepted_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    accepted_images = []
    rejected_images = []
    errors = list(state.get("errors", []))

    # --------------------------------------------------------
    # Load classifier once, not once per image.
    # --------------------------------------------------------

    try:
        model = load_biometric_classifier(model_path)

    except Exception as exc:
        error_message = (
            f"Could not load biometric classifier: {exc}"
        )

        print(error_message)
        errors.append(error_message)

        # Mark all normalized images as failed in tracking.
        for image_path in normalized_images:
            image_path = Path(image_path)

            image_id = get_image_id_by_artifact_path(
                tracking_data,
                image_path
            )

            if image_id is not None:
                update_image_stage(
                    tracking_data,
                    tracking_path,
                    image_id,
                    stage_name="biometric_quality",
                    status="failed",
                    details={
                        "input": str(image_path),
                        "reason": error_message,
                    },
                    current_status="failed",
                    save=False,
                )

        if tracking_path:

            tracking_data["dataset_merge_new_cattle_ids"] = sorted(
                new_cattle_ids
            )

            tracking_data["dataset_merge_new_cattle_count"] = len(
                new_cattle_ids
            )

            save_tracking(
                tracking_data,
                tracking_path
            )

        return {
            "biometric_quality_results": results,
            "biometric_quality_accepted_images": accepted_images,
            "biometric_quality_rejected_images": rejected_images,
            "biometric_quality_status": "failed",
            "image_tracking": tracking_data,
            "errors": errors,
        }

    # --------------------------------------------------------
    # Process each normalized image.
    # --------------------------------------------------------

    for image_path in normalized_images:

        image_path = Path(image_path)

        try:
            if not image_path.exists():
                raise FileNotFoundError(
                    f"Normalized image not found: {image_path}"
                )

            image_id = get_image_id_by_artifact_path(
                tracking_data,
                image_path
            )

            if image_id is None:
                raise ValueError(
                    f"No tracking record found for: {image_path}"
                )

            # Preserve cattle ID folder structure.
            relative_path = image_path.relative_to(normalized_dir)

            prediction = classify_image(
                model,
                image_path,
                threshold
            )

            if prediction["quality"] == "GOOD":
                output_path = accepted_dir / relative_path
                accepted_images.append(str(output_path.resolve()))

            else:
                output_path = rejected_dir / relative_path
                rejected_images.append(str(output_path.resolve()))

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Copy without changing the normalized source image.
            shutil.copy2(image_path, output_path)

            record_biometric_result(
                tracking_data=tracking_data,
                tracking_path=tracking_path,
                image_id=image_id,
                result=prediction,
                input_path=image_path,
                output_path=output_path,
                model_path=model_path,
            )

            results[str(image_path)] = {
                **prediction,
                "output_path": str(output_path.resolve()),
            }

            print(
                f"{image_path.name}: "
                f"{prediction['quality']} "
                f"(GOOD probability: "
                f"{prediction['good_probability']:.4f})"
            )

        except Exception as exc:

            error_message = (
                f"Biometric quality failed for "
                f"{image_path}: {exc}"
            )

            print(error_message)
            errors.append(error_message)

            image_id = get_image_id_by_artifact_path(
                tracking_data,
                image_path
            )

            if image_id is not None:
                update_image_stage(
                    tracking_data,
                    tracking_path,
                    image_id,
                    stage_name="biometric_quality",
                    status="failed",
                    details={
                        "input": str(image_path),
                        "reason": str(exc),
                    },
                    current_status="failed",
                    save=False,
                )

    # --------------------------------------------------------
    # Save tracking once after processing all images.
    # --------------------------------------------------------

    if tracking_path:
        save_tracking(tracking_data, tracking_path)

    # --------------------------------------------------------
    # Determine overall node status.
    # --------------------------------------------------------

    if errors:
        node_status = "completed_with_errors"
    else:
        node_status = "completed"

    print("\nBiometric quality check completed.")
    print("GOOD images:", len(accepted_images))
    print("BAD images:", len(rejected_images))
    print("Errors:", len(errors))

    return {
        "biometric_quality_results": results,
        "biometric_quality_accepted_images": accepted_images,
        "biometric_quality_rejected_images": rejected_images,
        "biometric_quality_status": node_status,
        "image_tracking": tracking_data,
        "errors": errors,
    }