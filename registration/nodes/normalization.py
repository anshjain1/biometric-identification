from pathlib import Path
import logging

import cv2

from registration.config import (
    QUALITY_ACCEPTED_DIR,
    NORMALIZED_MUZZLES_DIR,
    NORMALIZATION_WIDTH,
    NORMALIZATION_HEIGHT,
    NORMALIZATION_JPEG_QUALITY,
    NORMALIZATION_PADDING_VALUE,
)

from registration.tracking.tracker import (
    update_image_stage,
    update_artifact,
    get_image_id_by_artifact_path,
    save_tracking,
)

logger = logging.getLogger(__name__)


# ============================================================
# NORMALIZE ONE IMAGE
# ============================================================

def normalize_image(
    image_path: Path,
    output_path: Path,
    target_width: int = 480,
    target_height: int = 320,
    jpeg_quality: int = 90,
    padding_value: int = 0,
):
    """
    Resize an image while preserving its aspect ratio.

    Padding is added to produce the exact target dimensions.
    The original image is never modified.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    original_height, original_width = image.shape[:2]

    if original_width <= 0 or original_height <= 0:
        raise ValueError("Invalid image dimensions.")

    # Calculate aspect-ratio-preserving scale.
    scale = min(
        target_width / original_width,
        target_height / original_height
    )

    resized_width = max(
        1,
        int(round(original_width * scale))
    )

    resized_height = max(
        1,
        int(round(original_height * scale))
    )

    # Resize image.
    interpolation = (
        cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=interpolation
    )

    # Calculate padding.
    horizontal_padding = target_width - resized_width
    vertical_padding = target_height - resized_height

    left = horizontal_padding // 2
    right = horizontal_padding - left

    top = vertical_padding // 2
    bottom = vertical_padding - top

    # Add padding to reach exact dimensions.
    normalized = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(
            padding_value,
            padding_value,
            padding_value
        )
    )

    # Ensure output directory exists.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save as JPEG.
    success = cv2.imwrite(
        str(output_path),
        normalized,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            jpeg_quality
        ]
    )

    if not success:
        raise IOError(
            f"Could not save normalized image: {output_path}"
        )

    return {
        "original_width": original_width,
        "original_height": original_height,
        "normalized_width": target_width,
        "normalized_height": target_height,
        "resized_width": resized_width,
        "resized_height": resized_height,
        "padding": {
            "top": top,
            "bottom": bottom,
            "left": left,
            "right": right
        },
        "jpeg_quality": jpeg_quality,
        "output_path": str(output_path.resolve())
    }


# ============================================================
# NORMALIZATION NODE
# ============================================================

def normalization_node(state: dict) -> dict:
    """
    Normalize all images accepted by the image-quality stage.

    Each image keeps its original image_id in tracking.
    """

    accepted_images = state.get(
        "quality_accepted_images", []
    )

    accepted_dir = Path(
        state.get(
            "quality_accepted_dir",
            str(QUALITY_ACCEPTED_DIR)
        )
    ).resolve()

    output_dir = Path(
        state.get(
            "normalized_muzzles_dir",
            str(NORMALIZED_MUZZLES_DIR)
        )
    ).resolve()

    target_width = state.get(
        "normalization_width",
        NORMALIZATION_WIDTH
    )

    target_height = state.get(
        "normalization_height",
        NORMALIZATION_HEIGHT
    )

    jpeg_quality = state.get(
        "normalization_jpeg_quality",
        NORMALIZATION_JPEG_QUALITY
    )

    padding_value = state.get(
        "normalization_padding_value",
        NORMALIZATION_PADDING_VALUE
    )

    tracking_data = state["image_tracking"]
    tracking_path = state["tracking_report_path"]

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results = {
        "total_images": len(accepted_images),
        "completed_images": [],
        "failed_images": [],
    }

    # ========================================================
    # PROCESS ACCEPTED IMAGES
    # ========================================================

    for image_path_string in accepted_images:

        image_path = Path(image_path_string).resolve()

        try:

            # Find the original tracking record using the
            # quality_accepted artifact path.
            image_id = get_image_id_by_artifact_path(
                tracking_data,
                image_path
            )

            if image_id is None:
                raise ValueError(
                    f"No tracking record found for {image_path}"
                )

            # Preserve cattle-ID folder structure.
            relative_path = image_path.relative_to(
                accepted_dir
            )

            # All normalized outputs use JPEG.
            output_path = (
                output_dir
                / relative_path.parent
                / f"{relative_path.stem}.jpg"
            )

            # Normalize image.
            normalization_details = normalize_image(
                image_path=image_path,
                output_path=output_path,
                target_width=target_width,
                target_height=target_height,
                jpeg_quality=jpeg_quality,
                padding_value=padding_value
            )

            # Update normalization stage.
            update_image_stage(
                data=tracking_data,
                tracking_path=tracking_path,
                image_id=image_id,
                stage_name="normalization",
                status="completed",
                details={
                    "input": str(image_path),
                    "output": normalization_details["output_path"],
                    "original_dimensions": {
                        "width": normalization_details["original_width"],
                        "height": normalization_details["original_height"]
                    },
                    "normalized_dimensions": {
                        "width": target_width,
                        "height": target_height
                    },
                    "resized_dimensions": {
                        "width": normalization_details["resized_width"],
                        "height": normalization_details["resized_height"]
                    },
                    "padding": normalization_details["padding"],
                    "jpeg_quality": jpeg_quality,
                    "reason": None
                },
                current_status="processing",
                save=False
            )

            # Store normalized artifact.
            update_artifact(
                data=tracking_data,
                tracking_path=tracking_path,
                image_id=image_id,
                artifact_name="normalized",
                artifact_path=output_path,
                save=False
            )

            results["completed_images"].append({
                "image_id": image_id,
                "cattle_id": tracking_data["images"][image_id]["cattle_id"],
                "input_path": str(image_path),
                "output_path": str(output_path.resolve())
            })

        except Exception as error:

            logger.exception(
                "Normalization failed for %s",
                image_path
            )

            results["failed_images"].append({
                "image_path": str(image_path),
                "reason": str(error)
            })

            # Record failure if the image has a tracking record.
            try:

                image_id = get_image_id_by_artifact_path(
                    tracking_data,
                    image_path
                )

                if image_id is not None:

                    update_image_stage(
                        data=tracking_data,
                        tracking_path=tracking_path,
                        image_id=image_id,
                        stage_name="normalization",
                        status="failed",
                        details={
                            "input": str(image_path),
                            "reason": str(error)
                        },
                        current_status="failed",
                        save=False
                    )

            except Exception:
                logger.exception(
                    "Could not update tracking for %s",
                    image_path
                )

    # ========================================================
    # SAVE TRACKING ONCE AFTER PROCESSING
    # ========================================================

    save_tracking(
        tracking_data,
        tracking_path
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    results["total_completed"] = len(
        results["completed_images"]
    )

    results["total_failed"] = len(
        results["failed_images"]
    )

    errors = list(state.get("errors", []))

    for item in results["failed_images"]:

        errors.append(
            f"Normalization failed for "
            f"{item['image_path']}: {item['reason']}"
        )

    logger.info(
        "Normalization completed: %s successful, %s failed.",
        results["total_completed"],
        results["total_failed"]
    )

    # ========================================================
    # RETURN UPDATED STATE
    # ========================================================

    return {
        "normalization_results": results,

        "normalized_images": [
            item["output_path"]
            for item in results["completed_images"]
        ],

        "normalization_status": (
            "completed"
            if results["total_failed"] == 0
            else "completed_with_errors"
        ),

        "image_tracking": tracking_data,

        "errors": errors
    }