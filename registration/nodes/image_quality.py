from pathlib import Path
from datetime import datetime
import json
import logging
import shutil

import cv2

from registration.config import (
    PROCESSED_MUZZLES_DIR,
    QUALITY_ACCEPTED_DIR,
    QUALITY_REJECTED_DIR,
    QUALITY_REPORTS_DIR,
    MIN_BRIGHTNESS,
    MAX_BRIGHTNESS,
    MIN_BLURNESS,
    MIN_WIDTH,
    MIN_HEIGHT,
    MIN_ASPECT_RATIO,
    MAX_ASPECT_RATIO,
)

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}
from registration.tracking.tracker import (
    update_image_stage,
    update_artifact,
    save_tracking
)

def record_image_quality_result(
    state,
    processed_path,
    quality_result,
    accepted,
    copied_path=None
):

    tracking_data = state["image_tracking"]
    tracking_path = state["tracking_report_path"]

    processed_path = Path(processed_path).resolve()

    mapping = next(
        (
            item
            for item in state.get("processed_image_map", [])
            if Path(item["processed_path"]).resolve() == processed_path
        ),
        None
    )

    if mapping is None:
        raise ValueError(
            f"No original-image mapping found for {processed_path}"
        )

    image_id = mapping["image_id"]

    rejection_reasons = quality_result.get(
        "rejection_reasons", []
    )

    details = {
        "metrics": {
            "brightness": quality_result["brightness"]["value"],
            "blur_score": quality_result["blur_score"]["value"],
            "aspect_ratio": quality_result["aspect_ratio"]["value"],
            "width": quality_result["resolution"]["width"],
            "height": quality_result["resolution"]["height"]
        },
        "rejection_reasons": rejection_reasons,
        "processed_input": str(processed_path),
        "output": str(copied_path) if copied_path else None
    }

    status = "accepted" if accepted else "rejected"

    update_image_stage(
        data=tracking_data,
        tracking_path=tracking_path,
        image_id=image_id,
        stage_name="image_quality",
        status=status,
        details=details,
        current_status=(
            "quality_accepted" if accepted else "rejected"
        ),

        save=False
    )

    if accepted and copied_path:

        update_artifact(
            data=tracking_data,
            tracking_path=tracking_path,
            image_id=image_id,
            artifact_name="quality_accepted",
            artifact_path=copied_path,
            save=False
        )

    elif not accepted and copied_path:

        update_artifact(
            data=tracking_data,
            tracking_path=tracking_path,
            image_id=image_id,
            artifact_name="quality_rejected",
            artifact_path=copied_path,
            save=False
        )
    # Mark downstream stages as skipped for rejected images.
    if not accepted:

        for stage_name in [
            "biometric_quality",
            "normalization",
            "dataset_merge"
        ]:

            update_image_stage(
                data=tracking_data,
                tracking_path=tracking_path,
                image_id=image_id,
                stage_name=stage_name,
                status="skipped",
                save=False
            )

        # Save stage and artifact changes together.
        save_tracking(tracking_data, tracking_path)

def record_image_quality_failure(state, failed_image):

    processed_path = Path(
        failed_image["image_path"]
    ).resolve()

    mapping = next(
        (
            item
            for item in state.get("processed_image_map", [])
            if Path(item["processed_path"]).resolve() == processed_path
        ),
        None
    )

    if mapping is None:
        return

    tracking_data = state["image_tracking"]
    tracking_path = state["tracking_report_path"]

    update_image_stage(
        data=tracking_data,
        tracking_path=tracking_path,
        image_id=mapping["image_id"],
        stage_name="image_quality",
        status="failed",
        details={
            "reason": failed_image["reason"],
            "processed_input": str(processed_path)
        },
        save=False
    )

    save_tracking(tracking_data, tracking_path)
# ============================================================
# CHECK ONE IMAGE
# ============================================================

def check_image_quality(
    image_path: Path,
    min_brightness: float = 50,
    max_brightness: float = 200,
    min_blurness: float = 100,
    min_width: int = 256,
    min_height: int = 256,
    min_aspect_ratio: float = 0.5,
    max_aspect_ratio: float = 2.0,
):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Could not read image.")

    height, width = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Brightness check
    brightness = float(gray.mean())

    brightness_good = (
        min_brightness <= brightness <= max_brightness
    )

    # Blur check
    blur_score = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

    blur_good = blur_score >= min_blurness

    # Aspect ratio check
    aspect_ratio = width / height

    aspect_ratio_good = (
        min_aspect_ratio <= aspect_ratio <= max_aspect_ratio
    )

    # Resolution check
    resolution_good = (
        width >= min_width and height >= min_height
    )

    quality_good = (
        brightness_good
        and blur_good
        and aspect_ratio_good
        and resolution_good
    )

    # Identify why an image failed
    rejection_reasons = []

    if not brightness_good:
        rejection_reasons.append(
            "Brightness outside allowed range"
        )

    if not blur_good:
        rejection_reasons.append(
            "Image is too blurry"
        )

    if not aspect_ratio_good:
        rejection_reasons.append(
            "Aspect ratio outside allowed range"
        )

    if not resolution_good:
        rejection_reasons.append(
            "Image resolution too low"
        )

    return {
        "image_path": str(image_path),

        "resolution": {
            "width": width,
            "height": height,
            "passed": resolution_good,
        },

        "brightness": {
            "value": round(brightness, 2),
            "passed": brightness_good,
        },

        "blur_score": {
            "value": round(blur_score, 2),
            "passed": blur_good,
        },

        "aspect_ratio": {
            "value": round(aspect_ratio, 3),
            "passed": aspect_ratio_good,
        },

        "quality": "GOOD" if quality_good else "BAD",
        "passed": quality_good,

        # New field
        "rejection_reasons": rejection_reasons,
    }


# ============================================================
# COPY IMAGE WHILE PRESERVING CATTLE ID FOLDER
# ============================================================

def copy_quality_image(
    image_path: Path,
    input_dir: Path,
    output_dir: Path,
):
    relative_path = image_path.relative_to(input_dir)

    destination = output_dir / relative_path

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        image_path,
        destination,
    )

    return str(destination)


# ============================================================
# PROCESS ALL IMAGES
# ============================================================

def process_image_quality(
    input_dir: str,
    accepted_dir: str,
    rejected_dir: str,
    report_dir: str,
    min_brightness: float = 50,
    max_brightness: float = 200,
    min_blurness: float = 100,
    min_width: int = 256,
    min_height: int = 256,
    min_aspect_ratio: float = 0.5,
    max_aspect_ratio: float = 2.0,
):
    input_dir = Path(input_dir)
    accepted_dir = Path(accepted_dir)
    rejected_dir = Path(rejected_dir)
    report_dir = Path(report_dir)

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    accepted_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "total_images": 0,
        "accepted_images": [],
        "rejected_images": [],
        "failed_images": [],
    }

    images = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image_path in images:

        results["total_images"] += 1

        try:
            quality_result = check_image_quality(
                image_path=image_path,
                min_brightness=min_brightness,
                max_brightness=max_brightness,
                min_blurness=min_blurness,
                min_width=min_width,
                min_height=min_height,
                min_aspect_ratio=min_aspect_ratio,
                max_aspect_ratio=max_aspect_ratio,
            )

            if quality_result["passed"]:

                destination = copy_quality_image(
                    image_path,
                    input_dir,
                    accepted_dir,
                )

                quality_result["copied_to"] = destination

                results["accepted_images"].append(
                    quality_result
                )

            else:

                destination = copy_quality_image(
                    image_path,
                    input_dir,
                    rejected_dir,
                )

                quality_result["copied_to"] = destination

                results["rejected_images"].append(
                    quality_result
                )

            logger.info(
                "%s | %s",
                image_path.name,
                quality_result["quality"],
            )

        except Exception as error:

            logger.exception(
                "Image quality check failed: %s",
                image_path,
            )

            results["failed_images"].append({
                "image_path": str(image_path),
                "reason": str(error),
            })

    results["total_accepted"] = len(
        results["accepted_images"]
    )

    results["total_rejected"] = len(
        results["rejected_images"]
    )

    results["total_failed"] = len(
        results["failed_images"]
    )

    # Save JSON report
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    report_path = (
        report_dir
        / f"image_quality_report_{timestamp}.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    results["report_path"] = str(report_path)

    logger.info("Image quality check completed.")
    logger.info("Total images: %s", results["total_images"])
    logger.info("Accepted: %s", results["total_accepted"])
    logger.info("Rejected: %s", results["total_rejected"])
    logger.info("Failed: %s", results["total_failed"])

    return results
# ============================================================
# LANGGRAPH NODE
# ============================================================

def image_quality_node(state: dict) -> dict:


    # ========================================================
    # PROCESS IMAGE QUALITY
    # ========================================================

    results = process_image_quality(
        input_dir=state["processed_muzzles_dir"],

        accepted_dir=state.get(
            "quality_accepted_dir",
            str(QUALITY_ACCEPTED_DIR)
        ),

        rejected_dir=state.get(
            "quality_rejected_dir",
            str(QUALITY_REJECTED_DIR)
        ),

        report_dir=state.get(
            "quality_reports_dir",
            str(QUALITY_REPORTS_DIR)
        ),

        min_brightness=state.get(
            "min_brightness", MIN_BRIGHTNESS
        ),

        max_brightness=state.get(
            "max_brightness", MAX_BRIGHTNESS
        ),

        min_blurness=state.get(
            "min_blurness", MIN_BLURNESS
        ),

        min_width=state.get(
            "min_width", MIN_WIDTH
        ),

        min_height=state.get(
            "min_height", MIN_HEIGHT
        ),

        min_aspect_ratio=state.get(
            "min_aspect_ratio", MIN_ASPECT_RATIO
        ),

        max_aspect_ratio=state.get(
            "max_aspect_ratio", MAX_ASPECT_RATIO
        )
    )

    # ========================================================
    # UPDATE TRACKING FOR ACCEPTED IMAGES
    # ========================================================

    for item in results["accepted_images"]:

        record_image_quality_result(
            state=state,
            processed_path=item["image_path"],
            quality_result=item,
            accepted=True,
            copied_path=item["copied_to"]
        )

    # ========================================================
    # UPDATE TRACKING FOR REJECTED IMAGES
    # ========================================================

    for item in results["rejected_images"]:

        record_image_quality_result(
            state=state,
            processed_path=item["image_path"],
            quality_result=item,
            accepted=False,
            copied_path=item["copied_to"]
        )

    # ========================================================
    # UPDATE TRACKING FOR FAILED IMAGES
    # ========================================================

    for item in results["failed_images"]:

        record_image_quality_failure(
            state,
            item
        )

    # ========================================================
    # COLLECT ERRORS
    # ========================================================

    errors = list(state.get("errors", []))

    for failed_image in results["failed_images"]:

        errors.append(
            f"Image quality check failed for "
            f"{failed_image['image_path']}: "
            f"{failed_image['reason']}"
        )

    # ========================================================
    # RETURN UPDATED STATE
    # ========================================================

    return {
        "image_quality_results": results,

        "quality_accepted_images": [
            item["copied_to"]
            for item in results["accepted_images"]
        ],

        "quality_rejected_images": [
            item["copied_to"]
            for item in results["rejected_images"]
        ],

        "image_quality_status": (
            "completed"
            if results["total_failed"] == 0
            else "completed_with_errors"
        ),

        "image_tracking": state["image_tracking"],

        "processed_image_map": state.get(
            "processed_image_map", []
        ),

        "errors": errors
    }
# ============================================================
# STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    results = process_image_quality(
        input_dir=str(PROCESSED_MUZZLES_DIR),
        accepted_dir=str(QUALITY_ACCEPTED_DIR),
        rejected_dir=str(QUALITY_REJECTED_DIR),
        report_dir=str(QUALITY_REPORTS_DIR),
        min_brightness=MIN_BRIGHTNESS,
        max_brightness=MAX_BRIGHTNESS,
        min_blurness=MIN_BLURNESS,
        min_width=MIN_WIDTH,
        min_height=MIN_HEIGHT,
        min_aspect_ratio=MIN_ASPECT_RATIO,
        max_aspect_ratio=MAX_ASPECT_RATIO,
    )

    print("\n========== IMAGE QUALITY SUMMARY ==========")
    print("Total images:", results["total_images"])
    print("Accepted:", results["total_accepted"])
    print("Rejected:", results["total_rejected"])
    print("Failed:", results["total_failed"])
    print("Report:", results["report_path"])
    print("============================================")