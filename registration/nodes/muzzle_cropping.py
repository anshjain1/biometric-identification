from pathlib import Path
import logging
import shutil

import cv2
from ultralytics import YOLO


logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}
from registration.tracking.tracker import (
    update_image_stage,
    update_artifact,
    save_tracking
)


def record_muzzle_result(
    state,
    image_id,
    output_path,
    image_type,
    status="completed",
    reason=None
):
    tracking_path = state["tracking_report_path"]
    tracking_data = state["image_tracking"]

    original_record = next(
        (
            item
            for item in state.get("incoming_image_records", [])
            if item["image_id"] == image_id
        ),
        None
    )

    resolved_output = (
        Path(output_path).resolve()
        if output_path else None
    )

    details = {
        "output": str(resolved_output) if resolved_output else None,
        "reason": reason,
        "input_type": image_type
    }

    update_image_stage(
        data=tracking_data,
        tracking_path=tracking_path,
        image_id=image_id,
        stage_name="muzzle_cropping",
        status=status,
        details=details,
        save=False
    )

    # If muzzle cropping rejects an image,
    # skip all subsequent pipeline stages.

    if status == "rejected":

        for stage_name in [
            "image_quality",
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


    if resolved_output and status == "completed":

        update_artifact(
            data=tracking_data,
            tracking_path=tracking_path,
            image_id=image_id,
            artifact_name="processed_muzzle",
            artifact_path=resolved_output,
            save=False
        )

        if original_record:

            mapping = {
                "image_id": image_id,
                "cattle_id": original_record["cattle_id"],
                "image_type": image_type,
                "original_path": original_record.get(
                    "original_path",
                    original_record.get("original_image")
                ),
                "processed_path": str(resolved_output)
            }

            mappings = state.setdefault("processed_image_map", [])

            if not any(
                item["image_id"] == image_id
                and Path(item["processed_path"]).resolve() == resolved_output
                for item in mappings
            ):
                mappings.append(mapping)


# ============================================================
# MODEL LOADER
# ============================================================

def load_muzzle_model(model_path: str):

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Muzzle detection model not found: {model_path}"
        )

    model = YOLO(str(model_path))

    logger.info("Muzzle detection model loaded.")

    return model


# ============================================================
# UNIQUE OUTPUT PATH
# ============================================================

def get_unique_path(output_path: Path) -> Path:

    if not output_path.exists():
        return output_path

    counter = 1

    while True:

        candidate = output_path.with_name(
            f"{output_path.stem}_{counter}{output_path.suffix}"
        )

        if not candidate.exists():
            return candidate

        counter += 1


# ============================================================
# PROCESS FACE IMAGES
# ============================================================

def process_face_images(
    face_dir: Path,
    model,
    processed_dir: Path,
    detection_dir: Path,
    confidence_threshold: float,
    yolo_confidence: float,
):

    results = {
        "total": 0,
        "accepted": [],
        "rejected": [],
        "failed": [],
    }

    cattle_folders = sorted(
        p for p in face_dir.iterdir()
        if p.is_dir()
    )

    for cattle_folder in cattle_folders:

        cattle_id = cattle_folder.name

        images = sorted(
            p for p in cattle_folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in images:

            results["total"] += 1

            try:

                image = cv2.imread(str(image_path))

                if image is None:
                    raise ValueError("Unable to read image.")

                height, width = image.shape[:2]

                predictions = model.predict(
                    source=image,
                    conf=yolo_confidence,
                    verbose=False,
                )

                if not predictions:
                    raise ValueError("No prediction returned.")

                prediction = predictions[0]

                if (
                    prediction.boxes is None
                    or len(prediction.boxes) == 0
                ):

                    results["rejected"].append({
                        "cattle_id": cattle_id,
                        "image_path": str(image_path),
                        "reason": "No muzzle detected",
                    })

                    continue

                boxes = prediction.boxes

                best_index = int(
                    boxes.conf.argmax().item()
                )

                box = boxes[best_index]

                confidence = float(box.conf.item())

                class_id = int(box.cls.item())

                class_name = model.names[class_id]

                if confidence <= confidence_threshold:

                    results["rejected"].append({
                        "cattle_id": cattle_id,
                        "image_path": str(image_path),
                        "confidence": confidence,
                        "reason": "Confidence below threshold",
                    })

                    continue

                x1, y1, x2, y2 = (
                    box.xyxy[0]
                    .cpu()
                    .numpy()
                    .astype(int)
                )

                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))

                if x2 <= x1 or y2 <= y1:
                    raise ValueError("Invalid bounding box.")

                muzzle_crop = image[y1:y2, x1:x2]

                if muzzle_crop.size == 0:
                    raise ValueError("Empty muzzle crop.")

                relative_path = image_path.relative_to(
                    cattle_folder
                )

                output_subdir = relative_path.parent

                crop_folder = (
                    processed_dir / cattle_id / output_subdir
                )

                detection_folder = (
                    detection_dir / cattle_id / output_subdir
                )

                crop_folder.mkdir(
                    parents=True,
                    exist_ok=True
                )

                detection_folder.mkdir(
                    parents=True,
                    exist_ok=True
                )

                crop_path = get_unique_path(
                    crop_folder / f"{image_path.stem}_muzzle.jpg"
                )

                detection_path = get_unique_path(
                    detection_folder / f"{image_path.stem}_detection.jpg"
                )

                if not cv2.imwrite(
                    str(crop_path),
                    muzzle_crop
                ):
                    raise IOError("Failed to save muzzle crop.")

                annotated = image.copy()

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    3,
                )

                cv2.putText(
                    annotated,
                    f"{class_name} {confidence:.2f}",
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                if not cv2.imwrite(
                    str(detection_path),
                    annotated
                ):

                    crop_path.unlink(missing_ok=True)

                    raise IOError(
                        "Failed to save detection preview."
                    )

                results["accepted"].append({
                    "cattle_id": cattle_id,
                    "original_image": str(image_path),
                    "processed_image": str(crop_path),
                    "detection_image": str(detection_path),
                    "source_type": "face",
                    "confidence": confidence,
                    "class_name": class_name,
                    "bounding_box": [x1, y1, x2, y2],
                })

                logger.info(
                    "Face image cropped: %s",
                    image_path.name
                )

            except Exception as error:

                logger.exception(
                    "Face image processing failed: %s",
                    image_path
                )

                results["failed"].append({
                    "cattle_id": cattle_id,
                    "image_path": str(image_path),
                    "reason": str(error),
                })

    return results


# ============================================================
# PROCESS DIRECT MUZZLE IMAGES
# ============================================================

def process_direct_muzzles(
    muzzle_dir: Path,
    processed_dir: Path,
):

    results = {
        "total": 0,
        "accepted": [],
        "failed": [],
    }

    cattle_folders = sorted(
        p for p in muzzle_dir.iterdir()
        if p.is_dir()
    )

    for cattle_folder in cattle_folders:

        cattle_id = cattle_folder.name

        images = sorted(
            p for p in cattle_folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in images:

            results["total"] += 1

            try:

                relative_path = image_path.relative_to(
                    cattle_folder
                )

                output_folder = (
                    processed_dir / cattle_id / relative_path.parent
                )

                output_folder.mkdir(
                    parents=True,
                    exist_ok=True
                )

                output_path = get_unique_path(
                    output_folder / image_path.name
                )

                # Preserve original file without recompression
                shutil.copy2(
                    image_path,
                    output_path
                )

                results["accepted"].append({
                    "cattle_id": cattle_id,
                    "original_image": str(image_path),
                    "processed_image": str(output_path),
                    "source_type": "muzzle",
                })

                logger.info(
                    "Direct muzzle copied: %s",
                    image_path.name
                )

            except Exception as error:

                logger.exception(
                    "Muzzle image copy failed: %s",
                    image_path
                )

                results["failed"].append({
                    "cattle_id": cattle_id,
                    "image_path": str(image_path),
                    "reason": str(error),
                })

    return results


# ============================================================
# MAIN PROCESSING FUNCTION
# ============================================================

def process_muzzle_cropping(
    face_dir: str,
    muzzle_dir: str,
    model_path: str,
    processed_dir: str,
    detection_dir: str,
    confidence_threshold: float = 0.5,
    yolo_confidence: float = 0.001,
):

    face_dir = Path(face_dir)
    muzzle_dir = Path(muzzle_dir)
    processed_dir = Path(processed_dir)
    detection_dir = Path(detection_dir)

    if not face_dir.is_dir():
        raise FileNotFoundError(
            f"Face input directory not found: {face_dir}"
        )

    if not muzzle_dir.is_dir():
        raise FileNotFoundError(
            f"Muzzle input directory not found: {muzzle_dir}"
        )

    if not 0 <= confidence_threshold <= 1:
        raise ValueError("Invalid confidence threshold.")

    if not 0 <= yolo_confidence <= 1:
        raise ValueError("Invalid YOLO confidence.")

    processed_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    detection_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load model only for face images
    model = load_muzzle_model(model_path)

    # Branch 1: Detect and crop face images
    face_results = process_face_images(
        face_dir=face_dir,
        model=model,
        processed_dir=processed_dir,
        detection_dir=detection_dir,
        confidence_threshold=confidence_threshold,
        yolo_confidence=yolo_confidence,
    )

    # Branch 2: Copy existing muzzle images
    muzzle_results = process_direct_muzzles(
        muzzle_dir=muzzle_dir,
        processed_dir=processed_dir,
    )

    processed_images = (
        face_results["accepted"]
        + muzzle_results["accepted"]
    )

    all_failed = (
        face_results["failed"]
        + muzzle_results["failed"]
    )

    results = {
        "total_images": (
            face_results["total"]
            + muzzle_results["total"]
        ),

        "total_accepted": len(processed_images),

        "total_rejected": len(face_results["rejected"]),

        "total_failed": len(all_failed),

        "accepted_images": processed_images,

        "rejected_images": face_results["rejected"],

        "failed_images": all_failed,

        "face_results": face_results,

        "muzzle_results": muzzle_results,

        "processed_images": [
            item["processed_image"]
            for item in processed_images
        ],
    }

    logger.info(
        "Processing completed | Total: %d | Accepted: %d | "
        "Rejected: %d | Failed: %d",
        results["total_images"],
        results["total_accepted"],
        results["total_rejected"],
        results["total_failed"],
    )

    return results


# ============================================================
# LANGGRAPH NODE
# ============================================================

def muzzle_cropping_node(state: dict) -> dict:

    results = process_muzzle_cropping(
        face_dir=state["face_uploads_dir"],
        muzzle_dir=state["muzzle_uploads_dir"],
        model_path=state["muzzle_model_path"],
        processed_dir=state["processed_muzzles_dir"],
        detection_dir=state["muzzle_detections_dir"],
        confidence_threshold=state.get(
            "muzzle_confidence_threshold", 0.5
        ),
        yolo_confidence=state.get(
            "yolo_confidence", 0.001
        ),
    )

    # ------------------------------------------------
    # UPDATE TRACKING FOR SUCCESSFULLY PROCESSED IMAGES
    # ------------------------------------------------

    for item in results["accepted_images"]:

        original_path = Path(item["original_image"]).resolve()

        record = next(
            (
                r for r in state.get("incoming_image_records", [])
                if Path(
                    r.get("original_path", r.get("original_image"))
                ).resolve() == original_path
            ),
            None
        )

        if record:
            record_muzzle_result(
                state=state,
                image_id=record["image_id"],
                output_path=item["processed_image"],
                image_type=item["source_type"],
                status="completed"
            )

    # ------------------------------------------------
    # UPDATE TRACKING FOR REJECTED FACE IMAGES
    # ------------------------------------------------

    for item in results["rejected_images"]:

        original_path = Path(item["image_path"]).resolve()

        record = next(
            (
                r for r in state.get("incoming_image_records", [])
                if Path(
                    r.get("original_path", r.get("original_image"))
                ).resolve() == original_path
            ),
            None
        )

        if record:
            record_muzzle_result(
                state=state,
                image_id=record["image_id"],
                output_path=None,
                image_type="face",
                status="rejected",
                reason=item["reason"]
            )

    # ------------------------------------------------
    # UPDATE TRACKING FOR FAILED IMAGES
    # ------------------------------------------------

    # ------------------------------------------------
    # UPDATE TRACKING FOR FAILED IMAGES
    # ------------------------------------------------

    for item in results["failed_images"]:

        original_path = Path(item["image_path"]).resolve()

        record = next(
            (
                r for r in state.get("incoming_image_records", [])
                if Path(
                    r.get("original_path", r.get("original_image"))
                ).resolve() == original_path
            ),
            None
        )

        if record:
            record_muzzle_result(
                state=state,
                image_id=record["image_id"],
                output_path=None,
                image_type=record["image_type"],
                status="failed",
                reason=item["reason"]
            )
    # Save all muzzle tracking updates together
    save_tracking(
        state["image_tracking"],
        state["tracking_report_path"]
    )

    errors = list(state.get("errors", []))
    errors.extend(results["failed_images"])

    status = (
        "completed"
        if results["total_failed"] == 0
        else "completed_with_errors"
    )
    
    return {
        "muzzle_cropping_results": results,
        "processed_images": results["processed_images"],
        "processed_image_map": state.get("processed_image_map", []),
        "image_tracking": state["image_tracking"],
        "muzzle_cropping_status": status,
        "errors": errors
    }

# ============================================================
# STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    from registration.config import (
        FACE_UPLOADS_DIR,
        MUZZLE_UPLOADS_DIR,
        MUZZLE_MODEL_PATH,
        PROCESSED_MUZZLES_DIR,
        MUZZLE_DETECTIONS_DIR,
        MUZZLE_CONFIDENCE_THRESHOLD,
        YOLO_CONFIDENCE,
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    results = process_muzzle_cropping(
        face_dir=str(FACE_UPLOADS_DIR),
        muzzle_dir=str(MUZZLE_UPLOADS_DIR),
        model_path=str(MUZZLE_MODEL_PATH),
        processed_dir=str(PROCESSED_MUZZLES_DIR),
        detection_dir=str(MUZZLE_DETECTIONS_DIR),
        confidence_threshold=MUZZLE_CONFIDENCE_THRESHOLD,
        yolo_confidence=YOLO_CONFIDENCE,
    )

    print("\n========== MUZZLE PROCESSING SUMMARY ==========")

    print("Total images:", results["total_images"])
    print("Accepted:", results["total_accepted"])
    print("Rejected:", results["total_rejected"])
    print("Failed:", results["total_failed"])

    print("Face images processed:",
          results["face_results"]["total"])

    print("Direct muzzle images copied:",
          results["muzzle_results"]["total"])

    print("Output directory:", PROCESSED_MUZZLES_DIR)