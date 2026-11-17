import shutil
import uuid

import cv2

from pathlib import Path
from ultralytics import YOLO

from verification.config import (
    MUZZLE_MODEL_PATH,
    MUZZLE_CONFIDENCE_THRESHOLD,
    YOLO_CONFIDENCE,
    VERIFICATION_TEMP_DIR,
)


def muzzle_preprocessing_node(state):

    errors = list(state.get("errors", []))

    input_image_path = Path(state["input_image_path"])
    input_type = state["input_type"]

    # --------------------------------------------------------
    # Create a unique temporary directory for this query
    # --------------------------------------------------------

    temp_dir = state.get("verification_temp_dir")

    if temp_dir:
        temp_dir = Path(temp_dir)
    else:
        temp_dir = (
            VERIFICATION_TEMP_DIR / f"query_{uuid.uuid4().hex[:12]}"
        )

    temp_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # CASE 1: Input is already a muzzle image
    # --------------------------------------------------------

    if input_type == "muzzle":

        output_path = (
            temp_dir / f"muzzle{input_image_path.suffix.lower()}"
        )

        try:

            shutil.copy2(
                input_image_path,
                output_path,
            )

            return {
                "verification_temp_dir": str(temp_dir),
                "cropped_muzzle_path": str(output_path),
                "muzzle_preprocessing_status": "completed",
                "muzzle_preprocessing_result": {
                    "input_type": "muzzle",
                    "method": "direct_image",
                    "output_path": str(output_path),
                },
                "errors": errors,
            }

        except Exception as exc:

            errors.append(
                f"Failed to copy muzzle image: {exc}"
            )

            return {
                "muzzle_preprocessing_status": "failed",
                "verification_status": "failed",
                "errors": errors,
            }

    # --------------------------------------------------------
    # CASE 2: Input is a face image
    # Detect and crop muzzle using YOLO
    # --------------------------------------------------------

    if input_type == "face":

        try:

            image = cv2.imread(str(input_image_path))

            if image is None:

                raise ValueError(
                    f"Could not read input image: {input_image_path}"
                )

            image_height, image_width = image.shape[:2]

            model = YOLO(str(MUZZLE_MODEL_PATH))

            results = model.predict(
                source=str(input_image_path),
                conf=YOLO_CONFIDENCE,
                verbose=False,
            )

            if not results or results[0].boxes is None:

                raise ValueError(
                    "YOLO did not detect any muzzle."
                )

            boxes = results[0].boxes

            if len(boxes) == 0:

                raise ValueError(
                    "No muzzle detection found."
                )

            # ------------------------------------------------
            # Select the detection with highest confidence
            # ------------------------------------------------

            confidences = boxes.conf.cpu().numpy()

            best_index = int(confidences.argmax())

            best_confidence = float(
                confidences[best_index]
            )

            if best_confidence < MUZZLE_CONFIDENCE_THRESHOLD:

                raise ValueError(
                    f"Muzzle confidence too low: "
                    f"{best_confidence:.4f}"
                )

            coordinates = (
                boxes.xyxy[best_index]
                .cpu()
                .numpy()
            )

            x1, y1, x2, y2 = map(
                int,
                coordinates,
            )

            # ------------------------------------------------
            # Clamp coordinates to image boundaries
            # ------------------------------------------------

            x1 = max(0, min(x1, image_width))
            y1 = max(0, min(y1, image_height))

            x2 = max(0, min(x2, image_width))
            y2 = max(0, min(y2, image_height))

            if x2 <= x1 or y2 <= y1:

                raise ValueError(
                    "YOLO produced an invalid bounding box."
                )

            # ------------------------------------------------
            # Crop muzzle
            # ------------------------------------------------

            muzzle_crop = image[y1:y2, x1:x2]

            if muzzle_crop.size == 0:

                raise ValueError(
                    "Extracted muzzle crop is empty."
                )

            output_path = temp_dir / "muzzle.jpg"

            success = cv2.imwrite(
                str(output_path),
                muzzle_crop,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    95,
                ],
            )

            if not success:

                raise RuntimeError(
                    "Failed to save cropped muzzle image."
                )

            return {
                "verification_temp_dir": str(temp_dir),
                "cropped_muzzle_path": str(output_path),
                "muzzle_preprocessing_status": "completed",

                "muzzle_preprocessing_result": {
                    "input_type": "face",
                    "method": "yolo_detection",
                    "confidence": best_confidence,
                    "bounding_box": [
                        x1,
                        y1,
                        x2,
                        y2,
                    ],
                    "output_path": str(output_path),
                },

                "errors": errors,
            }

        except Exception as exc:

            errors.append(
                f"Muzzle preprocessing failed: {exc}"
            )

            return {
                "muzzle_preprocessing_status": "failed",
                "verification_status": "failed",
                "errors": errors,
            }

    # --------------------------------------------------------
    # Unexpected input type
    # --------------------------------------------------------

    errors.append(
        f"Unsupported input type: {input_type}"
    )

    return {
        "muzzle_preprocessing_status": "failed",
        "verification_status": "failed",
        "errors": errors,
    }