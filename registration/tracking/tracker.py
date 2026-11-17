import json
import uuid
import tempfile
import os

from datetime import datetime
from pathlib import Path


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}


def create_registration_run(reports_dir):
    """Create a unique folder and tracking file for one registration run."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"registration_{timestamp}_{uuid.uuid4().hex[:6]}"

    run_dir = Path(reports_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    tracking_path = run_dir / "image_tracking.json"

    data = {
        "registration_id": run_id,
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "images": {}
    }

    save_tracking(data, tracking_path)

    return run_id, str(run_dir), str(tracking_path), data


def save_tracking(data, tracking_path):
    """
    Atomically save tracking data.

    Call this after making one or more updates with save=False.
    """

    tracking_path = Path(tracking_path)
    tracking_path.parent.mkdir(parents=True, exist_ok=True)

    data["updated_at"] = datetime.now().isoformat()

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=tracking_path.parent,
            suffix=".tmp",
            delete=False
        ) as temp_file:

            json.dump(data, temp_file, indent=4)
            temp_path = temp_file.name

        os.replace(temp_path, tracking_path)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def load_tracking(tracking_path):
    """Load an existing registration tracking file."""

    with open(tracking_path, "r", encoding="utf-8") as file:
        return json.load(file)


def create_image_record(
    original_path,
    cattle_id,
    image_type,
    registration_id
):
    """Create one permanent tracking record for an incoming image."""

    original_path = Path(original_path).resolve()

    image_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{registration_id}:{original_path.as_posix()}"
        )
    )

    return {
        "image_id": image_id,
        "registration_id": registration_id,
        "cattle_id": str(cattle_id),
        "image_type": image_type,
        "original_image": str(original_path),

        "current_status": "processing",

        "artifacts": {
            "processed_muzzle": None,
            "quality_accepted": None,
            "quality_rejected": None,
            "normalized": None,
            "biometric_quality_accepted": None,
            "biometric_quality_rejected": None,
            "registered": None,
            "dataset_merged": None
            
        },

        "stages": {
            "muzzle_cropping": {
                "status": "pending",
                "output": None,
                "reason": None
            },
            "image_quality": {
                "status": "pending",
                "metrics": {},
                "rejection_reasons": []
            },
            "biometric_quality": {
                "status": "not_started",
                "metrics": {},
                "rejection_reasons": []
            },
            "normalization": {
                "status": "not_started",
                "output": None,
                "reason": None
            },
            "dataset_merge": {
                "status": "not_started",
                "output": None,
                "reason": None
            }
        }
    }


def register_image(
    data,
    tracking_path,
    original_path,
    cattle_id,
    image_type,
    save=True
):
    """Add an incoming image if it has not already been registered."""

    record = create_image_record(
        original_path=original_path,
        cattle_id=cattle_id,
        image_type=image_type,
        registration_id=data["registration_id"]
    )

    image_id = record["image_id"]

    if image_id not in data["images"]:
        data["images"][image_id] = record

        if save:
            save_tracking(data, tracking_path)

    return image_id


def update_image_stage(
    data,
    tracking_path,
    image_id,
    stage_name,
    status,
    details=None,
    current_status=None,
    save=True
):
    """Update one stage of an existing image record."""

    if image_id not in data["images"]:
        raise KeyError(f"Unknown image_id: {image_id}")

    record = data["images"][image_id]

    if stage_name not in record["stages"]:
        raise KeyError(f"Unknown stage: {stage_name}")

    stage = record["stages"][stage_name]

    stage["status"] = status
    stage["updated_at"] = datetime.now().isoformat()

    if details:
        stage.update(details)

    if current_status:
        record["current_status"] = current_status

    elif status == "rejected":
        record["current_status"] = "rejected"

    elif status == "failed":
        record["current_status"] = "failed"

    if save:
        save_tracking(data, tracking_path)

    return record


def update_artifact(
    data,
    tracking_path,
    image_id,
    artifact_name,
    artifact_path,
    save=True
):
    """Store the path of an output generated from an incoming image."""

    if image_id not in data["images"]:
        raise KeyError(f"Unknown image_id: {image_id}")

    record = data["images"][image_id]

    if artifact_name not in record["artifacts"]:
        raise KeyError(f"Unknown artifact: {artifact_name}")

    record["artifacts"][artifact_name] = (
        str(Path(artifact_path).resolve())
        if artifact_path is not None
        else None
    )

    if save:
        save_tracking(data, tracking_path)


def set_image_status(
    data,
    tracking_path,
    image_id,
    status,
    save=True
):
    """Set the overall status of an incoming image."""

    if image_id not in data["images"]:
        raise KeyError(f"Unknown image_id: {image_id}")

    data["images"][image_id]["current_status"] = status

    if save:
        save_tracking(data, tracking_path)


def get_image_id_by_original_path(data, original_path):
    """Find a tracking ID using the original upload path."""

    target = Path(original_path).resolve()

    for image_id, record in data["images"].items():
        if Path(record["original_image"]).resolve() == target:
            return image_id

    return None


def get_image_id_by_artifact_path(data, artifact_path):
    """Find the original image record using any generated artifact path."""

    target = Path(artifact_path).resolve()

    for image_id, record in data["images"].items():

        for path in record.get("artifacts", {}).values():
            if path and Path(path).resolve() == target:
                return image_id

        for stage in record.get("stages", {}).values():
            output = stage.get("output")

            if output and Path(output).resolve() == target:
                return image_id

    return None