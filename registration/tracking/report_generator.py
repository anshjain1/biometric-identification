import json

from pathlib import Path
from datetime import datetime


def generate_registration_report(tracking_path):
    """Generate a detailed registration summary from tracking records."""

    tracking_path = Path(tracking_path)

    if not tracking_path.exists():
        raise FileNotFoundError(
            f"Tracking file not found: {tracking_path}"
        )

    with open(tracking_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    images = data.get("images", {})

    summary = {
        "registration_id": data.get("registration_id"),
        "created_at": data.get("created_at"),
        "generated_at": datetime.now().isoformat(),

        "total_incoming_images": len(images),

        "image_types": {
            "face": 0,
            "muzzle": 0
        },

        "muzzle_cropping": {
            "completed": 0,
            "failed": 0,
            "rejected": 0,
            "pending": 0
        },

        "image_quality": {
            "accepted": 0,
            "rejected": 0,
            "failed": 0,
            "pending": 0
        },

        "biometric_quality": {
            "accepted": 0,
            "rejected": 0,
            "failed": 0,
            "not_started": 0
        },

        "normalization": {
            "completed": 0,
            "failed": 0,
            "not_started": 0
        },

        "dataset_merge": {
            "completed": 0,
            "skipped": 0,
            "failed": 0,
            "not_started": 0
        },

        "final_status": {
            "registered": 0,
            "rejected": 0,
            "failed": 0,
            "processing": 0
        },

        "new_cattle_registered": data.get(
            "dataset_merge_new_cattle_count", 0
        ),

        "new_cattle_ids": data.get(
            "dataset_merge_new_cattle_ids", []
        ),

        "image_details": []
    }
    summary["embedding_training"] = data.get(
        "embedding_training",
        {
            "status": "not_started",
        },
    )

    summary["svm_training"] = data.get(
        "svm_training",
        {
            "status": "not_started",
        },
    )

    for image_id, record in images.items():

        image_type = record.get("image_type")

        if image_type in summary["image_types"]:
            summary["image_types"][image_type] += 1

        stages = record.get("stages", {})

        # ----------------------------------------------------
        # COUNT INDIVIDUAL PIPELINE STAGES
        # ----------------------------------------------------

        for stage_name in (
            "muzzle_cropping",
            "image_quality",
            "biometric_quality",
            "normalization",
            "dataset_merge",
        ):
            stage_data = stages.get(stage_name, {})
            status = stage_data.get("status", "not_started")

            # A skipped stage without a reason means it was never reached.
            if status == "skipped" and not stage_data.get("reason"):
                status = "not_started"

            if status in summary[stage_name]:
                summary[stage_name][status] += 1

        # ----------------------------------------------------
        # DETERMINE FINAL IMAGE STATUS
        # ----------------------------------------------------

        dataset_merge_status = stages.get(
            "dataset_merge", {}
        ).get("status")

        if dataset_merge_status == "completed":

            final_status = "registered"

        elif dataset_merge_status == "skipped":

            final_status = "rejected"

        elif dataset_merge_status == "failed":

            final_status = "failed"

        else:

            current_status = record.get(
                "current_status", "processing"
            )

            if current_status in ("failed",):
                final_status = "failed"

            elif current_status in (
                "rejected",
                "muzzle_cropping_rejected",
                "image_quality_rejected",
                "biometric_quality_rejected"
            ):
                final_status = "rejected"

            else:
                final_status = "processing"

        summary["final_status"][final_status] += 1

        # ----------------------------------------------------
        # COLLECT REJECTION AND FAILURE REASONS
        # ----------------------------------------------------

        reasons = {}

        for stage_name, stage_data in stages.items():

            stage_reasons = stage_data.get(
                "rejection_reasons", []
            )

            reason = stage_data.get("reason")

            if stage_reasons:
                reasons[stage_name] = stage_reasons

            elif reason:
                reasons[stage_name] = reason

        # ----------------------------------------------------
        # IMAGE DETAILS
        # ----------------------------------------------------

        image_details = {
            "image_id": image_id,
            "cattle_id": record.get("cattle_id"),
            "image_type": image_type,
            "original_image": record.get("original_image"),
            "current_status": final_status,

            "stages": {
                stage_name: {
                    "status": stage_data.get(
                        "status", "not_started"
                    ),
                    "output": stage_data.get("output"),
                    "reason": stage_data.get("reason"),
                    "rejection_reasons": stage_data.get(
                        "rejection_reasons", []
                    ),
                    "metrics": stage_data.get("metrics", {})
                }
                for stage_name, stage_data in stages.items()
            },

            "artifacts": record.get("artifacts", {}),
            "reasons": reasons
        }

        summary["image_details"].append(image_details)

        

    # --------------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------------

    summary_path = tracking_path.parent / "summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== REGISTRATION REPORT ==========")

    print("Incoming images:", summary["total_incoming_images"])
    print("Registered:", summary["final_status"]["registered"])
    print("Rejected:", summary["final_status"]["rejected"])
    print("Failed:", summary["final_status"]["failed"])
    print("Processing:", summary["final_status"]["processing"])

    print(
        "New cattle registered:",
        summary["new_cattle_registered"]
    )

    print("Summary saved to:", summary_path)

    return summary


def generate_reports_from_state(state):
    """Generate the final registration report from LangGraph state."""

    tracking_path = state.get("tracking_report_path")

    if not tracking_path:
        raise ValueError(
            "tracking_report_path is missing from state."
        )

    return generate_registration_report(tracking_path)