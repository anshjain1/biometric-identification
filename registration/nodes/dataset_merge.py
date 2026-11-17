import shutil
from pathlib import Path

from registration.config import (
    DATASET_DIR,
    BIOMETRIC_QUALITY_ACCEPTED_DIR,
    DATASET_TRAIN_RATIO,
    DATASET_VAL_RATIO,
)

from registration.tracking.tracker import (
    update_image_stage,
    update_artifact,
    get_image_id_by_artifact_path,
    save_tracking,
)


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}

# Minimum total images required for cattle registration.
MIN_IMAGES_PER_CATTLE = 5


# ============================================================
# DATASET HELPERS
# ============================================================

def count_images(directory):
    """Count supported images recursively in a directory."""

    directory = Path(directory)

    if not directory.exists():
        return 0

    return sum(
        1
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def get_existing_cattle_ids(train_dir, val_dir):
    """
    Return cattle IDs that have at least one image
    in the existing train or validation dataset.
    """

    cattle_ids = set()

    for split_dir in (train_dir, val_dir):

        if not split_dir.exists():
            continue

        for path in split_dir.iterdir():

            if path.is_dir() and count_images(path) > 0:
                cattle_ids.add(path.name)

    return cattle_ids


def get_incoming_cattle_counts(accepted_images, accepted_dir):
    """Count incoming accepted images for each cattle ID."""

    incoming_counts = {}

    accepted_dir = Path(accepted_dir).resolve()

    for image_path in accepted_images:

        image_path = Path(image_path)

        if not image_path.exists():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:

            relative_path = (
                image_path.resolve().relative_to(accepted_dir)
            )

            if len(relative_path.parts) < 2:
                continue

            cattle_id = relative_path.parts[0]

            incoming_counts[cattle_id] = (
                incoming_counts.get(cattle_id, 0) + 1
            )

        except ValueError:
            continue

    return incoming_counts


def choose_dataset_split(
    train_count,
    val_count,
    train_ratio=14,
    val_ratio=3
):
    """
    Ensure at least 3 training and 2 validation images,
    then balance toward the configured ratio.
    """

    # Ensure minimum training images.
    if train_count < 3:
        return "train"

    # Ensure minimum validation images.
    if val_count < 2:
        return "val"

    total_count = train_count + val_count

    target_train_ratio = (
        train_ratio / (train_ratio + val_ratio)
    )

    train_error = abs(
        ((train_count + 1) / (total_count + 1))
        - target_train_ratio
    )

    val_error = abs(
        (train_count / (total_count + 1))
        - target_train_ratio
    )

    return "train" if train_error <= val_error else "val"


def get_unique_destination(destination):
    """Avoid overwriting an existing dataset image."""

    destination = Path(destination)

    if not destination.exists():
        return destination

    stem = destination.stem
    suffix = destination.suffix
    parent = destination.parent

    counter = 1

    while True:

        new_destination = (
            parent / f"{stem}_copy{counter}{suffix}"
        )

        if not new_destination.exists():
            return new_destination

        counter += 1


# ============================================================
# TRACKING
# ============================================================

def record_dataset_merge_result(
    tracking_data,
    tracking_path,
    image_id,
    status,
    details,
    output_path=None,
):
    """Update dataset merge tracking for one image."""

    if status == "completed":
        current_status = "dataset_merged"

    elif status == "skipped":
        current_status = "dataset_merge_skipped"

    else:
        current_status = "failed"

    update_image_stage(
        tracking_data,
        tracking_path,
        image_id,
        stage_name="dataset_merge",
        status=status,
        details=details,
        current_status=current_status,
        save=False,
    )

    if output_path is not None:

        update_artifact(
            tracking_data,
            tracking_path,
            image_id,
            "dataset_merged",
            output_path,
            save=False,
        )


# ============================================================
# MAIN DATASET MERGE NODE
# ============================================================

def dataset_merge_node(state):

    print("\n========== DATASET MERGE ==========")

    accepted_images = state.get(
        "biometric_quality_accepted_images", []
    )

    accepted_dir = Path(
        state.get(
            "biometric_quality_accepted_dir",
            BIOMETRIC_QUALITY_ACCEPTED_DIR
        )
    )

    dataset_dir = Path(
        state.get("dataset_dir", DATASET_DIR)
    )

    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"

    train_ratio = state.get(
        "dataset_train_ratio",
        DATASET_TRAIN_RATIO
    )

    val_ratio = state.get(
        "dataset_val_ratio",
        DATASET_VAL_RATIO
    )

    tracking_data = state.get("image_tracking", {})
    tracking_path = state.get("tracking_report_path")

    results = {}
    added_images = []
    skipped_images = []
    errors = list(state.get("errors", []))

    new_cattle_ids = set()

    # --------------------------------------------------------
    # VALIDATE INPUTS
    # --------------------------------------------------------

    if not accepted_dir.exists():

        error_message = (
            f"Biometric accepted directory does not exist: "
            f"{accepted_dir}"
        )

        errors.append(error_message)

        return {
            "dataset_merge_results": results,
            "dataset_merge_added_images": added_images,
            "dataset_merge_skipped_images": skipped_images,
            "dataset_merge_new_cattle_ids": [],
            "dataset_merge_new_cattle_count": 0,
            "dataset_merge_status": "failed",
            "errors": errors,
        }

    # Create train and validation directories if necessary.
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    if train_ratio <= 0 or val_ratio <= 0:

        error_message = (
            "Train and validation ratios must be positive."
        )

        errors.append(error_message)

        return {
            "dataset_merge_results": results,
            "dataset_merge_added_images": added_images,
            "dataset_merge_skipped_images": skipped_images,
            "dataset_merge_new_cattle_ids": [],
            "dataset_merge_new_cattle_count": 0,
            "dataset_merge_status": "failed",
            "errors": errors,
        }

    # --------------------------------------------------------
    # FIND EXISTING CATTLE IDS
    # --------------------------------------------------------

    existing_cattle_ids = get_existing_cattle_ids(
        train_dir,
        val_dir
    )

    print(
        "\nExisting cattle IDs:",
        sorted(existing_cattle_ids)
    )

    # Initialize image counts for existing cattle.
    cattle_counts = {}

    for cattle_id in existing_cattle_ids:

        cattle_counts[cattle_id] = {
            "train": count_images(train_dir / cattle_id),
            "val": count_images(val_dir / cattle_id),
        }

    # --------------------------------------------------------
    # CHECK MINIMUM IMAGE REQUIREMENT
    # --------------------------------------------------------

    incoming_counts = get_incoming_cattle_counts(
        accepted_images,
        accepted_dir
    )

    insufficient_cattle = {}

    for cattle_id, incoming_count in incoming_counts.items():

        existing_counts = cattle_counts.get(
            cattle_id,
            {"train": 0, "val": 0}
        )

        existing_count = (
            existing_counts["train"]
            + existing_counts["val"]
        )

        total_count = existing_count + incoming_count

        if total_count < MIN_IMAGES_PER_CATTLE:

            insufficient_cattle[cattle_id] = {
                "existing_images": existing_count,
                "incoming_images": incoming_count,
                "total_images": total_count,
                "required_images": MIN_IMAGES_PER_CATTLE,
            }

    print("\n========== REGISTRATION ELIGIBILITY ==========")

    for cattle_id, details in sorted(
        insufficient_cattle.items()
    ):

        print(
            f"SKIPPED CATTLE {cattle_id}: "
            f"Existing={details['existing_images']}, "
            f"Incoming={details['incoming_images']}, "
            f"Total={details['total_images']}, "
            f"Required={MIN_IMAGES_PER_CATTLE}"
        )

    eligible_cattle_ids = (
        set(incoming_counts.keys())
        - set(insufficient_cattle.keys())
    )

    print(
        "\nEligible cattle IDs:",
        sorted(eligible_cattle_ids)
    )

    # --------------------------------------------------------
    # PROCESS BIOMETRICALLY ACCEPTED IMAGES
    # --------------------------------------------------------

    for image_path in accepted_images:

        image_path = Path(image_path)

        image_id = get_image_id_by_artifact_path(
            tracking_data,
            image_path
        )

        try:

            # Validate image existence.
            if not image_path.exists():

                raise FileNotFoundError(
                    f"Accepted image not found: {image_path}"
                )

            # Identify cattle ID from source folder.
            try:

                relative_path = (
                    image_path.resolve()
                    .relative_to(accepted_dir.resolve())
                )

            except ValueError:

                raise ValueError(
                    f"Image is outside accepted directory: "
                    f"{image_path}"
                )

            if len(relative_path.parts) < 2:

                raise ValueError(
                    "Image must be inside a cattle ID folder."
                )

            cattle_id = relative_path.parts[0]

            # Validate image extension.
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:

                raise ValueError(
                    f"Unsupported image format: "
                    f"{image_path.suffix}"
                )

            # Validate tracking record.
            if image_id is None:

                raise ValueError(
                    f"No tracking record found for {image_path}"
                )

            # ------------------------------------------------
            # SKIP INELIGIBLE CATTLE IDS
            # ------------------------------------------------

            if cattle_id in insufficient_cattle:

                details = {
                    "cattle_id": cattle_id,
                    "reason": "insufficient_images",
                    **insufficient_cattle[cattle_id],
                }

                skipped_images.append({
                    "image": str(image_path.resolve()),
                    **details,
                })

                record_dataset_merge_result(
                    tracking_data,
                    tracking_path,
                    image_id,
                    status="skipped",
                    details=details,
                )

                results[str(image_path)] = {
                    "status": "skipped",
                    **details,
                }

                print(
                    f"SKIPPED: {image_path.name} | "
                    f"Cattle {cattle_id} has insufficient images"
                )

                continue

            # ------------------------------------------------
            # HANDLE ELIGIBLE CATTLE IDS
            # ------------------------------------------------

            is_new_cattle = (
                cattle_id not in existing_cattle_ids
            )

            if cattle_id not in cattle_counts:

                cattle_counts[cattle_id] = {
                    "train": 0,
                    "val": 0,
                }

            counts = cattle_counts[cattle_id]

            train_count = counts["train"]
            val_count = counts["val"]

            # ------------------------------------------------
            # SELECT TRAIN OR VALIDATION
            # ------------------------------------------------

            selected_split = choose_dataset_split(
                train_count,
                val_count,
                train_ratio,
                val_ratio,
            )

            if selected_split == "train":

                destination_dir = train_dir / cattle_id

            else:

                destination_dir = val_dir / cattle_id

            destination_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # ------------------------------------------------
            # COPY IMAGE
            # ------------------------------------------------

            destination_path = (
                destination_dir / image_path.name
            )

            destination_path = get_unique_destination(
                destination_path
            )

            shutil.copy2(
                image_path,
                destination_path
            )

            # ------------------------------------------------
            # UPDATE COUNTS
            # ------------------------------------------------

            counts[selected_split] += 1

            added_images.append(
                str(destination_path.resolve())
            )

            # Count a new cattle ID only after its first
            # successful image copy.
            if is_new_cattle:

                new_cattle_ids.add(cattle_id)
                existing_cattle_ids.add(cattle_id)

            # ------------------------------------------------
            # UPDATE TRACKING
            # ------------------------------------------------

            details = {
                "input": str(image_path.resolve()),
                "output": str(destination_path.resolve()),
                "cattle_id": cattle_id,
                "selected_split": selected_split,
                "train_count_after_merge": counts["train"],
                "val_count_after_merge": counts["val"],
                "total_count_after_merge": (
                    counts["train"] + counts["val"]
                ),
                "train_ratio": train_ratio,
                "val_ratio": val_ratio,
                "new_cattle_id": is_new_cattle,
            }

            record_dataset_merge_result(
                tracking_data,
                tracking_path,
                image_id,
                status="completed",
                details=details,
                output_path=destination_path,
            )

            results[str(image_path)] = {
                "status": "completed",
                **details,
            }

            print(
                f"ADDED: {image_path.name} -> "
                f"{selected_split}/{cattle_id}"
            )

        except Exception as exc:

            error_message = (
                f"Dataset merge failed for "
                f"{image_path}: {exc}"
            )

            errors.append(error_message)

            print(error_message)

            if image_id is not None:

                record_dataset_merge_result(
                    tracking_data,
                    tracking_path,
                    image_id,
                    status="failed",
                    details={
                        "input": str(image_path),
                        "reason": str(exc),
                    },
                )

    # --------------------------------------------------------
    # SAVE TRACKING
    # --------------------------------------------------------

    if tracking_path:

        tracking_data["dataset_merge_new_cattle_ids"] = (
            sorted(new_cattle_ids)
        )

        tracking_data["dataset_merge_new_cattle_count"] = (
            len(new_cattle_ids)
        )

        save_tracking(
            tracking_data,
            tracking_path
        )

    # --------------------------------------------------------
    # PRINT FINAL DATASET COUNTS
    # --------------------------------------------------------

    print("\n========== DATASET COUNTS AFTER MERGE ==========")

    for cattle_id, counts in sorted(cattle_counts.items()):

        total = counts["train"] + counts["val"]

        print(
            f"Cattle {cattle_id}: "
            f"Train={counts['train']}, "
            f"Val={counts['val']}, "
            f"Total={total}"
        )

    # --------------------------------------------------------
    # NODE STATUS
    # --------------------------------------------------------

    if errors:
        node_status = "completed_with_errors"

    elif skipped_images:
        node_status = "completed_with_skips"

    else:
        node_status = "completed"

    print("\n========== DATASET MERGE SUMMARY ==========")

    print("Added images:", len(added_images))
    print("Skipped images:", len(skipped_images))
    print("New cattle registered:", len(new_cattle_ids))
    print("New cattle IDs:", sorted(new_cattle_ids))
    print("Errors:", len(errors))

    print("Dataset merge status:", node_status)

    return {
        "dataset_merge_results": results,
        "dataset_merge_added_images": added_images,
        "dataset_merge_skipped_images": skipped_images,
        "dataset_merge_new_cattle_ids": sorted(new_cattle_ids),
        "dataset_merge_new_cattle_count": len(new_cattle_ids),
        "dataset_merge_status": node_status,
        "errors": errors,
    }