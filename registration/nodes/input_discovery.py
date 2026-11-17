from pathlib import Path

from registration.config import (
    FACE_UPLOADS_DIR,
    MUZZLE_UPLOADS_DIR,
    REGISTRATION_REPORTS_DIR,
    SUPPORTED_IMAGE_EXTENSIONS
)

from registration.tracking.tracker import (
    create_registration_run,
    register_image,
    save_tracking
)



def discover_images(directory, image_type):
    """Discover incoming images organized by cattle ID."""

    directory = Path(directory)
    discovered = []

    if not directory.exists():
        return discovered

    for cattle_dir in sorted(directory.iterdir()):

        if not cattle_dir.is_dir():
            continue

        cattle_id = cattle_dir.name

        for image_path in sorted(cattle_dir.rglob("*")):

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue

            discovered.append({
                "original_path": str(image_path.resolve()),
                "cattle_id": cattle_id,
                "image_type": image_type
            })

    return discovered


def input_discovery_node(state):
    """Initialize a registration run and track every incoming image."""

    errors = list(state.get("errors", []))

    face_dir = state.get(
        "face_uploads_dir",
        str(FACE_UPLOADS_DIR)
    )

    muzzle_dir = state.get(
        "muzzle_uploads_dir",
        str(MUZZLE_UPLOADS_DIR)
    )

    reports_dir = state.get(
        "registration_reports_dir",
        str(REGISTRATION_REPORTS_DIR)
    )

    try:

        # Create a new registration run.
        registration_id, run_dir, tracking_path, tracking_data = (
            create_registration_run(reports_dir)
        )

        # Discover face and muzzle uploads.
        incoming_images = []

        incoming_images.extend(
            discover_images(face_dir, "face")
        )

        incoming_images.extend(
            discover_images(muzzle_dir, "muzzle")
        )

        # Create one permanent record for each incoming image.
                # Create tracking records in memory.
        for image in incoming_images:

            image_id = register_image(
                data=tracking_data,
                tracking_path=tracking_path,
                original_path=image["original_path"],
                cattle_id=image["cattle_id"],
                image_type=image["image_type"],
                save=False
            )

            image["image_id"] = image_id

        # Save all incoming image records together.
        save_tracking(tracking_data, tracking_path)


        return {
            "registration_id": registration_id,
            "registration_run_dir": run_dir,
            "tracking_report_path": tracking_path,

            "image_tracking": tracking_data,

            "incoming_image_records": incoming_images,

            "errors": errors,
            "registration_status": "input_discovery_completed"
        }

    except Exception as exc:

        errors.append(
            f"Input discovery failed: {str(exc)}"
        )

        return {
            "errors": errors,
            "registration_status": "input_discovery_failed"
        }


if __name__ == "__main__":

    result = input_discovery_node({})

    print("\nINPUT DISCOVERY RESULT")
    print("=" * 50)

    print(
        "Registration ID:",
        result.get("registration_id")
    )

    print(
        "Incoming images:",
        len(result.get("incoming_image_records", []))
    )

    print(
        "Tracking file:",
        result.get("tracking_report_path")
    )

    print(
        "Status:",
        result.get("registration_status")
    )

    if result.get("errors"):
        print("Errors:", result["errors"])