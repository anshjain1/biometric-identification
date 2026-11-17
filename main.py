from registration.tracking.tracker import save_tracking
from registration.tracking.report_generator import generate_reports_from_state

from registration.graphs.registration_graph import (
    build_registration_graph
)

from registration.config import (
    INCOMING_UPLOADS_DIR,
    FACE_UPLOADS_DIR,
    MUZZLE_UPLOADS_DIR,
    DATASET_DIR,

    MUZZLE_MODEL_PATH,

    PROCESSED_MUZZLES_DIR,
    MUZZLE_DETECTIONS_DIR,

    QUALITY_REPORTS_DIR,
    QUALITY_ACCEPTED_DIR,
    QUALITY_REJECTED_DIR,

    NORMALIZED_MUZZLES_DIR,

    REGISTRATION_REPORTS_DIR,

    MUZZLE_CONFIDENCE_THRESHOLD,
    YOLO_CONFIDENCE,

    MIN_BRIGHTNESS,
    MAX_BRIGHTNESS,
    MIN_BLURNESS,
    MIN_WIDTH,
    MIN_HEIGHT,
    MIN_ASPECT_RATIO,
    MAX_ASPECT_RATIO,

    NORMALIZATION_WIDTH,
    NORMALIZATION_HEIGHT,
    NORMALIZATION_JPEG_QUALITY,
    NORMALIZATION_PADDING_VALUE,

    MUZZLE_CLASSIFIER_PATH,
    BIOMETRIC_QUALITY_ACCEPTED_DIR,
    BIOMETRIC_QUALITY_REJECTED_DIR,
    BIOMETRIC_QUALITY_THRESHOLD,
    DATASET_TRAIN_RATIO,
    DATASET_VAL_RATIO,
)


# ============================================================
# PRINT NODE OUTPUT
# ============================================================

def print_node_output(node_name, node_output):

    print("\n" + "=" * 65, flush=True)
    print(f"NODE COMPLETED: {node_name.upper()}", flush=True)
    print("=" * 65, flush=True)

    for key, value in node_output.items():

        if key == "image_tracking":

            images = value.get("images", {})

            print(
                f"Tracked images: {len(images)}",
                flush=True
            )

        elif key == "processed_image_map":

            print(
                f"Processed image mappings: {len(value)}",
                flush=True
            )

        elif key == "incoming_image_records":

            print(
                f"Incoming image records: {len(value)}",
                flush=True
            )

        elif isinstance(value, list):

            print(
                f"{key}: {len(value)} records",
                flush=True
            )

        elif isinstance(value, dict):

            print(
                f"{key}: {len(value)} entries",
                flush=True
            )

        else:

            print(
                f"{key}: {value}",
                flush=True
            )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("\n" + "=" * 65, flush=True)
    print("       CATTLE REGISTRATION PIPELINE", flush=True)
    print("=" * 65, flush=True)

    # ========================================================
    # INITIALIZE PIPELINE STATE
    # ========================================================

    print("\n1. Initializing pipeline state...", flush=True)
    
    # Create biometric quality output directories
    BIOMETRIC_QUALITY_ACCEPTED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    BIOMETRIC_QUALITY_REJECTED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    initial_state = {

        # INPUT PATHS
        "incoming_uploads_dir": str(INCOMING_UPLOADS_DIR),
        "face_uploads_dir": str(FACE_UPLOADS_DIR),
        "muzzle_uploads_dir": str(MUZZLE_UPLOADS_DIR),
        "dataset_dir": str(DATASET_DIR),

        # MODEL PATHS
        "muzzle_model_path": str(MUZZLE_MODEL_PATH),

        # OUTPUT PATHS
        "processed_muzzles_dir": str(PROCESSED_MUZZLES_DIR),
        "muzzle_detections_dir": str(MUZZLE_DETECTIONS_DIR),

        "quality_reports_dir": str(QUALITY_REPORTS_DIR),
        "quality_accepted_dir": str(QUALITY_ACCEPTED_DIR),
        "quality_rejected_dir": str(QUALITY_REJECTED_DIR),

        "normalized_muzzles_dir": str(NORMALIZED_MUZZLES_DIR),

        "registration_reports_dir": str(REGISTRATION_REPORTS_DIR),

        # MUZZLE DETECTION SETTINGS
        "muzzle_confidence_threshold": MUZZLE_CONFIDENCE_THRESHOLD,
        "yolo_confidence": YOLO_CONFIDENCE,

        # IMAGE QUALITY SETTINGS
        "min_brightness": MIN_BRIGHTNESS,
        "max_brightness": MAX_BRIGHTNESS,
        "min_blurness": MIN_BLURNESS,
        "min_width": MIN_WIDTH,
        "min_height": MIN_HEIGHT,
        "min_aspect_ratio": MIN_ASPECT_RATIO,
        "max_aspect_ratio": MAX_ASPECT_RATIO,

        # NORMALIZATION SETTINGS
        "normalization_width": NORMALIZATION_WIDTH,
        "normalization_height": NORMALIZATION_HEIGHT,
        "normalization_jpeg_quality": NORMALIZATION_JPEG_QUALITY,
        "normalization_padding_value": NORMALIZATION_PADDING_VALUE,

        "muzzle_classifier_path": str(MUZZLE_CLASSIFIER_PATH),

        "biometric_quality_accepted_dir": str(
            BIOMETRIC_QUALITY_ACCEPTED_DIR
        ),

        "biometric_quality_rejected_dir": str(
            BIOMETRIC_QUALITY_REJECTED_DIR
        ),

        "biometric_quality_threshold": BIOMETRIC_QUALITY_THRESHOLD,
        # DATASET MERGE SETTINGS
        "dataset_train_ratio": DATASET_TRAIN_RATIO,
        "dataset_val_ratio": DATASET_VAL_RATIO,

        # PIPELINE STATUS
        "errors": [],
        "registration_status": "started",
    }

    # ========================================================
    # BUILD GRAPH
    # ========================================================

    print("\n2. Building registration graph...", flush=True)

    registration_graph = build_registration_graph()

    print("3. Graph built successfully.", flush=True)

    # ========================================================
    # EXECUTE GRAPH
    # ========================================================

    print("\n4. Starting node-by-node execution...", flush=True)

    final_state = initial_state.copy()

    for node_update in registration_graph.stream(
        initial_state,
        stream_mode="updates"
    ):

        for node_name, output in node_update.items():

            final_state.update(output)

            print_node_output(
                node_name,
                output
            )

    print("\n5. Graph execution completed.", flush=True)

    # ========================================================
    # SAVE TRACKING AND GENERATE REPORT
    # ========================================================

    if (
        final_state.get("image_tracking")
        and final_state.get("tracking_report_path")
    ):

        save_tracking(
            final_state["image_tracking"],
            final_state["tracking_report_path"]
        )

        summary = generate_reports_from_state(
            final_state
        )

        print("\nRegistration summary generated.", flush=True)

        print(
            "Registration run directory:",
            final_state.get("registration_run_dir", ""),
            flush=True
        )

        if summary:

            print("\nFinal image counts:", flush=True)

            print(
                "Total incoming images:",
                summary.get("total_incoming_images", 0),
                flush=True
            )

            print(
                "Final status:",
                summary.get("final_status", {}),
                flush=True
            )

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 65, flush=True)
    print("       FINAL REGISTRATION RESULTS", flush=True)
    print("=" * 65, flush=True)

    print(
        "\nRegistration ID:",
        final_state.get("registration_id")
    )

    print(
        "\nRegistration status:",
        final_state.get("registration_status")
    )

    print(
        "\nMuzzle cropping status:",
        final_state.get("muzzle_cropping_status")
    )

    print(
        "\nImage quality status:",
        final_state.get("image_quality_status")
    )

    print(
        "\nNormalization status:",
        final_state.get("normalization_status")
    )

    accepted_images = final_state.get(
        "quality_accepted_images", []
    )

    rejected_images = final_state.get(
        "quality_rejected_images", []
    )

    normalized_images = final_state.get(
        "normalized_images", []
    )

    print("\nAccepted images:", len(accepted_images))
    print("Rejected images:", len(rejected_images))
    print("Normalized images:", len(normalized_images))

    normalization_results = final_state.get(
        "normalization_results", {}
    )

    print(
        "Normalization failures:",
        normalization_results.get("total_failed", 0)
    )

    print(
        "Biometric GOOD images:",
        len(final_state.get("biometric_quality_accepted_images", []))
    )

    print(
        "Biometric BAD images:",
        len(final_state.get("biometric_quality_rejected_images", []))
    )

    print(
        "Biometric quality status:",
        final_state.get("biometric_quality_status")
    )

    print(
        "\nDataset merge status:",
        final_state.get("dataset_merge_status")
    )

    print(
        "Dataset images added:",
        len(final_state.get("dataset_merge_added_images", []))
    )

    print(
        "Dataset images skipped:",
        len(final_state.get("dataset_merge_skipped_images", []))
    )

    
    print(
        "New cattle count:",
        final_state.get("dataset_merge_new_cattle_count")
    )

    print(
        "New cattle IDs:",
        final_state.get("dataset_merge_new_cattle_ids")
    )
  
    # ========================================================
    # ERRORS
    # ========================================================

    errors = final_state.get("errors", [])

    print("\nTotal errors:", len(errors))

    for error in errors:
        print(error)

    # ========================================================
    # TRACKING LOCATION
    # ========================================================

    print(
        "\nTracking report:",
        final_state.get("tracking_report_path")
    )

    print("\n" + "=" * 65, flush=True)
    print("       PIPELINE EXECUTION FINISHED", flush=True)
    print("=" * 65, flush=True)


    print("\n========== EMBEDDING TRAINING ==========")

    training_results = final_state.get(
        "embedding_training_results",
        {},
    )

    print(
        "Training status:",
        final_state.get(
            "embedding_training_status",
            "not_started",
        ),
    )

    if training_results:

        print(
            "Images added:",
            training_results.get("images_added"),
        )

        print(
            "Training classes:",
            training_results.get("training_classes"),
        )

        print(
            "Best validation Rank-1:",
            training_results.get("best_validation_rank1"),
        )

        print(
            "Best model:",
            training_results.get("best_model_path"),
        )

        if training_results.get("reason"):
            print(
                "Reason:",
                training_results["reason"],
            )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()