import json
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
import joblib

from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score

from registration.config import (
    DATASET_DIR,
    EMBEDDING_OUTPUT_DIR,
    SVM_OUTPUT_DIR,
)

from registration.tracking.tracker import save_tracking


# ============================================================
# CONFIGURATION
# ============================================================

IMG_H = 320
IMG_W = 480

BATCH_SIZE = 32
SVM_C = 1.0

TSEP_MIN = 0.0
TSEP_MAX = 3.0
TSEP_STEPS = 301

TARGET_ACCEPTED_ACC = 1.00
TARGET_FAR = 0.05
MIN_COVERAGE = 0.05

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp",
}


# ============================================================
# DATASET HELPERS
# ============================================================

def get_class_images(directory):

    directory = Path(directory)
    class_images = {}

    if not directory.exists():
        return class_images

    for class_dir in sorted(directory.iterdir()):

        if not class_dir.is_dir():
            continue

        images = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if images:
            class_images[class_dir.name] = images

    return class_images


def load_image(path):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False,
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [IMG_H, IMG_W],
    )

    return tf.cast(image, tf.float32)


def make_dataset(paths):

    dataset = tf.data.Dataset.from_tensor_slices(
        [str(path) for path in paths]
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(BATCH_SIZE)

    return dataset.prefetch(tf.data.AUTOTUNE)


# ============================================================
# DECISION SCORES
# ============================================================

def get_decision_scores(clf, embeddings):

    scores = clf.decision_function(embeddings)

    if scores.ndim == 1:

        if len(clf.classes_) != 2:
            raise ValueError(
                "Unexpected one-dimensional SVM scores."
            )

        scores = np.column_stack(
            [-scores, scores]
        )

    return scores


def calculate_margins(scores):

    sorted_scores = np.sort(
        scores,
        axis=1,
    )

    return (
        sorted_scores[:, -1]
        - sorted_scores[:, -2]
    )


# ============================================================
# THRESHOLD EVALUATION
# ============================================================

def evaluate_tsep(
    threshold,
    registered_margins,
    correct_top1,
    true_in_top2,
    unregistered_margins,
    unregistered_group_margins,
):

    # --------------------------------------------------------
    # REGISTERED ACCEPTANCE
    # --------------------------------------------------------

    registered_accept = (
        registered_margins >= threshold
    )

    accepted_count = int(
        registered_accept.sum()
    )

    coverage = float(
        registered_accept.mean()
    )

    if accepted_count > 0:

        accepted_acc = float(
            correct_top1[registered_accept].mean()
        )

    else:

        accepted_acc = None

    # --------------------------------------------------------
    # IMAGE-LEVEL FAR
    # --------------------------------------------------------

    unregistered_accept = (
        unregistered_margins >= threshold
    )

    unregistered_accepted_count = int(
        unregistered_accept.sum()
    )

    far = float(
        unregistered_accept.mean()
    )

    # --------------------------------------------------------
    # CATTLE-LEVEL FAR
    # --------------------------------------------------------

    cattle_accepted = []

    for cattle_id, margins in (
        unregistered_group_margins.items()
    ):

        cattle_accepted.append(
            bool(np.any(margins >= threshold))
        )

    cattle_far = (
        float(np.mean(cattle_accepted))
        if cattle_accepted
        else 0.0
    )

    # --------------------------------------------------------
    # CONFLICT METRICS
    # --------------------------------------------------------

    conflict = ~registered_accept

    conflict_rate = float(
        conflict.mean()
    )

    conflict_true_in_pair = (
        float(true_in_top2[conflict].mean())
        if conflict.sum() > 0
        else None
    )

    return {

        "t_sep": float(threshold),

        "coverage": coverage,

        "accepted_acc": accepted_acc,

        # Primary threshold constraint
        "far": far,

        # Additional reporting metric
        "cattle_level_far": cattle_far,

        "registered_accepted": accepted_count,

        "unregistered_accepted": (
            unregistered_accepted_count
        ),

        "unregistered_total": len(
            unregistered_margins
        ),

        "unregistered_cattle_total": len(
            unregistered_group_margins
        ),

        "conflict_rate": conflict_rate,

        "conflict_true_in_pair": (
            conflict_true_in_pair
        ),
    }


# ============================================================
# THRESHOLD SELECTION
# ============================================================

def choose_tsep(
    sweep,
    target_acc=TARGET_ACCEPTED_ACC,
    min_coverage=MIN_COVERAGE,
    target_far=TARGET_FAR,
):

    candidates = [

        item

        for item in sweep

        if item["accepted_acc"] is not None

        and item["accepted_acc"] >= target_acc

        and item["coverage"] >= min_coverage

        # Image-level FAR is the primary constraint
        and item["far"] <= target_far
    ]

    if not candidates:

        raise ValueError(
            "\nNo threshold satisfies all calibration constraints.\n"
            f"Target accepted accuracy: {target_acc:.2%}\n"
            f"Minimum coverage: {min_coverage:.2%}\n"
            f"Maximum image-level FAR: {target_far:.2%}\n"
        )

    chosen = max(
        candidates,
        key=lambda item: item["coverage"],
    )

    return (
        chosen,
        "target_accuracy_far_and_coverage_met",
    )


# ============================================================
# SVM TRAINING NODE
# ============================================================

def svm_training_node(state):

    print("\n========== SVM TRAINING ==========")

    tracking_data = state.get("image_tracking")

    tracking_path = state.get(
        "tracking_report_path"
    )

    registration_id = state.get(
        "registration_id"
    )

    # --------------------------------------------------------
    # VALIDATE TRACKING
    # --------------------------------------------------------

    if (
        not isinstance(tracking_data, dict)
        or "images" not in tracking_data
    ):

        raise ValueError(
            "Valid image_tracking data is missing."
        )

    if not tracking_path:

        raise ValueError(
            "tracking_report_path is missing."
        )

    if not registration_id:

        raise ValueError(
            "registration_id is missing."
        )

    started_at = datetime.now().isoformat()

    output_dir = None

    # --------------------------------------------------------
    # TRACKING HELPER
    # --------------------------------------------------------

    def save_svm_status(status, **extra):

        metadata = {

            "status": status,

            "started_at": started_at,

            "updated_at": datetime.now().isoformat(),

            **extra,
        }

        tracking_data["svm_training"] = metadata

        save_tracking(
            tracking_data,
            tracking_path,
        )

        return metadata

    # ========================================================
    # TRAINING PROCESS
    # ========================================================

    try:

        # ----------------------------------------------------
        # CHECK EMBEDDING TRAINING
        # ----------------------------------------------------

        embedding_status = state.get(
            "embedding_training_status"
        )

        if embedding_status != "completed":

            reason = (
                f"embedding_training_"
                f"{embedding_status or 'not_completed'}"
            )

            metadata = save_svm_status(
                "skipped",
                skipped_at=datetime.now().isoformat(),
                reason=reason,
            )

            print(
                "SVM training skipped:",
                reason,
            )

            return {

                "svm_training_status": "skipped",

                "svm_training_results": metadata,

                "image_tracking": tracking_data,
            }

        # ----------------------------------------------------
        # MARK AS RUNNING
        # ----------------------------------------------------

        save_svm_status("running")

        # ----------------------------------------------------
        # PATHS
        # ----------------------------------------------------

        dataset_dir = Path(
            state.get("dataset_dir", DATASET_DIR)
        )

        embedding_dir = (
            Path(EMBEDDING_OUTPUT_DIR)
            / registration_id
        )

        embedding_model_path = (
            embedding_dir
            / "best_embedding_model.keras"
        )

        mapping_path = (
            embedding_dir
            / "class_mapping.json"
        )

        output_dir = (
            Path(SVM_OUTPUT_DIR)
            / registration_id
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ----------------------------------------------------
        # VALIDATE FILES
        # ----------------------------------------------------

        if not embedding_model_path.exists():

            raise FileNotFoundError(
                f"Embedding model not found: "
                f"{embedding_model_path}"
            )

        if not mapping_path.exists():

            raise FileNotFoundError(
                f"Class mapping not found: "
                f"{mapping_path}"
            )

        # ----------------------------------------------------
        # LOAD CLASS MAPPING
        # ----------------------------------------------------

        with open(
            mapping_path,
            "r",
            encoding="utf-8",
        ) as file:

            class_to_idx = json.load(file)

        if len(class_to_idx) < 2:

            raise ValueError(
                "At least two registered cattle classes "
                "are required for SVM training."
            )

        idx_to_class = {

            int(index): cattle_id

            for cattle_id, index in class_to_idx.items()
        }

        # ====================================================
        # LOAD REGISTERED TRAINING DATA
        # ====================================================

        print("\nLoading registered training data...")

        train_classes = get_class_images(
            dataset_dir / "train"
        )

        train_paths = []
        train_labels = []

        for cattle_id, images in train_classes.items():

            if cattle_id not in class_to_idx:

                raise ValueError(
                    f"Training cattle ID {cattle_id} "
                    "is missing from class mapping."
                )

            label = class_to_idx[cattle_id]

            for image_path in images:

                train_paths.append(image_path)

                train_labels.append(label)

        train_labels = np.asarray(
            train_labels,
            dtype=np.int64,
        )

        if len(train_paths) == 0:

            raise ValueError(
                "No registered training images found."
            )

        if len(np.unique(train_labels)) < 2:

            raise ValueError(
                "Training data must contain at least "
                "two registered cattle classes."
            )

        # ====================================================
        # LOAD REGISTERED VALIDATION DATA
        # ====================================================

        print("\nLoading registered validation data...")

        val_classes = get_class_images(
            dataset_dir / "val"
        )

        val_paths = []
        val_labels = []

        for cattle_id, images in val_classes.items():

            if cattle_id not in class_to_idx:

                raise ValueError(
                    f"Validation cattle ID {cattle_id} "
                    "is missing from class mapping."
                )

            label = class_to_idx[cattle_id]

            for image_path in images:

                val_paths.append(image_path)

                val_labels.append(label)

        val_labels = np.asarray(
            val_labels,
            dtype=np.int64,
        )

        if len(val_paths) == 0:

            raise ValueError(
                "No registered validation images found."
            )

        # ====================================================
        # LOAD UNREGISTERED VALIDATION DATA
        # ====================================================

        print("\nLoading unregistered validation data...")

        unregistered_classes = get_class_images(
            dataset_dir / "unregistered"
        )

        if not unregistered_classes:

            raise ValueError(
                "No unregistered validation folders found."
            )

        unregistered_paths = []

        unregistered_group_sizes = {}

        for cattle_id, images in unregistered_classes.items():

            unregistered_group_sizes[cattle_id] = len(images)

            unregistered_paths.extend(images)

        if not unregistered_paths:

            raise ValueError(
                "No unregistered validation images found."
            )

        print(
            "Unregistered cattle:",
            len(unregistered_classes),
        )

        print(
            "Unregistered images:",
            len(unregistered_paths),
        )

        # ====================================================
        # LOAD EMBEDDING MODEL
        # ====================================================

        print("\nLoading embedding model...")

        embedding_model = tf.keras.models.load_model(
            str(embedding_model_path),
            compile=False,
        )

        # ====================================================
        # EXTRACT EMBEDDINGS
        # ====================================================

        print("\nExtracting training embeddings...")

        train_embeddings = embedding_model.predict(
            make_dataset(train_paths),
            verbose=1,
        )

        print("\nExtracting registered validation embeddings...")

        val_embeddings = embedding_model.predict(
            make_dataset(val_paths),
            verbose=1,
        )

        print("\nExtracting unregistered validation embeddings...")

        unregistered_embeddings = embedding_model.predict(
            make_dataset(unregistered_paths),
            verbose=1,
        )

        # ====================================================
        # SAVE EMBEDDINGS
        # ====================================================

        np.save(
            output_dir / "train_embeddings.npy",
            train_embeddings,
        )

        np.save(
            output_dir / "train_labels.npy",
            train_labels,
        )

        np.save(
            output_dir / "val_embeddings.npy",
            val_embeddings,
        )

        np.save(
            output_dir / "val_labels.npy",
            val_labels,
        )

        np.save(
            output_dir / "unregistered_val_embeddings.npy",
            unregistered_embeddings,
        )

        # ====================================================
        # TRAIN ONE-VS-REST LINEAR SVM
        # ====================================================

        print("\n========== TRAINING ONE-VS-REST SVM ==========")

        clf = OneVsRestClassifier(
            LinearSVC(
                C=SVM_C,
                dual="auto",
                random_state=42,
            )
        )

        clf.fit(
            train_embeddings,
            train_labels,
        )

        svm_model_path = (
            output_dir / "svm_model.joblib"
        )

        joblib.dump(
            clf,
            svm_model_path,
        )

        train_predictions = clf.predict(
            train_embeddings
        )

        train_accuracy = accuracy_score(
            train_labels,
            train_predictions,
        )

        # ====================================================
        # REGISTERED VALIDATION SCORES
        # ====================================================

        print("\n========== REGISTERED VALIDATION ==========")

        registered_scores = get_decision_scores(
            clf,
            val_embeddings,
        )

        class_order = clf.classes_

        sorted_indices = np.argsort(
            -registered_scores,
            axis=1,
        )

        top1_columns = sorted_indices[:, 0]
        top2_columns = sorted_indices[:, 1]

        row_indices = np.arange(len(val_labels))

        top1_labels = class_order[top1_columns]
        top2_labels = class_order[top2_columns]

        top1_scores = registered_scores[
            row_indices,
            top1_columns,
        ]

        top2_scores = registered_scores[
            row_indices,
            top2_columns,
        ]

        registered_margins = (
            top1_scores - top2_scores
        )

        correct_top1 = (
            top1_labels == val_labels
        )

        true_in_top2 = (
            (top1_labels == val_labels)
            | (top2_labels == val_labels)
        )

        val_top1_accuracy = float(
            correct_top1.mean()
        )

        val_top2_accuracy = float(
            true_in_top2.mean()
        )

        # ====================================================
        # UNREGISTERED VALIDATION SCORES
        # ====================================================

        print("\n========== UNREGISTERED VALIDATION ==========")

        unregistered_scores = get_decision_scores(
            clf,
            unregistered_embeddings,
        )

        unregistered_margins = calculate_margins(
            unregistered_scores
        )

        # ----------------------------------------------------
        # GROUP MARGINS BY CATTLE IDENTITY
        # ----------------------------------------------------

        unregistered_group_margins = {}

        start_index = 0

        for cattle_id, image_count in (
            unregistered_group_sizes.items()
        ):

            end_index = start_index + image_count

            unregistered_group_margins[cattle_id] = (
                unregistered_margins[
                    start_index:end_index
                ]
            )

            start_index = end_index

        # ====================================================
        # T_SEP SWEEP
        # ====================================================

        print("\n========== T_SEP OPTIMIZATION ==========")

        thresholds = np.linspace(
            TSEP_MIN,
            TSEP_MAX,
            TSEP_STEPS,
        )

        sweep = [

            evaluate_tsep(

                threshold=threshold,

                registered_margins=registered_margins,

                correct_top1=correct_top1,

                true_in_top2=true_in_top2,

                unregistered_margins=unregistered_margins,

                unregistered_group_margins=(
                    unregistered_group_margins
                ),
            )

            for threshold in thresholds
        ]

        # ====================================================
        # CHOOSE T_SEP
        # ====================================================

        chosen, selection_reason = choose_tsep(
            sweep=sweep,
        )

        # ====================================================
        # SAVE SWEEP RESULTS
        # ====================================================

        with open(
            output_dir / "tsep_sweep.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                sweep,
                file,
                indent=4,
            )

        # ====================================================
        # SAVE CHOSEN THRESHOLD
        # ====================================================

        chosen_result = dict(chosen)

        chosen_result.update({

            "selection_reason": selection_reason,

            "target_accepted_accuracy": (
                TARGET_ACCEPTED_ACC
            ),

            "target_far": TARGET_FAR,

            "minimum_coverage": MIN_COVERAGE,

            "far_constraint_metric": "image_level_far",

            "unregistered_validation_cattle": (
                len(unregistered_classes)
            ),

            "unregistered_validation_images": (
                len(unregistered_paths)
            ),
        })

        with open(
            output_dir / "chosen_tsep.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                chosen_result,
                file,
                indent=4,
            )

        # ====================================================
        # SAVE CLASS MAPPING
        # ====================================================

        with open(
            output_dir / "idx_to_class.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                {
                    str(index): cattle_id
                    for index, cattle_id in idx_to_class.items()
                },
                file,
                indent=4,
            )

        # ====================================================
        # SUMMARY
        # ====================================================

        print("\n========== SVM TRAINING SUMMARY ==========")

        print("Training images:", len(train_paths))

        print("Registered validation images:", len(val_paths))

        print("Unregistered validation cattle:", len(unregistered_classes))

        print("Unregistered validation images:", len(unregistered_paths))

        print("Registered cattle classes:", len(class_to_idx))

        print(
            f"\nTraining accuracy: {train_accuracy:.4f}"
        )

        print(
            f"Registered validation top-1 accuracy: "
            f"{val_top1_accuracy:.4f}"
        )

        print(
            f"Registered validation top-2 accuracy: "
            f"{val_top2_accuracy:.4f}"
        )

        print("\n========== SELECTED THRESHOLD ==========")

        print(
            f"T_sep: {chosen['t_sep']:.4f}"
        )

        print(
            f"Accepted accuracy: "
            f"{chosen['accepted_acc']:.4f}"
        )

        print(
            f"Registered coverage: "
            f"{chosen['coverage']:.4f}"
        )

        print(
            f"Image-level FAR: "
            f"{chosen['far']:.4f}"
        )

        print(
            f"Cattle-level FAR: "
            f"{chosen['cattle_level_far']:.4f}"
        )

        print(
            f"Selection reason: {selection_reason}"
        )

        # ====================================================
        # TRACK COMPLETION
        # ====================================================

        completed_at = datetime.now().isoformat()

        metadata = save_svm_status(

            "completed",

            completed_at=completed_at,

            training_images=len(train_paths),

            validation_images=len(val_paths),

            unregistered_validation_images=(
                len(unregistered_paths)
            ),

            unregistered_validation_cattle=(
                len(unregistered_classes)
            ),

            training_classes=len(class_to_idx),

            train_accuracy=float(train_accuracy),

            validation_top1_accuracy=val_top1_accuracy,

            validation_top2_accuracy=val_top2_accuracy,

            chosen_tsep=chosen["t_sep"],

            accepted_accuracy=chosen["accepted_acc"],

            coverage=chosen["coverage"],

            unregistered_far=chosen["far"],

            unregistered_cattle_far=(
                chosen["cattle_level_far"]
            ),

            target_far=TARGET_FAR,

            selection_reason=selection_reason,

            svm_model_path=str(
                svm_model_path.resolve()
            ),

            embedding_model_path=str(
                embedding_model_path.resolve()
            ),

            output_dir=str(
                output_dir.resolve()
            ),
        )

        return {

            "svm_training_status": "completed",

            "svm_training_results": metadata,

            "image_tracking": tracking_data,
        }

    # ========================================================
    # FAILURE HANDLING
    # ========================================================

    except Exception as exc:

        error_message = (
            f"SVM training failed: {exc}"
        )

        print(error_message)

        metadata = save_svm_status(

            "failed",

            failed_at=datetime.now().isoformat(),

            reason=str(exc),

            output_dir=(

                str(output_dir.resolve())

                if output_dir is not None

                else None
            ),
        )

        return {

            "svm_training_status": "failed",

            "svm_training_results": metadata,

            "image_tracking": tracking_data,

            "errors": (

                list(state.get("errors", []))

                + [error_message]
            ),
        }
