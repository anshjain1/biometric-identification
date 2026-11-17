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
    """
    Return decision scores with shape (N, number_of_classes).

    OneVsRestClassifier can return a 1D score array
    for binary classification. Convert it into two
    class scores so top-1/top-2 work consistently.
    """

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


# ============================================================
# THRESHOLD EVALUATION
# ============================================================

def evaluate_tsep(
    threshold,
    margins,
    correct_top1,
    true_in_top2,
):

    accept = margins >= threshold

    accepted_count = int(accept.sum())

    if accepted_count == 0:

        return {
            "t_sep": float(threshold),
            "coverage": 0.0,
            "accepted_acc": None,
            "conflict_rate": 1.0,
            "conflict_true_in_pair": None,
        }

    accepted_acc = float(
        correct_top1[accept].mean()
    )

    conflict = ~accept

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
        "coverage": float(
            accepted_count / len(margins)
        ),
        "accepted_acc": accepted_acc,
        "conflict_rate": conflict_rate,
        "conflict_true_in_pair": conflict_true_in_pair,
    }


def choose_tsep(
    sweep,
    target_acc=TARGET_ACCEPTED_ACC,
    min_coverage=MIN_COVERAGE,
):

    candidates = [
        item
        for item in sweep
        if item["accepted_acc"] is not None
        and item["accepted_acc"] >= target_acc
        and item["coverage"] >= min_coverage
    ]

    if candidates:

        return (
            max(
                candidates,
                key=lambda item: item["coverage"],
            ),
            "target_met",
        )

    valid = [
        item
        for item in sweep
        if item["accepted_acc"] is not None
        and item["coverage"] >= min_coverage
    ]

    if valid:

        return (
            max(
                valid,
                key=lambda item: (
                    item["accepted_acc"],
                    item["coverage"],
                ),
            ),
            "fallback_min_coverage",
        )

    valid = [
        item
        for item in sweep
        if item["accepted_acc"] is not None
    ]

    if valid:

        return (
            max(
                valid,
                key=lambda item: (
                    item["accepted_acc"],
                    item["coverage"],
                ),
            ),
            "fallback_any_coverage",
        )

    raise ValueError(
        "No threshold accepted any validation samples. "
        "Unable to select T_sep."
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
                f"embedding_training_{embedding_status or 'not_completed'}"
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
                f"Class mapping not found: {mapping_path}"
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
                "At least two cattle classes are required "
                "for SVM training."
            )

        idx_to_class = {
            int(index): cattle_id
            for cattle_id, index in class_to_idx.items()
        }

        # ----------------------------------------------------
        # LOAD DATASET
        # ----------------------------------------------------

        train_classes = get_class_images(
            dataset_dir / "train"
        )

        val_classes = get_class_images(
            dataset_dir / "val"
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

        train_labels = np.asarray(
            train_labels,
            dtype=np.int64,
        )

        val_labels = np.asarray(
            val_labels,
            dtype=np.int64,
        )

        if len(train_paths) == 0:

            raise ValueError(
                "No training images found."
            )

        if len(val_paths) == 0:

            raise ValueError(
                "No validation images found."
            )

        if len(np.unique(train_labels)) < 2:

            raise ValueError(
                "Training data must contain at least "
                "two cattle classes."
            )

        # ----------------------------------------------------
        # LOAD EMBEDDING MODEL
        # ----------------------------------------------------

        print("Loading embedding model...")

        embedding_model = tf.keras.models.load_model(
            str(embedding_model_path),
            compile=False,
        )

        # ----------------------------------------------------
        # EXTRACT EMBEDDINGS
        # ----------------------------------------------------

        print("\nExtracting training embeddings...")

        train_embeddings = embedding_model.predict(
            make_dataset(train_paths),
            verbose=1,
        )

        print("\nExtracting validation embeddings...")

        val_embeddings = embedding_model.predict(
            make_dataset(val_paths),
            verbose=1,
        )

        # ----------------------------------------------------
        # SAVE EMBEDDINGS
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # TRAIN ONE-VS-REST LINEAR SVM
        # ----------------------------------------------------

        print(
            "\n========== TRAINING ONE-VS-REST SVM =========="
        )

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

        # ----------------------------------------------------
        # VALIDATION DECISION SCORES
        # ----------------------------------------------------

        print(
            "\n========== VALIDATION EVALUATION =========="
        )

        scores = get_decision_scores(
            clf,
            val_embeddings,
        )

        class_order = clf.classes_

        sorted_indices = np.argsort(
            -scores,
            axis=1,
        )

        top1_columns = sorted_indices[:, 0]
        top2_columns = sorted_indices[:, 1]

        top1_labels = class_order[top1_columns]
        top2_labels = class_order[top2_columns]

        row_indices = np.arange(
            len(val_labels)
        )

        top1_scores = scores[
            row_indices,
            top1_columns,
        ]

        top2_scores = scores[
            row_indices,
            top2_columns,
        ]

        margins = top1_scores - top2_scores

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

        # ----------------------------------------------------
        # T_SEP SWEEP
        # ----------------------------------------------------

        print(
            "\n========== T_SEP OPTIMIZATION =========="
        )

        sweep = [
            evaluate_tsep(
                threshold,
                margins,
                correct_top1,
                true_in_top2,
            )
            for threshold in np.linspace(
                TSEP_MIN,
                TSEP_MAX,
                TSEP_STEPS,
            )
        ]

        chosen, selection_reason = choose_tsep(
            sweep
        )

        # ----------------------------------------------------
        # SAVE RESULTS
        # ----------------------------------------------------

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

        chosen_result = dict(chosen)

        chosen_result["selection_reason"] = (
            selection_reason
        )

        chosen_result["target_accepted_accuracy"] = (
            TARGET_ACCEPTED_ACC
        )

        chosen_result["minimum_coverage"] = (
            MIN_COVERAGE
        )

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

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        print("\n========== SVM TRAINING SUMMARY ==========")

        print("Training images:", len(train_paths))
        print("Validation images:", len(val_paths))

        print("Cattle classes:", len(class_to_idx))

        print(
            f"Training accuracy: {train_accuracy:.4f}"
        )

        print(
            f"Validation top-1 accuracy: "
            f"{val_top1_accuracy:.4f}"
        )

        print(
            f"Validation top-2 accuracy: "
            f"{val_top2_accuracy:.4f}"
        )

        print(
            f"Chosen T_sep: {chosen['t_sep']:.4f}"
        )

        print(
            f"Accepted accuracy: "
            f"{chosen['accepted_acc']:.4f}"
        )

        print(
            f"Coverage: {chosen['coverage']:.4f}"
        )

        if selection_reason != "target_met":

            print(
                "\nWARNING: Target accepted accuracy "
                "was not achieved at the required coverage."
            )

        # ----------------------------------------------------
        # TRACK COMPLETION
        # ----------------------------------------------------

        completed_at = datetime.now().isoformat()

        metadata = save_svm_status(
            "completed",

            completed_at=completed_at,

            training_images=len(train_paths),
            validation_images=len(val_paths),

            training_classes=len(class_to_idx),

            train_accuracy=float(train_accuracy),
            validation_top1_accuracy=val_top1_accuracy,
            validation_top2_accuracy=val_top2_accuracy,

            chosen_tsep=chosen["t_sep"],
            accepted_accuracy=chosen["accepted_acc"],
            coverage=chosen["coverage"],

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