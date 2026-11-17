import json
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf

from registration.config import (
    DATASET_DIR,
    EMBEDDING_OUTPUT_DIR,
)

from registration.tracking.tracker import save_tracking


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp",
}

IMG_H = 320
IMG_W = 480
EMB_DIM = 512
BATCH_SIZE = 8

WARMUP_EPOCHS = 5
FINETUNE_EPOCHS = 30

LR_WARMUP = 1e-3
LR_FINETUNE = 1e-4

ARC_SCALE = 30.0
ARC_MARGIN = 0.35

SEED = 42


# ============================================================
# DATASET HELPERS
# ============================================================

def get_class_images(directory):
    """Return image paths grouped by cattle ID."""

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
    """Load and resize an image to the model input dimensions."""

    image_bytes = tf.io.read_file(path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False,
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [IMG_H, IMG_W],
    )

    return tf.cast(image, tf.float32)


# ============================================================
# DATA AUGMENTATION
# ============================================================

augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomRotation(
            0.05,
            fill_mode="constant",
        ),
        tf.keras.layers.RandomZoom(
            height_factor=0.10,
            width_factor=0.10,
            fill_mode="constant",
        ),
        tf.keras.layers.RandomTranslation(
            height_factor=0.05,
            width_factor=0.05,
            fill_mode="constant",
        ),
        tf.keras.layers.RandomContrast(0.20),
    ],
    name="data_augmentation",
)


def make_dataset(paths, labels, training=False):
    """Create a tf.data dataset."""

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            [str(path) for path in paths],
            labels,
        )
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    def process(path, label):

        image = load_image(path)

        if training:
            image = augmentation(
                image,
                training=True,
            )

            image = tf.image.random_brightness(
                image,
                max_delta=20.0,
            )

            image = tf.clip_by_value(
                image,
                0.0,
                255.0,
            )

        return (image, label), label

    dataset = dataset.map(
        process,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(
        BATCH_SIZE,
        drop_remainder=False,
    )

    return dataset.prefetch(tf.data.AUTOTUNE)


# ============================================================
# ARCFACE LAYER
# ============================================================

class ArcFace(tf.keras.layers.Layer):

    def __init__(
        self,
        num_classes,
        scale=ARC_SCALE,
        margin=ARC_MARGIN,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin

    def build(self, input_shape):

        embedding_shape = input_shape[0]

        self.kernel = self.add_weight(
            name="class_weights",
            shape=(
                embedding_shape[-1],
                self.num_classes,
            ),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, inputs):

        embeddings, labels = inputs

        embeddings = tf.nn.l2_normalize(
            embeddings,
            axis=1,
        )

        weights = tf.nn.l2_normalize(
            self.kernel,
            axis=0,
        )

        cosine = tf.matmul(
            embeddings,
            weights,
        )

        cosine = tf.clip_by_value(
            cosine,
            -1.0 + 1e-7,
            1.0 - 1e-7,
        )

        theta = tf.acos(cosine)

        phi = tf.cos(
            theta + self.margin
        )

        threshold = tf.cos(
            np.pi - self.margin
        )

        mm = (
            np.sin(np.pi - self.margin)
            * self.margin
        )

        phi = tf.where(
            cosine > threshold,
            phi,
            cosine - mm,
        )

        labels = tf.cast(
            tf.reshape(labels, [-1]),
            tf.int32,
        )

        one_hot = tf.one_hot(
            labels,
            depth=self.num_classes,
        )

        logits = (
            one_hot * phi
            + (1.0 - one_hot) * cosine
        )

        return logits * self.scale


# ============================================================
# MODEL CREATION
# ============================================================

def build_models(num_classes):

    image_input = tf.keras.Input(
        shape=(IMG_H, IMG_W, 3),
        name="image",
    )

    label_input = tf.keras.Input(
        shape=(),
        dtype=tf.int32,
        name="label",
    )

    backbone = (
        tf.keras.applications.EfficientNetV2B0(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(IMG_H, IMG_W, 3),
        )
    )

    backbone.trainable = False

    features = backbone(
        image_input,
        training=False,
    )

    embeddings = tf.keras.layers.Dense(
        EMB_DIM,
        use_bias=False,
        name="embedding_dense",
    )(features)

    embeddings = tf.keras.layers.BatchNormalization(
        name="embedding_bn",
    )(embeddings)

    embeddings = tf.keras.layers.UnitNormalization(
        axis=1,
        name="embedding",
    )(embeddings)

    embedding_model = tf.keras.Model(
        inputs=image_input,
        outputs=embeddings,
        name="cattle_embedding_model",
    )

    logits = ArcFace(
        num_classes=num_classes,
        name="arcface",
    )(
        [embeddings, label_input]
    )

    training_model = tf.keras.Model(
        inputs=[image_input, label_input],
        outputs=logits,
        name="cattle_arcface_training_model",
    )

    return (
        training_model,
        embedding_model,
        backbone,
    )


# ============================================================
# VALIDATION RETRIEVAL METRIC
# ============================================================

def calculate_retrieval_metrics(
    embedding_model,
    val_paths,
    val_labels,
):
    """
    Calculate validation Rank-1 and Rank-5.

    Each validation image is queried against the other
    validation images. The query itself is excluded.
    """

    embeddings = embedding_model.predict(
        tf.data.Dataset.from_tensor_slices(
            [str(path) for path in val_paths]
        )
        .map(
            lambda path: load_image(path),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE),
        verbose=0,
    )

    embeddings = embeddings / np.maximum(
        np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True,
        ),
        1e-12,
    )

    similarities = embeddings @ embeddings.T

    # Exclude each image from its own retrieval results.
    np.fill_diagonal(
        similarities,
        -np.inf,
    )

    labels = np.asarray(val_labels)

    valid_queries = [
        index
        for index, label in enumerate(labels)
        if np.sum(labels == label) >= 2
    ]

    if not valid_queries:
        return None, None

    rank1_hits = []
    rank5_hits = []

    for index in valid_queries:

        ranking = np.argsort(
            similarities[index]
        )[::-1]

        top1 = ranking[:1]
        top5 = ranking[:min(5, len(ranking))]

        rank1_hits.append(
            labels[top1[0]] == labels[index]
        )

        rank5_hits.append(
            np.any(labels[top5] == labels[index])
        )

    return (
        float(np.mean(rank1_hits)),
        float(np.mean(rank5_hits)),
    )


class RetrievalCallback(tf.keras.callbacks.Callback):

    def __init__(
        self,
        embedding_model,
        val_paths,
        val_labels,
        best_model_path,
    ):
        super().__init__()

        self.embedding_model = embedding_model
        self.val_paths = val_paths
        self.val_labels = val_labels
        self.best_model_path = Path(best_model_path)

        self.best_rank1 = -1.0
        self.best_rank5 = None
        self.has_valid_metric = False

    def on_epoch_end(self, epoch, logs=None):

        if logs is None:
            logs = {}

        rank1, rank5 = calculate_retrieval_metrics(
            self.embedding_model,
            self.val_paths,
            self.val_labels,
        )

        if rank1 is None:

            print(
                "\nValidation Rank-1 unavailable: "
                "no validation class has at least two images."
            )

            return

        self.has_valid_metric = True

        logs["val_rank1"] = rank1
        logs["val_rank5"] = rank5

        print(
            f"\nValidation Rank-1: {rank1:.4f} | "
            f"Rank-5: {rank5:.4f}"
        )

        if rank1 > self.best_rank1:

            self.best_rank1 = rank1
            self.best_rank5 = rank5

            self.best_model_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            self.embedding_model.save(
                self.best_model_path
            )

            print(
                "Saved best embedding model:",
                self.best_model_path,
            )


# ============================================================
# TRAINING NODE
# ============================================================

def embedding_training_node(state):

    print("\n========== EMBEDDING TRAINING ==========")

    added_images = state.get(
        "dataset_merge_added_images",
        [],
    )

    tracking_data = state.get("image_tracking")

    tracking_path = state.get(
        "tracking_report_path"
    )

    # --------------------------------------------------------
    # VALIDATE TRACKING DATA
    # --------------------------------------------------------

    if (
        not isinstance(tracking_data, dict)
        or "images" not in tracking_data
    ):
        raise ValueError(
            "Valid image_tracking data is missing from state."
        )

    if not tracking_path:
        raise ValueError(
            "tracking_report_path is missing from state."
        )

    started_at = datetime.now().isoformat()

    output_dir = None

    # --------------------------------------------------------
    # TRACKING STATUS HELPER
    # --------------------------------------------------------

    def save_training_status(status, **extra):

        metadata = {
            "status": status,
            "started_at": started_at,
            "updated_at": datetime.now().isoformat(),
            "images_added": len(added_images),
            **extra,
        }

        tracking_data["embedding_training"] = metadata

        save_tracking(
            tracking_data,
            tracking_path,
        )

        return metadata

    # ========================================================
    # ENTIRE TRAINING PROCESS IS PROTECTED BY TRY
    # ========================================================

    try:

        # ----------------------------------------------------
        # MARK TRAINING AS RUNNING
        # ----------------------------------------------------

        save_training_status(
            "running",
        )

        # ----------------------------------------------------
        # CHECK WHETHER TRAINING SHOULD RUN
        # ----------------------------------------------------

        if not added_images:

            metadata = save_training_status(
                "skipped",
                skipped_at=datetime.now().isoformat(),
                reason="no_images_added_to_dataset",
            )

            return {
                "embedding_training_status": "skipped",
                "embedding_training_results": metadata,
                "image_tracking": tracking_data,
            }

        # ----------------------------------------------------
        # DATASET PATHS
        # ----------------------------------------------------

        dataset_dir = Path(
            state.get("dataset_dir", DATASET_DIR)
        )

        train_dir = dataset_dir / "train"
        val_dir = dataset_dir / "val"

        train_classes = get_class_images(train_dir)
        val_classes = get_class_images(val_dir)

        if len(train_classes) < 2:

            metadata = save_training_status(
                "skipped",
                skipped_at=datetime.now().isoformat(),
                reason=(
                    "at_least_two_training_classes_required"
                ),
                training_classes=len(train_classes),
            )

            return {
                "embedding_training_status": "skipped",
                "embedding_training_results": metadata,
                "image_tracking": tracking_data,
            }

        # ----------------------------------------------------
        # CREATE CLASS MAPPING
        # ----------------------------------------------------

        class_names = sorted(train_classes.keys())

        class_mapping = {
            cattle_id: index
            for index, cattle_id in enumerate(class_names)
        }

        train_paths = []
        train_labels = []

        for cattle_id, images in train_classes.items():

            label = class_mapping[cattle_id]

            for image_path in images:
                train_paths.append(image_path)
                train_labels.append(label)

        val_paths = []
        val_labels = []

        # Only evaluate validation classes known to training.
        for cattle_id, images in val_classes.items():

            if cattle_id not in class_mapping:
                continue

            label = class_mapping[cattle_id]

            for image_path in images:
                val_paths.append(image_path)
                val_labels.append(label)

        if not train_paths:

            metadata = save_training_status(
                "skipped",
                skipped_at=datetime.now().isoformat(),
                reason="training_dataset_is_empty",
            )

            return {
                "embedding_training_status": "skipped",
                "embedding_training_results": metadata,
                "image_tracking": tracking_data,
            }

        if not val_paths:

            metadata = save_training_status(
                "skipped",
                skipped_at=datetime.now().isoformat(),
                reason=(
                    "no_validation_images_for_training_classes"
                ),
                training_images=len(train_paths),
                training_classes=len(train_classes),
            )

            return {
                "embedding_training_status": "skipped",
                "embedding_training_results": metadata,
                "image_tracking": tracking_data,
            }

        # ----------------------------------------------------
        # OUTPUT DIRECTORY
        # ----------------------------------------------------

        registration_id = state.get(
            "registration_id",
            datetime.now().strftime("%Y%m%d_%H%M%S"),
        )

        output_dir = (
            Path(EMBEDDING_OUTPUT_DIR)
            / registration_id
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        best_model_path = (
            output_dir / "best_embedding_model.keras"
        )

        last_model_path = (
            output_dir / "last_embedding_model.keras"
        )

        mapping_path = (
            output_dir / "class_mapping.json"
        )

        history_path = (
            output_dir / "training_history.json"
        )

        # ----------------------------------------------------
        # SAVE CLASS MAPPING
        # ----------------------------------------------------

        with open(
            mapping_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                class_mapping,
                file,
                indent=4,
            )

        # ----------------------------------------------------
        # CREATE DATASETS
        # ----------------------------------------------------

        tf.keras.utils.set_random_seed(SEED)

        train_dataset = make_dataset(
            train_paths,
            train_labels,
            training=True,
        )

        val_dataset = make_dataset(
            val_paths,
            val_labels,
            training=False,
        )

        # ----------------------------------------------------
        # BUILD MODEL
        # ----------------------------------------------------

        training_model, embedding_model, backbone = (
            build_models(
                num_classes=len(class_names)
            )
        )

        loss_function = (
            tf.keras.losses.SparseCategoricalCrossentropy(
                from_logits=True
            )
        )

        retrieval_callback = RetrievalCallback(
            embedding_model=embedding_model,
            val_paths=val_paths,
            val_labels=val_labels,
            best_model_path=best_model_path,
        )

        training_history = {
            "warmup": {},
            "fine_tuning": {},
        }

        # ----------------------------------------------------
        # UPDATE RUNNING STATUS WITH DATASET DETAILS
        # ----------------------------------------------------

        save_training_status(
            "running",
            training_images=len(train_paths),
            validation_images=len(val_paths),
            training_classes=len(train_classes),
            output_dir=str(output_dir.resolve()),
            class_mapping_path=str(mapping_path.resolve()),
        )

        print("Training images:", len(train_paths))
        print("Validation images:", len(val_paths))
        print("Training classes:", len(train_classes))
        print("Output directory:", output_dir)

        # ----------------------------------------------------
        # WARM-UP: FREEZE BACKBONE
        # ----------------------------------------------------

        print("\n========== WARM-UP TRAINING ==========")

        backbone.trainable = False

        training_model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=LR_WARMUP
            ),
            loss=loss_function,
        )

        warmup_callbacks = [
            retrieval_callback,
        ]

        warmup_history = training_model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=WARMUP_EPOCHS,
            callbacks=warmup_callbacks,
        )

        training_history["warmup"] = {
            key: [float(value) for value in values]
            for key, values in warmup_history.history.items()
        }

        # ----------------------------------------------------
        # FINE-TUNING: UNFREEZE BACKBONE
        # ----------------------------------------------------

        print("\n========== FINE-TUNING ==========")

        backbone.trainable = True

        # Keep BatchNormalization layers frozen.
        for layer in backbone.layers:

            if isinstance(
                layer,
                tf.keras.layers.BatchNormalization,
            ):
                layer.trainable = False

        training_model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=LR_FINETUNE
            ),
            loss=loss_function,
        )

        val_label_counts = np.unique(
            np.asarray(val_labels),
            return_counts=True,
        )[1]

        has_valid_retrieval = np.any(
            val_label_counts >= 2
        )

        monitor_metric = (
            "val_rank1"
            if has_valid_retrieval
            else "val_loss"
        )

        monitor_mode = (
            "max"
            if has_valid_retrieval
            else "min"
        )

        fine_tune_callbacks = [
            retrieval_callback,

            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor_metric,
                factor=0.5,
                patience=3,
                mode=monitor_mode,
                min_lr=1e-7,
                verbose=1,
            ),

            tf.keras.callbacks.EarlyStopping(
                monitor=monitor_metric,
                patience=7,
                mode=monitor_mode,
                restore_best_weights=True,
                verbose=1,
            ),
        ]

        fine_tune_history = training_model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=FINETUNE_EPOCHS,
            callbacks=fine_tune_callbacks,
        )

        training_history["fine_tuning"] = {
            key: [float(value) for value in values]
            for key, values in fine_tune_history.history.items()
        }

        # ----------------------------------------------------
        # SAVE LAST MODEL
        # ----------------------------------------------------

        embedding_model.save(last_model_path)

        # If retrieval evaluation could not produce Rank-1,
        # use the final trained embedding model as the best
        # available model for this run.
        if not retrieval_callback.has_valid_metric:

            embedding_model.save(best_model_path)

        # ----------------------------------------------------
        # SAVE TRAINING HISTORY
        # ----------------------------------------------------

        with open(
            history_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                training_history,
                file,
                indent=4,
            )

        # ----------------------------------------------------
        # MARK TRAINING AS COMPLETED
        # ----------------------------------------------------

        completed_at = datetime.now().isoformat()

        metadata = save_training_status(
            "completed",
            completed_at=completed_at,
            training_images=len(train_paths),
            validation_images=len(val_paths),
            training_classes=len(train_classes),
            class_mapping_path=str(mapping_path.resolve()),
            best_model_path=str(best_model_path.resolve()),
            last_model_path=str(last_model_path.resolve()),
            history_path=str(history_path.resolve()),
            best_validation_rank1=(
                retrieval_callback.best_rank1
                if retrieval_callback.has_valid_metric
                else None
            ),
            best_validation_rank5=(
                retrieval_callback.best_rank5
                if retrieval_callback.has_valid_metric
                else None
            ),
            retrieval_metric_available=(
                retrieval_callback.has_valid_metric
            ),
        )

        print("\n========== EMBEDDING TRAINING SUMMARY ==========")
        print("Training status: completed")
        print("Best model:", best_model_path)
        print("Last model:", last_model_path)
        print(
            "Best validation Rank-1:",
            metadata["best_validation_rank1"],
        )

        return {
            "embedding_training_status": "completed",
            "embedding_training_results": metadata,
            "image_tracking": tracking_data,
        }

    # ========================================================
    # HANDLE ALL TRAINING FAILURES
    # ========================================================

    except Exception as exc:

        error_message = (
            f"Embedding training failed: {exc}"
        )

        print(error_message)

        metadata = save_training_status(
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
            "embedding_training_status": "failed",
            "embedding_training_results": metadata,
            "image_tracking": tracking_data,
            "errors": (
                list(state.get("errors", []))
                + [error_message]
            ),
        }


# ============================================================
# CONDITIONAL ROUTING
# ============================================================

def should_train_embedding(state):

    added_images = state.get(
        "dataset_merge_added_images",
        [],
    )

    return (
        "train"
        if len(added_images) > 0
        else "skip"
    )


# ============================================================
# TRAINING SKIPPED NODE
# ============================================================

def embedding_training_skipped_node(state):

    tracking_data = state.get("image_tracking")

    tracking_path = state.get(
        "tracking_report_path"
    )

    if (
        not isinstance(tracking_data, dict)
        or "images" not in tracking_data
    ):
        raise ValueError(
            "Valid image_tracking data is missing from state."
        )

    if not tracking_path:
        raise ValueError(
            "tracking_report_path is missing from state."
        )

    skipped_at = datetime.now().isoformat()

    metadata = {
        "status": "skipped",
        "reason": "no_images_added_to_dataset",
        "images_added": 0,
        "skipped_at": skipped_at,
        "updated_at": skipped_at,
    }

    tracking_data["embedding_training"] = metadata

    save_tracking(
        tracking_data,
        tracking_path,
    )

    print(
        "\nEmbedding training skipped: "
        "no images were added to the dataset."
    )

    return {
        "embedding_training_status": "skipped",
        "embedding_training_results": metadata,
        "image_tracking": tracking_data,
    }