import numpy as np
import tensorflow as tf

from pathlib import Path
from functools import lru_cache


# ============================================================
# CONFIGURATION
# ============================================================

# Must match registration/SVM training configuration

IMG_H = 320
IMG_W = 480


# ============================================================
# EMBEDDING MODEL LOADER
# ============================================================

@lru_cache(maxsize=1)
def load_embedding_model(embedding_model_path):
    """
    Load the embedding model once.

    The cached model is reused for subsequent images.
    """

    print("\nLoading embedding model for the first time...")

    model = tf.keras.models.load_model(
        embedding_model_path,
        compile=False,
    )

    print("Embedding model loaded successfully.")

    return model


# ============================================================
# IMAGE LOADER
# ============================================================

def load_query_image(image_path):
    """
    Load one normalized muzzle image.

    Must match the image loading logic used during
    SVM training.
    """

    image_path = str(image_path)

    image = tf.io.read_file(image_path)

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

    image = tf.cast(
        image,
        tf.float32,
    )

    # Do not divide by 255.
    # This matches the SVM training image loader.

    image = tf.expand_dims(
        image,
        axis=0,
    )

    return image


# ============================================================
# EMBEDDING EXTRACTION NODE
# ============================================================

def embedding_extraction_node(state):

    print("\n========== EMBEDDING EXTRACTION ==========")

    try:

        normalized_image_path = state.get(
            "normalized_image_path"
        )

        embedding_model_path = state.get(
            "embedding_model_path"
        )

        if not normalized_image_path:
            raise ValueError(
                "normalized_image_path is missing."
            )

        if not embedding_model_path:
            raise ValueError(
                "embedding_model_path is missing."
            )

        if not Path(normalized_image_path).is_file():
            raise FileNotFoundError(
                f"Normalized image not found: "
                f"{normalized_image_path}"
            )

        if not Path(embedding_model_path).is_file():
            raise FileNotFoundError(
                f"Embedding model not found: "
                f"{embedding_model_path}"
            )

        # ----------------------------------------------------
        # LOAD IMAGE
        # ----------------------------------------------------

        image = load_query_image(
            normalized_image_path
        )

        # ----------------------------------------------------
        # LOAD OR REUSE EMBEDDING MODEL
        # ----------------------------------------------------

        model_path = str(
            Path(embedding_model_path).resolve()
        )

        embedding_model = load_embedding_model(
            model_path
        )

        # ----------------------------------------------------
        # EXTRACT EMBEDDING
        # ----------------------------------------------------

        print("Extracting query embedding...")

        # Direct model inference avoids the additional
        # overhead of Keras model.predict().

        embedding = embedding_model(
            image,
            training=False,
        )

        embedding = np.asarray(
            embedding,
            dtype=np.float32,
        )

        if embedding.ndim != 2 or embedding.shape[0] != 1:
            raise ValueError(
                f"Unexpected embedding shape: {embedding.shape}"
            )

        if not np.all(np.isfinite(embedding)):
            raise ValueError(
                "Embedding contains NaN or infinite values."
            )

        print(
            "Embedding shape:",
            embedding.shape,
        )

        print("Embedding extraction completed.")

        return {
            "query_embedding": embedding,
            "embedding_status": "completed",
        }

    except Exception as exc:

        error_message = (
            f"Embedding extraction failed: {exc}"
        )

        print(error_message)

        return {
            "embedding_status": "failed",
            "verification_status": "failed",
            "errors": (
                list(state.get("errors", []))
                + [error_message]
            ),
        }