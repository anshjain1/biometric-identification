import joblib
import numpy as np
import json

from pathlib import Path


# ============================================================
# LOAD JSON
# ============================================================

def load_json(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"JSON file not found: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


# ============================================================
# DECISION SCORES
# ============================================================

def get_decision_scores(clf, embeddings):
    """
    Return scores in the same order as clf.classes_.
    """

    scores = clf.decision_function(
        embeddings
    )

    scores = np.asarray(scores)

    # Handle binary classification
    if scores.ndim == 1:

        if len(clf.classes_) != 2:
            raise ValueError(
                "Unexpected one-dimensional SVM scores."
            )

        scores = np.column_stack(
            [-scores, scores]
        )

    if scores.ndim != 2:
        raise ValueError(
            f"Unexpected SVM score shape: {scores.shape}"
        )

    if scores.shape[1] != len(clf.classes_):
        raise ValueError(
            "SVM score columns do not match clf.classes_."
        )

    if not np.all(np.isfinite(scores)):
        raise ValueError(
            "SVM scores contain NaN or infinite values."
        )

    return scores


# ============================================================
# SVM PREDICTION NODE
# ============================================================

def svm_prediction_node(state):

    print("\n========== SVM PREDICTION ==========")

    try:

        # ----------------------------------------------------
        # GET ARTIFACT PATHS
        # ----------------------------------------------------

        svm_model_path = state.get(
            "svm_model_path"
        )

        idx_to_class_path = state.get(
            "idx_to_class_path"
        )

        chosen_tsep_path = state.get(
            "chosen_tsep_path"
        )

        if not svm_model_path:
            raise ValueError(
                "svm_model_path is missing."
            )

        if not idx_to_class_path:
            raise ValueError(
                "idx_to_class_path is missing."
            )

        if not chosen_tsep_path:
            raise ValueError(
                "chosen_tsep_path is missing."
            )

        for path in (
            svm_model_path,
            idx_to_class_path,
            chosen_tsep_path,
        ):

            if not Path(path).is_file():
                raise FileNotFoundError(
                    f"Required artifact not found: {path}"
                )

        # ----------------------------------------------------
        # GET QUERY EMBEDDING
        # ----------------------------------------------------

        embedding = state.get(
            "query_embedding"
        )

        if embedding is None:
            raise ValueError(
                "query_embedding is missing."
            )

        embedding = np.asarray(
            embedding,
            dtype=np.float32,
        )

        if embedding.ndim != 2 or embedding.shape[0] != 1:
            raise ValueError(
                f"Unexpected query embedding shape: "
                f"{embedding.shape}"
            )

        if not np.all(np.isfinite(embedding)):
            raise ValueError(
                "Query embedding contains invalid values."
            )

        # ----------------------------------------------------
        # LOAD SVM
        # ----------------------------------------------------

        print("Loading SVM model...")

        clf = joblib.load(
            svm_model_path
        )

        # ----------------------------------------------------
        # LOAD CLASS MAPPING
        # ----------------------------------------------------

        idx_to_class = load_json(
            idx_to_class_path
        )

        # Convert JSON string keys into integer keys
        idx_to_class = {
            int(index): cattle_id
            for index, cattle_id
            in idx_to_class.items()
        }

        # ----------------------------------------------------
        # LOAD T_SEP
        # ----------------------------------------------------

        chosen_tsep = load_json(
            chosen_tsep_path
        )

        t_sep = float(
            chosen_tsep["t_sep"]
        )

        if not np.isfinite(t_sep) or t_sep < 0:
            raise ValueError(
                f"Invalid T_sep value: {t_sep}"
            )

        # ----------------------------------------------------
        # CHECK MODEL COMPATIBILITY
        # ----------------------------------------------------

        if embedding.shape[1] != clf.estimators_[0].n_features_in_:
            raise ValueError(
                "Query embedding dimension does not match "
                "the SVM training embedding dimension."
            )

        if len(clf.classes_) != len(idx_to_class):
            raise ValueError(
                "SVM class count does not match "
                "idx_to_class mapping."
            )

        for class_index in clf.classes_:

            if int(class_index) not in idx_to_class:
                raise ValueError(
                    f"SVM class index {class_index} "
                    "is missing from idx_to_class."
                )

        # ----------------------------------------------------
        # GET DECISION SCORES
        # ----------------------------------------------------

        print("Calculating SVM decision scores...")

        scores = get_decision_scores(
            clf,
            embedding,
        )

        # ----------------------------------------------------
        # RANK CANDIDATES
        # ----------------------------------------------------

        sorted_indices = np.argsort(
            -scores[0]
        )

        top_candidates = []

        for column_index in sorted_indices:

            class_index = int(
                clf.classes_[column_index]
            )

            cattle_id = idx_to_class[
                class_index
            ]

            score = float(
                scores[0, column_index]
            )

            top_candidates.append({
                "cattle_id": cattle_id,
                "class_index": class_index,
                "score": score,
            })

        if len(top_candidates) < 2:
            raise ValueError(
                "At least two SVM candidates are required "
                "to calculate the decision margin."
            )

        # ----------------------------------------------------
        # TOP-1 / TOP-2
        # ----------------------------------------------------

        top1 = top_candidates[0]
        top2 = top_candidates[1]

        top1_score = top1["score"]
        top2_score = top2["score"]

        margin = (
            top1_score - top2_score
        )

        # ----------------------------------------------------
        # ACCEPTANCE DECISION
        # ----------------------------------------------------

        accepted = (
            margin >= t_sep
        )

        print("\n========== SVM RESULT ==========")

        print(
            "Top-1 cattle ID:",
            top1["cattle_id"],
        )

        print(
            "Top-2 cattle ID:",
            top2["cattle_id"],
        )

        print(
            f"Top-1 score: {top1_score:.6f}"
        )

        print(
            f"Top-2 score: {top2_score:.6f}"
        )

        print(
            f"Margin: {margin:.6f}"
        )

        print(
            f"T_sep: {t_sep:.6f}"
        )

        print(
            "Decision:",
            "ACCEPTED" if accepted else "AMBIGUOUS",
        )

        # ----------------------------------------------------
        # RETURN STATE
        # ----------------------------------------------------

        if accepted:

            return {
                "svm_scores": scores[0].tolist(),

                "svm_candidates": top_candidates[:5],

                "predicted_cattle_id": (
                    top1["cattle_id"]
                ),

                "top1_score": top1_score,
                "top2_score": top2_score,
                "score_margin": float(margin),

                "verification_status": "accepted",

                "verification_result": (
                    top1["cattle_id"]
                ),

                "verification_method": "svm",

                "verification_confidence": (
                    float(margin)
                ),
                "svm_status": "accepted",
                "svm_prediction": top1["cattle_id"],
            }

        # Ambiguous result: preserve candidates for Ollama later
        return {
            "svm_scores": scores[0].tolist(),

            "svm_candidates": top_candidates[:5],

            "predicted_cattle_id": None,

            "top1_score": top1_score,
            "top2_score": top2_score,
            "score_margin": float(margin),

            "verification_status": "ambiguous",

            "verification_result": None,

            "verification_method": "svm_ambiguous",

            "verification_confidence": (
                float(margin)
            ),

            # These are the initial candidates
            # that Ollama can compare later.
             "vlm_candidates": top_candidates[:2],
            #"vlm_candidates": top_candidates[:5],

            "vlm_status": "pending",
            "svm_status": "ambiguous",
            "svm_prediction": None,
        }

    except Exception as exc:

        error_message = (
            f"SVM prediction failed: {exc}"
        )

        print(error_message)

        return {
            "verification_status": "failed",

            "verification_result": None,

            "svm_status": "failed",

            "errors": (
                list(state.get("errors", []))
                + [error_message]
            ),
        }