import json
import logging

from pathlib import Path

from verification.config import (
    EMBEDDING_DIR,
    SVM_DIR,
)

logger = logging.getLogger(__name__)


# ============================================================
# JSON LOADER
# ============================================================

def load_json(path: Path) -> dict:

    if not path.exists():
        raise FileNotFoundError(
            f"Required JSON file not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not data:
        raise ValueError(
            f"Invalid or empty JSON mapping: {path}"
        )

    return data


# ============================================================
# VALIDATE REGISTRATION ARTIFACTS
# ============================================================

def validate_registration(registration_id: str) -> dict:
    """
    Validate all artifacts belonging to one registration.

    Every artifact must belong to the same registration ID.
    """

    embedding_run_dir = EMBEDDING_DIR / registration_id
    svm_run_dir = SVM_DIR / registration_id

    # --------------------------------------------------------
    # Expected artifact paths
    # --------------------------------------------------------

    embedding_model_path = (
        embedding_run_dir / "best_embedding_model.keras"
    )

    class_mapping_path = (
        embedding_run_dir / "class_mapping.json"
    )

    svm_model_path = (
        svm_run_dir / "svm_model.joblib"
    )

    idx_to_class_path = (
        svm_run_dir / "idx_to_class.json"
    )

    chosen_tsep_path = (
        svm_run_dir / "chosen_tsep.json"
    )

    required_files = {
        "embedding model": embedding_model_path,
        "class mapping": class_mapping_path,
        "SVM model": svm_model_path,
        "index mapping": idx_to_class_path,
        "SVM threshold": chosen_tsep_path,
    }

    # --------------------------------------------------------
    # Check required files
    # --------------------------------------------------------

    for artifact_name, artifact_path in required_files.items():

        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Missing {artifact_name}: {artifact_path}"
            )

        if artifact_path.stat().st_size == 0:
            raise ValueError(
                f"Empty {artifact_name}: {artifact_path}"
            )

    # --------------------------------------------------------
    # Load mappings
    # --------------------------------------------------------

    class_mapping = load_json(class_mapping_path)

    idx_to_class = load_json(idx_to_class_path)

    # Expected class_mapping:
    # {
    #     "cattle_001": 0,
    #     "cattle_002": 1
    # }

    # Expected idx_to_class:
    # {
    #     "0": "cattle_001",
    #     "1": "cattle_002"
    # }

    normalized_class_mapping = {}

    for cattle_id, class_index in class_mapping.items():

        try:
            normalized_class_mapping[cattle_id] = int(class_index)
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid class index for {cattle_id}"
            )

    normalized_idx_to_class = {}

    for class_index, cattle_id in idx_to_class.items():

        try:
            normalized_idx_to_class[int(class_index)] = cattle_id
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid index in idx_to_class: {class_index}"
            )

    # --------------------------------------------------------
    # Ensure both mappings describe the same classes
    # --------------------------------------------------------

    expected_mapping = {
        class_index: cattle_id
        for cattle_id, class_index
        in normalized_class_mapping.items()
    }

    if expected_mapping != normalized_idx_to_class:
        raise ValueError(
            "class_mapping.json and idx_to_class.json "
            "do not match."
        )

    # --------------------------------------------------------
    # Load selected SVM threshold
    # --------------------------------------------------------

    chosen_tsep = load_json(chosen_tsep_path)

    if "t_sep" not in chosen_tsep:
        raise ValueError(
            f"'t_sep' missing from {chosen_tsep_path}"
        )

    try:
        t_sep = float(chosen_tsep["t_sep"])
    except (TypeError, ValueError):
        raise ValueError(
            "Invalid t_sep value in chosen_tsep.json"
        )

    import math

    if not math.isfinite(t_sep) or t_sep < 0:
        raise ValueError(
            f"Invalid SVM threshold: {t_sep}"
        )

    # --------------------------------------------------------
    # Return validated artifact information
    # --------------------------------------------------------

    return {
        "registration_id": registration_id,

        "embedding_model_path": str(
            embedding_model_path.resolve()
        ),

        "class_mapping_path": str(
            class_mapping_path.resolve()
        ),

        "svm_model_path": str(
            svm_model_path.resolve()
        ),

        "idx_to_class_path": str(
            idx_to_class_path.resolve()
        ),

        "chosen_tsep_path": str(
            chosen_tsep_path.resolve()
        ),

        "chosen_tsep": t_sep,

        "number_of_classes": len(class_mapping),
    }


# ============================================================
# FIND LATEST COMPLETE REGISTRATION
# ============================================================

def get_latest_registration_artifacts() -> dict:
    """
    Automatically select the newest registration with
    a complete and internally consistent artifact set.

    If the newest registration is incomplete, try the
    previous registration.
    """

    if not EMBEDDING_DIR.is_dir():
        raise FileNotFoundError(
            f"Embedding directory not found: {EMBEDDING_DIR}"
        )

    if not SVM_DIR.is_dir():
        raise FileNotFoundError(
            f"SVM directory not found: {SVM_DIR}"
        )

    registration_dirs = sorted(
        [
            path
            for path in EMBEDDING_DIR.iterdir()
            if path.is_dir()
            and path.name.startswith("registration_")
        ],
        key=lambda path: path.name,
        reverse=True,
    )

    if not registration_dirs:
        raise FileNotFoundError(
            "No registration folders found."
        )

    rejected_registrations = []

    for registration_dir in registration_dirs:

        registration_id = registration_dir.name

        try:

            artifacts = validate_registration(
                registration_id
            )

            logger.info(
                "Selected registration: %s",
                registration_id
            )

            return artifacts

        except Exception as exc:

            reason = str(exc)

            rejected_registrations.append({
                "registration_id": registration_id,
                "reason": reason,
            })

            logger.warning(
                "Skipping registration %s: %s",
                registration_id,
                reason,
            )

    # --------------------------------------------------------
    # No complete registration found
    # --------------------------------------------------------

    error_details = "\n".join(
        f"- {item['registration_id']}: {item['reason']}"
        for item in rejected_registrations
    )

    raise RuntimeError(
        "No complete and valid registration was found.\n"
        f"Checked registrations:\n{error_details}"
    )


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    artifacts = get_latest_registration_artifacts()

    print("\n========== SELECTED REGISTRATION ==========")

    for key, value in artifacts.items():
        print(f"{key}: {value}")

    print("============================================")