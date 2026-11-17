import csv
import json
import logging
import time

from datetime import datetime
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    classification_report,
)

# IMPORTANT:
# Import Triton before the verification graph.
# This preserves the import-order workaround for TensorFlow/PyTorch.
import triton

from verification.graphs.verification_graph import run_verification


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

TEST_DATASET_DIR = Path(
    "/home/cse/.Documents/BTP/data/dataset/test"
)

REPORT_ROOT = PROJECT_DIR / "outputs" / "verification" / "evaluation"

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

INPUT_TYPE = "muzzle"

SPECIAL_LABELS = [
    "NOT_FOUND",
    "INCONCLUSIVE",
    "FAILED",
    "OTHER",
]


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# DATASET DISCOVERY
# ============================================================

def discover_test_images():
    """
    Discover all test images.

    Expected structure:

        test/
            001/
                image1.jpg
                image2.jpg
            002/
                image1.jpg
                image2.jpg

    Folder name is the ground-truth cattle ID.
    """

    if not TEST_DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Test dataset directory not found: {TEST_DATASET_DIR}"
        )

    samples = []

    cattle_folders = sorted(
        [
            folder
            for folder in TEST_DATASET_DIR.iterdir()
            if folder.is_dir()
        ],
        key=lambda folder: folder.name,
    )

    for cattle_folder in cattle_folders:

        ground_truth = cattle_folder.name

        images = sorted(
            [
                image
                for image in cattle_folder.rglob("*")
                if image.is_file()
                and image.suffix.lower() in SUPPORTED_EXTENSIONS
            ],
            key=lambda image: str(image).lower(),
        )

        for image_path in images:

            samples.append(
                {
                    "image_path": str(image_path.resolve()),
                    "ground_truth": ground_truth,
                }
            )

    return samples


# ============================================================
# RESULT EXTRACTION
# ============================================================

def extract_graph_state(result):
    """
    Extract the final state returned by run_verification().

    Normally run_verification returns the graph state directly.
    The additional checks support wrapped result dictionaries.
    """

    if not isinstance(result, dict):
        raise TypeError(
            "run_verification() did not return a dictionary. "
            f"Received: {type(result).__name__}"
        )

    if isinstance(result.get("final_state"), dict):
        return result["final_state"]

    if isinstance(result.get("state"), dict):
        return result["state"]

    return result


def normalize_prediction(state):
    """
    Convert graph output into a consistent evaluation prediction.

    Only accepted results are treated as cattle-ID predictions.
    """

    status = str(
        state.get("verification_status", "failed")
    ).lower()

    result = state.get("verification_result")

    method = state.get(
        "verification_method",
        "unknown",
    )

    if status == "accepted" and result is not None:

        prediction = str(result)

        return prediction, "accepted", str(method)

    if status in {"not_found", "not-found"}:

        return "NOT_FOUND", "not_found", str(method)

    if status in {"inconclusive", "not_sure", "not_sure"}:

        return "INCONCLUSIVE", "inconclusive", str(method)

    if status == "failed":

        return "FAILED", "failed", str(method)

    return "OTHER", status, str(method)


# ============================================================
# SINGLE IMAGE VERIFICATION
# ============================================================

def verify_single_image(sample, index, total):
    """
    Invoke the LangGraph verification pipeline for one image.
    """

    image_path = sample["image_path"]
    ground_truth = sample["ground_truth"]

    logger.info(
        "[%d/%d] Verifying: %s | Actual ID: %s",
        index,
        total,
        Path(image_path).name,
        ground_truth,
    )

    start_time = time.perf_counter()

    try:

        graph_result = run_verification(
            input_image_path=image_path,
            input_type=INPUT_TYPE,
        )

        elapsed_time = time.perf_counter() - start_time

        state = extract_graph_state(graph_result)

        prediction, status, method = normalize_prediction(state)

        candidates = state.get("svm_candidates", [])

        top_candidate = (
            candidates[0]
            if candidates
            else {}
        )

        errors = state.get("errors", [])

        record = {
            "image_path": image_path,
            "image_name": Path(image_path).name,
            "actual_id": ground_truth,
            "predicted_id": prediction,
            "verification_status": status,
            "verification_method": method,
            "is_correct": prediction == ground_truth,
            "elapsed_seconds": round(elapsed_time, 4),

            "score_margin": state.get(
                "verification_confidence"
            ),

            "svm_top_candidate": top_candidate.get(
                "cattle_id"
            ),

            "svm_top_score": top_candidate.get(
                "score"
            ),

            "vlm_status": state.get(
                "vlm_status"
            ),

            "vlm_decision": state.get(
                "vlm_result"
            ),

            "vlm_reason": state.get(
                "vlm_reason"
            ),

            "vlm_reference_a": state.get(
                "vlm_reference_a_path"
            ),

            "vlm_reference_b": state.get(
                "vlm_reference_b_path"
            ),

            "errors": " | ".join(
                str(error) for error in errors
            ),
        }

        logger.info(
            "Actual=%s | Predicted=%s | Status=%s | "
            "Method=%s | Time=%.2fs",
            ground_truth,
            prediction,
            status,
            method,
            elapsed_time,
        )

        return record

    except Exception as exc:

        elapsed_time = time.perf_counter() - start_time

        logger.exception(
            "Verification failed for %s",
            image_path,
        )

        return {
            "image_path": image_path,
            "image_name": Path(image_path).name,
            "actual_id": ground_truth,
            "predicted_id": "FAILED",
            "verification_status": "failed",
            "verification_method": "exception",
            "is_correct": False,
            "elapsed_seconds": round(elapsed_time, 4),
            "score_margin": None,
            "svm_top_candidate": None,
            "svm_top_score": None,
            "vlm_status": None,
            "vlm_decision": None,
            "vlm_reason": None,
            "vlm_reference_a": None,
            "vlm_reference_b": None,
            "errors": str(exc),
        }


# ============================================================
# EVALUATION METRICS
# ============================================================

def calculate_metrics(records, cattle_ids):

    y_true = [
        record["actual_id"]
        for record in records
    ]

    y_pred = [
        record["predicted_id"]
        for record in records
    ]

    total = len(records)

    accepted_records = [
        record
        for record in records
        if record["verification_status"] == "accepted"
    ]

    correct_records = [
        record
        for record in records
        if record["is_correct"]
    ]

    incorrect_accepted = [
        record
        for record in accepted_records
        if not record["is_correct"]
    ]

    status_counts = Counter(
        record["verification_status"]
        for record in records
    )

    method_counts = Counter(
        record["verification_method"]
        for record in records
    )

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(y_true, y_pred)

    coverage = (
        len(accepted_records) / total
        if total else 0
    )

    selective_accuracy = (
        len([r for r in accepted_records if r["is_correct"]])
        / len(accepted_records)
        if accepted_records else 0
    )

    error_rate = (
        1 - accuracy
        if total else 0
    )

    # --------------------------------------------------------
    # Precision, recall and F1
    # --------------------------------------------------------

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=cattle_ids,
            average=None,
            zero_division=0,
        )
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=cattle_ids,
            average="macro",
            zero_division=0,
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=cattle_ids,
            average="weighted",
            zero_division=0,
        )
    )

    per_class_metrics = {}

    for index, cattle_id in enumerate(cattle_ids):

        per_class_metrics[cattle_id] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1_score": float(f1[index]),
            "support": int(y_true.count(cattle_id)),
        }

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    confusion_labels = cattle_ids + SPECIAL_LABELS

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=confusion_labels,
    )

    # --------------------------------------------------------
    # Timing metrics
    # --------------------------------------------------------

    timings = [
        record["elapsed_seconds"]
        for record in records
    ]

    average_time = (
        float(np.mean(timings))
        if timings else 0
    )

    minimum_time = (
        float(np.min(timings))
        if timings else 0
    )

    maximum_time = (
        float(np.max(timings))
        if timings else 0
    )

    # --------------------------------------------------------
    # SVM and VLM breakdown
    # --------------------------------------------------------

    svm_only = [
        record
        for record in records
        if record["verification_method"] == "svm"
    ]

    svm_vlm = [
        record
        for record in records
        if record["verification_method"] == "svm_vlm"
    ]

    vlm_triggered = [
        record
        for record in records
        if record.get("vlm_status") not in (
            None,
            "not_started",
        )
    ]

    metrics = {

        "dataset": {
            "dataset_directory": str(TEST_DATASET_DIR),
            "total_images": total,
            "total_cattle_ids": len(cattle_ids),
            "cattle_ids": cattle_ids,
        },

        "overall": {
            "accuracy": float(accuracy),
            "accuracy_percentage": float(accuracy * 100),

            "error_rate": float(error_rate),

            "total_correct": len(correct_records),
            "total_incorrect": total - len(correct_records),

            "accepted": len(accepted_records),
            "incorrect_accepted": len(incorrect_accepted),

            "not_found": status_counts["not_found"],
            "inconclusive": status_counts["inconclusive"],
            "failed": status_counts["failed"],

            "coverage": float(coverage),
            "coverage_percentage": float(coverage * 100),

            "selective_accuracy": float(selective_accuracy),
            "selective_accuracy_percentage": float(
                selective_accuracy * 100
            ),
        },

        "classification": {
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),

            "weighted_precision": float(weighted_precision),
            "weighted_recall": float(weighted_recall),
            "weighted_f1": float(weighted_f1),

            "per_class": per_class_metrics,
        },

        "pipeline": {
            "method_counts": dict(method_counts),
            "status_counts": dict(status_counts),

            "svm_only_count": len(svm_only),
            "svm_vlm_count": len(svm_vlm),
            "vlm_triggered_count": len(vlm_triggered),

            "svm_only_accuracy": (
                float(np.mean([
                    record["is_correct"]
                    for record in svm_only
                ]))
                if svm_only else None
            ),

            "svm_vlm_accuracy": (
                float(np.mean([
                    record["is_correct"]
                    for record in svm_vlm
                ]))
                if svm_vlm else None
            ),
        },

        "timing": {
            "average_seconds": average_time,
            "minimum_seconds": minimum_time,
            "maximum_seconds": maximum_time,
            "total_seconds": float(sum(timings)),
        },

        "confusion_matrix": {
            "labels": confusion_labels,
            "values": matrix.tolist(),
        },
    }

    return metrics


# ============================================================
# REPORT GENERATION
# ============================================================

def save_csv(path, records):

    if not records:
        return

    fieldnames = list(records[0].keys())

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(records)


def save_confusion_matrix(path, metrics):

    labels = metrics["confusion_matrix"]["labels"]
    values = metrics["confusion_matrix"]["values"]

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(["Actual / Predicted"] + labels)

        for label, row in zip(labels, values):

            writer.writerow([label] + row)


def save_json(path, data):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            default=str,
        )


def save_text_report(path, metrics):

    overall = metrics["overall"]
    classification = metrics["classification"]
    pipeline = metrics["pipeline"]
    timing = metrics["timing"]

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write("=" * 65 + "\n")
        file.write("CATTLE MUZZLE VERIFICATION EVALUATION REPORT\n")
        file.write("=" * 65 + "\n\n")

        file.write("DATASET\n")
        file.write("-" * 65 + "\n")

        file.write(
            f"Dataset directory: "
            f"{metrics['dataset']['dataset_directory']}\n"
        )

        file.write(
            f"Total images: "
            f"{metrics['dataset']['total_images']}\n"
        )

        file.write(
            f"Total cattle IDs: "
            f"{metrics['dataset']['total_cattle_ids']}\n\n"
        )

        file.write("OVERALL PERFORMANCE\n")
        file.write("-" * 65 + "\n")

        for key, value in overall.items():

            file.write(f"{key}: {value}\n")

        file.write("\nCLASSIFICATION METRICS\n")
        file.write("-" * 65 + "\n")

        for key, value in classification.items():

            if key != "per_class":
                file.write(f"{key}: {value}\n")

        file.write("\nPER-CATTLE PERFORMANCE\n")
        file.write("-" * 65 + "\n")

        for cattle_id, values in classification["per_class"].items():

            file.write(
                f"\nCattle ID: {cattle_id}\n"
            )

            for metric_name, metric_value in values.items():

                file.write(
                    f"  {metric_name}: {metric_value}\n"
                )

        file.write("\nPIPELINE BREAKDOWN\n")
        file.write("-" * 65 + "\n")

        for key, value in pipeline.items():

            file.write(f"{key}: {value}\n")

        file.write("\nTIMING\n")
        file.write("-" * 65 + "\n")

        for key, value in timing.items():

            file.write(f"{key}: {value}\n")

        file.write("\nCONFUSION MATRIX\n")
        file.write("-" * 65 + "\n")

        labels = metrics["confusion_matrix"]["labels"]
        matrix = metrics["confusion_matrix"]["values"]

        file.write(
            "Rows = actual identities; columns = predicted identities.\n\n"
        )

        file.write(
            "Actual / Predicted".ljust(20)
            + " ".join(label.rjust(12) for label in labels)
            + "\n"
        )

        for label, row in zip(labels, matrix):

            file.write(
                label.ljust(20)
                + " ".join(str(value).rjust(12) for value in row)
                + "\n"
            )


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("CATTLE MUZZLE VERIFICATION EVALUATION")
    print("=" * 65)

    print("\nDiscovering test images...")

    samples = discover_test_images()

    if not samples:
        raise RuntimeError(
            f"No supported images found in {TEST_DATASET_DIR}"
        )

    cattle_ids = sorted(
        set(sample["ground_truth"] for sample in samples)
    )

    print(f"\nDataset: {TEST_DATASET_DIR}")
    print(f"Total cattle IDs: {len(cattle_ids)}")
    print(f"Total test images: {len(samples)}")

    print("\nCattle IDs:")

    for cattle_id in cattle_ids:
        print(f"  {cattle_id}")

    # --------------------------------------------------------
    # Run verification for every image
    # --------------------------------------------------------

    records = []

    print("\nStarting image-by-image verification...\n")

    for index, sample in enumerate(samples, start=1):

        record = verify_single_image(
            sample=sample,
            index=index,
            total=len(samples),
        )

        records.append(record)

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    print("\nCalculating evaluation metrics...")

    metrics = calculate_metrics(
        records=records,
        cattle_ids=cattle_ids,
    )

    # --------------------------------------------------------
    # Create timestamped report directory
    # --------------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    report_dir = REPORT_ROOT / f"evaluation_{timestamp}"

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    save_csv(
        report_dir / "image_results.csv",
        records,
    )

    save_confusion_matrix(
        report_dir / "confusion_matrix.csv",
        metrics,
    )

    save_json(
        report_dir / "metrics.json",
        metrics,
    )

    save_text_report(
        report_dir / "evaluation_report.txt",
        metrics,
    )

    # --------------------------------------------------------
    # Final console summary
    # --------------------------------------------------------

    overall = metrics["overall"]
    timing = metrics["timing"]

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)

    print(
        f"\nTotal images       : "
        f"{metrics['dataset']['total_images']}"
    )

    print(
        f"Correct            : "
        f"{overall['total_correct']}"
    )

    print(
        f"Incorrect          : "
        f"{overall['total_incorrect']}"
    )

    print(
        f"Accuracy           : "
        f"{overall['accuracy_percentage']:.2f}%"
    )

    print(
        f"Macro F1           : "
        f"{metrics['classification']['macro_f1']:.4f}"
    )

    print(
        f"Weighted F1        : "
        f"{metrics['classification']['weighted_f1']:.4f}"
    )

    print(
        f"Coverage           : "
        f"{overall['coverage_percentage']:.2f}%"
    )

    print(
        f"Selective accuracy : "
        f"{overall['selective_accuracy_percentage']:.2f}%"
    )

    print(
        f"Average time/image : "
        f"{timing['average_seconds']:.2f} seconds"
    )

    print(
        f"Total time         : "
        f"{timing['total_seconds']:.2f} seconds"
    )

    print("\nPipeline breakdown:")

    for method, count in metrics["pipeline"]["method_counts"].items():

        print(f"  {method}: {count}")

    print("\nReport files saved in:")

    print(report_dir.resolve())

    print("\nGenerated files:")

    for file in sorted(report_dir.iterdir()):

        print(f"  {file.name}")

    print("\n" + "=" * 65)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()