from pathlib import Path
from verification.vlm_fallback import compare_candidates

PROJECT_DIR = Path(__file__).resolve().parent


def find_image(directory):
    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    images = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )

    if not images:
        raise FileNotFoundError(
            f"No images found in: {directory}"
        )

    return str(images[0])


def run_test(query_image, best_1_image, best_2_image):
    query_image = PROJECT_DIR / query_image
    best_1_image = PROJECT_DIR / best_1_image
    best_2_image = PROJECT_DIR / best_2_image

    competitor_a = find_image(best_1_image)
    competitor_b = find_image(best_2_image)

    print("\n========== VLM TEST INPUT ==========")
    print("Test image:", query_image)
    print("Best candidate 1:", competitor_a)
    print("Best candidate 2:", competitor_b)

    result = compare_candidates(
        query_image_path=str(query_image),
        competitor_a_path=competitor_a,
        competitor_b_path=competitor_b,
    )

    print("\n========== FINAL VLM RESULT ==========")
    print(result)
    print("Actual VLM decision:", result["decision"])
    print("======================================\n")


# IMPORTANT: Keep this block outside run_test()
if __name__ == "__main__":
    run_test(
        "data/dataset_backup/test/045/IMG_0317.JPG",
        "data/dataset_backup/train/045",
        "data/dataset_backup/train/087",
    )