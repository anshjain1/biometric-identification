# from verification.vlm_fallback import compare_candidates

# result = compare_candidates(
#     query_image_path="/home/cse/.Documents/project/graph_dataset/test/001/IMG_0011.JPG",
#     competitor_a_path="/home/cse/.Documents/BTP/data/dataset/train/003/IMG_0028.jpg",
#     competitor_b_path="/home/cse/.Documents/BTP/data/dataset/train/001/IMG_0012.jpg",
    
# )

# print("\nVLM RESULT:")
# print(result)
from pathlib import Path

from verification.vlm_fallback import compare_candidates


# ============================================================
# IMAGE PATHS
# ============================================================

# QUERY_IMAGE = (
#     "/home/cse/.Documents/BTP/data/dataset/test/"
#     "174/IMG_1528.JPG"
# )

# BEST_1_IMAGE = (
#     "/home/cse/.Documents/BTP/data/dataset/train/"
#     "174/"
# )

# BEST_2_IMAGE = (
#     "/home/cse/.Documents/BTP/data/dataset/train/"
#     "104/"
# )
QUERY_IMAGE = (
    "/home/cse/.Documents/BTP/data/dataset_backup/test/"
    "327/IMG_3243.JPG"
)

BEST_1_IMAGE = (
    "/home/cse/.Documents/BTP/data/dataset_backup/train/"
    "326/"
)

BEST_2_IMAGE = (
    "/home/cse/.Documents/BTP/data/dataset_backup/train/"
    "066/"
)

# ============================================================
# FIND REFERENCE IMAGES
# ============================================================

def find_image(directory):

    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    }

    images = sorted(
        path for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in extensions
    )

    if not images:
        raise FileNotFoundError(
            f"No images found in: {directory}"
        )

    return str(images[0])


# ============================================================
# RUN VLM COMPARISON
# ============================================================

if __name__ == "__main__":

    competitor_a = find_image(BEST_1_IMAGE)
    competitor_b = find_image(BEST_2_IMAGE)

    print("\n========== VLM TEST INPUT ==========")

    print("Test image:", QUERY_IMAGE)
    print("Best candidate 1:", competitor_a)
    print("Best candidate 2:", competitor_b)



    result = compare_candidates(
        query_image_path=QUERY_IMAGE,
        competitor_a_path=competitor_a,
        competitor_b_path=competitor_b,
    )

    print("\n========== FINAL VLM RESULT ==========")

    print(result)

    print("Actual VLM decision:", result["decision"])


    print("======================================\n")
# from verification.vlm_fallback import compare_candidates

# result = compare_candidates(
#     query_image_path=(
#         "/home/cse/.Documents/project/graph_dataset/test/001/IMG_0011.JPG"
#     ),

#     candidate_paths=[
#         "/home/cse/.Documents/BTP/data/dataset/train/003/IMG_0028.jpg",
#         "/home/cse/.Documents/BTP/data/dataset/train/001/IMG_0012.jpg",
#         "/home/cse/.Documents/BTP/data/dataset/train/026/IMG_0176.jpg",
#         "/home/cse/.Documents/BTP/data/dataset/train/054/IMG_0385.jpg",
#         "/home/cse/.Documents/BTP/data/dataset/train/083/IMG_0638.jpg",
#     ],
# )

# print("\n========== VLM RESULT ==========")
# print("Decision:", result["decision"])
# print("Reason:", result["reason"])
# print("Model:", result["model"])