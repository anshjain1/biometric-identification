import triton

from verification.graphs.verification_graph import run_verification


result = run_verification(
    input_image_path="data/dataset/test/050/IMG_0356.JPG",
    input_type="muzzle",
)

print("\nFINAL RESULT:")
print(result)