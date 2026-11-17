import json
import matplotlib.pyplot as plt
from pathlib import Path

# Update these paths if required
RUN1_FILE = "/home/cse/.Documents/BTP/outputs/svm/registration_20261106_161635_783917/tsep_sweep.json"
RUN2_FILE = "/home/cse/.Documents/BTP(copy)/outputs/svm/registration_20261116_113107_6690c0/tsep_sweep.json"

OUTPUT_DIR = Path("svm_graphs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_sweep(filepath):
    with open(filepath, "r") as f:
        return json.load(f)


run1 = load_sweep(RUN1_FILE)
run2 = load_sweep(RUN2_FILE)


def get_values(data, key):
    x = [entry["t_sep"] for entry in data]
    y = [
        entry.get(key, float("nan"))
        if entry.get(key) is not None
        else float("nan")
        for entry in data
    ]
    return x, y


# --------------------------------
# 1. Accepted Accuracy vs T_sep
# --------------------------------

x1, acc1 = get_values(run1, "accepted_acc")
x2, acc2 = get_values(run2, "accepted_acc")

plt.figure(figsize=(9, 5))
plt.plot(x1, acc1, label="Run 1: No FAR constraint")
plt.plot(x2, acc2, label="Run 2: FAR constraint")

plt.axvline(0.13, linestyle="--", label="Run 1 selected T_sep = 0.13")
plt.axvline(0.25, linestyle=":", label="Run 2 selected T_sep = 0.25")

plt.xlabel("Separation Threshold (T_sep)")
plt.ylabel("Accepted Accuracy")
plt.title("SVM Accepted Accuracy vs Separation Threshold")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "accepted_accuracy_vs_tsep.png", dpi=300)
plt.close()


# --------------------------------
# 2. Registered Coverage vs T_sep
# --------------------------------

x1, cov1 = get_values(run1, "coverage")
x2, cov2 = get_values(run2, "coverage")

plt.figure(figsize=(9, 5))
plt.plot(x1, cov1, label="Run 1: No FAR constraint")
plt.plot(x2, cov2, label="Run 2: FAR constraint")

plt.axvline(0.13, linestyle="--", label="Run 1 selected T_sep = 0.13")
plt.axvline(0.25, linestyle=":", label="Run 2 selected T_sep = 0.25")

plt.xlabel("Separation Threshold (T_sep)")
plt.ylabel("Registered Coverage")
plt.title("SVM Registered Coverage vs Separation Threshold")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "coverage_vs_tsep.png", dpi=300)
plt.close()


# --------------------------------
# 3. False Acceptance Rate vs T_sep
# --------------------------------

x2, image_far = get_values(run2, "far")
_, cattle_far = get_values(run2, "cattle_level_far")

plt.figure(figsize=(9, 5))
plt.plot(x2, image_far, label="Image-level FAR")
plt.plot(x2, cattle_far, label="Cattle-level FAR")

plt.axhline(0.05, linestyle="--", label="Target image-level FAR = 5%")
plt.axvline(0.25, linestyle=":", label="Selected T_sep = 0.25")

plt.xlabel("Separation Threshold (T_sep)")
plt.ylabel("False Acceptance Rate")
plt.title("False Acceptance Rate vs Separation Threshold (Run 2)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "false_acceptance_rate_vs_tsep.png", dpi=300)
plt.close()

print("All graphs saved in:", OUTPUT_DIR.resolve())