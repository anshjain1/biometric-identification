
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Output directory: figures will be saved beside this script
OUTPUT_DIR = Path("embedding_figures")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# RUN 1: registration_20261106_161635_783917
# ============================================================

run1_train_loss = [
    14.0256, 9.2617, 6.2581, 4.1854, 2.9850,
    1.4483, 0.6293, 0.3949, 0.2674, 0.2030,
    0.1482, 0.1299, 0.0839, 0.0563, 0.0476,
    0.0558, 0.0481, 0.0407, 0.0373, 0.0349,
    0.0355, 0.0257, 0.0273, 0.0205
]

run1_val_loss = [
    12.1987, 8.9085, 6.4580, 4.6166, 3.9964,
    2.1417, 1.2069, 1.0596, 0.7445, 0.6140,
    0.6294, 0.6988, 0.4335, 0.4023, 0.3993,
    0.4075, 0.3888, 0.4043, 0.3714, 0.4368,
    0.3411, 0.3356, 0.3279, 0.3155
]

run1_rank1 = [
    0.8346, 0.8792, 0.9071, 0.9145, 0.9275,
    0.9740, 0.9758, 0.9796, 0.9870, 0.9796,
    0.9870, 0.9851, 0.9888, 0.9926, 0.9888,
    0.9907, 0.9944, 0.9907, 0.9926, 0.9870,
    0.9944, 0.9926, 0.9926, 0.9926
]

run1_rank5 = [
    0.8885, 0.9182, 0.9368, 0.9442, 0.9498,
    0.9851, 0.9870, 0.9926, 0.9926, 0.9963,
    0.9926, 0.9963, 0.9944, 0.9963, 0.9963,
    0.9944, 0.9981, 0.9981, 0.9944, 0.9981,
    0.9963, 0.9944, 0.9963, 0.9981
]

# ============================================================
# RUN 2: registration_20261116_113107_6690c0
# ============================================================

run2_train_loss = [
    14.0305, 9.1116, 6.0203, 3.9615, 2.8387,
    1.4300, 0.6247, 0.4236, 0.2881, 0.1759,
    0.1522, 0.1085, 0.0976, 0.0798, 0.0458,
    0.0392, 0.0408, 0.0361, 0.0307, 0.0200,
    0.0241, 0.0228, 0.0286, 0.0191, 0.0214,
    0.0166, 0.0163, 0.0200, 0.0153, 0.0152,
    0.0151, 0.0129, 0.0130
]

run2_val_loss = [
    12.4100, 9.5406, 6.5676, 4.9058, 4.0915,
    2.3076, 1.3714, 1.0138, 0.9431, 0.6626,
    0.6676, 0.6222, 0.6996, 0.5238, 0.4239,
    0.4091, 0.3926, 0.4411, 0.4169, 0.3623,
    0.3592, 0.3629, 0.3408, 0.3446, 0.3545,
    0.3404, 0.3353, 0.3412, 0.3403, 0.3296,
    0.3312, 0.3329, 0.3274
]

run2_rank1 = [
    0.8364, 0.8773, 0.8996, 0.9089, 0.9238,
    0.9684, 0.9777, 0.9740, 0.9796, 0.9814,
    0.9851, 0.9851, 0.9833, 0.9833, 0.9851,
    0.9907, 0.9907, 0.9851, 0.9907, 0.9926,
    0.9926, 0.9907, 0.9926, 0.9907, 0.9944,
    0.9926, 0.9944, 0.9944, 0.9926, 0.9926,
    0.9944, 0.9944, 0.9944
]

run2_rank5 = [
    0.8848, 0.9145, 0.9349, 0.9424, 0.9480,
    0.9833, 0.9833, 0.9888, 0.9851, 0.9907,
    0.9907, 0.9944, 0.9944, 0.9963, 0.9944,
    0.9963, 0.9963, 0.9963, 0.9963, 0.9944,
    0.9963, 0.9963, 0.9963, 0.9963, 0.9963,
    0.9963, 0.9963, 0.9963, 0.9963, 0.9963,
    0.9963, 0.9963, 0.9963
]

# ============================================================
# COMMON SETTINGS
# ============================================================

epochs_run1 = np.arange(1, len(run1_train_loss) + 1)
epochs_run2 = np.arange(1, len(run2_train_loss) + 1)

def mark_training_phases(ax):
    """Mark the transition from warm-up to fine-tuning."""
    ax.axvline(
        x=5.5,
        linestyle="--",
        linewidth=1.2,
        label="Warm-up / fine-tuning boundary"
    )
    ax.text(
        3, ax.get_ylim()[1] * 0.92,
        "Warm-up",
        ha="center"
    )
    ax.text(
        6.5, ax.get_ylim()[1] * 0.92,
        "Fine-tuning",
        ha="left"
    )
# ============================================================
# HELPER: MARK WARM-UP AND FINE-TUNING PHASES
# ============================================================

def mark_training_phases(ax):
    ax.axvline(
        x=5.5,
        linestyle="--",
        linewidth=1.2,
        label="Warm-up / fine-tuning boundary"
    )
    ax.grid(True, linestyle=":", alpha=0.6)


# ============================================================
# FIGURE 1: FIRST RUN - TRAINING AND VALIDATION LOSS
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(epochs_run1, run1_train_loss,
        marker="o", markersize=3, label="Training Loss")

ax.plot(epochs_run1, run1_val_loss,
        marker="s", markersize=3, label="Validation Loss")

ax.set_title("Run 1: Training and Validation Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_xticks(range(1, len(run1_train_loss) + 1, 2))
ax.legend()
mark_training_phases(ax)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "run1_training_loss.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)


# ============================================================
# FIGURE 2: FIRST RUN - VALIDATION ACCURACY
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(epochs_run1, np.array(run1_rank1) * 100,
        marker="o", markersize=3, label="Rank-1 Accuracy")

ax.plot(epochs_run1, np.array(run1_rank5) * 100,
        marker="s", markersize=3, label="Rank-5 Accuracy")

ax.set_title("Run 1: Validation Retrieval Accuracy")
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(80, 101)
ax.set_xticks(range(1, len(run1_rank1) + 1, 2))
ax.legend()
mark_training_phases(ax)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "run1_validation_accuracy.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)


# ============================================================
# FIGURE 3: SECOND RUN - TRAINING AND VALIDATION LOSS
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(epochs_run2, run2_train_loss,
        marker="o", markersize=3, label="Training Loss")

ax.plot(epochs_run2, run2_val_loss,
        marker="s", markersize=3, label="Validation Loss")

ax.set_title("Run 2: Training and Validation Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_xticks(range(1, len(run2_train_loss) + 1, 2))
ax.legend()
mark_training_phases(ax)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "run2_training_loss.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)


# ============================================================
# FIGURE 4: SECOND RUN - VALIDATION ACCURACY
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(epochs_run2, np.array(run2_rank1) * 100,
        marker="o", markersize=3, label="Rank-1 Accuracy")

ax.plot(epochs_run2, np.array(run2_rank5) * 100,
        marker="s", markersize=3, label="Rank-5 Accuracy")

ax.set_title("Run 2: Validation Retrieval Accuracy")
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(80, 101)
ax.set_xticks(range(1, len(run2_rank1) + 1, 2))
ax.legend()
mark_training_phases(ax)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "run2_validation_accuracy.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)


# ============================================================
# COMPLETION
# ============================================================

print("\nAll four figures generated successfully:")

for file in OUTPUT_DIR.glob("*.png"):
    print(file.resolve())