from pathlib import Path
import random
import matplotlib.pyplot as plt

from PIL import Image

from preprocessing.classifier_preprocessing import preprocess_classifier_image


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_PATH = Path(
    r"C:\Users\LQQ\Desktop\classifier1\data\cleaned\testing"
)

SAMPLES_PER_CLASS = 3

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]


# ============================================================
# 2. FIND IMAGES FROM EACH CLASS
# ============================================================

random.seed(42)

class_folders = [
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
]

print("Classes found:", len(class_folders))


# ============================================================
# 3. VISUALIZE ORIGINAL AND PREPROCESSED IMAGES
# ============================================================

total_rows = 0

for folder in class_folders:

    images = [
        p for p in folder.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    selected_images = random.sample(
        images,
        min(SAMPLES_PER_CLASS, len(images))
    )

    total_rows += len(selected_images)


fig, axes = plt.subplots(
    total_rows,
    2,
    figsize=(10, total_rows * 3)
)

if total_rows == 1:
    axes = axes.reshape(1, 2)

row = 0

for folder in class_folders:

    images = [
        p for p in folder.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    selected_images = random.sample(
        images,
        min(SAMPLES_PER_CLASS, len(images))
    )

    for image_path in selected_images:

        original = Image.open(image_path)

        processed = preprocess_classifier_image(original)

        # Original image
        axes[row, 0].imshow(original, cmap="gray")
        axes[row, 0].set_title(
            f"Original - {folder.name}"
        )

        axes[row, 0].axis("off")

        # Preprocessed image
        axes[row, 1].imshow(processed)
        axes[row, 1].set_title(
            "Preprocessed - 224 x 224"
        )

        axes[row, 1].axis("off")

        row += 1


plt.tight_layout()

plt.savefig(
    "preprocessing_comparison.png",
    dpi=150
)

plt.show()

print("Visual inspection completed!")
print("Saved as preprocessing_comparison.png")


"""

The script will:
1. Open your cleaned testing dataset.
2. Identify the class folders.
3. Select three random images from each class.
4. Apply your existing deterministic preprocessing.
5. Display original and preprocessed images side by side.
6. Save the comparison as preprocessing_comparison.png.
For example, if you have three classes, you will see approximately nine comparisons.

Important: If a class folder is empty, the script will need a small adjustment. Otherwise, it should work with your current folder structure.

"""
