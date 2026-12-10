
import cv2
import os
import random
import argparse
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image


# ==========================================
# CONFIGURATION
# ==========================================

IMAGE_SIZE = 224
THRESHOLD = 10

# Number of images to inspect
NUM_IMAGES = 50

# Output directory
OUTPUT_DIR = "cropping_validation"


# ==========================================
# 1. LOAD IMAGE
# ==========================================

def load_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot load image: {image_path}")

    # BGR to RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    return image


# ==========================================
# 2. DETECT BRAIN REGION
# ==========================================

def detect_brain_region(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # Thresholding
    _, thresh = cv2.threshold(
        gray,
        THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    # Find external contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    # Largest contour
    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    x, y, w, h = cv2.boundingRect(
        largest_contour
    )

    return x, y, w, h


# ==========================================
# 3. CROP BRAIN
# ==========================================

def crop_brain(image, bbox):

    if bbox is None:
        return image

    x, y, w, h = bbox

    cropped = image[
        y:y+h,
        x:x+w
    ]

    return cropped


# ==========================================
# 4. PAD IMAGE TO SQUARE
# ==========================================

def pad_to_square(image):

    h, w = image.shape[:2]

    side = max(h, w)

    top = (side - h) // 2
    bottom = side - h - top

    left = (side - w) // 2
    right = side - w - left

    padded = cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0)
    )

    return padded


# ==========================================
# 5. RESIZE IMAGE
# ==========================================

def resize_image(image):

    resized = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    return resized


# ==========================================
# 6. PROCESS IMAGE
# ==========================================

def process_image(image):

    bbox = detect_brain_region(image)

    cropped = crop_brain(
        image,
        bbox
    )

    padded = pad_to_square(cropped)

    resized = resize_image(padded)

    return bbox, cropped, resized


# ==========================================
# 7. VISUALIZE COMPARISON
# ==========================================

def visualize_image(image_path, save=True):

    original = load_image(image_path)

    bbox, cropped, resized = process_image(original)

    # Draw bounding box
    boundary_image = original.copy()

    if bbox is not None:

        x, y, w, h = bbox

        cv2.rectangle(
            boundary_image,
            (x, y),
            (x+w, y+h),
            (255, 0, 0),
            2
        )

    # Display
    fig, axes = plt.subplots(
        1, 4,
        figsize=(18, 5)
    )

    axes[0].imshow(original)
    axes[0].set_title("Original MRI")

    axes[1].imshow(boundary_image)
    axes[1].set_title("Detected Crop Boundary")

    axes[2].imshow(cropped)
    axes[2].set_title("Cropped MRI")

    axes[3].imshow(resized)
    axes[3].set_title("Final 224 x 224")

    for ax in axes:
        ax.axis("off")

    plt.suptitle(
        f"Cropping Validation: {Path(image_path).name}"
    )

    plt.tight_layout()

    if save:

        os.makedirs(
            OUTPUT_DIR,
            exist_ok=True
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            Path(image_path).stem + "_comparison.png"
        )

        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

    plt.show()
    plt.close(fig)

    # Print measurements
    original_area = (
        original.shape[0] * original.shape[1]
    )

    cropped_area = (
        cropped.shape[0] * cropped.shape[1]
    )

    retention = (
        cropped_area / original_area
    ) * 100

    print("\nImage:", image_path)
    print("Original dimensions:", original.shape[:2])
    print("Cropped dimensions:", cropped.shape[:2])
    print("Final dimensions:", resized.shape[:2])
    print(f"Crop area retention: {retention:.2f}%")

    if bbox is None:
        print("WARNING: No crop boundary detected.")


# ==========================================
# 8. SELECT RANDOM DATASET IMAGES
# ==========================================

def get_random_images(dataset_path, num_images):

    extensions = [
        ".jpg", ".jpeg", ".png", ".bmp"
    ]

    all_images = [
        p for p in Path(dataset_path).rglob("*")
        if p.suffix.lower() in extensions
    ]

    if not all_images:
        raise ValueError("No images found in dataset.")

    selected = random.sample(
        all_images,
        min(num_images, len(all_images))
    )

    return selected


# ==========================================
# 9. MAIN
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to Kaggle dataset"
    )

    parser.add_argument(
        "--num_images",
        type=int,
        default=NUM_IMAGES
    )

    args = parser.parse_args()

    selected_images = get_random_images(
        args.dataset,
        args.num_images
    )

    print(f"\nSelected {len(selected_images)} images.")

    for image_path in selected_images:

        visualize_image(image_path)

    print("\nCropping validation completed.")
    print("Check the cropping_validation folder.")
