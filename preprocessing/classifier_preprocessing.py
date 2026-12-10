"""
CLASSIFIER IMAGE PREPROCESSING
Architecture: EfficientNet-B0
Dataset: Kaggle Brain Tumor MRI
Classes: Glioma, Meningioma, No Tumor

This script handles:
1. Grayscale conversion
2. Brain-region detection
3. Brain cropping with margin
4. Percentile-based intensity normalization
5. Square padding
6. Resizing to 224 x 224
7. RGB conversion
8. Training-only augmentation
9. Tensor conversion
10. ImageNet normalization
11. User-upload inference preprocessing

The same deterministic preprocessing is used during
training, validation, testing, and inference.
"""

import numpy as np

from PIL import Image

import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode


# ============================================================
# 1. CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

# Foreground detection threshold
BG_FRACTION = 0.05

# Additional margin around detected brain
CROP_MARGIN = 0.03

# Percentile clipping
PCT_LOW = 0.5
PCT_HIGH = 99.5

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]

IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# 2. CONVERT IMAGE TO GRAYSCALE
# ============================================================

def to_grayscale(img):
    """
    Convert an input PIL image to grayscale.

    Output:
        PIL grayscale image (L mode)
    """

    if not isinstance(img, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    return img.convert("L")


# ============================================================
# 3. DETECT BRAIN BOUNDING BOX
# ============================================================

def detect_brain_bbox(image):
    """
    Detect the approximate brain region using thresholding.

    Returns:
        (x, y, width, height)

    The detected foreground region is expanded
    using an additional margin.
    """

    arr = np.asarray(image, dtype=np.float32)

    height, width = arr.shape

    max_intensity = arr.max()

    # Handle completely black images
    if max_intensity <= 0:
        return 0, 0, width, height

    # Binary foreground detection
    threshold = BG_FRACTION * max_intensity

    foreground = arr > threshold

    # Identify rows and columns containing foreground
    rows = np.where(foreground.any(axis=1))[0]

    cols = np.where(foreground.any(axis=0))[0]

    if len(rows) == 0 or len(cols) == 0:
        return 0, 0, width, height

    # Bounding box coordinates
    y_min = rows[0]
    y_max = rows[-1] + 1

    x_min = cols[0]
    x_max = cols[-1] + 1

    # Add margin
    margin = int(
        CROP_MARGIN * max(
            y_max - y_min,
            x_max - x_min
        )
    )

    # Keep coordinates within original image
    x_min = max(0, x_min - margin)
    y_min = max(0, y_min - margin)

    x_max = min(width, x_max + margin)
    y_max = min(height, y_max + margin)

    return (
        x_min,
        y_min,
        x_max - x_min,
        y_max - y_min
    )


# ============================================================
# 4. CROP BRAIN REGION
# ============================================================

def crop_brain(image):
    """
    Crop the detected brain region.

    Returns:
        cropped_image
        bounding_box
    """

    x, y, w, h = detect_brain_bbox(image)

    cropped = image.crop(
        (x, y, x + w, y + h)
    )

    return cropped, (x, y, w, h)


# ============================================================
# 5. ROBUST INTENSITY NORMALIZATION
# ============================================================

def normalize_intensity(image):
    """
    Apply percentile-based intensity normalization.

    Steps:
        1. Identify foreground pixels.
        2. Calculate lower and upper percentiles.
        3. Clip extreme intensities.
        4. Scale intensities to [0, 1].
        5. Keep background pixels at zero.

    Returns:
        float32 numpy array in [0, 1]
    """

    arr = np.asarray(image, dtype=np.float32)

    max_intensity = arr.max()

    if max_intensity <= 0:
        return np.zeros_like(arr, dtype=np.float32)

    # Identify foreground pixels
    foreground = arr > BG_FRACTION * max_intensity

    if foreground.sum() < 10:
        return np.zeros_like(arr, dtype=np.float32)

    # Calculate percentile limits
    lower, upper = np.percentile(
        arr[foreground],
        [PCT_LOW, PCT_HIGH]
    )

    # Avoid division by zero
    if upper <= lower:
        upper = lower + 1.0

    # Clip and scale
    normalized = np.clip(
        (arr - lower) / (upper - lower),
        0.0,
        1.0
    )

    # Preserve black background
    normalized[~foreground] = 0.0

    return normalized.astype(np.float32)


# ============================================================
# 6. PAD IMAGE TO SQUARE
# ============================================================

def pad_to_square(image):
    """
    Pad image to a square without stretching it.

    Padding is added symmetrically using black pixels.
    """

    height, width = image.shape

    side = max(height, width)

    top = (side - height) // 2
    bottom = side - height - top

    left = (side - width) // 2
    right = side - width - left

    padded = np.zeros(
        (side, side),
        dtype=np.float32
    )

    padded[
        top:top + height,
        left:left + width
    ] = image

    return padded


# ============================================================
# 7. RESIZE TO 224 x 224
# ============================================================

def resize_image(image):
    """
    Resize image to 224 x 224.

    Bilinear interpolation is used because
    MRI image intensities are continuous values.
    """

    pil_image = Image.fromarray(image.astype(np.float32))

    resized = pil_image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        resample=Image.Resampling.BILINEAR
    )

    return np.asarray(
        resized,
        dtype=np.float32
    )


# ============================================================
# 8. CONVERT GRAYSCALE TO RGB
# ============================================================

def grayscale_to_rgb(image):
    """
    Convert normalized grayscale image to RGB.

    The same grayscale information is repeated
    across the three channels.

    Required for EfficientNet-B0 with ImageNet weights.
    """

    image = np.clip(image, 0.0, 1.0)

    image_uint8 = (
        image * 255
    ).round().astype(np.uint8)

    grayscale_pil = Image.fromarray(
        image_uint8)
    return grayscale_pil.convert("RGB")


# ============================================================
# 9. COMPLETE DETERMINISTIC PREPROCESSING
# ============================================================

def preprocess_classifier_image(img):
    """
    Complete deterministic preprocessing pipeline.

    Input:
        PIL MRI image

    Output:
        RGB PIL image of size 224 x 224

    Operations:
        Grayscale
        Crop
        Intensity normalization
        Square padding
        Resize
        RGB conversion
    """

    # Step 1: Grayscale conversion
    gray = to_grayscale(img)

    # Step 2: Brain cropping
    cropped, bbox = crop_brain(gray)

    # Step 3: Intensity normalization
    normalized = normalize_intensity(cropped)

    # Step 4: Pad to square
    padded = pad_to_square(normalized)

    # Step 5: Resize
    resized = resize_image(padded)

    # Step 6: Convert to RGB
    rgb_image = grayscale_to_rgb(resized)

    return rgb_image


# ============================================================
# CLASSIFIER PREPROCESSING CALLABLE CLASS
# ============================================================

class ClassifierPreprocess:

    def __call__(self, img):

        return preprocess_classifier_image(img)


# ============================================================
# 10. TRAINING TRANSFORMATION
# ============================================================

def get_train_transform(horizontal_flip_prob=0.0):
    """
    Training transformation.

    Includes:
        Deterministic preprocessing
        Random affine augmentation
        Optional horizontal flip
        Mild brightness and contrast changes
        Tensor conversion
        ImageNet normalization
    """

    return transforms.Compose([

        # Deterministic preprocessing
        ClassifierPreprocess(),

        # Geometric augmentation
        transforms.RandomAffine(
            degrees=10,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1),
            interpolation=InterpolationMode.BILINEAR,
            fill=0
        ),

        # Horizontal flip is disabled by default.
        # Enable only after evaluating its suitability.
        transforms.RandomHorizontalFlip(
            p=horizontal_flip_prob
        ),

        # Mild intensity augmentation
        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1
        ),

        # Convert PIL image to tensor
        transforms.ToTensor(),

        # ImageNet normalization
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )

    ])


# ============================================================
# 11. VALIDATION AND TEST TRANSFORMATION
# ============================================================

def get_eval_transform():
    """
    Deterministic transformation for validation and testing.

    No random augmentation is applied.
    """

    return transforms.Compose([

        ClassifierPreprocess(),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )

    ])


# ============================================================
# 12. USER UPLOAD / INFERENCE PREPROCESSING
# ============================================================

def prepare_upload(image):
    """
    Prepare a user-uploaded MRI image for EfficientNet-B0.

    Input:
        PIL image

    Output:
        Tensor with shape [1, 3, 224, 224]

    Uses the same deterministic preprocessing
    as validation and testing.
    """

    transform = get_eval_transform()

    tensor = transform(image)

    # Add batch dimension
    tensor = tensor.unsqueeze(0)

    return tensor


# ============================================================
# 13. BASIC PREPROCESSING VALIDATION
# ============================================================

def validate_preprocessing(image_path):
    """
    Run a basic preprocessing test on one image.
    """

    image = Image.open(image_path)

    processed = preprocess_classifier_image(image)

    transform = get_eval_transform()

    tensor = transform(image)

    print("\nPREPROCESSING VALIDATION")

    print("------------------------------")

    print("Original image size:", image.size)

    print("Processed image size:", processed.size)

    print("Processed image mode:", processed.mode)

    print("Tensor shape:", tensor.shape)

    print("Tensor dtype:", tensor.dtype)

    print("Tensor minimum:", tensor.min().item())

    print("Tensor maximum:", tensor.max().item())

    print("------------------------------")

    assert processed.size == (224, 224)

    assert processed.mode == "RGB"

    assert tensor.shape == (3, 224, 224)

    assert torch.isfinite(tensor).all()

    print("Preprocessing validation successful!")


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to an MRI image"
    )

    args = parser.parse_args()

    validate_preprocessing(args.image)