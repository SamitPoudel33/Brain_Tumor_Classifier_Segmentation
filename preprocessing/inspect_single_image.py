import matplotlib.pyplot as plt
import numpy as np

from PIL import Image, ImageDraw

from preprocessing.classifier_preprocessing import (
    to_grayscale,
    detect_brain_bbox,
    crop_brain,
    normalize_intensity,
    pad_to_square,
    resize_image,
    grayscale_to_rgb
)


# ============================================================
# 1. IMAGE PATH
# ============================================================

IMAGE_PATH = (
    r"C:\Users\LQQ\Desktop\classifier1\data\cleaned"
    r"\testing\glioma\Te-gl_74.jpg"
)


# ============================================================
# 2. LOAD ORIGINAL IMAGE
# ============================================================

original = Image.open(IMAGE_PATH)

gray = to_grayscale(original)


# ============================================================
# 3. DETECT BRAIN REGION
# ============================================================

bbox = detect_brain_bbox(gray)

x, y, w, h = bbox

marked_image = gray.copy()

draw = ImageDraw.Draw(marked_image)

draw.rectangle(
    (x, y, x + w, y + h),
    outline="red",
    width=3
)


# ============================================================
# 4. CROP BRAIN
# ============================================================

cropped, _ = crop_brain(gray)


# ============================================================
# 5. INTENSITY NORMALIZATION
# ============================================================

normalized = normalize_intensity(cropped)


# ============================================================
# 6. SQUARE PADDING
# ============================================================

padded = pad_to_square(normalized)


# ============================================================
# 7. RESIZE
# ============================================================

resized = resize_image(padded)


# ============================================================
# 8. RGB CONVERSION
# ============================================================

final_image = grayscale_to_rgb(resized)


# ============================================================
# 9. VISUALIZATION
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# Original image
axes[0, 0].imshow(gray, cmap="gray")
axes[0, 0].set_title("1. Original MRI")

# Brain detection
axes[0, 1].imshow(marked_image, cmap="gray")
axes[0, 1].set_title("2. Detected Brain Region")

# Cropped image
axes[0, 2].imshow(cropped, cmap="gray")
axes[0, 2].set_title("3. Brain Cropped")

# Normalized image
axes[1, 0].imshow(normalized, cmap="gray", vmin=0, vmax=1)
axes[1, 0].set_title("4. Intensity Normalized")

# Padded image
axes[1, 1].imshow(padded, cmap="gray", vmin=0, vmax=1)
axes[1, 1].set_title("5. Square Padding")

# Final image
axes[1, 2].imshow(final_image)
axes[1, 2].set_title("6. Final 224 x 224")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    "single_image_inspection.png",
    dpi=200
)

plt.show()

print("Individual image inspection completed!")