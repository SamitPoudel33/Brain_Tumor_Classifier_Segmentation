import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

from classifier_preprocessing import (
    to_grayscale,
    crop_brain,
    normalize_intensity
)


IMAGE_PATH = (
    r"C:\Users\LQQ\Desktop\classifier1\data\cleaned"
    r"\testing\glioma\Te-gl_1.jpg"
)


# Load image
image = Image.open(IMAGE_PATH)

gray = to_grayscale(image)

# Crop brain
cropped, _ = crop_brain(gray)

# Normalize intensity
normalized = normalize_intensity(cropped)

# Convert to arrays
original_array = np.asarray(cropped, dtype=np.float32)

normalized_array = normalized


# Display images and histograms
fig, axes = plt.subplots(2, 2, figsize=(12, 9))


# Original image
axes[0, 0].imshow(original_array, cmap="gray")
axes[0, 0].set_title("Original Cropped MRI")


# Normalized image
axes[0, 1].imshow(normalized_array, cmap="gray", vmin=0, vmax=1)
axes[0, 1].set_title("Normalized MRI")


# Original intensity histogram
axes[1, 0].hist(
    original_array.flatten(),
    bins=100
)

axes[1, 0].set_title("Original Intensity Distribution")
axes[1, 0].set_xlabel("Pixel Intensity")
axes[1, 0].set_ylabel("Frequency")


# Normalized intensity histogram
axes[1, 1].hist(
    normalized_array.flatten(),
    bins=100
)

axes[1, 1].set_title("Normalized Intensity Distribution")
axes[1, 1].set_xlabel("Normalized Intensity")
axes[1, 1].set_ylabel("Frequency")


plt.tight_layout()

plt.savefig("intensity_analysis.png", dpi=200)

plt.show()


print("Original minimum:", original_array.min())
print("Original maximum:", original_array.max())

print("Normalized minimum:", normalized_array.min())
print("Normalized maximum:", normalized_array.max())








"""
1. What is intensity normalization?
MRI images contain pixels with different intensity values.

For example:
Pixel	Intensity
Background	0
Dark brain region	35
Normal brain tissue	100
Bright brain region	180
Very bright region	240


These values are just illustrative.

Different MRI images can have different intensity distributions.

For example:
- Image A may have intensity values between 0 and 180.
- Image B may have intensity values between 0 and 250.
- Image C may have intensity values between 0 and 140.
This variation can make it difficult for a deep learning model to learn consistent features.

Intensity normalization adjusts the intensity values to a common range.

In your project, we scale the relevant intensities to:
\[
[0,1]
\]
For example:
Original intensity	Normalized intensity
0	0.00
50	0.20
100	0.40
150	0.60
200	0.80
250	1.00


These are simplified examples of min-max scaling.

Your actual implementation uses percentile-based normalization.
2. How does your current normalization work?
Let's examine your existing function.
def normalize_intensity(image):    arr = np.asarray(image, dtype=np.float32)    max_intensity = arr.max()    if max_intensity <= 0:        return np.zeros_like(arr, dtype=np.float32)    foreground = arr > BG_FRACTION * max_intensity    if foreground.sum() < 10:        return np.zeros_like(arr, dtype=np.float32)    lower, upper = np.percentile(        arr[foreground],        [PCT_LOW, PCT_HIGH]    )    if upper <= lower:        upper = lower + 1.0    normalized = np.clip(        (arr - lower) / (upper - lower),        0.0,        1.0    )    normalized[~foreground] = 0.0    return normalized.astype(np.float32)


There are five important operations.
Step 1: Convert image into an array
arr = np.asarray(image, dtype=np.float32)


Converts the image into numerical pixel values.
Step 2: Identify foreground pixels
foreground = arr > BG_FRACTION * max_intensity


Your configuration contains:
BG_FRACTION = 0.05


This means pixels having intensity greater than 5% of the maximum image intensity are treated as foreground.

The remaining pixels are treated as background.
Step 3: Calculate percentiles
lower, upper = np.percentile(    arr[foreground],    [PCT_LOW, PCT_HIGH])


Your configuration:
PCT_LOW = 0.5PCT_HIGH = 99.5


This means:
- The lower 0.5th percentile is selected.
- The upper 99.5th percentile is selected.
Why?

Because some pixels may have unusually low or high intensities.

These extreme values can affect normalization.

Percentile clipping reduces their influence.
Step 4: Scale intensity values
normalized = np.clip(    (arr - lower) / (upper - lower),    0.0,    1.0)


This scales the selected intensity range to between 0 and 1.

Values below the lower limit become 0.

Values above the upper limit become 1.
Step 5: Preserve black background
normalized[~foreground] = 0.0


This ensures that the detected background remains black.
PART 3: How Can We Improve Intensity Normalization?
There are several approaches, but we should not blindly change the algorithm.

First, understand these three approaches.
Method	How it works	Consideration
Min-Max Normalization	Scales minimum and maximum intensities to 0–1.	Sensitive to extreme values.
Percentile Normalization	Clips extreme intensities and scales the remaining values.	More robust to extreme intensities.
Z-score Normalization	Centers intensities around the mean and scales by standard deviation.	Commonly used in MRI preprocessing.


My recommendation: Retain percentile normalization initially.
Why?
1. Your current implementation already uses percentile clipping.
2. It limits the influence of extreme intensities.
3. It preserves values in the [0,1] range.
4. It works naturally with your subsequent RGB conversion and ImageNet normalization.



"""