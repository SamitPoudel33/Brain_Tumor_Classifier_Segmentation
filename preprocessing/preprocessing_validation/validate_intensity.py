import numpy as np
from src.classifier_preprocessing import to_grayscale, crop_brain, normalize_intensity
from .common import parse_image_arg, load_image, save_comparison, save_text

args = parse_image_arg("Validate percentile-based intensity normalization")
image = load_image(args.image)
gray = to_grayscale(image)
cropped, bbox = crop_brain(gray)
normalized = normalize_intensity(cropped)
display = (np.clip(normalized, 0, 1) * 255).round().astype(np.uint8)
save_comparison([("Before normalization", cropped), ("After normalization", display)],
                args.output_dir, "03_intensity_normalization.png",
                "Stage 3 - Percentile-based intensity normalization")
report = (f"Crop bounding box: {bbox}\\n"
          f"Input min/max: {np.asarray(cropped).min()} / {np.asarray(cropped).max()}\\n"
          f"Normalized min/max: {normalized.min():.6f} / {normalized.max():.6f}\\n"
          f"Output dtype: {normalized.dtype}\\n"
          "Percentiles used: 0.5 and 99.5\\n")
print(report)
save_text(report, args.output_dir, "03_intensity_details.txt")
