from preprocessing.classifier_preprocessing import (
    to_grayscale, crop_brain, normalize_intensity, pad_to_square, resize_image, grayscale_to_rgb
)
from .common import parse_image_arg, load_image, save_comparison, save_text

args = parse_image_arg("Validate grayscale-to-RGB conversion")
gray = to_grayscale(load_image(args.image))
cropped, _ = crop_brain(gray)
normalized = normalize_intensity(cropped)
padded = pad_to_square(normalized)
resized = resize_image(padded)
rgb = grayscale_to_rgb(resized)
save_comparison([("Resized grayscale", resized), ("RGB image", rgb)],
                args.output_dir, "06_rgb_conversion.png", "Stage 6 - RGB conversion")
save_text(f"RGB size: {rgb.size}\\nMode: {rgb.mode}\\nChannels: {rgb.getbands()}\\n",
          args.output_dir, "06_rgb_details.txt")
