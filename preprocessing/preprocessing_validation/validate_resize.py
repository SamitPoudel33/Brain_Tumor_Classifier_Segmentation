from preprocessing.classifier_preprocessing import to_grayscale, crop_brain, normalize_intensity, pad_to_square, resize_image
from .common import parse_image_arg, load_image, save_comparison, save_text

args = parse_image_arg("Validate resize to 224 x 224")
gray = to_grayscale(load_image(args.image))
cropped, _ = crop_brain(gray)
normalized = normalize_intensity(cropped)
padded = pad_to_square(normalized)
resized = resize_image(padded)
save_comparison([("Before resize", padded), ("After resize", resized)],
                args.output_dir, "05_resize.png", "Stage 5 - Bilinear resize")
save_text(f"Before shape: {padded.shape}\\nAfter shape: {resized.shape}\\n",
          args.output_dir, "05_resize_details.txt")
