from preprocessing.classifier_preprocessing import to_grayscale, crop_brain, normalize_intensity, pad_to_square
from .common import parse_image_arg, load_image, save_comparison, save_text

args = parse_image_arg("Validate square padding")
gray = to_grayscale(load_image(args.image))
cropped, _ = crop_brain(gray)
normalized = normalize_intensity(cropped)
padded = pad_to_square(normalized)
save_comparison([("Before padding", normalized), ("After square padding", padded)],
                args.output_dir, "04_square_padding.png", "Stage 4 - Square padding")
save_text(f"Before shape (height, width): {normalized.shape}\\n"
          f"After shape (height, width): {padded.shape}\\n"
          "Padding value: 0 (black)\\n",
          args.output_dir, "04_padding_details.txt")
