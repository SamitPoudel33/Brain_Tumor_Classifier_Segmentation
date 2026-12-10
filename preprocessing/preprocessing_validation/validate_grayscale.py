from preprocessing.classifier_preprocessing import to_grayscale
from .common import parse_image_arg, load_image, save_comparison

args = parse_image_arg("Validate grayscale conversion")
original = load_image(args.image)
gray = to_grayscale(original)
save_comparison([("Original image", original), ("Grayscale image", gray)],
                args.output_dir, "01_grayscale.png", "Stage 1 - Grayscale conversion")
print("Original mode:", original.mode, "| Output mode:", gray.mode)
