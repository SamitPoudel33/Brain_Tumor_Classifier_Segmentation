import torch
from preprocessing.classifier_preprocessing import get_eval_transform
from .common import parse_image_arg, load_image, save_text

args = parse_image_arg("Validate tensor conversion and ImageNet normalization")
tensor = get_eval_transform()(load_image(args.image))
report = (f"Shape (C,H,W): {tuple(tensor.shape)}\\n"
          f"Dtype: {tensor.dtype}\\n"
          f"All values finite: {bool(torch.isfinite(tensor).all())}\\n"
          f"Minimum: {tensor.min().item():.6f}\\n"
          f"Maximum: {tensor.max().item():.6f}\\n"
          f"Channel means: {tensor.mean(dim=(1,2)).tolist()}\\n"
          f"Channel standard deviations: {tensor.std(dim=(1,2)).tolist()}\\n"
          "Note: values outside [0,1], including negative values, are expected "
          "after ImageNet normalization.\\n")
print(report)
save_text(report, args.output_dir, "08_tensor_normalization.txt")
