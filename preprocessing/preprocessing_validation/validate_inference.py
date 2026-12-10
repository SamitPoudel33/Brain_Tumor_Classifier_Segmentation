import torch
from preprocessing.classifier_preprocessing import prepare_upload, get_eval_transform
from .common import parse_image_arg, load_image, save_text

args = parse_image_arg("Validate user-upload inference preprocessing")
image = load_image(args.image)
batch = prepare_upload(image)
same = torch.equal(batch[0], get_eval_transform()(image))
report = (f"Output shape (N,C,H,W): {tuple(batch.shape)}\\n"
          f"Expected: (1, 3, 224, 224)\\n"
          f"Dtype: {batch.dtype}\\n"
          f"All values finite: {bool(torch.isfinite(batch).all())}\\n"
          f"Minimum/maximum: {batch.min().item():.6f} / {batch.max().item():.6f}\\n"
          f"Matches deterministic evaluation transform: {same}\\n")
print(report)
save_text(report, args.output_dir, "09_inference_validation.txt")
