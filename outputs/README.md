# Classifier training results

Final run: `fixedbn_6700xt`, EfficientNet-B0 with ImageNet initialization. Epochs 1–5 trained the head; epochs 6–30 fine-tuned the full model while keeping BatchNorm running statistics fixed. The epoch-30 checkpoint was selected by lowest validation loss.

| Evaluation | Images | Accuracy | Balanced accuracy | Macro-F1 | Report |
| --- | ---: | ---: | ---: | ---: | --- |
| Validation | 814 | 99.02% | 99.02% | 99.02% | [Validation](evaluation/fixedbn_6700xt_val_report.txt) |
| Test subset | 1,042 | 98.37% | 98.27% | 98.28% | [Test report](evaluation/fixedbn_6700xt_test_report.txt) |

The test result is for a post-hoc subset sampled by original glioma image dimensions after exact cross-split pixel matches were removed. Results are image-level; patient-level independence was not verified.

See the [training configuration](checkpoints/fixedbn_6700xt_config.json), [epoch history](checkpoints/fixedbn_6700xt_history.json), and [learning curves](graphs/fixedbn_6700xt_curves.png). Per-image predictions, image montages, raw logs, and model weights are kept locally.

## Inference handoff

See `outputs/checkpoints/fixedbn_6700xt_best.pth` . Use matching versions of PyTorch and torchvision for the target machine.

```python
import torch
from PIL import Image

from preprocessing.classifier_preprocessing import prepare_upload
from src.model import load_checkpoint

device = torch.device("cpu")
model, checkpoint = load_checkpoint("outputs/checkpoints/fixedbn_6700xt_best.pth", device)
with Image.open("example.png") as image:
    batch = prepare_upload(image).to(device)
with torch.inference_mode():
    probabilities = model(batch).softmax(dim=1)[0]
prediction = probabilities.argmax().item()
print(checkpoint["classes"][prediction], probabilities[prediction].item())
```
