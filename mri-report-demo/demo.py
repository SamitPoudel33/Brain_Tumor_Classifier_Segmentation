"""Run the bundled MRI report or classify a single image on CPU."""
import argparse
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from preprocessing.classifier_preprocessing import get_eval_transform, prepare_upload
from src.model import load_checkpoint

ROOT = Path(__file__).resolve().parent


def load_demo_model():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model, checkpoint = load_checkpoint(ROOT / "fixedbn_6700xt_best.pth", "cpu")
    return model, list(checkpoint["classes"])


@torch.inference_mode()
def classify_image(image, model, classes):
    batch = prepare_upload(image)
    if batch.shape != (1, 3, 224, 224):
        raise ValueError(f"Unexpected input shape: {tuple(batch.shape)}")
    logits = model(batch)
    if logits.shape != (1, len(classes)) or not torch.isfinite(logits).all():
        raise ValueError("The classifier returned invalid scores.")
    scores = logits.softmax(dim=1)[0]
    index = scores.argmax().item()
    return classes[index], scores[index].item()


@torch.inference_mode()
def evaluate_report(model, classes, on_progress=None):
    dataset = ImageFolder(ROOT / "images", transform=get_eval_transform())
    paths = [Path(path).relative_to(dataset.root).as_posix() for path, _ in dataset.samples]
    if paths != (ROOT / "manifest.txt").read_text(encoding="utf-8").splitlines():
        raise ValueError("Image list does not match the packaged report cohort.")
    if dataset.classes != classes:
        raise ValueError("Image folder labels do not match the model classes.")

    predictions = []
    for images, _ in DataLoader(dataset, batch_size=16):
        predictions.extend(model(images).argmax(dim=1).tolist())
        if on_progress is not None:
            on_progress(len(predictions), len(dataset))
    correct = sum(a == b for a, b in zip(dataset.targets, predictions))
    summary = classification_report(dataset.targets, predictions, target_names=classes, digits=4)
    matrix = confusion_matrix(dataset.targets, predictions)
    return (
        f"Accuracy: {correct}/{len(dataset)} ({correct / len(dataset):.2%})\n\n"
        f"{summary}\n"
        f"Confusion matrix (actual rows, predicted columns): {', '.join(classes)}\n"
        f"{matrix}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="classify one image instead of running the report")
    args = parser.parse_args()
    model, classes = load_demo_model()
    if args.image is None:
        print(evaluate_report(model, classes))
    else:
        with Image.open(args.image) as image:
            label, score = classify_image(image, model, classes)
        print(f"{label} ({score:.2%} model score)")


if __name__ == "__main__":
    main()
