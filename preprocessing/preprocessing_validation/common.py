from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def parse_image_arg(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--image", required=True, help="Path to one MRI image")
    p.add_argument("--output-dir", default="outputs/preprocessing_validation")
    return p.parse_args()

def load_image(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    return Image.open(path).convert("RGB")

def save_comparison(items, output_dir, filename, title=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(items), figsize=(5 * len(items), 5))
    if len(items) == 1:
        axes = [axes]
    for ax, (label, img) in zip(axes, items):
        if isinstance(img, Image.Image):
            ax.imshow(img, cmap="gray" if img.mode == "L" else None)
        else:
            ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=1)
        ax.set_title(label)
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path = output_dir / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", path)

def save_text(content, output_dir, filename):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    path.write_text(content, encoding="utf-8")
    print("Saved:", path)
