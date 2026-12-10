"""
EFFICIENTNET-B0 MODEL TRAINING (final version)

Project: Brain Tumor Classification using MRI Images
Classes: glioma, meningioma, notumor

Uses ONE data module (src/dataset_loader.py) and ONE model module (src/model.py):
1. Loads data/processed/{train,val,test} through dataset_loader (augmentation on the training set only).
2. Builds EfficientNet-B0 (ImageNet weights) with a new 3-class head.
3. Stage 1: trains only the new head (backbone frozen, its BatchNorm statistics fixed).
4. Stage 2: fine-tunes all weights with fixed BatchNorm statistics (backbone LR < head LR).
5. Tracks loss, accuracy and macro-F1, saves the best checkpoint by VALIDATION loss,
   stops early, saves history and learning curves.
The test set is never used for training or model selection.

Run from the project root (the folder that contains src/ and preprocessing/):
    python -m src.train
    python -m src.train --run_name flip --flip 0.5
    python -m src.train --run_name cw --class_weights
    python -m src.train --workers 2          # faster data loading once everything works
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:          # works with "python -m src.train" AND "python src/train.py"
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from src.dataset_loader import (
    BATCH_SIZE,
    CKPT_DIR,
    GRAPH_DIR,
    NUM_CLASSES,
    build_datasets,
    class_weights,
    create_output_directories,
    display_dataset_information,
    make_loader,
    set_seed,
    validate_dataloaders,
)
from src.model import build_model, set_backbone_trainable


# ============================================================
# 1. CONFIGURATION
# ============================================================

WEIGHT_DECAY = 1e-4


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", default="baseline", help="name used for the saved files")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    p.add_argument("--freeze_epochs", type=int, default=5, help="epochs that train only the new head (0 = none)")
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--backbone_lr", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=7, help="early stopping on validation loss")
    p.add_argument("--flip", type=float, default=0.0, help="horizontal flip probability (0 = off)")
    p.add_argument("--class_weights", action="store_true", help="inverse-frequency class weights in the loss")
    p.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 is the safest on Windows)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def validate_args(args):
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.freeze_epochs < 0:
        raise ValueError("--freeze_epochs cannot be negative.")
    if args.freeze_epochs >= args.epochs:
        print("WARNING: --freeze_epochs >= --epochs, so the backbone will never be unfrozen.")
    if args.patience < 1:
        raise ValueError("--patience must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be at least 1.")
    if args.workers < 0:
        raise ValueError("--workers cannot be negative.")
    if not 0.0 <= args.flip <= 1.0:
        raise ValueError("--flip must be between 0 and 1.")
    if args.head_lr <= 0 or args.backbone_lr <= 0:
        raise ValueError("Learning rates must be positive.")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must be between 0 and 1.")
    if not args.run_name or Path(args.run_name).name != args.run_name:
        raise ValueError("--run_name must be a simple name such as baseline or flip (no slashes).")
    if args.backbone_lr >= args.head_lr:
        raise ValueError(
        "--backbone_lr must be lower than --head_lr.")

def get_device():
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    print("CUDA unavailable. Using CPU (training will be slow).")
    return torch.device("cpu")


# ============================================================
# 2. DATA (all heavy lifting is in src/dataset_loader.py)
# ============================================================

def load_data(args):
    train_ds, val_ds, test_ds = build_datasets(flip_prob=args.flip)
    display_dataset_information(train_ds, val_ds, test_ds)

    train_loader = make_loader(train_ds, batch_size=args.batch_size, shuffle=True,
                               workers=args.workers, seed=args.seed)
    val_loader = make_loader(val_ds, batch_size=args.batch_size, shuffle=False, workers=args.workers)

    # Checks one training batch (shape, dtype, finite values, label range).
    # val_loader is passed twice only because the function expects three loaders; no test loader is created here.
    validate_dataloaders(train_loader, val_loader)
    print("Horizontal flip probability:", args.flip)

    return train_ds, train_loader, val_loader


# ============================================================
# 3. OPTIMIZER AND SCHEDULER
# ============================================================

def create_optimizer(model, backbone_trainable, head_lr, backbone_lr):
    if backbone_trainable:
        return AdamW(
            [
                {"params": model.features.parameters(), "lr": backbone_lr},
                {"params": model.classifier.parameters(), "lr": head_lr},
            ],
            weight_decay=WEIGHT_DECAY,
        )
    return AdamW(model.classifier.parameters(), lr=head_lr, weight_decay=WEIGHT_DECAY)


def create_scheduler(optimizer):
    return ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)


# ============================================================
# 4. ONE EPOCH (training or validation)
# ============================================================

def run_epoch(model, loader, criterion, device, optimizer=None, backbone_frozen=False, desc=""):
    training = optimizer is not None
    model.train(training)
    if training and backbone_frozen:
        model.features.eval()          # keep BatchNorm statistics of the frozen backbone unchanged
    elif training:
        # Use pretrained statistics while still learning BatchNorm scale and bias.
        for layer in model.features.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()

    running_loss, total = 0.0, 0
    all_preds, all_labels = [], []

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            running_loss += loss.item() * images.size(0)
            total += images.size(0)
            all_preds.append(outputs.argmax(dim=1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    preds, labels = np.concatenate(all_preds), np.concatenate(all_labels)
    accuracy = 100.0 * float((preds == labels).mean())
    macro_f1 = 100.0 * f1_score(labels, preds, average="macro", zero_division=0)
    return running_loss / total, accuracy, macro_f1


# ============================================================
# 5. SAVING
# ============================================================

def save_checkpoint(path, model, epoch, classes, val_loss, val_acc, val_f1, args):
    torch.save({
        "model_state_dict": model.state_dict(),     # required by src/model.py load_checkpoint()
        "classes": classes,                         # required by src/model.py load_checkpoint()
        "dropout": args.dropout,                    # required by src/model.py load_checkpoint()
        "epoch": epoch,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_f1": val_f1,
        "run_name": args.run_name,
        "args": vars(args),
    }, path)
    print("  -> best checkpoint saved:", path.name)


def plot_history(history, path, title):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    panels = [("loss", "Loss"), ("acc", "Accuracy (%)"), ("f1", "Validation macro F1 (%)")]
    for ax, (key, name) in zip(axes, panels):
        if key != "f1":
            ax.plot(history[f"train_{key}"], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================
# 6. MAIN TRAINING PIPELINE
# ============================================================

def train():
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = get_device()
    create_output_directories()
    ckpt_path = CKPT_DIR / f"{args.run_name}_best.pth"

    print(f"\nRUN: {args.run_name}")
    train_ds, train_loader, val_loader = load_data(args)

    print("\nBUILDING EFFICIENTNET-B0")
    print("--------------------------------")
    model = build_model(num_classes=NUM_CLASSES, pretrained=True, dropout=args.dropout).to(device)

    weight = None
    if args.class_weights:
        weight = class_weights(train_ds).to(device)
        print("Class weights:", [round(w, 3) for w in weight.tolist()])
    criterion = nn.CrossEntropyLoss(weight=weight)

    backbone_frozen = args.freeze_epochs > 0
    set_backbone_trainable(model, trainable=not backbone_frozen)
    optimizer = create_optimizer(model, not backbone_frozen, args.head_lr, args.backbone_lr)
    scheduler = create_scheduler(optimizer)

    print("Backbone frozen at start:", backbone_frozen)
    print("Total epochs:", args.epochs, "| freeze epochs:", args.freeze_epochs)
    print("--------------------------------")

    history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc", "val_f1")}
    best_val_loss, best_epoch, bad_epochs = float("inf"), 0, 0

    try:
        for epoch in range(1, args.epochs + 1):

            # Stage 2: unfreeze the backbone after the head-only stage
            if args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
                print("\nUNFREEZING BACKBONE")
                print("--------------------------------")
                set_backbone_trainable(model, trainable=True)
                backbone_frozen = False
                optimizer = create_optimizer(model, True, args.head_lr, args.backbone_lr)
                scheduler = create_scheduler(optimizer)
                bad_epochs = 0      # give the fine-tuning stage a fresh early-stopping budget

            stage = "head only" if backbone_frozen else "full fine-tuning"
            start = time.time()

            train_loss, train_acc, _ = run_epoch(model, train_loader, criterion, device, optimizer,
                                                 backbone_frozen, desc=f"train {epoch}")
            val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, device, desc=f"val {epoch}")
            scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            history["val_f1"].append(val_f1)

            lrs = ["{:.1e}".format(g["lr"]) for g in optimizer.param_groups]
            print(f"\nEpoch [{epoch}/{args.epochs}] ({stage}) | {time.time() - start:.0f}s | lrs {lrs}")
            print(f"  Train loss {train_loss:.4f} | acc {train_acc:.2f}%")
            print(f"  Val   loss {val_loss:.4f} | acc {val_acc:.2f}% | macro-F1 {val_f1:.2f}%")

            if val_loss < best_val_loss:
                best_val_loss, best_epoch, bad_epochs = val_loss, epoch, 0
                save_checkpoint(ckpt_path, model, epoch, train_ds.classes, val_loss, val_acc, val_f1, args)
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    print(f"\nEARLY STOPPING: no validation loss improvement for {args.patience} epochs.")
                    break
    except KeyboardInterrupt:
        print("\nTraining interrupted by the user. The best checkpoint so far is kept "
              "(the unfinished epoch is not saved). Saving the history of completed epochs.")

    # ---------------- save results ----------------
    if history["val_loss"]:
        with open(CKPT_DIR / f"{args.run_name}_history.json", "w") as f:
            json.dump(history, f, indent=2)
        with open(CKPT_DIR / f"{args.run_name}_config.json", "w") as f:
            json.dump(vars(args), f, indent=2)
        plot_history(history, GRAPH_DIR / f"{args.run_name}_curves.png", f"Run: {args.run_name}")

    print("\nTRAINING COMPLETED")
    print("--------------------------------")
    if best_epoch > 0:
        i = best_epoch - 1
        print(f"Best epoch: {best_epoch} | val loss {history['val_loss'][i]:.4f} | "
              f"val acc {history['val_acc'][i]:.2f}% | val macro-F1 {history['val_f1'][i]:.2f}%")
        print("Best checkpoint:", ckpt_path)
        print("Curves:", GRAPH_DIR / f"{args.run_name}_curves.png")
        print(f"Next: python -m src.evaluate --run_name {args.run_name} --split val")
    else:
        print("No epoch finished, so no checkpoint was saved.")
    print("--------------------------------")


if __name__ == "__main__":
    train()
