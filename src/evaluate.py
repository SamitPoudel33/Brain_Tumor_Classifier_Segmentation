"""
EVALUATION OF A TRAINED RUN (final version)

Project: Brain Tumor Classification using MRI Images
Classes: glioma, meningioma, notumor

Uses the same modules as train.py: src/dataset_loader.py (data) and src/model.py (model).

Run from the project root:
    python -m src.evaluate --run_name baseline --split val          # while experimenting (default split)
    python -m src.evaluate --run_name baseline --split test         # ONCE, for the final chosen model
    python -m src.evaluate --compare baseline flip cw --split val   # table of several runs (after evaluating each)

Three levels of evaluation
    1. Three-class classification: glioma / meningioma / notumor
    2. Binary tumor detection: tumor vs no tumor (missed tumors are the costly mistake)
    3. Error analysis: misclassified images, confidence scores, confusion patterns

Saved in outputs/evaluation/ for every evaluation:
    <run>_<split>_report.txt              full text report
    <run>_<split>_metrics.json            all numbers, for your report and for --compare
    <run>_<split>_confusion_matrix.png    counts and row-normalised (recall) matrices
    <run>_<split>_predictions.csv         prediction and probabilities for EVERY evaluated image
    <run>_<split>_misclassified.csv       only the wrong predictions
    <run>_<split>_misclassified.png       the most confident mistakes, shown on the original images
Every evaluation on the TEST split is also appended to test_evaluations.log, so the number of times the
test set was looked at stays visible.
"""

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:          # works with "python -m src.evaluate" AND "python src/evaluate.py"
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.dataset_loader import (
    BATCH_SIZE,
    CKPT_DIR,
    EVAL_DIR,
    build_datasets,
    create_output_directories,
    make_loader,
)
from src.model import load_checkpoint


# ============================================================
# 1. ARGUMENTS
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", default="baseline", help="run to evaluate (checkpoint <run_name>_best.pth)")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--compare", nargs="+", default=None, metavar="RUN",
                   help="print a comparison table of already evaluated runs and exit")
    args = p.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch_size must be at least 1.")
    if args.workers < 0:
        raise ValueError("--workers cannot be negative.")
    return args


# ============================================================
# 2. METRICS
# ============================================================

def safe_div(a, b):
    return float(a) / float(b) if b else None


def check_probabilities(probs):
    """Stop early if the model output is invalid, because every metric would be meaningless."""
    if not np.isfinite(probs).all():
        raise ValueError("Predicted probabilities contain NaN or infinite values. The model output is invalid.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Predicted probabilities do not sum to 1 for every image.")


def cross_entropy(probs, labels):
    """Mean cross-entropy loss (unweighted), comparable to the validation loss printed during training."""
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(p).mean())


def per_class_auc(labels, probs, n_classes):
    """One-vs-rest ROC-AUC for every class (None if a class is missing from the labels)."""
    out = {}
    for c in range(n_classes):
        try:
            out[c] = float(roc_auc_score((labels == c).astype(int), probs[:, c]))
        except ValueError:
            out[c] = None
    return out


def macro_auc(labels, probs, n_classes):
    try:
        return float(roc_auc_score(labels, probs, multi_class="ovr", average="macro",
                                   labels=list(range(n_classes))))
    except ValueError:
        return None


def per_class_rates(cm, classes, aucs):
    """Sensitivity (recall), specificity, precision and AUC of every class."""
    total = cm.sum()
    rows = {}
    for c, name in enumerate(classes):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = total - tp - fn - fp
        rows[name] = {
            "sensitivity": safe_div(tp, tp + fn),
            "specificity": safe_div(tn, tn + fp),
            "precision": safe_div(tp, tp + fp),
            "auc": aucs[c],
            "support": int(tp + fn),
        }
    return rows


def tumor_detection_metrics(labels, preds, classes):
    """Tumor vs no tumor (glioma and meningioma count as tumor). A missed tumor is the costly mistake."""
    if "notumor" not in classes:
        return None
    no_idx = list(classes).index("notumor")
    true_tumor = labels != no_idx
    pred_tumor = preds != no_idx
    return {
        "sensitivity": safe_div((true_tumor & pred_tumor).sum(), true_tumor.sum()),
        "specificity": safe_div((~true_tumor & ~pred_tumor).sum(), (~true_tumor).sum()),
        "missed_tumors": int((true_tumor & ~pred_tumor).sum()),
        "false_alarms": int((~true_tumor & pred_tumor).sum()),
        "tumor_images": int(true_tumor.sum()),
        "healthy_images": int((~true_tumor).sum()),
    }


# ============================================================
# 3. PLOTS
# ============================================================

def plot_confusion_matrices(cm, classes, path, title):
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float), where=row_sums > 0) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, data, sub, fmt_str in ((axes[0], cm, "Counts", "{:d}"), (axes[1], norm, "Row-normalised (%)", "{:.1f}")):
        ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(sub)
        threshold = data.max() / 2 if data.max() > 0 else 0
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = int(data[i, j]) if fmt_str == "{:d}" else data[i, j]
                ax.text(j, i, fmt_str.format(value), ha="center", va="center",
                        color="white" if data[i, j] > threshold else "black")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_misclassified_grid(dataset, wrong, labels, preds, probs, classes, path, max_images=12):
    """Show the most confident mistakes (original images, not the preprocessed ones)."""
    if len(wrong) == 0:
        return
    order = wrong[np.argsort(-probs[wrong].max(axis=1))][:max_images]
    cols = 4
    rows = int(math.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.5 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), order):
        ax.imshow(Image.open(dataset.samples[i][0]).convert("L"), cmap="gray")
        ax.set_title("true: {}\npred: {} ({:.0%})".format(classes[labels[i]], classes[preds[i]], probs[i].max()),
                     fontsize=8)
        ax.axis("off")
    fig.suptitle("Most confident mistakes")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ============================================================
# 4. COMPARE SEVERAL RUNS
# ============================================================

def fmt(value, scale=100.0, digits=2):
    return "n/a" if value is None or value != value else "{:.{d}f}".format(value * scale, d=digits)


def compare_runs(run_names, split):
    row_format = "{:<14}{:>7}{:>10}{:>12}{:>9}{:>14}{:>14}{:>9}"
    header = row_format.format("run", "epoch", "acc %", "macroF1 %", "AUC %", "tumorSens %", "tumorSpec %", "missed")
    print(f"\nComparison on the {split} split")
    print(header)
    print("-" * len(header))
    for run in run_names:
        path = EVAL_DIR / f"{run}_{split}_metrics.json"
        if not path.exists():
            print(f"{run:<14}no metrics yet: run  python -m src.evaluate --run_name {run} --split {split}")
            continue
        m = json.loads(path.read_text())
        t = m.get("tumor_detection") or {}
        print(row_format.format(
            run, m["best_epoch"], fmt(m["accuracy"]), fmt(m["macro_f1"]), fmt(m.get("macro_auc")),
            fmt(t.get("sensitivity")), fmt(t.get("specificity")), t.get("missed_tumors", "n/a")))


# ============================================================
# 5. MAIN
# ============================================================

def main():
    args = parse_args()

    if args.compare:
        compare_runs(args.compare, args.split)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    create_output_directories()

    ckpt_path = CKPT_DIR / f"{args.run_name}_best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No checkpoint at {ckpt_path}. Train first: python -m src.train --run_name {args.run_name}")
    model, ckpt = load_checkpoint(ckpt_path, device)       # model is already in eval mode

    _, val_ds, test_ds = build_datasets(flip_prob=0.0)
    dataset = test_ds if args.split == "test" else val_ds
    classes = list(dataset.classes)
    if classes != list(ckpt["classes"]):
        raise ValueError(f"Class mismatch: data {classes} vs checkpoint {ckpt['classes']}")

    print(f"Evaluating run '{args.run_name}' (best epoch {ckpt['epoch']}) on the {args.split} split: "
          f"{len(dataset)} images, device {device}")
    if args.split == "test":
        print("NOTE: this is the final evaluation. Report it as is and do not tune anything based on it.")

    # shuffle=False keeps the order identical to dataset.samples (needed for the prediction lists)
    loader = make_loader(dataset, batch_size=args.batch_size, shuffle=False, workers=args.workers)

    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            all_labels.append(labels.numpy())
    probs, labels = np.concatenate(all_probs), np.concatenate(all_labels)
    check_probabilities(probs)
    preds = probs.argmax(axis=1)

    # ---------------- metrics ----------------
    n_classes = len(classes)
    idx = list(range(n_classes))
    accuracy = float((preds == labels).mean())
    balanced_acc = float(balanced_accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    loss = cross_entropy(probs, labels)
    aucs = per_class_auc(labels, probs, n_classes)
    auc = macro_auc(labels, probs, n_classes)
    cm = confusion_matrix(labels, preds, labels=idx)
    rates = per_class_rates(cm, classes, aucs)
    tumor = tumor_detection_metrics(labels, preds, classes)
    report = classification_report(labels, preds, labels=idx, target_names=classes, digits=3, zero_division=0)

    # ---------------- text report ----------------
    lines = [
        f"Run: {args.run_name} | split: {args.split} | best epoch: {ckpt['epoch']} | images: {len(labels)}",
        "",
        "1. THREE-CLASS CLASSIFICATION",
        f"  Accuracy {fmt(accuracy)}% | Balanced accuracy {fmt(balanced_acc)}% | Cross-entropy loss {loss:.4f}",
        f"  Macro F1 {fmt(macro_f1)}% | Weighted precision {fmt(w_prec)}% | Weighted recall {fmt(w_rec)}% | "
        f"Weighted F1 {fmt(w_f1)}%",
        f"  Macro AUC (one-vs-rest) {fmt(auc)}%",
        "",
        report,
        "  Per-class sensitivity, specificity, precision and AUC",
    ]
    for name, r in rates.items():
        lines.append("    {:<12} sensitivity {:>6}%  specificity {:>6}%  precision {:>6}%  AUC {:>6}%  (n={})".format(
            name, fmt(r["sensitivity"]), fmt(r["specificity"]), fmt(r["precision"]), fmt(r["auc"]), r["support"]))
    if tumor is not None:
        lines += [
            "",
            "2. TUMOR VS NO TUMOR (glioma and meningioma counted as tumor)",
            "  sensitivity {}%  specificity {}%".format(fmt(tumor["sensitivity"]), fmt(tumor["specificity"])),
            "  missed tumors: {} of {} tumor images | false alarms: {} of {} healthy images".format(
                tumor["missed_tumors"], tumor["tumor_images"], tumor["false_alarms"], tumor["healthy_images"]),
        ]
    lines += ["", "3. ERROR ANALYSIS", "  Confusion matrix (rows = true, columns = predicted)", "  " + str(classes)]
    lines += ["  " + row for row in str(cm).splitlines()]

    # integrity check: on the validation split the loss should match the value saved during training
    saved_loss = ckpt.get("val_loss")
    if args.split == "val" and saved_loss is not None:
        weighted_run = bool((ckpt.get("args") or {}).get("class_weights"))
        if weighted_run:
            check = "(this run used class weights, so the saved loss is weighted and is not comparable)"
        elif abs(loss - saved_loss) < 1e-3:
            check = "(matches the loss saved during training)"
        else:
            check = "(DIFFERS from the loss saved during training: check that nothing changed in the data or the model)"
        lines += ["", f"  Loss here {loss:.4f} vs saved at training time {saved_loss:.4f} {check}"]

    text = "\n".join(lines) + "\n"
    print("\n" + text)

    # ---------------- save files ----------------
    tag = f"{args.run_name}_{args.split}"
    (EVAL_DIR / f"{tag}_report.txt").write_text(text)

    metrics = {
        "run_name": args.run_name,
        "split": args.split,
        "best_epoch": int(ckpt["epoch"]),
        "images": int(len(labels)),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "loss": loss,
        "macro_f1": macro_f1,
        "weighted_precision": float(w_prec),
        "weighted_recall": float(w_rec),
        "weighted_f1": float(w_f1),
        "macro_auc": auc,
        "per_class": rates,
        "tumor_detection": tumor,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }
    (EVAL_DIR / f"{tag}_metrics.json").write_text(json.dumps(metrics, indent=2))

    plot_confusion_matrices(cm, classes, EVAL_DIR / f"{tag}_confusion_matrix.png",
                            f"{args.run_name} ({args.split}) accuracy {accuracy * 100:.1f}%")

    prob_columns = [f"prob_{c}" for c in classes]
    with open(EVAL_DIR / f"{tag}_predictions.csv", "w", newline="") as f_all, \
            open(EVAL_DIR / f"{tag}_misclassified.csv", "w", newline="") as f_wrong:
        w_all, w_wrong = csv.writer(f_all), csv.writer(f_wrong)
        w_all.writerow(["image_path", "true_class", "predicted_class", "correct", "confidence"] + prob_columns)
        w_wrong.writerow(["image_path", "true_class", "predicted_class", "confidence"] + prob_columns)
        for i in range(len(labels)):
            path_i, true_c, pred_c = dataset.samples[i][0], classes[labels[i]], classes[preds[i]]
            conf = "{:.4f}".format(probs[i].max())
            plist = ["{:.4f}".format(p) for p in probs[i]]
            w_all.writerow([path_i, true_c, pred_c, int(preds[i] == labels[i]), conf] + plist)
            if preds[i] != labels[i]:
                w_wrong.writerow([path_i, true_c, pred_c, conf] + plist)

    wrong = np.where(preds != labels)[0]
    save_misclassified_grid(dataset, wrong, labels, preds, probs, classes, EVAL_DIR / f"{tag}_misclassified.png")

    if args.split == "test":
        with open(EVAL_DIR / "test_evaluations.log", "a") as f:
            f.write("{} | run {} | accuracy {:.2f}% | macro F1 {:.2f}%\n".format(
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"), args.run_name, accuracy * 100, macro_f1 * 100))

    print(f"Misclassified: {len(wrong)} of {len(labels)} images. Files saved in {EVAL_DIR}")


if __name__ == "__main__":
    main()