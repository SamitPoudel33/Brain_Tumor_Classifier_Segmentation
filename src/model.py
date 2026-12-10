"""
EFFICIENTNET-B0 MODEL IMPLEMENTATION

Project: Brain Tumor Classification using MRI Images
Architecture: EfficientNet-B0 (ImageNet pretrained, transfer learning)
Classes: glioma, meningioma, notumor

This file:
1. Builds EfficientNet-B0 with a new 3-class output layer.
2. Can freeze/unfreeze the backbone (used by train.py --freeze_epochs).
3. Loads a trained checkpoint for evaluation and inference (used by evaluate.py).
4. Validates the architecture and output dimensions when run directly.
"""

import torch
import torch.nn as nn
from torchvision import models


# ============================================================
# 1. CONFIGURATION
# ============================================================

NUM_CLASSES = 3

# For display only. The real class order always comes from the dataset folders / the checkpoint.
CLASS_NAMES = ["glioma", "meningioma", "notumor"]

INPUT_CHANNELS = 3
IMAGE_SIZE = 224

# ============================================================
# 2. BUILD EFFICIENTNET-B0
# ============================================================

def build_model(num_classes=NUM_CLASSES, pretrained=True, dropout=0.2):
    """
    Build EfficientNet-B0 for brain tumor classification.

    num_classes : number of output classes
    pretrained  : if True, load ImageNet weights (downloaded once, needs internet)
    dropout     : dropout probability before the final layer (torchvision default is 0.2)
    """
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    # classifier = Sequential(Dropout, Linear(1280 -> 1000)); keep the dropout, replace the Linear
    in_features = model.classifier[1].in_features
    model.classifier[0] = nn.Dropout(p=dropout)
    model.classifier[1] = nn.Linear(in_features, num_classes)

    return model


def set_backbone_trainable(model, trainable):
    """Freeze (False) or unfreeze (True) the convolutional backbone. The new head is not affected."""
    for parameter in model.features.parameters():
        parameter.requires_grad = trainable


# ============================================================
# 3. LOAD A TRAINED CHECKPOINT
# ============================================================

def load_checkpoint(path, device):
    """Load a checkpoint written by train.py. Returns (model in eval mode, checkpoint dict)."""
    checkpoint = torch.load(path, map_location=device)
    model = build_model(
        num_classes=len(checkpoint["classes"]),
        pretrained=False,
        dropout=checkpoint.get("dropout", 0.2),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()   # IMPORTANT: switches off dropout and uses BatchNorm running statistics
    return model, checkpoint


# ============================================================
# 4. MODEL VALIDATION
# ============================================================

def validate_model(model):
    """Check that the model accepts RGB 224x224 images and returns finite 3-class outputs."""
    model.eval()
    dummy_input = torch.randn(2, INPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)

    with torch.no_grad():
        output = model(dummy_input)

    print("\nMODEL VALIDATION")
    print("--------------------------------")
    print("Input shape:", tuple(dummy_input.shape))
    print("Output shape:", tuple(output.shape))
    print("Output dtype:", output.dtype)
    print("--------------------------------")

    assert output.shape == (2, NUM_CLASSES)
    assert torch.isfinite(output).all()
    print("EfficientNet-B0 validation successful!")


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    model = build_model(num_classes=NUM_CLASSES, pretrained=True)

    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\nEFFICIENTNET-B0 MODEL")
    print("--------------------------------")
    print("Pretrained: ImageNet")
    print("Number of classes:", NUM_CLASSES)
    print("Class names:", CLASS_NAMES)
    print("Total parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)
    print("--------------------------------")

    validate_model(model)