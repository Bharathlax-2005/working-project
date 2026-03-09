"""
=============================================================================
 models/resnet50_model.py
 Pig Skin Disease Detection — ResNet50 Model Architecture
=============================================================================
 Architecture:
   Input (224×224×3)
     → ResNet50 Backbone (pretrained on ImageNet)
     → Global Average Pooling  (built into ResNet50)
     → Dropout(0.5)
     → Linear(2048 → 10)
     → Softmax  (applied at inference)
=============================================================================
"""

import torch
import torch.nn as nn
from torchvision import models

# ─── Constants ────────────────────────────────────────────────────────────────
# ⚙️  MODIFY: Change if you add / remove disease classes
NUM_CLASSES = 10


# ─── Model Builder ────────────────────────────────────────────────────────────

def build_resnet50(
    num_classes:      int  = NUM_CLASSES,
    pretrained:       bool = True,
    freeze_backbone:  bool = False,
    dropout_rate:     float = 0.5,
) -> nn.Module:
    """
    Construct a ResNet50 fine-tuned for pig skin disease classification.

    Parameters
    ----------
    num_classes     : Number of output disease classes  (default = 10)
    pretrained      : Load ImageNet pretrained weights   (default = True)
    freeze_backbone : If True, only the final FC head is trainable.
                      Useful for very small datasets.    (default = False)
    dropout_rate    : Dropout probability before FC layer (default = 0.5)

    Returns
    -------
    model : nn.Module — Modified ResNet50 ready for training
    """
    # ── Load backbone ─────────────────────────────────────────────────────────
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model   = models.resnet50(weights=weights)

    # ── Optionally freeze all backbone parameters ──────────────────────────────
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        print("[MODEL] Backbone frozen — only FC head will be trained.")

    # ── Replace classification head ───────────────────────────────────────────
    #    ResNet50 default: fc = Linear(2048, 1000)
    in_features = model.fc.in_features     # 2048 for ResNet50
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(in_features, num_classes),
    )

    # ── Report ────────────────────────────────────────────────────────────────
    total_params    = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] ResNet50 built  —  "
          f"Total params: {total_params:,}  |  "
          f"Trainable: {trainable_params:,}  |  "
          f"Classes: {num_classes}")

    return model


# ─── Model Loader ─────────────────────────────────────────────────────────────

def load_model(
    model_path:  str,
    num_classes: int            = NUM_CLASSES,
    device:      torch.device   = None,
) -> nn.Module:
    """
    Load a saved ResNet50 state-dict from disk and return the model in
    eval mode.

    Parameters
    ----------
    model_path  : Path to the ``.pth`` file saved during training.
    num_classes : Number of classes the model was trained with.
    device      : Target device (auto-detects CUDA if None).

    Returns
    -------
    model : nn.Module — Loaded model in eval mode.

    Raises
    ------
    FileNotFoundError : If `model_path` does not exist.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"[MODEL] Trained model not found at: {model_path}\n"
            "        Run  python training/train_model.py  first."
        )

    model = build_resnet50(num_classes=num_classes, pretrained=False)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print(f"[MODEL] Loaded weights from  '{model_path}'  →  device: {device}")
    return model


# ─── Module-level import guard ────────────────────────────────────────────────
import os  # noqa: E402  (placed here to keep top of file clean)

# ─── Quick sanity check ───────────────────────────────────────────────────────
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = build_resnet50(num_classes=NUM_CLASSES, pretrained=True).to(device)

    # Single forward pass
    dummy = torch.randn(2, 3, 224, 224).to(device)
    out   = model(dummy)
    print(f"[TEST] Output shape: {out.shape}")  # Expected: torch.Size([2, 10])
