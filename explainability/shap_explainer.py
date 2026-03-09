"""
=============================================================================
 explainability/shap_explainer.py
 Pig Skin Disease Detection — SHAP Gradient Explainer
=============================================================================
 Method:  SHAP GradientExplainer (Lundberg & Lee, 2017)
          https://arxiv.org/abs/1705.07874

 What it does:
   Computes SHAP values for each pixel channel to show which parts of the
   input image most influenced the model's class prediction.
   Uses a background dataset to establish a reference for importance.

 Key function:
   generate_shap_explanation(model, pil_image, background_loader,
                              class_names, n_background, device)
     → fig        (matplotlib Figure)
     → pred_class (int)
=============================================================================
"""

import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

# ── SHAP import with friendly error ──────────────────────────────────────────
try:
    import shap
except ImportError:
    raise ImportError(
        "SHAP library not found.\n"
        "Install it with:  pip install shap"
    )

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

# ─── Constants ────────────────────────────────────────────────────────────────
IMAGE_SIZE    = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# =============================================================================
#  Image Utilities
# =============================================================================

def preprocess_pil_image(pil_image: Image.Image) -> torch.Tensor:
    """
    Resize, normalise, and batch a PIL image.

    Returns
    -------
    Tensor of shape (1, 3, 224, 224)
    """
    tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN.tolist(),
            std=IMAGENET_STD.tolist(),
        ),
    ])
    return tf(pil_image.convert("RGB")).unsqueeze(0)   # (1, 3, H, W)


def tensor_to_display_numpy(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a normalised image tensor to a displayable [0, 1] numpy array.

    Parameters
    ----------
    tensor : Tensor of shape (1, 3, H, W) or (3, H, W)

    Returns
    -------
    np.ndarray of shape (H, W, 3) in [0, 1]
    """
    img = tensor.squeeze().permute(1, 2, 0).cpu().numpy()   # (H, W, 3)
    img = img * IMAGENET_STD + IMAGENET_MEAN                 # Denormalise
    return np.clip(img, 0.0, 1.0).astype(np.float32)


# =============================================================================
#  SHAPExplainer Class
# =============================================================================

class SHAPExplainer:
    """
    Wrapper around ``shap.GradientExplainer`` for ResNet50.

    Parameters
    ----------
    model             : Trained ResNet50 (will be set to eval mode).
    background_tensor : Tensor (N, 3, H, W) — representative background images
                        used to estimate feature importance baselines.
    device            : Torch device (auto-detected if None).
    """

    def __init__(
        self,
        model:             torch.nn.Module,
        background_tensor: torch.Tensor,
        device:            torch.device = None,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.model  = model.to(device).eval()

        background = background_tensor.to(device)
        self.explainer = shap.GradientExplainer(self.model, background)
        print(f"[SHAP] GradientExplainer initialised  "
              f"(background: {background.shape[0]} images  |  device: {device})")

    def explain(
        self,
        input_tensor:    torch.Tensor,
        ranked_outputs:  int = 1,
    ) -> tuple:
        """
        Compute SHAP values for ``input_tensor``.

        Parameters
        ----------
        input_tensor   : Tensor (1, 3, H, W)
        ranked_outputs : Number of top-predicted classes to explain.

        Returns
        -------
        shap_values : list of arrays, length = ranked_outputs
        indices     : Tensor — top-k class indices
        """
        input_tensor = input_tensor.to(self.device)
        shap_values, indices = self.explainer.shap_values(
            input_tensor,
            ranked_outputs=ranked_outputs,
        )
        return shap_values, indices


# =============================================================================
#  SHAP Map Builder
# =============================================================================

def _build_shap_map(shap_values: list) -> np.ndarray:
    """
    Convert raw SHAP values (C, H, W) → aggregated importance map (H, W)
    normalised to [0, 1].

    Strategy: mean of absolute values across colour channels.
    """
    # shap_values is a list; element 0 has shape (1, C, H, W) for one image
    sv = np.array(shap_values[0])          # (1, C, H, W)
    sv = sv[0]                             # (C, H, W)
    sv = np.transpose(sv, (1, 2, 0))       # (H, W, C)

    shap_map = np.mean(np.abs(sv), axis=2) # (H, W)

    s_min, s_max = shap_map.min(), shap_map.max()
    if s_max - s_min > 1e-8:
        shap_map = (shap_map - s_min) / (s_max - s_min)
    else:
        shap_map = np.zeros_like(shap_map)

    return shap_map.astype(np.float32)


# =============================================================================
#  Public API
# =============================================================================

def generate_shap_explanation(
    model:             torch.nn.Module,
    pil_image:         Image.Image,
    background_loader: torch.utils.data.DataLoader,
    class_names:       list,
    n_background:      int           = 30,
    device:            torch.device  = None,
) -> tuple[plt.Figure, int]:
    """
    Full SHAP pipeline: image → explanation figure.

    Parameters
    ----------
    model             : Trained ResNet50 in eval mode.
    pil_image         : PIL.Image — input image to explain.
    background_loader : DataLoader providing training images for background.
    class_names       : List of class name strings.
    n_background      : Number of background images to use (default = 30).
                        ⚙️ Increase for more accurate SHAP (slower).
    device            : Torch device (auto-detected if None).

    Returns
    -------
    fig        : matplotlib Figure with 3 panels
    pred_class : int — predicted class index
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Collect background batch ───────────────────────────────────────────────
    bg_batches = []
    collected  = 0
    for imgs, _ in background_loader:
        bg_batches.append(imgs)
        collected += imgs.size(0)
        if collected >= n_background:
            break

    if not bg_batches:
        raise RuntimeError(
            "background_loader is empty — ensure dataset/train/ exists and "
            "contains images."
        )

    background_tensor = torch.cat(bg_batches, dim=0)[:n_background]
    print(f"[SHAP] Background tensor: {background_tensor.shape}")

    # ── Preprocess input ──────────────────────────────────────────────────────
    input_tensor = preprocess_pil_image(pil_image)   # (1, 3, H, W)

    # ── SHAP ─────────────────────────────────────────────────────────────────
    explainer               = SHAPExplainer(model, background_tensor, device=device)
    shap_values, indices    = explainer.explain(input_tensor, ranked_outputs=1)

    # ── Predicted class ───────────────────────────────────────────────────────
    pred_class = (
        indices[0].item()
        if isinstance(indices, torch.Tensor) and indices.ndim >= 1
        else int(np.array(indices).ravel()[0])
    )

    # ── Build SHAP map ────────────────────────────────────────────────────────
    shap_map   = _build_shap_map(shap_values)
    orig_np    = tensor_to_display_numpy(input_tensor)   # (H, W, 3) [0,1]
    class_label = (
        class_names[pred_class]
        if 0 <= pred_class < len(class_names)
        else f"Class {pred_class}"
    )

    # ── Build Figure ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Original
    axes[0].imshow(orig_np)
    axes[0].set_title("Original Image", fontsize=13, fontweight="bold")
    axes[0].axis("off")

    # Panel 2: SHAP importance map
    im = axes[1].imshow(shap_map, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("SHAP Feature Importance", fontsize=13, fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Importance")

    # Panel 3: SHAP overlay
    hot_rgb  = plt.cm.hot(shap_map)[:, :, :3]           # (H, W, 3) float
    overlay  = np.clip(0.55 * orig_np + 0.45 * hot_rgb, 0, 1)
    axes[2].imshow(overlay)
    axes[2].set_title("SHAP Overlay", fontsize=13, fontweight="bold")
    axes[2].axis("off")

    fig.suptitle(
        f"SHAP Explanation  —  Predicted: {class_label}",
        fontsize=15,
        fontweight="bold",
    )
    plt.tight_layout()

    return fig, pred_class


def save_shap_result(fig: plt.Figure, save_path: str) -> None:
    """Save the SHAP figure to disk."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[SHAP] Result saved → {save_path}")


# ─── CLI test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    from models.resnet50_model import load_model
    from data_preprocessing.preprocess import get_dataloaders, CLASS_NAMES

    parser = argparse.ArgumentParser(description="Run SHAP on a single image")
    parser.add_argument("--image",  required=True, help="Path to pig skin image")
    parser.add_argument("--model",  default=os.path.join(ROOT_DIR, "saved_models",
                                                          "pig_disease_model.pth"))
    parser.add_argument("--output", default=os.path.join(ROOT_DIR, "results",
                                                          "shap_results", "result.png"))
    args = parser.parse_args()

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net        = load_model(args.model, device=device)
    loaders, _, _ = get_dataloaders(
        os.path.join(ROOT_DIR, "dataset"), batch_size=16
    )
    img = Image.open(args.image).convert("RGB")

    fig, pred = generate_shap_explanation(
        net, img, loaders["train"], CLASS_NAMES, n_background=30, device=device
    )
    save_shap_result(fig, args.output)
    print(f"SHAP Prediction: {CLASS_NAMES[pred]}")
