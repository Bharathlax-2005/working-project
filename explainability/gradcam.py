"""
=============================================================================
 explainability/gradcam.py
 Pig Skin Disease Detection — Gradient-weighted Class Activation Mapping
=============================================================================
 Method:  Grad-CAM (Selvaraju et al., 2017)
          https://arxiv.org/abs/1610.02391

 What it does:
   Uses the gradients flowing into the last convolutional layer (layer4 in
   ResNet50) to produce a coarse localisation map that highlights the image
   regions most important for predicting a specific class.

 Key function:
   generate_gradcam(model, image_input, class_idx, device)
     → overlay (np.ndarray)   - original blended with heatmap
     → colormap (np.ndarray)  - pure JET heatmap
     → pred_class (int)       - predicted class index
     → confidence (float)     - prediction confidence [0,1]
=============================================================================
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_cm
from torchvision import transforms
from PIL import Image

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

# ─── Constants ────────────────────────────────────────────────────────────────
IMAGE_SIZE      = 224
TARGET_LAYER    = "layer4"         # ⚙️ Last conv block of ResNet50
IMAGENET_MEAN   = [0.485, 0.456, 0.406]
IMAGENET_STD    = [0.229, 0.224, 0.225]


# =============================================================================
#  GradCAM Class
# =============================================================================

class GradCAM:
    """
    Pure-PyTorch Grad-CAM implementation using forward / backward hooks.

    Usage
    -----
    gradcam = GradCAM(model, target_layer_name="layer4")
    cam, pred_class, confidence = gradcam.generate(input_tensor)
    """

    def __init__(self, model: torch.nn.Module, target_layer_name: str = TARGET_LAYER):
        self.model       = model
        self.model.eval()
        self._activations = None
        self._gradients   = None
        self._handles     = []
        self._register_hooks(target_layer_name)

    # ── Hook Registration ────────────────────────────────────────────────────

    def _register_hooks(self, layer_name: str) -> None:
        """Attach forward and backward hooks to the target layer."""
        named_modules = dict(self.model.named_modules())
        if layer_name not in named_modules:
            raise ValueError(
                f"Layer '{layer_name}' not found in model.\n"
                f"Available layers: {list(named_modules.keys())[:20]} …"
            )
        target = named_modules[layer_name]

        def _forward_hook(module, inp, output):
            self._activations = output.detach()

        def _backward_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self._handles.append(target.register_forward_hook(_forward_hook))
        self._handles.append(target.register_full_backward_hook(_backward_hook))

    # ── Cleanup ──────────────────────────────────────────────────────────────

    def remove_hooks(self) -> None:
        """Remove all registered hooks (call when done to free memory)."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # ── Core Generate ────────────────────────────────────────────────────────

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx:    int = None,
    ) -> tuple[np.ndarray, int, float]:
        """
        Compute the Grad-CAM heatmap for one image.

        Parameters
        ----------
        input_tensor : Tensor of shape (1, C, H, W) — preprocessed image.
        class_idx    : Target class index.  None → uses predicted class.

        Returns
        -------
        cam        : np.ndarray (H, W) in [0, 1]
        pred_class : int   — predicted class index
        confidence : float — softmax probability of predicted class
        """
        # ── Forward pass ──────────────────────────────────────────────────────
        logits = self.model(input_tensor)                        # (1, C)
        probs  = F.softmax(logits, dim=1)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        confidence = probs[0, class_idx].item()

        # ── Backward pass ─────────────────────────────────────────────────────
        self.model.zero_grad()
        logits[0, class_idx].backward(retain_graph=False)

        # ── Grad-CAM computation ──────────────────────────────────────────────
        # weights: global average pooled gradients  (1, C_feat, 1, 1)
        weights = self._gradients.mean(dim=[2, 3], keepdim=True)

        # weighted sum of activations  (1, 1, h, w)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)                                        # Remove negatives

        # ── Up-sample to input size ───────────────────────────────────────────
        cam = F.interpolate(
            cam,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        # ── Normalise to [0, 1] ───────────────────────────────────────────────
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, class_idx, confidence


# =============================================================================
#  Pre/Post-processing Utilities
# =============================================================================

def preprocess_pil_image(pil_image: Image.Image) -> torch.Tensor:
    """
    Resize, convert to tensor, and normalise a PIL image.

    Returns
    -------
    Tensor of shape (1, 3, 224, 224)
    """
    tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return tf(pil_image).unsqueeze(0)   # (1, C, H, W)


def overlay_heatmap(
    original_image: Image.Image,
    cam:            np.ndarray,
    alpha:          float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Blend the Grad-CAM heatmap with the original image.

    Parameters
    ----------
    original_image : PIL.Image
    cam            : Normalised heatmap array (H, W) in [0, 1]
    alpha          : Weight for original image in the blend (default = 0.5)

    Returns
    -------
    overlay  : np.ndarray (H, W, 3) uint8 — blended image
    colormap : np.ndarray (H, W, 3) uint8 — pure JET-coloured heatmap
    """
    orig_np  = np.array(original_image.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32)
    colormap = (mpl_cm.jet(cam)[:, :, :3] * 255).astype(np.float32)
    overlay  = np.clip(alpha * orig_np + (1 - alpha) * colormap, 0, 255).astype(np.uint8)
    colormap = colormap.astype(np.uint8)

    return overlay, colormap


# =============================================================================
#  Public API  —  called by streamlit_app.py and CLI scripts
# =============================================================================

def generate_gradcam(
    model:        torch.nn.Module,
    image_input,                   # PIL.Image or str (file path)
    class_idx:    int   = None,
    alpha:        float = 0.5,
    device:       torch.device = None,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """
    Full Grad-CAM pipeline: image → heatmap overlay.

    Parameters
    ----------
    model       : Trained ResNet50 (eval mode).
    image_input : A PIL.Image object or a file-path string.
    class_idx   : Target class (None → use predicted class).
    alpha       : Blend opacity for overlay (default = 0.5).
    device      : Torch device (auto-detected if None).

    Returns
    -------
    overlay    : np.ndarray  — blended heatmap image
    colormap   : np.ndarray  — pure colour heatmap
    pred_class : int         — predicted class index
    confidence : float       — confidence score [0, 1]
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load image ────────────────────────────────────────────────────────────
    if isinstance(image_input, str):
        pil_image = Image.open(image_input).convert("RGB")
    else:
        pil_image = image_input.convert("RGB")

    input_tensor = preprocess_pil_image(pil_image).to(device)
    model        = model.to(device)

    # ── Run Grad-CAM ─────────────────────────────────────────────────────────
    gcam                           = GradCAM(model, target_layer_name=TARGET_LAYER)
    cam, pred_class, confidence    = gcam.generate(input_tensor, class_idx)
    gcam.remove_hooks()

    # ── Overlay ───────────────────────────────────────────────────────────────
    overlay, colormap = overlay_heatmap(pil_image, cam, alpha=alpha)

    return overlay, colormap, pred_class, confidence


def save_gradcam_result(
    original_image: Image.Image,
    overlay:        np.ndarray,
    colormap:       np.ndarray,
    class_name:     str,
    confidence:     float,
    save_path:      str,
) -> None:
    """
    Save a 3-panel figure:  Original  |  GradCAM Heatmap  |  Overlay.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    orig_np = np.array(original_image.resize((IMAGE_SIZE, IMAGE_SIZE)))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    panels = [
        (orig_np,   "Original Image"),
        (colormap,  "Grad-CAM Heatmap"),
        (overlay,   "Overlay"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=13)
        ax.axis("off")

    fig.suptitle(
        f"Grad-CAM  —  Prediction: {class_name}  ({confidence * 100:.1f}%)",
        fontsize=15,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[GRADCAM] Result saved → {save_path}")


# ─── CLI test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    from models.resnet50_model import load_model
    from data_preprocessing.preprocess import CLASS_NAMES

    parser = argparse.ArgumentParser(description="Run Grad-CAM on a single image")
    parser.add_argument("--image",  required=True, help="Path to pig skin image")
    parser.add_argument("--model",  default=os.path.join(ROOT_DIR, "saved_models",
                                                          "pig_disease_model.pth"))
    parser.add_argument("--output", default=os.path.join(ROOT_DIR, "results",
                                                          "gradcam_results", "result.png"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net    = load_model(args.model, device=device)
    img    = Image.open(args.image).convert("RGB")

    overlay, colormap, pred, conf = generate_gradcam(net, img, device=device)
    save_gradcam_result(img, overlay, colormap, CLASS_NAMES[pred], conf, args.output)
    print(f"Prediction: {CLASS_NAMES[pred]}  ({conf * 100:.1f}%)")
