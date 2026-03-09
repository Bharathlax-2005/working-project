"""
=============================================================================
 app/streamlit_app.py
 Pig Skin Disease Detection — Interactive Streamlit Interface
=============================================================================
 Run:
   streamlit run app/streamlit_app.py

 Features:
   • Upload any pig skin image (JPG / PNG / JPEG)
   • ResNet50 disease prediction + confidence score
   • Top-5 probability bar chart
   • Grad-CAM heatmap visualisation
   • SHAP feature importance explanation
   • Auto-save results to results/gradcam_results/ & results/shap_results/
=============================================================================
"""

import io
import os
import sys

import matplotlib
matplotlib.use("Agg")                     # Must set before any plt import
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from data_preprocessing.preprocess import CLASS_NAMES
from explainability.gradcam import generate_gradcam, save_gradcam_result
from explainability.shap_explainer import (
    generate_shap_explanation,
    save_shap_result,
)
from models.resnet50_model import load_model

# =============================================================================
#  ⚙️  CONFIGURATION  —  modify paths here if needed
# =============================================================================
MODEL_PATH  = os.path.join(ROOT_DIR, "saved_models", "pig_disease_model.pth")
DATASET_DIR = os.path.join(ROOT_DIR, "dataset")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 10
IMAGE_SIZE  = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
# =============================================================================

# ── Disease metadata (emoji + badge colour) ───────────────────────────────────
CLASS_META = {
    "Bacterial_Erysipelas":           {"emoji": "🦠", "color": "#e74c3c"},
    "Environmental_Dermatitis":       {"emoji": "🌿", "color": "#f39c12"},
    "Environmental_Sunburn":          {"emoji": "☀️",  "color": "#e67e22"},
    "Fungal_Pityriasis_Rosea":        {"emoji": "🍄", "color": "#9b59b6"},
    "Fungal_Ringworm":                {"emoji": "🔵", "color": "#8e44ad"},
    "Greasy_Pig_Disease":             {"emoji": "💧", "color": "#3498db"},
    "Healthy":                        {"emoji": "✅", "color": "#2ecc71"},
    "Parasitic_Mange":                {"emoji": "🪲", "color": "#c0392b"},
    "Viral_Foot_and_Mouth_Disease":   {"emoji": "🦶", "color": "#16a085"},
    "Viral_Swinepox":                 {"emoji": "🔴", "color": "#d35400"},
}


# =============================================================================
#  Cached Resources
# =============================================================================

@st.cache_resource(show_spinner="🔄  Loading ResNet50 model …")
def _load_model() -> torch.nn.Module:
    return load_model(MODEL_PATH, num_classes=NUM_CLASSES, device=DEVICE)


@st.cache_resource(show_spinner="📦  Loading background dataset for SHAP …")
def _load_background_loader():
    """Return a DataLoader for SHAP background sampling, or None if unavailable."""
    try:
        from data_preprocessing.preprocess import get_dataloaders
        loaders, _, _ = get_dataloaders(DATASET_DIR, batch_size=16, num_workers=0)
        return loaders["train"]
    except Exception as exc:
        st.warning(f"⚠️  Could not load background dataset: {exc}")
        return None


# =============================================================================
#  Inference
# =============================================================================

def _predict(model: torch.nn.Module, pil_image: Image.Image) -> np.ndarray:
    """
    Run forward pass and return softmax probability array of shape (10,).
    """
    tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tensor = tf(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.nn.functional.softmax(logits, dim=1)[0]

    return probs.cpu().numpy()


# =============================================================================
#  Chart Helper
# =============================================================================

def _confidence_chart(probs: np.ndarray, class_names: list) -> plt.Figure:
    """Horizontal bar chart showing top-5 predicted probabilities."""
    top_n   = min(5, len(class_names))
    idx     = np.argsort(probs)[::-1][:top_n]
    labels  = [class_names[i].replace("_", " ") for i in idx]
    values  = [probs[i] * 100 for i in idx]
    colors  = [CLASS_META.get(class_names[i], {}).get("color", "#3498db") for i in idx]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    bars    = ax.barh(labels[::-1], values[::-1], color=colors[::-1],
                      edgecolor="white", linewidth=0.6, height=0.55)
    ax.set_xlabel("Confidence (%)", fontsize=11)
    ax.set_title("Top-5 Predictions", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 110)
    ax.spines[["top", "right"]].set_visible(False)

    for bar, val in zip(bars, values[::-1]):
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=10,
        )
    plt.tight_layout()
    return fig


# =============================================================================
#  Page Layout
# =============================================================================

def _inject_css() -> None:
    st.markdown(
        """
        <style>
        /* ── Main header ──────────────────────────────────────── */
        .app-header {
            text-align: center;
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
            padding: 24px 20px;
            border-radius: 14px;
            color: white;
            margin-bottom: 28px;
        }
        .app-header h1 { margin: 0; font-size: 2rem; }
        .app-header p  { margin: 6px 0 0 0; font-size: 1rem; opacity: 0.9; }

        /* ── Section headers ──────────────────────────────────── */
        .sec-header {
            font-size: 1.2rem;
            font-weight: 700;
            color: #1e293b;
            border-left: 4px solid #4f46e5;
            padding-left: 10px;
            margin: 24px 0 10px 0;
        }

        /* ── Prediction box ───────────────────────────────────── */
        .pred-box {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-left: 5px solid #4f46e5;
            padding: 16px 20px;
            border-radius: 10px;
            margin-bottom: 12px;
        }
        .pred-box h2 { margin: 0 0 6px 0; font-size: 1.6rem; }
        .pred-box p  { margin: 0; font-size: 0.95rem; color: #475569; }

        /* ── Class cards ──────────────────────────────────────── */
        .cls-card {
            background: white;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 10px 6px;
            text-align: center;
            font-size: 0.78rem;
            box-shadow: 0 1px 4px rgba(0,0,0,0.05);
            margin-bottom: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    # ── Page config ──────────────────────────────────────────────────────────
    st.set_page_config(
        page_title="Pig Skin Disease Detection",
        page_icon="🐷",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()

    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="app-header">
            <h1>🐷 Pig Skin Disease Detection</h1>
            <p>ResNet50 Deep Learning  ·  Explainable AI via Grad-CAM & SHAP</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        st.markdown("---")

        enable_gradcam  = st.toggle("🔥 Grad-CAM Visualisation", value=True)
        enable_shap     = st.toggle("📊 SHAP Explanation",        value=True)
        gradcam_alpha   = st.slider(
            "Grad-CAM Blend Opacity", min_value=0.3, max_value=0.8,
            value=0.5, step=0.05,
            help="Higher = more original image visible in overlay."
        )

        st.markdown("---")
        st.markdown("### 📋 Disease Classes")
        for cls, meta in CLASS_META.items():
            st.markdown(f"{meta['emoji']} {cls.replace('_', ' ')}")

        st.markdown("---")
        st.info(
            "**Model:**  ResNet50 (ImageNet pretrained, fine-tuned)\n\n"
            "**XAI:**   Grad-CAM + SHAP GradientExplainer\n\n"
            f"**Device:**  {DEVICE}"
        )

    # ── Load model ────────────────────────────────────────────────────────────
    try:
        model = _load_model()
        st.sidebar.success(f"✅ Model ready  ({DEVICE})")
    except FileNotFoundError as exc:
        st.error(
            f"❌ **{exc}**\n\n"
            "Train the model first:\n```bash\npython training/train_model.py\n```"
        )
        st.stop()

    # =========================================================================
    #  Section 1 — Image Upload
    # =========================================================================
    st.markdown('<div class="sec-header">📤 Upload Pig Image</div>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Choose a pig skin image (JPG / PNG / JPEG)",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear, well-lit photograph of pig skin.",
    )

    # ── Welcome screen when no image is uploaded ──────────────────────────────
    if uploaded is None:
        st.info("👆 Upload an image above to start the analysis pipeline.")

        st.markdown("**Detectable conditions:**")
        cols = st.columns(5)
        for idx, (cls, meta) in enumerate(CLASS_META.items()):
            with cols[idx % 5]:
                st.markdown(
                    f"<div class='cls-card'>{meta['emoji']}<br>"
                    f"{cls.replace('_', ' ')}</div>",
                    unsafe_allow_html=True,
                )
        return

    # ── Load uploaded image ───────────────────────────────────────────────────
    pil_image = Image.open(uploaded).convert("RGB")

    col_img, col_pred = st.columns([1, 1], gap="large")

    # =========================================================================
    #  Section 2 — Image Preview + Prediction
    # =========================================================================
    with col_img:
        st.markdown('<div class="sec-header">🖼️ Uploaded Image</div>',
                    unsafe_allow_html=True)
        st.image(pil_image, use_container_width=True, caption="Input image")

    with col_pred:
        st.markdown('<div class="sec-header">🎯 Prediction</div>',
                    unsafe_allow_html=True)

        with st.spinner("🔍 Running inference …"):
            probs = _predict(model, pil_image)

        pred_idx    = int(np.argmax(probs))
        pred_cls    = CLASS_NAMES[pred_idx]
        confidence  = float(probs[pred_idx])
        meta        = CLASS_META.get(pred_cls, {"emoji": "🐷", "color": "#4f46e5"})

        # ── Prediction badge ──────────────────────────────────────────────────
        st.markdown(
            f"""
            <div class="pred-box">
                <h2 style="color:{meta['color']};">
                    {meta['emoji']}  {pred_cls.replace('_', ' ')}
                </h2>
                <p><strong>Confidence:</strong>  {confidence * 100:.2f}%</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Progress bar
        st.progress(float(confidence))

        # Confidence chart
        chart = _confidence_chart(probs, CLASS_NAMES)
        buf   = io.BytesIO()
        chart.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        buf.seek(0)
        st.image(buf, use_container_width=True)
        plt.close(chart)

    st.divider()

    # =========================================================================
    #  Section 3 — Grad-CAM
    # =========================================================================
    if enable_gradcam:
        st.markdown('<div class="sec-header">🔥 Grad-CAM Explanation</div>',
                    unsafe_allow_html=True)
        st.caption(
            "Grad-CAM highlights the **image regions** the model focused on "
            "when making its prediction. Red/yellow = high importance."
        )

        with st.spinner("Generating Grad-CAM heatmap …"):
            try:
                overlay, colormap, gc_class, gc_conf = generate_gradcam(
                    model,
                    pil_image,
                    alpha=gradcam_alpha,
                    device=DEVICE,
                )
                orig_resized = np.array(pil_image.resize((IMAGE_SIZE, IMAGE_SIZE)))

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.image(orig_resized, caption="Original",      use_container_width=True)
                with c2:
                    st.image(colormap,     caption="Grad-CAM Heat", use_container_width=True)
                with c3:
                    st.image(overlay,      caption=f"Overlay  (α={gradcam_alpha:.2f})",
                             use_container_width=True)

                st.success(
                    f"✅ Grad-CAM complete — "
                    f"Prediction: **{CLASS_NAMES[gc_class].replace('_', ' ')}** "
                    f"({gc_conf * 100:.1f}%)"
                )

                # ── Auto-save ─────────────────────────────────────────────────
                os.makedirs(os.path.join(RESULTS_DIR, "gradcam_results"), exist_ok=True)
                gc_save = os.path.join(
                    RESULTS_DIR, "gradcam_results", f"{pred_cls}_gradcam.png"
                )
                save_gradcam_result(
                    pil_image, overlay, colormap, pred_cls, gc_conf, gc_save
                )

                # ── Download button ───────────────────────────────────────────
                fig_gc, ax_gc = plt.subplots(1, 3, figsize=(15, 4))
                for ax, img, t in zip(
                    ax_gc,
                    [orig_resized, colormap, overlay],
                    ["Original", "Heatmap", "Overlay"],
                ):
                    ax.imshow(img); ax.set_title(t); ax.axis("off")
                fig_gc.suptitle(
                    f"{CLASS_NAMES[gc_class].replace('_',' ')} ({gc_conf*100:.1f}%)",
                    fontweight="bold",
                )
                plt.tight_layout()
                dl_buf = io.BytesIO()
                fig_gc.savefig(dl_buf, format="png", dpi=150, bbox_inches="tight")
                dl_buf.seek(0)
                plt.close(fig_gc)
                st.download_button(
                    "⬇️  Download Grad-CAM",
                    data=dl_buf,
                    file_name=f"{pred_cls}_gradcam.png",
                    mime="image/png",
                )

            except Exception as exc:
                st.error(f"Grad-CAM error: {exc}")

        st.divider()

    # =========================================================================
    #  Section 4 — SHAP
    # =========================================================================
    if enable_shap:
        st.markdown('<div class="sec-header">📊 SHAP Explanation</div>',
                    unsafe_allow_html=True)
        st.caption(
            "SHAP shows which **pixels / features** had the highest impact on "
            "the model's decision. Brighter = more important."
        )

        background_loader = _load_background_loader()

        if background_loader is None:
            st.warning(
                "⚠️ SHAP requires the training dataset.\n\n"
                "Ensure `dataset/train/` is populated and re-launch the app."
            )
        else:
            with st.spinner(
                "Computing SHAP values — this may take 20–60 s on CPU …"
            ):
                try:
                    shap_fig, shap_class = generate_shap_explanation(
                        model,
                        pil_image,
                        background_loader,
                        CLASS_NAMES,
                        n_background=30,     # ⚙️ Increase for accuracy, slower
                        device=DEVICE,
                    )

                    # ── Render in Streamlit ────────────────────────────────────
                    shap_buf = io.BytesIO()
                    shap_fig.savefig(
                        shap_buf, format="png", dpi=150, bbox_inches="tight"
                    )
                    shap_buf.seek(0)
                    st.image(
                        shap_buf,
                        caption="SHAP Feature Importance Analysis",
                        use_container_width=True,
                    )
                    plt.close(shap_fig)

                    st.success(
                        f"✅ SHAP complete — "
                        f"Most influential features identified for: "
                        f"**{CLASS_NAMES[shap_class].replace('_', ' ')}**"
                    )

                    # ── Auto-save ──────────────────────────────────────────────
                    os.makedirs(
                        os.path.join(RESULTS_DIR, "shap_results"), exist_ok=True
                    )
                    shap_save = os.path.join(
                        RESULTS_DIR, "shap_results", f"{pred_cls}_shap.png"
                    )
                    # Regenerate for file save (buffer already consumed)
                    shap_fig2, _ = generate_shap_explanation(
                        model, pil_image, background_loader,
                        CLASS_NAMES, n_background=30, device=DEVICE,
                    )
                    save_shap_result(shap_fig2, shap_save)

                    # ── Download button ────────────────────────────────────────
                    shap_buf.seek(0)
                    st.download_button(
                        "⬇️  Download SHAP",
                        data=shap_buf,
                        file_name=f"{pred_cls}_shap.png",
                        mime="image/png",
                    )

                except Exception as exc:
                    st.error(f"SHAP error: {exc}")

    # =========================================================================
    #  Footer
    # =========================================================================
    st.divider()
    st.markdown(
        "<div style='text-align:center; color:#94a3b8; font-size:0.82rem;'>"
        "🐷  Pig Skin Disease Detection System  ·  "
        "ResNet50 + Grad-CAM + SHAP  ·  Built with Streamlit"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
