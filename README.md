# 🐷 Pig Skin Disease Detection with Explainable AI

> **ResNet50** · **Grad-CAM** · **SHAP** · **Streamlit**  
> A complete deep learning research project for automated pig skin disease diagnosis with visual AI explanations.

---

## 📁 Project Structure

```
pig_skin_disease_xai/
│
├── dataset/                        ← Put your images here
│   ├── train/
│   │   ├── Bacterial_Erysipelas/
│   │   ├── Environmental_Dermatitis/
│   │   ├── Environmental_Sunburn/
│   │   ├── Fungal_Pityriasis_Rosea/
│   │   ├── Fungal_Ringworm/
│   │   ├── Greasy_Pig_Disease/
│   │   ├── Healthy/
│   │   ├── Parasitic_Mange/
│   │   ├── Viral_Foot_and_Mouth_Disease/
│   │   └── Viral_Swinepox/
│   ├── valid/  (same 10 sub-folders)
│   └── test/   (same 10 sub-folders)
│
├── data_preprocessing/
│   └── preprocess.py               ← Transforms + DataLoaders
│
├── models/
│   └── resnet50_model.py           ← ResNet50 architecture
│
├── training/
│   └── train_model.py              ← Training loop
│
├── evaluation/
│   └── evaluate_model.py           ← Metrics + confusion matrix
│
├── explainability/
│   ├── gradcam.py                  ← Grad-CAM implementation
│   └── shap_explainer.py           ← SHAP implementation
│
├── saved_models/
│   └── pig_disease_model.pth       ← Auto-saved best checkpoint
│
├── results/
│   ├── accuracy_plot.png
│   ├── loss_plot.png
│   ├── confusion_matrix.png
│   ├── gradcam_results/
│   └── shap_results/
│
├── app/
│   └── streamlit_app.py            ← Interactive web interface
│
├── requirements.txt
└── README.md
```

---

## 🔟 Disease Classes

| # | Class Name | Category |
|---|-----------|----------|
| 0 | Bacterial_Erysipelas | Bacterial |
| 1 | Environmental_Dermatitis | Environmental |
| 2 | Environmental_Sunburn | Environmental |
| 3 | Fungal_Pityriasis_Rosea | Fungal |
| 4 | Fungal_Ringworm | Fungal |
| 5 | Greasy_Pig_Disease | Other |
| 6 | Healthy | Healthy |
| 7 | Parasitic_Mange | Parasitic |
| 8 | Viral_Foot_and_Mouth_Disease | Viral |
| 9 | Viral_Swinepox | Viral |

> ⚠️ **Important**: Your dataset folder names **must exactly match** the class names above (case-sensitive). They are sorted alphabetically by `torchvision.datasets.ImageFolder`.

---

## 🚀 Step-by-Step: How to Run

### Step 1 — Clone / Download the Project

```bash
# If using git:
git clone <your-repo-url>
cd pig_skin_disease_xai

# Or just unzip the project folder and navigate into it
cd pig_skin_disease_xai
```

---

### Step 2 — Create a Virtual Environment

```bash
# Create environment
python -m venv venv

# Activate (Linux / macOS)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

**For GPU (NVIDIA CUDA)** — install the CUDA-enabled PyTorch version first:

```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Then install the rest
pip install -r requirements.txt
```

---

### Step 4 — Prepare Your Dataset

Organise your pig skin images in this exact structure:

```
dataset/
  train/
    Bacterial_Erysipelas/    ← put .jpg / .png images here
    Environmental_Dermatitis/
    Environmental_Sunburn/
    Fungal_Pityriasis_Rosea/
    Fungal_Ringworm/
    Greasy_Pig_Disease/
    Healthy/
    Parasitic_Mange/
    Viral_Foot_and_Mouth_Disease/
    Viral_Swinepox/
  valid/
    (same 10 class folders)
  test/
    (same 10 class folders)
```

**Recommended split:** 70% train · 15% valid · 15% test

---

### Step 5 — Train the Model

```bash
python training/train_model.py
```

**What happens:**
- Loads dataset from `dataset/`
- Fine-tunes pretrained ResNet50 for 30 epochs
- Saves best checkpoint → `saved_models/pig_disease_model.pth`
- Saves plots → `results/accuracy_plot.png` and `results/loss_plot.png`

**Expected output:**
```
Epoch [  1 / 30]
──────────────────────────────────────────────────────────
  🔵  Train  │  Loss: 1.8423  │  Acc: 42.15%
  🟠  Valid  │  Loss: 1.5201  │  Acc: 55.30%
  ✅  New best saved (Val Acc: 55.30%)
...
```

---

### Step 6 — Evaluate the Model

```bash
python evaluation/evaluate_model.py
```

**What happens:**
- Loads best model from `saved_models/pig_disease_model.pth`
- Runs inference on all test images
- Prints Accuracy / Precision / Recall / F1 + per-class report
- Saves `results/confusion_matrix.png`

---

### Step 7 — Launch the Streamlit App

```bash
streamlit run app/streamlit_app.py
```

Open your browser at: **http://localhost:8501**

**App workflow:**
1. Upload a pig skin image
2. View predicted disease + confidence score
3. View Grad-CAM heatmap (infected region highlighted)
4. View SHAP feature importance map
5. Download explanation images

---

### Step 8 (Optional) — Run Grad-CAM from CLI

```bash
python explainability/gradcam.py \
    --image path/to/pig_image.jpg \
    --model saved_models/pig_disease_model.pth \
    --output results/gradcam_results/my_result.png
```

---

### Step 9 (Optional) — Run SHAP from CLI

```bash
python explainability/shap_explainer.py \
    --image path/to/pig_image.jpg \
    --model saved_models/pig_disease_model.pth \
    --output results/shap_results/my_result.png
```

---

## ⚙️ Where to Modify Things

This section lists every configurable parameter and exactly which file to edit.

---

### 🗃️ Dataset Configuration

| What to change | File | Variable |
|----------------|------|----------|
| Class names / order | `data_preprocessing/preprocess.py` | `CLASS_NAMES` (line ~17) |
| Number of classes | `data_preprocessing/preprocess.py` | `NUM_CLASSES` |
| Image input size | `data_preprocessing/preprocess.py` | `IMAGE_SIZE` (default: 224) |
| Batch size | `data_preprocessing/preprocess.py` | `BATCH_SIZE` (default: 32) |
| Data augmentation | `data_preprocessing/preprocess.py` | `train_transform` inside `get_transforms()` |
| Dataset root path | `training/train_model.py` | `DATASET_DIR` |

---

### 🧠 Model Configuration

| What to change | File | Variable |
|----------------|------|----------|
| Number of output classes | `models/resnet50_model.py` | `NUM_CLASSES` |
| Dropout rate in FC head | `models/resnet50_model.py` | `dropout_rate` param in `build_resnet50()` |
| Use pretrained weights | `training/train_model.py` | `PRETRAINED = True/False` |
| Freeze backbone | `training/train_model.py` | `FREEZE_BACKBONE = True/False` |
| Grad-CAM target layer | `explainability/gradcam.py` | `TARGET_LAYER` (default: `"layer4"`) |

---

### 🎯 Training Hyperparameters

| Parameter | File | Variable | Default |
|-----------|------|----------|---------|
| Learning rate | `training/train_model.py` | `LEARNING_RATE` | `0.001` |
| Epochs | `training/train_model.py` | `NUM_EPOCHS` | `30` |
| Batch size | `training/train_model.py` | `BATCH_SIZE` | `32` |
| LR decay step | `training/train_model.py` | `STEP_SIZE` | `10` |
| LR decay factor | `training/train_model.py` | `GAMMA` | `0.1` |
| CPU workers | `training/train_model.py` | `NUM_WORKERS` | `4` (use `0` on Windows) |

---

### 📊 SHAP Configuration

| What to change | File | Variable |
|----------------|------|----------|
| Background images count | `app/streamlit_app.py` | `n_background=30` in SHAP section |
| Background images count (CLI) | `explainability/shap_explainer.py` | `n_background` param |

> Increase `n_background` for more accurate SHAP values (but slower computation).

---

### 🔥 Grad-CAM Configuration

| What to change | File | Variable |
|----------------|------|----------|
| Target convolutional layer | `explainability/gradcam.py` | `TARGET_LAYER = "layer4"` |
| Heatmap blend opacity | Streamlit sidebar slider | "Grad-CAM Blend Opacity" |

---

### 📁 Output Paths

| Output | File | Variable |
|--------|------|----------|
| Trained model path | `training/train_model.py` | `SAVE_MODEL_DIR` |
| Plots & results | `training/train_model.py` | `RESULTS_DIR` |
| Streamlit model path | `app/streamlit_app.py` | `MODEL_PATH` |

---

## 🐛 Common Issues & Fixes

### 1. `FileNotFoundError: No such file — pig_disease_model.pth`
**Fix:** Run training first:
```bash
python training/train_model.py
```

### 2. `CUDA out of memory`
**Fix:** Reduce batch size in `training/train_model.py`:
```python
BATCH_SIZE = 16   # or 8
```

### 3. SHAP takes too long
**Fix:** Reduce background images in `app/streamlit_app.py`:
```python
n_background=10   # default is 30
```
Or disable SHAP via the sidebar toggle.

### 4. Windows multiprocessing error
**Fix:** Set `NUM_WORKERS = 0` in `training/train_model.py` and `evaluation/evaluate_model.py`.

### 5. `RuntimeError: Expected all tensors to be on same device`
**Fix:** The device is auto-detected. If you have multiple GPUs, explicitly set in `training/train_model.py`:
```python
device = torch.device("cuda:0")
```

### 6. Dataset class mismatch
**Fix:** Ensure your dataset folder names **exactly** match `CLASS_NAMES` in `preprocess.py`, including capitalisation and underscores.

---

## 📋 Training Parameters Summary

```
┌─────────────────────────────────────────────┐
│            Training Configuration            │
├────────────────────┬────────────────────────┤
│ Model              │ ResNet50 (pretrained)   │
│ Optimizer          │ Adam (weight_decay=1e-4)│
│ Loss Function      │ CrossEntropyLoss        │
│ Batch Size         │ 32                      │
│ Epochs             │ 30                      │
│ Learning Rate      │ 0.001                   │
│ LR Schedule        │ StepLR (×0.1 / 10 ep.) │
│ Input Size         │ 224 × 224 × 3           │
│ Output Classes     │ 10                      │
└────────────────────┴────────────────────────┘
```

---

## 🔬 Pipeline Architecture

```
Pig Skin Image
      │
      ▼
Image Preprocessing
  • Resize to 224×224
  • Normalize (ImageNet stats)
  • Augmentation (train only)
      │
      ▼
ResNet50 Backbone
  • 50-layer CNN
  • Global Average Pooling
  • Dropout(0.5) + Linear(2048→10)
      │
      ▼
Disease Classification
  • Softmax → 10 class probabilities
      │
      ├──────────────────┐
      ▼                  ▼
  Grad-CAM           SHAP
  Heatmap         Feature Map
      │                  │
      └────────┬─────────┘
               ▼
     Streamlit Visualisation
```

---

## 📄 Citation / Reference

If you use this project in academic research, please cite:

```bibtex
@misc{pig_skin_xai_2024,
  title     = {Pig Skin Disease Detection with Explainable AI},
  author    = {Your Name},
  year      = {2024},
  note      = {ResNet50 + Grad-CAM + SHAP + Streamlit},
  url       = {https://github.com/your-repo}
}
```

---

## 📜 License

MIT License — free to use for research and educational purposes.
