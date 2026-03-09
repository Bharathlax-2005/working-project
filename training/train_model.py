"""
=============================================================================
 training/train_model.py
 Pig Skin Disease Detection — Model Training Script
=============================================================================
 Training Configuration:
   Optimizer  : Adam
   Loss       : CrossEntropyLoss
   Batch size : 32
   Epochs     : 30
   LR         : 0.001  (decayed ×0.1 every 10 epochs via StepLR)

 Outputs:
   saved_models/pig_disease_model.pth   — best checkpoint
   results/accuracy_plot.png            — train vs val accuracy
   results/loss_plot.png                — train vs val loss
=============================================================================
"""

import os
import sys
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")            # Non-interactive backend for servers
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import StepLR

# ── Path setup so sibling packages are importable ────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from data_preprocessing.preprocess import get_dataloaders
from models.resnet50_model import build_resnet50

# =============================================================================
#  ⚙️  CONFIGURATION  —  modify these values to change training behaviour
# =============================================================================
DATASET_DIR    = os.path.join(ROOT_DIR, "dataset")      # Path to dataset root
SAVE_MODEL_DIR = os.path.join(ROOT_DIR, "saved_models") # Where .pth is saved
RESULTS_DIR    = os.path.join(ROOT_DIR, "results")      # Where plots are saved

NUM_CLASSES    = 10      # ⚙️ Change if class count changes
BATCH_SIZE     = 32      # ⚙️ Reduce to 16 if GPU OOM
NUM_EPOCHS     = 30      # ⚙️ Increase for better accuracy
LEARNING_RATE  = 1e-3    # ⚙️ Adam initial learning rate
STEP_SIZE      = 10      # ⚙️ LR scheduler: decay every N epochs
GAMMA          = 0.1     # ⚙️ LR scheduler: multiply LR by this factor
PRETRAINED     = True    # ⚙️ Use ImageNet pretrained weights
FREEZE_BACKBONE = False  # ⚙️ True = train only FC head (fast, less accurate)
NUM_WORKERS    = 4       # ⚙️ Set 0 on Windows if multiprocessing errors occur
# =============================================================================


# ─── Directory Setup ──────────────────────────────────────────────────────────

def _ensure_dirs() -> None:
    os.makedirs(SAVE_MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR,    exist_ok=True)


# ─── Plot Helpers ─────────────────────────────────────────────────────────────

def _save_accuracy_plot(history: dict) -> None:
    epochs = range(1, len(history["train_acc"]) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_acc"], "b-o", label="Train Accuracy",  linewidth=2)
    plt.plot(epochs, history["val_acc"],   "r-s", label="Val  Accuracy",   linewidth=2)
    plt.title("Training vs Validation Accuracy", fontsize=15, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy (%)", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, "accuracy_plot.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[TRAIN] Accuracy plot saved → {save_path}")


def _save_loss_plot(history: dict) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_loss"], "b-o", label="Train Loss", linewidth=2)
    plt.plot(epochs, history["val_loss"],   "r-s", label="Val  Loss",  linewidth=2)
    plt.title("Training vs Validation Loss", fontsize=15, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Cross-Entropy Loss", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, "loss_plot.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[TRAIN] Loss plot saved → {save_path}")


# ─── Core Training Loop ───────────────────────────────────────────────────────

def train_model(
    model:         nn.Module,
    dataloaders:   dict,
    dataset_sizes: dict,
    criterion:     nn.Module,
    optimizer:     optim.Optimizer,
    scheduler,
    num_epochs:    int,
    device:        torch.device,
    save_dir:      str,
) -> tuple[nn.Module, dict]:
    """
    Run the full training loop (train + validation each epoch).

    Saves the best model (highest validation accuracy) automatically to
    ``save_dir/pig_disease_model.pth``.

    Returns
    -------
    model   : nn.Module — model loaded with best weights
    history : dict      — recorded loss/accuracy per epoch
    """
    best_weights = copy.deepcopy(model.state_dict())
    best_acc     = 0.0
    history      = {
        "train_acc":  [],
        "val_acc":    [],
        "train_loss": [],
        "val_loss":   [],
    }

    model_save_path = os.path.join(save_dir, "pig_disease_model.pth")
    t_start         = time.time()

    for epoch in range(num_epochs):
        print(f"\n{'─'*60}")
        print(f"  Epoch  [{epoch + 1:>3} / {num_epochs}]")
        print(f"{'─'*60}")

        for phase in ("train", "valid"):
            model.train() if phase == "train" else model.eval()

            running_loss    = 0.0
            running_correct = 0

            for batch_idx, (inputs, labels) in enumerate(dataloaders[phase]):
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs          = model(inputs)
                    _, preds         = torch.max(outputs, dim=1)
                    loss             = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss    += loss.item() * inputs.size(0)
                running_correct += (preds == labels).sum().item()

            # ── LR step after each training epoch ─────────────────────────
            if phase == "train":
                scheduler.step()

            epoch_loss = running_loss    / dataset_sizes[phase]
            epoch_acc  = running_correct / dataset_sizes[phase] * 100.0

            icon = "🔵" if phase == "train" else "🟠"
            print(f"  {icon}  {phase.capitalize():<6} │  "
                  f"Loss: {epoch_loss:.4f}  │  Acc: {epoch_acc:.2f}%")

            if phase == "train":
                history["train_loss"].append(epoch_loss)
                history["train_acc"].append(epoch_acc)
            else:
                history["val_loss"].append(epoch_loss)
                history["val_acc"].append(epoch_acc)

                # ── Save best model ────────────────────────────────────────
                if epoch_acc > best_acc:
                    best_acc     = epoch_acc
                    best_weights = copy.deepcopy(model.state_dict())
                    torch.save(best_weights, model_save_path)
                    print(f"  ✅  New best saved  "
                          f"(Val Acc: {best_acc:.2f}%)  →  {model_save_path}")

    elapsed = time.time() - t_start
    m, s    = divmod(int(elapsed), 60)
    print(f"\n{'='*60}")
    print(f"  Training complete  —  {m}m {s}s")
    print(f"  Best Validation Accuracy : {best_acc:.2f}%")
    print(f"  Model saved to           : {model_save_path}")
    print(f"{'='*60}\n")

    model.load_state_dict(best_weights)   # Restore best weights
    return model, history


# ─── Entry Point ──────────────────────────────────────────────────────────────

def main() -> None:
    _ensure_dirs()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[TRAIN] Device  : {device}")
    if device.type == "cuda":
        print(f"[TRAIN] GPU     : {torch.cuda.get_device_name(0)}")

    # ── Data ──────────────────────────────────────────────────────────────────
    dataloaders, dataset_sizes, class_names = get_dataloaders(
        DATASET_DIR,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_resnet50(
        num_classes=NUM_CLASSES,
        pretrained=PRETRAINED,
        freeze_backbone=FREEZE_BACKBONE,
    ).to(device)

    # ── Loss / Optimiser / Scheduler ──────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-4,          # L2 regularisation
    )
    scheduler = StepLR(optimizer, step_size=STEP_SIZE, gamma=GAMMA)

    # ── Train ─────────────────────────────────────────────────────────────────
    model, history = train_model(
        model=model,
        dataloaders=dataloaders,
        dataset_sizes=dataset_sizes,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=NUM_EPOCHS,
        device=device,
        save_dir=SAVE_MODEL_DIR,
    )

    # ── Save plots ────────────────────────────────────────────────────────────
    _save_accuracy_plot(history)
    _save_loss_plot(history)

    print("[TRAIN] 🎉  Pipeline complete.")


if __name__ == "__main__":
    main()
