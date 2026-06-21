"""
training/train_cnn.py
======================
Script d'entrainement complet pour la Tache 2 (CNN sur PlantVillage / maladies des feuilles).

Respecte les limites imposees :
    - Epochs maximum   : 5
    - Taille image      : 64x64 maximum
    - Nb convolutions   : maximum 2
    - Filtres           : Conv1=16, Conv2=32
    - Batch size        : 16

Pipeline :
    1. Chargement + split du dataset (synthetique ou reel)
    2. Entrainement du CNN (LightLeNet)
    3. Entrainement du MLP flatten (pour comparaison)
    4. Comparaison Accuracy / F1 / temps / nb parametres
    5. Visualisation des feature maps du CNN
"""

import os
import sys
import time
import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from datasets.plant_disease import PlantDiseaseDataset, CLASS_NAMES, IMG_SIZE
from models.cnn.architectures import LightLeNet, FlattenMLP
from utils.device import get_device, set_seed, count_parameters
from utils.metrics import classification_metrics, print_metrics
from utils.visualization import plot_training_curves, plot_confusion_matrix, plot_feature_maps, plot_bar_comparison

# --------------------------- Hyperparametres (limites imposees) ---------------------------
EPOCHS = 5
BATCH_SIZE = 16
CONV1_FILTERS = 16
CONV2_FILTERS = 32
KERNEL_SIZE = 3
LEARNING_RATE = 1e-3
N_PER_CLASS = 120     # sous-ensemble reduit (acceleration)
SEED = 42

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
CHECKPOINT_CNN = os.path.join(OUT_DIR, "checkpoints", "best_cnn.pt")
PLOT_CNN_CURVES = os.path.join(OUT_DIR, "plots", "cnn_training_curves.png")
PLOT_CNN_CM = os.path.join(OUT_DIR, "plots", "cnn_confusion_matrix.png")
PLOT_FEATURE_MAPS = os.path.join(OUT_DIR, "plots", "cnn_feature_maps.png")
PLOT_COMPARISON = os.path.join(OUT_DIR, "plots", "cnn_vs_mlp_comparison.png")


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            if train:
                optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * X_batch.size(0)
            correct += (logits.argmax(dim=1) == y_batch).sum().item()
            total += X_batch.size(0)

    return total_loss / total, correct / total


def train_one_model(model, model_name, train_loader, val_loader, test_loader, device):
    """Entraine un modele (CNN ou MLP) et retourne (history, metrics, train_time, n_params)."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc, best_state = 0.0, None

    print(f"\n[Train] {model_name} - debut entrainement ({EPOCHS} epochs)...")
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(f"  Epoch {epoch}/{EPOCHS} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"| val_loss={va_loss:.4f} val_acc={va_acc:.4f}")
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = copy.deepcopy(model.state_dict())
    train_time = time.time() - start
    print(f"[Train] {model_name} termine en {train_time:.2f}s. Meilleure val_acc={best_val_acc:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            preds = model(X_batch).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(y_batch.tolist())
    metrics = classification_metrics(all_labels, all_preds)
    metrics["train_time_sec"] = train_time
    metrics["n_params"] = count_parameters(model)

    return history, metrics, best_state, (all_labels, all_preds)


def train_cnn():
    set_seed(SEED)
    device = get_device()

    # 1. Donnees
    full_ds = PlantDiseaseDataset(n_per_class=N_PER_CLASS, img_size=IMG_SIZE, seed=SEED)
    n = len(full_ds)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    n_test = n - n_train - n_val
    train_ds, val_ds, test_ds = random_split(
        full_ds, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(SEED)
    )
    print(f"\n[Data] Total={n} | Train={n_train} Val={n_val} Test={n_test} | Classes={CLASS_NAMES}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # 2. CNN (LightLeNet)
    cnn = LightLeNet(in_channels=3, n_classes=len(CLASS_NAMES), img_size=IMG_SIZE,
                      conv1_filters=CONV1_FILTERS, conv2_filters=CONV2_FILTERS,
                      kernel_size=KERNEL_SIZE, stride=1, padding=1,
                      pool_type="max", pool_size=2, use_1x1=False).to(device)
    print(f"\n[Model] CNN (LightLeNet) - Nb parametres = {count_parameters(cnn)}")

    cnn_history, cnn_metrics, cnn_state, (y_true, y_pred) = train_one_model(
        cnn, "CNN", train_loader, val_loader, test_loader, device
    )
    print_metrics(cnn_metrics, title="CNN - Evaluation sur Test set")

    os.makedirs(os.path.dirname(CHECKPOINT_CNN), exist_ok=True)
    torch.save({
        "model_state_dict": cnn_state,
        "conv1_filters": CONV1_FILTERS, "conv2_filters": CONV2_FILTERS,
        "kernel_size": KERNEL_SIZE, "img_size": IMG_SIZE,
        "classes": CLASS_NAMES,
    }, CHECKPOINT_CNN)
    print(f"[Save] Meilleur CNN sauvegarde : {CHECKPOINT_CNN}")

    plot_training_curves(cnn_history, title="CNN - PlantVillage (maladies des feuilles)", save_path=PLOT_CNN_CURVES)
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES, title="CNN - Matrice de confusion (Test)", save_path=PLOT_CNN_CM)

    # Feature maps sur une image de test
    cnn.eval()
    sample_x, sample_y = test_ds[0]
    with torch.no_grad():
        acts = cnn.get_intermediate_activations(sample_x.unsqueeze(0).to(device))
    plot_feature_maps(acts["conv1"][0], title=f"Feature maps Conv1 (classe={CLASS_NAMES[sample_y]})",
                       save_path=PLOT_FEATURE_MAPS)

    # 3. MLP flatten (comparaison)
    mlp_flat = FlattenMLP(in_channels=3, img_size=IMG_SIZE, hidden_dim=128, n_classes=len(CLASS_NAMES)).to(device)
    print(f"\n[Model] MLP (flatten) - Nb parametres = {count_parameters(mlp_flat)}")
    mlp_history, mlp_metrics, _, _ = train_one_model(
        mlp_flat, "MLP-flatten", train_loader, val_loader, test_loader, device
    )
    print_metrics(mlp_metrics, title="MLP (flatten) - Evaluation sur Test set")

    # 4. Comparaison CNN vs MLP
    print("\n=== COMPARAISON CNN vs MLP (images flatten) ===")
    print(f"{'Metrique':<18s}{'CNN':>12s}{'MLP-flatten':>15s}")
    for key in ["accuracy", "f1", "train_time_sec", "n_params"]:
        print(f"{key:<18s}{cnn_metrics[key]:>12.4f}{mlp_metrics[key]:>15.4f}")

    plot_bar_comparison(
        labels=["CNN", "MLP-flatten"],
        values_dict={"Accuracy": [cnn_metrics["accuracy"], mlp_metrics["accuracy"]],
                     "F1-score": [cnn_metrics["f1"], mlp_metrics["f1"]]},
        ylabel="Score", title="CNN vs MLP - Accuracy / F1-score", save_path=PLOT_COMPARISON,
    )

    return cnn, mlp_flat, cnn_metrics, mlp_metrics


if __name__ == "__main__":
    train_cnn()
