"""
training/train_mlp.py
======================
Script d'entrainement complet pour la Tache 1 (MLP sur Crop Recommendation).

Respecte les limites imposees :
    - Epochs maximum : 10
    - Batch size     : 32
    - Hidden layers  : maximum 2
    - Hidden neurons : maximum 128

Pipeline :
    1. Chargement + pretraitement des donnees
    2. Construction du modele (Sequential ou Module, configurable)
    3. Initialisation des poids (Xavier par defaut)
    4. Boucle d'entrainement avec suivi train/val loss + accuracy
    5. Sauvegarde du meilleur modele (selon val_accuracy)
    6. Visualisation des courbes Loss / Accuracy
"""

import os
import sys
import time
import copy

import torch
import torch.nn as nn

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from datasets.crop_recommendation import load_crop_dataset
from models.mlp.preprocessing import preprocess_crop_data, get_dataloaders
from models.mlp.architectures import (
    build_mlp_sequential, MLPModule, apply_initialization, inspect_model_parameters
)
from utils.device import get_device, set_seed, count_parameters
from utils.metrics import classification_metrics, print_metrics
from utils.visualization import plot_training_curves, plot_confusion_matrix

# --------------------------- Hyperparametres (limites imposees) ---------------------------
EPOCHS = 10
BATCH_SIZE = 32
HIDDEN_DIM = 128
LEARNING_RATE = 1e-3
INIT_STRATEGY = "xavier"          # 'gaussian' | 'constant' | 'xavier'
MODEL_TYPE = "module"             # 'sequential' | 'module'
SEED = 42

CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "checkpoints", "best_mlp.pt")
PLOT_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "plots", "mlp_training_curves.png")
CM_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "plots", "mlp_confusion_matrix.png")


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    """Execute une epoch complete (train ou eval) et retourne (loss_moyenne, accuracy)."""
    model.train() if train else model.eval()

    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(X_batch)                 # (batch, n_classes)
            loss = criterion(logits, y_batch)

            if train:
                loss.backward()                      # retropropagation
                optimizer.step()                      # mise a jour des poids

            total_loss += loss.item() * X_batch.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += X_batch.size(0)

    return total_loss / total, correct / total


def train_mlp():
    set_seed(SEED)
    device = get_device()

    # 1. Donnees
    df = load_crop_dataset()
    data = preprocess_crop_data(df)
    train_loader, val_loader, test_loader = get_dataloaders(data, batch_size=BATCH_SIZE)
    print(f"\n[Data] Train={len(data['train_ds'])} Val={len(data['val_ds'])} Test={len(data['test_ds'])}")
    print(f"[Data] Features={data['n_features']} Classes={data['n_classes']} -> {list(data['label_encoder'].classes_)}")

    # 2. Modele
    if MODEL_TYPE == "sequential":
        model = build_mlp_sequential(data["n_features"], HIDDEN_DIM, data["n_classes"])
    else:
        model = MLPModule(data["n_features"], HIDDEN_DIM, data["n_classes"])
    apply_initialization(model, INIT_STRATEGY)
    model.to(device)

    print(f"\n[Model] Type={MODEL_TYPE} | Init={INIT_STRATEGY} | Nb parametres={count_parameters(model)}")
    inspect_model_parameters(model)

    # 3. Optimisation
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Boucle d'entrainement
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_state = None

    print(f"\n[Train] Debut entrainement ({EPOCHS} epochs max)...")
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:2d}/{EPOCHS} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"| val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        # 5. Sauvegarde du meilleur modele (selon accuracy validation)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    train_time = time.time() - start_time
    print(f"\n[Train] Termine en {train_time:.2f}s. Meilleure val_acc = {best_val_acc:.4f}")

    # Sauvegarde sur disque (poids + metadonnees necessaires pour recharger/inference)
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    torch.save({
        "model_state_dict": best_state,
        "model_type": MODEL_TYPE,
        "input_dim": data["n_features"],
        "hidden_dim": HIDDEN_DIM,
        "n_classes": data["n_classes"],
        "feature_names": data["feature_names"],
        "classes": list(data["label_encoder"].classes_),
        "scaler_mean": data["scaler"].mean_,
        "scaler_scale": data["scaler"].scale_,
    }, CHECKPOINT_PATH)
    print(f"[Save] Meilleur modele sauvegarde : {CHECKPOINT_PATH}")

    # 6. Visualisation
    plot_training_curves(history, title="MLP - Crop Recommendation", save_path=PLOT_PATH)

    # 7. Evaluation finale sur le TEST set avec le meilleur modele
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
    print_metrics(metrics, title="MLP - Evaluation sur Test set")
    plot_confusion_matrix(all_labels, all_preds, data["label_encoder"].classes_,
                           title="MLP - Matrice de confusion (Test)", save_path=CM_PATH)

    return model, history, metrics, train_time


if __name__ == "__main__":
    train_mlp()
