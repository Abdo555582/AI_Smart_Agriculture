"""
evaluation/evaluate_mlp.py
===========================
Demonstration du CHARGEMENT d'un modele MLP sauvegarde et de son utilisation
en inference sur de nouvelles donnees (sans re-entrainement).

Repond au point 6 du cahier des charges (Tache 1) : "Chargement du modele".
"""

import os
import sys

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from models.mlp.architectures import MLPModule, build_mlp_sequential
from utils.device import get_device

CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "checkpoints", "best_mlp.pt")


def load_mlp_model(checkpoint_path: str = CHECKPOINT_PATH, device=None):
    """
    Recharge un modele MLP depuis un checkpoint .pt et restaure egalement
    les parametres du StandardScaler (necessaires pour pretraiter de nouvelles
    donnees exactement comme a l'entrainement).
    """
    if device is None:
        device = get_device(verbose=False)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if checkpoint["model_type"] == "sequential":
        model = build_mlp_sequential(checkpoint["input_dim"], checkpoint["hidden_dim"], checkpoint["n_classes"])
    else:
        model = MLPModule(checkpoint["input_dim"], checkpoint["hidden_dim"], checkpoint["n_classes"])

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint, device


def predict_crop(model, checkpoint, device, sample: dict) -> str:
    """
    Predit la culture optimale a partir d'un dictionnaire de mesures brutes
    (ex: {"N": 90, "P": 40, "K": 40, "temperature": 25, "humidity": 80, "ph": 6.5, "rainfall": 200}).
    """
    feature_names = checkpoint["feature_names"]
    x_raw = np.array([[sample[f] for f in feature_names]], dtype=np.float32)

    # Reproduction EXACTE de la standardisation faite a l'entrainement
    mean = checkpoint["scaler_mean"]
    scale = checkpoint["scaler_scale"]
    x_scaled = (x_raw - mean) / scale

    x_tensor = torch.tensor(x_scaled, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(x_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))

    classes = checkpoint["classes"]
    return classes[pred_idx], {cls: float(p) for cls, p in zip(classes, probs)}


if __name__ == "__main__":
    if not os.path.exists(CHECKPOINT_PATH):
        print("[Erreur] Aucun checkpoint trouve. Lancez d'abord training/train_mlp.py")
        sys.exit(1)

    model, checkpoint, device = load_mlp_model()
    print(f"[Load] Modele MLP rechargee depuis : {CHECKPOINT_PATH}")
    print(f"[Load] Classes disponibles : {checkpoint['classes']}")

    # Exemple d'inference sur un nouvel echantillon
    sample = {"N": 90, "P": 40, "K": 40, "temperature": 25.5, "humidity": 80.0, "ph": 6.5, "rainfall": 200.0}
    pred_class, probs = predict_crop(model, checkpoint, device, sample)

    print(f"\n[Inference] Echantillon : {sample}")
    print(f"[Inference] Culture predite : {pred_class}")
    print("[Inference] Probabilites par classe :")
    for cls, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        print(f"    {cls:12s} : {p:.4f}")
