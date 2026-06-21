"""
evaluation/evaluate_cnn.py
============================
Chargement du CNN sauvegarde et inference sur une image (reelle ou synthetique).
"""

import os
import sys

import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from models.cnn.architectures import LightLeNet
from datasets.plant_disease import PlantDiseaseDataset, CLASS_NAMES, IMG_SIZE
from utils.device import get_device

CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "checkpoints", "best_cnn.pt")


def load_cnn_model(checkpoint_path: str = CHECKPOINT_PATH, device=None):
    if device is None:
        device = get_device(verbose=False)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = LightLeNet(
        in_channels=3, n_classes=len(checkpoint["classes"]), img_size=checkpoint["img_size"],
        conv1_filters=checkpoint["conv1_filters"], conv2_filters=checkpoint["conv2_filters"],
        kernel_size=checkpoint["kernel_size"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint, device


def predict_image(model, checkpoint, device, image_tensor: torch.Tensor):
    """
    Predit la classe d'une image.

    Parameters
    ----------
    image_tensor : torch.Tensor, shape (3, H, W), valeurs dans [0, 1]
    """
    x = image_tensor.unsqueeze(0).to(device)  # ajoute la dimension batch
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    classes = checkpoint["classes"]
    pred_idx = int(probs.argmax())
    return classes[pred_idx], {cls: float(p) for cls, p in zip(classes, probs)}


if __name__ == "__main__":
    if not os.path.exists(CHECKPOINT_PATH):
        print("[Erreur] Aucun checkpoint trouve. Lancez d'abord training/train_cnn.py")
        sys.exit(1)

    model, checkpoint, device = load_cnn_model()
    print(f"[Load] Modele CNN recharge depuis : {CHECKPOINT_PATH}")
    print(f"[Load] Classes : {checkpoint['classes']}")

    # Test sur une image synthetique fraiche
    test_ds = PlantDiseaseDataset(n_per_class=5, img_size=IMG_SIZE, seed=999)
    img, true_label = test_ds[0]
    pred_class, probs = predict_image(model, checkpoint, device, img)

    print(f"\n[Inference] Vraie classe   : {CLASS_NAMES[true_label]}")
    print(f"[Inference] Classe predite : {pred_class}")
    print("[Inference] Probabilites :")
    for cls, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        print(f"    {cls:18s} : {p:.4f}")
