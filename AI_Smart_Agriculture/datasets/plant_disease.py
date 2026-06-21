"""
datasets/plant_disease.py
==========================
Chargement (ou generation locale) d'un sous-ensemble du dataset "PlantVillage"
(classification de maladies des feuilles).

Comme pour la Tache 1, le dataset reel (https://www.kaggle.com/datasets/emmarex/plantdisease)
n'est pas embarque pour eviter toute dependance reseau. Ce module :
  1. tente de charger des images locales depuis `data/PlantVillage/<classe>/*.jpg`
     si l'etudiant les a telechargees ;
  2. sinon, genere des images SYNTHETIQUES procedurales (texture + couleur +
     "taches" simulant des symptomes de maladie) afin de garder un pipeline
     CNN 100% executable sans connexion internet, tout en respectant la
     contrainte "64x64 max" et "3 a 5 classes max" du cahier des charges.

Classes choisies (3, conformement a la limite "3 a 5 classes maximum") :
    - healthy            : feuille saine (vert uniforme, texture lisse)
    - bacterial_spot      : taches sombres irregulieres (simulation maladie bacterienne)
    - leaf_mold           : zones jaunatres/brunes diffuses (simulation moisissure)
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

LOCAL_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "PlantVillage")
CLASS_NAMES = ["healthy", "bacterial_spot", "leaf_mold"]
IMG_SIZE = 64  # contrainte du cahier des charges : 64x64 maximum


def _generate_leaf_image(rng: np.random.Generator, label: str, size: int = IMG_SIZE) -> np.ndarray:
    """Genere une image synthetique RGB (size, size, 3) imitant une feuille selon la classe."""
    # Fond "feuille" : vert avec variations de texture (bruit de Perlin simplifie via bruit gaussien lisse)
    base_green = rng.normal(loc=[40, 120, 40], scale=8, size=(size, size, 3))
    noise = rng.normal(0, 6, size=(size, size, 1))
    img = base_green + noise

    yy, xx = np.mgrid[0:size, 0:size]
    center = size / 2

    if label == "healthy":
        # Legere variation radiale (nervures), pas de taches
        vein = np.sin((xx - center) / 4.0) * 3
        img[..., 1] += vein

    elif label == "bacterial_spot":
        # Plusieurs petites taches sombres et nettes (cercles bruns/noirs)
        n_spots = rng.integers(6, 12)
        for _ in range(n_spots):
            cx, cy = rng.uniform(0, size, 2)
            r = rng.uniform(2, 5)
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
            img[mask] = rng.normal(loc=[60, 35, 15], scale=5, size=3)

    elif label == "leaf_mold":
        # Larges zones diffuses jaunatres/brunes (moisissure)
        n_blobs = rng.integers(2, 4)
        for _ in range(n_blobs):
            cx, cy = rng.uniform(0, size, 2)
            r = rng.uniform(10, 18)
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            intensity = np.clip(1 - dist / r, 0, 1)
            img[..., 0] += intensity * 90   # plus de rouge
            img[..., 1] += intensity * 40   # un peu plus de vert-jaune
            img[..., 2] -= intensity * 20   # moins de bleu

    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


class PlantDiseaseDataset(Dataset):
    """Dataset PyTorch pour la classification de maladies de feuilles (images RGB 64x64)."""

    def __init__(self, n_per_class: int = 120, img_size: int = IMG_SIZE, seed: int = 42, transform=None):
        self.img_size = img_size
        self.transform = transform
        self.samples = []  # liste de (image np.uint8 HWC, label_idx)

        if os.path.isdir(LOCAL_DIR) and any(os.scandir(LOCAL_DIR)):
            print(f"[Dataset] Chargement d'images reelles depuis : {LOCAL_DIR}")
            self._load_real_images()
        else:
            print("[Dataset] Dossier PlantVillage reel introuvable -> generation d'images SYNTHETIQUES "
                  f"({n_per_class} par classe, {img_size}x{img_size}, classes={CLASS_NAMES}).")
            self._generate_synthetic(n_per_class, seed)

    def _load_real_images(self):
        for label_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = os.path.join(LOCAL_DIR, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    path = os.path.join(class_dir, fname)
                    img = Image.open(path).convert("RGB").resize((self.img_size, self.img_size))
                    self.samples.append((np.array(img), label_idx))

    def _generate_synthetic(self, n_per_class: int, seed: int):
        rng = np.random.default_rng(seed)
        for label_idx, class_name in enumerate(CLASS_NAMES):
            for _ in range(n_per_class):
                img = _generate_leaf_image(rng, class_name, self.img_size)
                self.samples.append((img, label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        # HWC uint8 [0,255] -> CHW float32 [0,1]
        img_tensor = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0
        if self.transform:
            img_tensor = self.transform(img_tensor)
        return img_tensor, label


if __name__ == "__main__":
    ds = PlantDiseaseDataset(n_per_class=20)
    print(f"Taille dataset : {len(ds)}")
    x, y = ds[0]
    print(f"Shape image : {x.shape} | dtype={x.dtype} | min={x.min():.3f} max={x.max():.3f} | label={y} ({CLASS_NAMES[y]})")
