"""
datasets/crop_recommendation.py
================================
Chargement (ou generation locale) du dataset "Crop Recommendation".

Le dataset original (Kaggle, ~2200 lignes, 7 features, 22 classes de cultures)
n'est pas embarque ici pour eviter une dependance reseau lors de la soutenance.
Ce module :
  1. tente de charger un fichier local `data/Crop_recommendation.csv` si l'etudiant
     l'a telecharge (https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) ;
  2. sinon, genere un dataset SYNTHETIQUE realiste (memes colonnes, memes ordres
     de grandeur agronomiques) afin que le projet soit 100% reproductible et
     executable sans connexion internet.

Features (entree) :
    N, P, K            -> teneur du sol en Azote / Phosphore / Potassium (kg/ha)
    temperature         -> temperature moyenne (degres Celsius)
    humidity            -> humidite relative de l'air (%)
    ph                  -> pH du sol
    rainfall            -> pluviometrie (mm)

Cible (sortie) :
    label -> culture optimale parmi un sous-ensemble de cultures realistes
"""

import os
import numpy as np
import pandas as pd

LOCAL_CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "Crop_recommendation.csv")

# Sous-ensemble de cultures + profils agronomiques approximatifs (moyenne, ecart-type)
# Source d'inspiration : ordres de grandeur du dataset Kaggle Crop Recommendation
CROP_PROFILES = {
    "rice":   dict(N=(80, 15), P=(45, 10), K=(40, 10), temperature=(25, 2), humidity=(82, 5), ph=(6.4, 0.4), rainfall=(230, 40)),
    "maize":  dict(N=(75, 15), P=(45, 10), K=(20, 8),  temperature=(23, 3), humidity=(63, 8), ph=(6.2, 0.5), rainfall=(85, 25)),
    "chickpea": dict(N=(40, 10), P=(65, 10), K=(80, 10), temperature=(19, 3), humidity=(16, 5), ph=(7.3, 0.5), rainfall=(80, 20)),
    "banana": dict(N=(100, 15), P=(80, 10), K=(50, 10), temperature=(27, 2), humidity=(80, 5), ph=(6.0, 0.4), rainfall=(105, 20)),
    "coffee": dict(N=(100, 15), P=(20, 8),  K=(30, 8),  temperature=(25, 2), humidity=(58, 8), ph=(6.8, 0.4), rainfall=(160, 30)),
}


def generate_synthetic_dataset(n_samples_per_class: int = 150, seed: int = 42) -> pd.DataFrame:
    """Genere un dataset synthetique equilibre a partir de profils agronomiques realistes."""
    rng = np.random.default_rng(seed)
    rows = []
    for crop, profile in CROP_PROFILES.items():
        for _ in range(n_samples_per_class):
            row = {feat: rng.normal(mu, sigma) for feat, (mu, sigma) in profile.items()}
            row["label"] = crop
            rows.append(row)
    df = pd.DataFrame(rows)
    # Bornes physiques realistes
    df["humidity"] = df["humidity"].clip(10, 100)
    df["ph"] = df["ph"].clip(3.5, 9.5)
    df["rainfall"] = df["rainfall"].clip(20, 300)
    df[["N", "P", "K"]] = df[["N", "P", "K"]].clip(lower=0)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_crop_dataset(n_samples_per_class: int = 150, seed: int = 42) -> pd.DataFrame:
    """
    Charge le dataset reel s'il est present localement, sinon genere une
    version synthetique equivalente (memes colonnes).
    """
    if os.path.exists(LOCAL_CSV_PATH):
        print(f"[Dataset] Chargement du fichier reel : {LOCAL_CSV_PATH}")
        df = pd.read_csv(LOCAL_CSV_PATH)
        return df
    print("[Dataset] Fichier reel introuvable -> generation d'un dataset SYNTHETIQUE "
          "(memes colonnes que Crop Recommendation Dataset, Kaggle).")
    return generate_synthetic_dataset(n_samples_per_class, seed)


if __name__ == "__main__":
    df = load_crop_dataset()
    print(df.head())
    print(f"\nShape : {df.shape}")
    print(f"Classes : {sorted(df['label'].unique())}")
