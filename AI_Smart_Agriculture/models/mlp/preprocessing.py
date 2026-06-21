"""
models/mlp/preprocessing.py
============================
Pretraitement complet du dataset Crop Recommendation pour la Tache 1 (MLP).

Etapes :
  1. Nettoyage (suppression NaN/doublons)
  2. Encodage de la cible (LabelEncoder : string -> entier)
  3. Standardisation des features (StandardScaler : moyenne=0, ecart-type=1)
  4. Split Train / Validation / Test (70% / 15% / 15%, stratifie)

Concept Deep Learning :
------------------------
La standardisation (StandardScaler) est CRITIQUE pour un MLP : sans elle,
des features a des echelles tres differentes (ex: rainfall ~ [20,300] vs
ph ~ [4,9]) feraient dominer le gradient par les features de grande echelle,
ralentissant ou empechant la convergence.
"""

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import Dataset, DataLoader


class CropDataset(Dataset):
    """Dataset PyTorch simple pour donnees tabulaires (features + label entier)."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def preprocess_crop_data(df, test_size: float = 0.15, val_size: float = 0.15, seed: int = 42):
    """
    Pipeline complet de pretraitement.

    Returns
    -------
    dict contenant :
        - train_ds, val_ds, test_ds : objets CropDataset
        - scaler : StandardScaler entraine (a reutiliser en inference)
        - label_encoder : LabelEncoder entraine
        - feature_names : liste des noms de colonnes features
        - n_features, n_classes
    """
    # 1. Nettoyage
    df = df.dropna().drop_duplicates().reset_index(drop=True)

    feature_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    X = df[feature_cols].values.astype(np.float32)
    y_raw = df["label"].values

    # 2. Encodage de la cible (string -> entier)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    # 3. Split Train / Val / Test (stratifie pour garder les proportions de classes)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(test_size + val_size), random_state=seed, stratify=y
    )
    relative_test_size = test_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test_size, random_state=seed, stratify=y_temp
    )

    # 4. Standardisation (fit UNIQUEMENT sur train, pour eviter la fuite de donnees / data leakage)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return {
        "train_ds": CropDataset(X_train, y_train),
        "val_ds": CropDataset(X_val, y_val),
        "test_ds": CropDataset(X_test, y_test),
        "scaler": scaler,
        "label_encoder": label_encoder,
        "feature_names": feature_cols,
        "n_features": len(feature_cols),
        "n_classes": len(label_encoder.classes_),
    }


def get_dataloaders(data: dict, batch_size: int = 32):
    """Cree les DataLoader train/val/test a partir du dict retourne par preprocess_crop_data."""
    train_loader = DataLoader(data["train_ds"], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(data["val_ds"], batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(data["test_ds"], batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
    from datasets.crop_recommendation import load_crop_dataset

    df = load_crop_dataset()
    data = preprocess_crop_data(df)
    print(f"Train : {len(data['train_ds'])} | Val : {len(data['val_ds'])} | Test : {len(data['test_ds'])}")
    print(f"Nb features : {data['n_features']} | Nb classes : {data['n_classes']}")
    print(f"Classes : {list(data['label_encoder'].classes_)}")

    train_loader, val_loader, test_loader = get_dataloaders(data, batch_size=32)
    xb, yb = next(iter(train_loader))
    print(f"Batch X shape : {xb.shape} | Batch y shape : {yb.shape}")
