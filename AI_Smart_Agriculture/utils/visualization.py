"""
utils/visualization.py
=======================
Fonctions de visualisation reutilisables pour les 3 taches (MLP, CNN, RNN).

Concept Deep Learning :
------------------------
Visualiser les courbes Loss/Accuracy pendant l'entrainement permet de
diagnostiquer l'overfitting (val_loss qui remonte alors que train_loss
continue de descendre) ou le underfitting (les deux loss restent hautes).
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_training_curves(history: dict, title: str, save_path: str = None):
    """
    Trace les courbes Loss et Accuracy (train vs validation) sur deux sous-graphes.

    Parameters
    ----------
    history : dict
        Doit contenir les cles : 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        (chaque valeur est une liste de longueur = nombre d'epochs).
    title : str
        Titre global de la figure.
    save_path : str, optional
        Si fourni, sauvegarde la figure a ce chemin (PNG).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Courbe de Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if "train_acc" in history and "val_acc" in history:
        axes[1].plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
        axes[1].plot(epochs, history["val_acc"], marker="o", label="Val Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Courbe d'Accuracy")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"[Plot] Courbes sauvegardees : {save_path}")
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, class_names, title: str, save_path: str = None):
    """
    Affiche et sauvegarde la matrice de confusion sous forme de heatmap.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(5, len(class_names) * 0.8), max(4, len(class_names) * 0.7)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=ax, cbar=True)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Verite terrain")
    ax.set_title(title)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"[Plot] Matrice de confusion sauvegardee : {save_path}")
    plt.close(fig)


def plot_feature_maps(feature_maps, title: str, save_path: str = None, max_channels: int = 8):
    """
    Affiche les cartes de caracteristiques (feature maps) produites par une
    couche convolutionnelle, pour interpreter ce que le CNN "voit".

    Parameters
    ----------
    feature_maps : torch.Tensor
        Tenseur de forme (C, H, W) - une seule image, deja detachee du graphe.
    """
    feature_maps = feature_maps.detach().cpu().numpy()
    n_channels = min(feature_maps.shape[0], max_channels)
    cols = 4
    rows = int(np.ceil(n_channels / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
    axes = np.array(axes).reshape(-1)

    for i in range(rows * cols):
        if i < n_channels:
            axes[i].imshow(feature_maps[i], cmap="viridis")
            axes[i].set_title(f"Canal {i}", fontsize=8)
        axes[i].axis("off")

    fig.suptitle(title)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"[Plot] Feature maps sauvegardees : {save_path}")
    plt.close(fig)


def plot_bar_comparison(labels, values_dict, ylabel: str, title: str, save_path: str = None):
    """
    Trace un diagramme en barres comparant plusieurs modeles sur une metrique
    (ex: Accuracy, F1-score, temps d'entrainement, nombre de parametres).

    Parameters
    ----------
    labels : list[str]
        Noms des modeles (ex: ["MLP", "CNN"]).
    values_dict : dict[str, list[float]]
        Cle = nom de la metrique, valeur = liste de scores (un par label).
    """
    n_metrics = len(values_dict)
    x = np.arange(len(labels))
    width = 0.8 / n_metrics

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (metric_name, values) in enumerate(values_dict.items()):
        ax.bar(x + i * width, values, width, label=metric_name)

    ax.set_xticks(x + width * (n_metrics - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"[Plot] Comparaison sauvegardee : {save_path}")
    plt.close(fig)
