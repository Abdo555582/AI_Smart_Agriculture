"""
utils/metrics.py
=================
Metriques d'evaluation communes aux 3 taches (Accuracy, Precision, Recall, F1).

Concept Deep Learning :
------------------------
- Accuracy seule est trompeuse sur des datasets desequilibres
  (ex: 90% culture A, 10% culture B -> un modele qui predit toujours A
  obtient 90% d'accuracy sans rien avoir appris).
- Precision/Recall/F1 (moyenne 'weighted' ici car multi-classe) donnent
  une vision plus fine de la qualite des predictions par classe.
"""

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def classification_metrics(y_true, y_pred, average: str = "weighted") -> dict:
    """
    Calcule Accuracy, Precision, Recall et F1-score pour une tache de
    classification (binaire ou multi-classe).

    Returns
    -------
    dict avec les cles : accuracy, precision, recall, f1
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }


def print_metrics(metrics: dict, title: str = "Resultats"):
    """Affiche proprement un dictionnaire de metriques."""
    print(f"\n--- {title} ---")
    for name, value in metrics.items():
        print(f"  {name:>10s} : {value:.4f}")
