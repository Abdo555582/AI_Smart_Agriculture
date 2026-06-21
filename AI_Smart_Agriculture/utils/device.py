"""
utils/device.py
================
Detection automatique du device de calcul (GPU CUDA si disponible, sinon CPU).

Concept Deep Learning :
------------------------
PyTorch execute les tenseurs et les modeles sur un "device" precis (CPU ou GPU).
Un tenseur et un modele doivent IMPERATIVEMENT etre sur le meme device pour
pouvoir interagir (ex: model(x) leve une erreur si model est sur GPU et x sur CPU).
C'est pourquoi on centralise cette logique ici et on l'utilise partout via
`.to(device)`.
"""

import torch


def get_device(verbose: bool = True) -> torch.device:
    """
    Retourne le meilleur device disponible : CUDA (GPU) si present, sinon CPU.

    Parameters
    ----------
    verbose : bool
        Si True, affiche le device choisi et quelques infos GPU.

    Returns
    -------
    torch.device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            print(f"[Device] GPU detecte : {torch.cuda.get_device_name(0)}")
            print(f"[Device] Memoire totale : {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device("cpu")
        if verbose:
            print("[Device] Aucun GPU detecte, utilisation du CPU.")
    return device


def set_seed(seed: int = 42) -> None:
    """
    Fixe toutes les graines aleatoires pour assurer la reproductibilite
    des resultats (numpy, torch CPU et torch CUDA).
    """
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    """
    Compte le nombre total de parametres ENTRAINABLES d'un modele PyTorch.
    Utile pour comparer la complexite de differentes architectures (MLP vs CNN, etc.)
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = get_device()
    set_seed(42)
    print(f"Device final utilise : {device}")
