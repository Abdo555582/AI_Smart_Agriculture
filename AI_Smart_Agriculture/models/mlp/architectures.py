"""
models/mlp/architectures.py
============================
Deux implementations equivalentes d'un MLP pour la classification de cultures :
  1. MLPSequential   -> construit avec nn.Sequential (rapide, declaratif)
  2. MLPModule       -> classe heritee de nn.Module (flexible, explicite)

Contraintes du cahier des charges :
  - Hidden layers   : maximum 2
  - Hidden neurons  : maximum 128

Concept Deep Learning :
------------------------
nn.Sequential empile des couches dans l'ordre, sans logique conditionnelle
possible dans le forward. Une classe nn.Module personnalisee permet un
forward() arbitraire (branches, skip connections, sorties multiples...).
Les deux sont mathematiquement equivalentes ici, mais on les implemente
toutes les deux a but pedagogique (cf. exigence du cahier des charges).
"""

import torch
import torch.nn as nn


# --------------------------------------------------------------------------
# 1) Version nn.Sequential
# --------------------------------------------------------------------------
def build_mlp_sequential(input_dim: int, hidden_dim: int, n_classes: int) -> nn.Sequential:
    """
    Construit un MLP a 2 couches cachees avec nn.Sequential.

    Architecture :
        Linear(input_dim -> hidden_dim) -> ReLU -> Dropout
        Linear(hidden_dim -> hidden_dim // 2) -> ReLU -> Dropout
        Linear(hidden_dim // 2 -> n_classes)

    Shapes :
        Entree  : (batch_size, input_dim)
        Sortie  : (batch_size, n_classes)  -- logits non normalises (softmax applique par CrossEntropyLoss)
    """
    hidden2 = max(hidden_dim // 2, n_classes)
    model = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(hidden_dim, hidden2),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(hidden2, n_classes),
    )
    return model


# --------------------------------------------------------------------------
# 2) Version classe heritee de nn.Module
# --------------------------------------------------------------------------
class MLPModule(nn.Module):
    """
    MLP a 2 couches cachees, implemente comme classe personnalisee.

    Avantage pedagogique : le forward() est explicite, on voit chaque
    transformation tensorielle etape par etape (utile pour debug et soutenance).
    """

    def __init__(self, input_dim: int, hidden_dim: int, n_classes: int):
        super().__init__()
        hidden2 = max(hidden_dim // 2, n_classes)

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.2)

        self.fc2 = nn.Linear(hidden_dim, hidden2)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(0.2)

        self.fc3 = nn.Linear(hidden2, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (batch_size, input_dim)
        x = self.relu1(self.fc1(x))     # -> (batch_size, hidden_dim)
        x = self.drop1(x)
        x = self.relu2(self.fc2(x))     # -> (batch_size, hidden_dim // 2)
        x = self.drop2(x)
        x = self.fc3(x)                 # -> (batch_size, n_classes)
        return x


# --------------------------------------------------------------------------
# 3) Strategies d'initialisation des poids
# --------------------------------------------------------------------------
def init_weights_gaussian(module: nn.Module):
    """Initialisation Gaussienne (loi normale, mean=0, std=0.01)."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.01)
        nn.init.zeros_(module.bias)


def init_weights_constant(module: nn.Module):
    """
    Initialisation Constante (tous les poids = 0.1).
    Demonstration pedagogique : casse la symetrie de maniere insuffisante
    (tous les neurones d'une meme couche apprennent la meme chose) ->
    a eviter en pratique, mais utile pour illustrer le probleme.
    """
    if isinstance(module, nn.Linear):
        nn.init.constant_(module.weight, 0.1)
        nn.init.zeros_(module.bias)


def init_weights_xavier(module: nn.Module):
    """
    Initialisation Xavier/Glorot (uniforme).
    Recommandee pour les activations symetriques type tanh/sigmoid, mais
    reste un bon choix general pour stabiliser la variance des activations
    a travers les couches.
    """
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


INIT_STRATEGIES = {
    "gaussian": init_weights_gaussian,
    "constant": init_weights_constant,
    "xavier": init_weights_xavier,
}


def apply_initialization(model: nn.Module, strategy: str = "xavier") -> nn.Module:
    """Applique une strategie d'initialisation a tout le modele (recursivement)."""
    if strategy not in INIT_STRATEGIES:
        raise ValueError(f"Strategie inconnue : {strategy}. Choix possibles : {list(INIT_STRATEGIES.keys())}")
    model.apply(INIT_STRATEGIES[strategy])
    return model


# --------------------------------------------------------------------------
# 4) Inspection des parametres
# --------------------------------------------------------------------------
def inspect_model_parameters(model: nn.Module, max_display: int = 20):
    """
    Affiche les parametres du modele via named_parameters() et state_dict(),
    comme demande par le cahier des charges (Partie I, point 4).
    """
    print("\n=== named_parameters() ===")
    total = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        print(f"  {name:25s} shape={tuple(param.shape)!s:18s} requires_grad={param.requires_grad}  n_params={n}")
    print(f"  TOTAL parametres entrainables : {total}")

    print("\n=== state_dict() (cles uniquement) ===")
    for key in list(model.state_dict().keys())[:max_display]:
        print(f"  {key}")


if __name__ == "__main__":
    INPUT_DIM, HIDDEN_DIM, N_CLASSES = 7, 128, 5

    print(">>> Test MLPSequential")
    seq_model = build_mlp_sequential(INPUT_DIM, HIDDEN_DIM, N_CLASSES)
    apply_initialization(seq_model, "xavier")
    x = torch.randn(32, INPUT_DIM)
    out = seq_model(x)
    print(f"Entree : {x.shape} -> Sortie : {out.shape}")
    inspect_model_parameters(seq_model)

    print("\n>>> Test MLPModule")
    mod_model = MLPModule(INPUT_DIM, HIDDEN_DIM, N_CLASSES)
    apply_initialization(mod_model, "gaussian")
    out2 = mod_model(x)
    print(f"Entree : {x.shape} -> Sortie : {out2.shape}")
