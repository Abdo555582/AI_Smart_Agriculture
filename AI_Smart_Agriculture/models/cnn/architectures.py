"""
models/cnn/architectures.py
=============================
CNN leger inspire de LeNet pour la classification de maladies de feuilles.

Contraintes du cahier des charges :
    - Taille image     : 64x64 maximum
    - Nb convolutions   : maximum 2
    - Filtres           : Conv1=16, Conv2=32
    - Batch size        : 16

Architecture :
    Conv2D -> ReLU -> Pooling -> Conv2D -> ReLU -> Pooling -> FC -> Classification

Tous les hyperparametres spatiaux (stride, padding, pooling, kernel_size)
sont exposes en parametres du constructeur pour permettre l'etude
experimentale demandee dans le PDF (Partie II, point 6).
"""

import torch
import torch.nn as nn


class LightLeNet(nn.Module):
    """
    CNN leger a 2 couches convolutionnelles, inspire de LeNet-5.

    Parameters
    ----------
    in_channels : int       -- 3 pour RGB
    n_classes : int
    img_size : int          -- taille d'entree (carree), 64 par defaut
    conv1_filters : int     -- nb filtres conv1 (defaut 16, contrainte cahier des charges)
    conv2_filters : int     -- nb filtres conv2 (defaut 32, contrainte cahier des charges)
    kernel_size : int
    stride : int
    padding : int
    pool_type : str         -- 'max' ou 'avg'
    pool_size : int
    use_1x1 : bool          -- ajoute une convolution 1x1 apres conv2 (reduction/melange de canaux)
    """

    def __init__(self, in_channels=3, n_classes=3, img_size=64,
                 conv1_filters=16, conv2_filters=32,
                 kernel_size=3, stride=1, padding=1,
                 pool_type="max", pool_size=2, use_1x1=False):
        super().__init__()
        self.use_1x1 = use_1x1

        Pool = nn.MaxPool2d if pool_type == "max" else nn.AvgPool2d

        # --- Bloc 1 : Conv -> ReLU -> Pooling ---
        self.conv1 = nn.Conv2d(in_channels, conv1_filters, kernel_size, stride, padding)
        self.relu1 = nn.ReLU()
        self.pool1 = Pool(pool_size)

        # --- Bloc 2 : Conv -> ReLU -> Pooling ---
        self.conv2 = nn.Conv2d(conv1_filters, conv2_filters, kernel_size, stride, padding)
        self.relu2 = nn.ReLU()
        self.pool2 = Pool(pool_size)

        # --- Convolution 1x1 optionnelle (melange/reduction des canaux sans recepteur spatial) ---
        if use_1x1:
            self.conv1x1 = nn.Conv2d(conv2_filters, conv2_filters, kernel_size=1)
        else:
            self.conv1x1 = None

        # Calcul automatique de la taille flatten en faisant un forward "a blanc"
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, img_size, img_size)
            flat_dim = self._forward_features(dummy).view(1, -1).shape[1]

        self.fc = nn.Linear(flat_dim, n_classes)
        self._flat_dim = flat_dim

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Partie convolutionnelle uniquement (utile pour extraire des feature maps)."""
        x = self.pool1(self.relu1(self.conv1(x)))   # (B, conv1_filters, H1, W1)
        x = self.pool2(self.relu2(self.conv2(x)))   # (B, conv2_filters, H2, W2)
        if self.conv1x1 is not None:
            x = self.conv1x1(x)                      # (B, conv2_filters, H2, W2)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (batch_size, in_channels, img_size, img_size)
        x = self._forward_features(x)
        x = x.view(x.size(0), -1)                     # flatten -> (batch_size, flat_dim)
        x = self.fc(x)                                 # -> (batch_size, n_classes)
        return x

    def get_intermediate_activations(self, x: torch.Tensor) -> dict:
        """Retourne les activations intermediaires (utile pour feature map visualization)."""
        activations = {}
        a1 = self.relu1(self.conv1(x))
        activations["conv1"] = a1
        p1 = self.pool1(a1)
        activations["pool1"] = p1
        a2 = self.relu2(self.conv2(p1))
        activations["conv2"] = a2
        p2 = self.pool2(a2)
        activations["pool2"] = p2
        return activations


class FlattenMLP(nn.Module):
    """
    MLP "naif" qui prend l'image APLATIE (flatten) en entree, pour comparaison
    directe avec le CNN (cahier des charges, Tache 2 : "Comparer CNN / MLP
    utilisant les images flatten").

    Concept Deep Learning :
    ------------------------
    Un MLP sur image flatten ignore totalement la structure spatiale 2D
    (un pixel a (0,0) et un pixel a (0,1), voisins dans l'image, deviennent
    deux entrees independantes sans lien explicite) -> beaucoup plus de
    parametres pour une performance generalement inferieure a un CNN.
    """

    def __init__(self, in_channels=3, img_size=64, hidden_dim=128, n_classes=3):
        super().__init__()
        input_dim = in_channels * img_size * img_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


if __name__ == "__main__":
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
    from utils.device import count_parameters

    x = torch.randn(16, 3, 64, 64)  # batch_size=16 (contrainte), 3 canaux, 64x64

    print(">>> Test LightLeNet (sans 1x1)")
    cnn = LightLeNet(in_channels=3, n_classes=3, img_size=64, use_1x1=False)
    out = cnn(x)
    print(f"Entree : {x.shape} -> Sortie : {out.shape}")
    print(f"Flatten dim (auto-calcule) : {cnn._flat_dim}")
    print(f"Nb parametres CNN : {sum(p.numel() for p in cnn.parameters())}")

    print("\n>>> Test LightLeNet (avec conv 1x1)")
    cnn_1x1 = LightLeNet(in_channels=3, n_classes=3, img_size=64, use_1x1=True)
    out2 = cnn_1x1(x)
    print(f"Sortie avec 1x1 : {out2.shape}")

    print("\n>>> Test FlattenMLP (comparaison)")
    mlp = FlattenMLP(in_channels=3, img_size=64, n_classes=3)
    out3 = mlp(x)
    print(f"Entree : {x.shape} -> Sortie : {out3.shape}")
    print(f"Nb parametres MLP (flatten) : {sum(p.numel() for p in mlp.parameters())}")

    print("\n>>> Activations intermediaires")
    acts = cnn.get_intermediate_activations(x)
    for name, tensor in acts.items():
        print(f"  {name:10s} : {tensor.shape}")
