"""
models/cnn/manual_ops.py
=========================
Implementation MANUELLE (sans nn.Conv2d / nn.MaxPool2d) des operations
fondamentales d'un CNN, a but pedagogique. Demande explicitement par le
cahier des charges (Tache 2, point "Avant le CNN, implementer manuellement").

Concept Deep Learning :
------------------------
- Correlation croisee 2D : c'est l'operation REELLEMENT calculee par
  nn.Conv2d (PyTorch ne fait PAS de convolution mathematique stricte, qui
  necessiterait de retourner le kernel a 180 degres -- c'est une correlation
  croisee, plus simple a implementer et equivalente pour l'apprentissage).
- Max Pooling : reduit la dimension spatiale en gardant la valeur MAXIMALE
  de chaque fenetre -> preserve les activations fortes (features saillantes).
- Average Pooling : reduit la dimension spatiale en gardant la MOYENNE de
  chaque fenetre -> lisse l'information, moins sensible au bruit.
"""

import torch


def corr2d(X: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    Correlation croisee 2D manuelle (cas simple : 1 canal d'entree, pas de stride/padding).

    Parameters
    ----------
    X : torch.Tensor, shape (H, W)       -- image d'entree
    K : torch.Tensor, shape (kH, kW)     -- noyau de convolution

    Returns
    -------
    torch.Tensor, shape (H - kH + 1, W - kW + 1)

    Formule de la taille de sortie (sans padding, stride=1) :
        out_H = H - kH + 1
        out_W = W - kW + 1
    """
    h, w = K.shape
    out_h, out_w = X.shape[0] - h + 1, X.shape[1] - w + 1
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            # Produit element-par-element entre la fenetre courante et le noyau, puis somme
            Y[i, j] = (X[i:i + h, j:j + w] * K).sum()
    return Y


def corr2d_multi_in(X: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    Correlation croisee 2D avec plusieurs canaux d'entree (ex: image RGB).

    Parameters
    ----------
    X : torch.Tensor, shape (C_in, H, W)
    K : torch.Tensor, shape (C_in, kH, kW)

    Returns
    -------
    torch.Tensor, shape (out_H, out_W)
    Chaque canal est correle separement puis les resultats sont SOMMES
    (c'est ainsi que nn.Conv2d combine les canaux d'entree).
    """
    return sum(corr2d(x, k) for x, k in zip(X, K))


def conv_output_size(input_size: int, kernel_size: int, stride: int = 1, padding: int = 0) -> int:
    """
    Formule generale de la taille de sortie d'une convolution (ou pooling) :
        out = floor((input_size + 2*padding - kernel_size) / stride) + 1
    """
    return (input_size + 2 * padding - kernel_size) // stride + 1


def max_pool2d_manual(X: torch.Tensor, pool_size: tuple) -> torch.Tensor:
    """
    Max Pooling manuel (stride = pool_size, pas de padding).

    Parameters
    ----------
    X : torch.Tensor, shape (H, W)
    pool_size : tuple (pH, pW)

    Returns
    -------
    torch.Tensor, shape (H // pH, W // pW)
    """
    ph, pw = pool_size
    out_h, out_w = X.shape[0] // ph, X.shape[1] // pw
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            window = X[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
            Y[i, j] = window.max()
    return Y


def avg_pool2d_manual(X: torch.Tensor, pool_size: tuple) -> torch.Tensor:
    """
    Average Pooling manuel (stride = pool_size, pas de padding).
    Meme logique que max_pool2d_manual mais avec la moyenne au lieu du max.
    """
    ph, pw = pool_size
    out_h, out_w = X.shape[0] // ph, X.shape[1] // pw
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            window = X[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
            Y[i, j] = window.mean()
    return Y


if __name__ == "__main__":
    print(">>> Test corr2d (correlation croisee 2D)")
    X = torch.tensor([[0., 1., 2.], [3., 4., 5.], [6., 7., 8.]])
    K = torch.tensor([[0., 1.], [2., 3.]])
    Y_manual = corr2d(X, K)
    print(f"Manuel :\n{Y_manual}")

    # Verification avec torch.nn.functional.conv2d (qui fait reellement une correlation croisee)
    import torch.nn.functional as F
    Y_torch = F.conv2d(X.view(1, 1, 3, 3), K.view(1, 1, 2, 2)).view(2, 2)
    print(f"PyTorch (conv2d) :\n{Y_torch}")
    assert torch.allclose(Y_manual, Y_torch), "Mismatch entre implementation manuelle et PyTorch !"
    print("[OK] Implementation manuelle == PyTorch conv2d")

    print("\n>>> Test Max Pooling / Average Pooling")
    X2 = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.], [9., 10., 11., 12.], [13., 14., 15., 16.]])
    print(f"Max Pool (2x2) :\n{max_pool2d_manual(X2, (2, 2))}")
    print(f"Avg Pool (2x2) :\n{avg_pool2d_manual(X2, (2, 2))}")

    Y_maxpool_torch = F.max_pool2d(X2.view(1, 1, 4, 4), 2).view(2, 2)
    assert torch.allclose(max_pool2d_manual(X2, (2, 2)), Y_maxpool_torch)
    print("[OK] Max pooling manuel == PyTorch max_pool2d")

    print("\n>>> Test formule taille de sortie")
    print(f"input=28, kernel=5, stride=1, padding=0 -> out={conv_output_size(28, 5, 1, 0)}")
    print(f"input=28, kernel=5, stride=1, padding=2 -> out={conv_output_size(28, 5, 1, 2)} (same padding)")
