"""
models/rnn/recurrent_models.py
================================
Implementation de SimpleRNN, LSTM et GRU pour la modelisation de sequences,
ainsi que les utilitaires de gradient clipping et BPTT.

Contraintes du cahier des charges :
    - Embedding dimension          : 64
    - Hidden dimension             : 128
    - Nombre de couches recurrentes: 1
    - Longueur max sequences        : 30 tokens
    - Batch size                   : 16

Concept Deep Learning :
------------------------
- BPTT (BackPropagation Through Time) : la retropropagation standard,
  mais "deroulee" a travers chaque pas de temps de la sequence. Plus la
  sequence est longue, plus la chaine de derivees est longue -> risque de
  gradient qui explose ou disparait.
- Gradient Clipping : on borne la norme du gradient global pour eviter
  l'explosion du gradient (frequente avec les RNN sur sequences longues).
  C'est complementaire (pas un remede) au probleme de disparition du
  gradient, mieux traite par LSTM/GRU via leurs mecanismes de portes (gates).
"""

import torch
import torch.nn as nn

EMBED_DIM = 64
HIDDEN_DIM = 128
N_LAYERS = 1


class SimpleRNNClassifier(nn.Module):
    """
    RNN simple (nn.RNN) encodant une sequence en un vecteur de contexte,
    utilise ici pour une tache de classification de sequence (a but
    pedagogique de comparaison RNN vs LSTM vs GRU).
    """

    def __init__(self, vocab_size, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
                 n_classes=2, n_layers=N_LAYERS, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.rnn = nn.RNN(embed_dim, hidden_dim, num_layers=n_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (batch, seq_len)
        emb = self.embedding(x)                  # -> (batch, seq_len, embed_dim)
        output, hidden = self.rnn(emb)            # output: (batch, seq_len, hidden_dim) | hidden: (n_layers, batch, hidden_dim)
        last_hidden = hidden[-1]                  # -> (batch, hidden_dim)  -- dernier etat cache
        logits = self.fc(last_hidden)             # -> (batch, n_classes)
        return logits


class LSTMClassifier(nn.Module):
    """
    LSTM : ajoute un etat de cellule (cell state) et 3 portes (input/forget/output)
    qui regulent explicitement quelle information garder/oublier -> attenue le
    probleme de gradient qui disparait sur sequences longues, comparee a SimpleRNN.
    """

    def __init__(self, vocab_size, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
                 n_classes=2, n_layers=N_LAYERS, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=n_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        output, (hidden, cell) = self.lstm(emb)   # hidden: (n_layers, batch, hidden_dim)
        last_hidden = hidden[-1]
        logits = self.fc(last_hidden)
        return logits


class GRUClassifier(nn.Module):
    """
    GRU : version simplifiee du LSTM (2 portes : reset et update, pas d'etat
    de cellule separe) -> moins de parametres que LSTM, souvent des
    performances comparables, entrainement legerement plus rapide.
    """

    def __init__(self, vocab_size, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
                 n_classes=2, n_layers=N_LAYERS, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=n_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        output, hidden = self.gru(emb)
        last_hidden = hidden[-1]
        logits = self.fc(last_hidden)
        return logits


def clip_gradients(model: nn.Module, max_norm: float = 5.0) -> float:
    """
    Applique le Gradient Clipping (norme globale) sur les gradients du modele.
    A appeler APRES loss.backward() et AVANT optimizer.step().

    Returns
    -------
    float : la norme totale du gradient AVANT clipping (utile pour le suivi/diagnostic).
    """
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    return float(total_norm)


if __name__ == "__main__":
    VOCAB_SIZE, N_CLASSES, BATCH = 30, 3, 16
    x = torch.randint(0, VOCAB_SIZE, (BATCH, 11))  # (batch=16, seq_len=11)

    for name, ModelCls in [("SimpleRNN", SimpleRNNClassifier), ("LSTM", LSTMClassifier), ("GRU", GRUClassifier)]:
        model = ModelCls(VOCAB_SIZE, n_classes=N_CLASSES)
        out = model(x)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{name:10s} | Entree {tuple(x.shape)} -> Sortie {tuple(out.shape)} | Nb params = {n_params}")

        # Demo gradient clipping
        loss = out.sum()
        loss.backward()
        norm_before = clip_gradients(model, max_norm=5.0)
        print(f"           | Norme du gradient avant clipping : {norm_before:.4f}")
