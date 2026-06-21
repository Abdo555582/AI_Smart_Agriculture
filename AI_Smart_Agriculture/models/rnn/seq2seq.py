"""
models/rnn/seq2seq.py
=======================
Architecture Seq2Seq Encoder-Decoder (base sur GRU) pour la generation de
recommandations agricoles a partir de mesures structurees.

Schema :
    Encoder : sequence source -> vecteur de contexte (dernier etat cache)
    Decoder : vecteur de contexte + token precedent -> token suivant (autoregressif)

Concept Deep Learning :
------------------------
- Teacher Forcing : pendant l'ENTRAINEMENT, on alimente le decodeur avec le
  VRAI token precedent (issu de la sequence cible), plutot que sa propre
  prediction precedente. Cela stabilise et accelere l'entrainement, au prix
  d'un decalage train/inference (exposure bias) qu'on attenue en variant le
  taux de teacher forcing.
- En INFERENCE (pas de cible disponible), le decodeur doit utiliser sa
  propre prediction precedente comme entree suivante -> generation
  autoregressive (Greedy Search ou Beam Search, cf. decoding.py).
"""

import random
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
import torch
import torch.nn as nn

from models.rnn.vocab import SOS_IDX, EOS_IDX, MAX_SEQ_LEN


class Encoder(nn.Module):
    """Encode la sequence source en un etat cache final (vecteur de contexte)."""

    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, n_layers=1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=n_layers, batch_first=True)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # src : (batch, src_len)
        emb = self.embedding(src)                  # -> (batch, src_len, embed_dim)
        _, hidden = self.gru(emb)                   # hidden : (n_layers, batch, hidden_dim)
        return hidden                                # vecteur de contexte transmis au decodeur


class Decoder(nn.Module):
    """Genere la sequence cible token par token, conditionne par le contexte de l'encodeur."""

    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, n_layers=1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=n_layers, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_token: torch.Tensor, hidden: torch.Tensor):
        # input_token : (batch, 1)  -- un seul token a la fois
        emb = self.embedding(input_token)            # -> (batch, 1, embed_dim)
        output, hidden = self.gru(emb, hidden)        # output : (batch, 1, hidden_dim)
        logits = self.fc_out(output.squeeze(1))        # -> (batch, vocab_size)
        return logits, hidden


class Seq2Seq(nn.Module):
    """Assemble Encoder + Decoder, gere le teacher forcing pendant l'entrainement."""

    def __init__(self, encoder: Encoder, decoder: Decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, teacher_forcing_ratio: float = 0.5):
        """
        Parameters
        ----------
        src : (batch, src_len)
        tgt : (batch, tgt_len)  -- inclut SOS en position 0

        Returns
        -------
        outputs : (batch, tgt_len, vocab_size)  -- logits a chaque pas de temps
        """
        batch_size, tgt_len = tgt.shape
        vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(batch_size, tgt_len, vocab_size, device=self.device)

        hidden = self.encoder(src)                    # vecteur de contexte initial
        input_token = tgt[:, 0].unsqueeze(1)            # premier token = SOS, shape (batch, 1)

        for t in range(1, tgt_len):
            logits, hidden = self.decoder(input_token, hidden)
            outputs[:, t, :] = logits

            teacher_force = random.random() < teacher_forcing_ratio
            top1 = logits.argmax(dim=1, keepdim=True)   # (batch, 1) -- meilleure prediction du decodeur

            input_token = tgt[:, t].unsqueeze(1) if teacher_force else top1

        return outputs


if __name__ == "__main__":
    SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, BATCH = 25, 30, 16
    device = torch.device("cpu")

    encoder = Encoder(SRC_VOCAB_SIZE)
    decoder = Decoder(TGT_VOCAB_SIZE)
    model = Seq2Seq(encoder, decoder, device)

    src = torch.randint(4, SRC_VOCAB_SIZE, (BATCH, 11))
    tgt = torch.randint(4, TGT_VOCAB_SIZE, (BATCH, 14))
    tgt[:, 0] = SOS_IDX

    outputs = model(src, tgt, teacher_forcing_ratio=0.5)
    print(f"src shape     : {src.shape}")
    print(f"tgt shape     : {tgt.shape}")
    print(f"outputs shape : {outputs.shape}  (batch, tgt_len, vocab_size)")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Nb parametres Seq2Seq : {n_params}")
