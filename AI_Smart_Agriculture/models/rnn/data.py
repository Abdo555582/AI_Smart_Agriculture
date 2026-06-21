"""
models/rnn/data.py
====================
Dataset PyTorch pour les paires (sequence source, sequence cible) du corpus
agricole, avec padding dynamique par batch (collate_fn).

Concept Deep Learning :
------------------------
Les sequences d'un batch n'ont pas toutes la meme longueur. On les "pad"
(complete avec le token PAD) jusqu'a la longueur maximale du batch, afin de
pouvoir les empiler dans un seul tenseur (batch_size, seq_len). La loss
ignore ensuite les positions PAD via `ignore_index=PAD_IDX` dans
nn.CrossEntropyLoss.
"""

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from models.rnn.vocab import Vocab, PAD_IDX, MAX_SEQ_LEN


class AgriSeq2SeqDataset(Dataset):
    """Dataset de paires (source, cible) encodees en indices de vocabulaire."""

    def __init__(self, pairs, src_vocab: Vocab, tgt_vocab: Vocab, max_len: int = MAX_SEQ_LEN):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_text, tgt_text = self.pairs[idx]
        src_ids = self.src_vocab.encode(src_text, add_sos_eos=True, max_len=self.max_len)
        tgt_ids = self.tgt_vocab.encode(tgt_text, add_sos_eos=True, max_len=self.max_len)
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


def collate_fn(batch):
    """
    Construit un batch avec padding dynamique.

    Returns
    -------
    src_padded : (batch_size, src_max_len)
    tgt_padded : (batch_size, tgt_max_len)
    src_lengths : (batch_size,) -- longueurs reelles (utile pour pack_padded_sequence)
    """
    src_batch, tgt_batch = zip(*batch)
    src_lengths = torch.tensor([len(s) for s in src_batch], dtype=torch.long)

    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=PAD_IDX)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=PAD_IDX)

    return src_padded, tgt_padded, src_lengths


if __name__ == "__main__":
    from datasets.agri_recommendations import generate_pairs
    from torch.utils.data import DataLoader

    pairs = generate_pairs(max_pairs=400)
    src_vocab = Vocab().build([s for s, _ in pairs])
    tgt_vocab = Vocab().build([t for _, t in pairs])

    ds = AgriSeq2SeqDataset(pairs, src_vocab, tgt_vocab)
    loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=collate_fn)

    src_batch, tgt_batch, src_lengths = next(iter(loader))
    print(f"src_batch shape : {src_batch.shape}")
    print(f"tgt_batch shape : {tgt_batch.shape}")
    print(f"src_lengths     : {src_lengths}")
    print(f"\nExemple decode SRC : {src_vocab.decode(src_batch[0].tolist())}")
    print(f"Exemple decode TGT : {tgt_vocab.decode(tgt_batch[0].tolist())}")
