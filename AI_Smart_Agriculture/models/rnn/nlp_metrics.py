"""
models/rnn/nlp_metrics.py
============================
Metriques d'evaluation specifiques au NLP : Perplexite et BLEU score.

Concept Deep Learning :
------------------------
- Perplexite : exp(cross_entropy_loss). Mesure a quel point le modele est
  "surpris" par la sequence cible. Plus elle est BASSE, mieux le modele
  predit la distribution reelle des mots (perplexite=1 -> prediction parfaite
  et certaine ; perplexite=vocab_size -> equivalent a une prediction
  uniformement aleatoire).
- BLEU (Bilingual Evaluation Understudy) : mesure le chevauchement de
  n-grammes entre la sequence generee et la sequence de reference. Concu a
  l'origine pour la traduction automatique, utilisable ici pour evaluer la
  qualite des recommandations generees.
"""

import math
from collections import Counter

import torch
import torch.nn as nn


def compute_perplexity(model, data_loader, criterion, device) -> float:
    """
    Calcule la perplexite moyenne du modele Seq2Seq sur un DataLoader,
    en mode evaluation (teacher_forcing_ratio=1.0 pour une mesure
    deterministe basee sur la vraie sequence cible).
    """
    model.eval()
    total_loss, total_tokens = 0.0, 0

    with torch.no_grad():
        for src, tgt, _ in data_loader:
            src, tgt = src.to(device), tgt.to(device)
            outputs = model(src, tgt, teacher_forcing_ratio=1.0)  # (batch, tgt_len, vocab_size)

            # On ignore le premier token (SOS) dans le calcul de la loss
            outputs_flat = outputs[:, 1:, :].reshape(-1, outputs.size(-1))
            tgt_flat = tgt[:, 1:].reshape(-1)

            loss = criterion(outputs_flat, tgt_flat)
            n_tokens = (tgt_flat != criterion.ignore_index).sum().item()

            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens

    avg_loss = total_loss / max(total_tokens, 1)
    return math.exp(avg_loss)


def _get_ngrams(tokens: list, n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def sentence_bleu(candidate: list, reference: list, max_n: int = 4) -> float:
    """
    Calcule le score BLEU (simplifie, une seule reference) entre une phrase
    generee (candidate) et une phrase de reference, toutes deux donnees
    comme listes de tokens (mots).

    BLEU = brevity_penalty * exp( moyenne_geometrique( precision_n-gramme ) )
    """
    if len(candidate) == 0:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        cand_ngrams = _get_ngrams(candidate, n)
        ref_ngrams = _get_ngrams(reference, n)
        if not cand_ngrams:
            precisions.append(0.0)
            continue
        overlap = sum((cand_ngrams & ref_ngrams).values())
        total = sum(cand_ngrams.values())
        precisions.append(overlap / total if total > 0 else 0.0)

    if min(precisions) == 0:
        geo_mean = 0.0
    else:
        geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)

    # Penalite de brievete (penalise les phrases trop courtes par rapport a la reference)
    bp = 1.0 if len(candidate) > len(reference) else math.exp(1 - len(reference) / max(len(candidate), 1))

    return bp * geo_mean


def corpus_bleu(candidates: list, references: list, max_n: int = 4) -> float:
    """Moyenne le BLEU score sur un ensemble de paires (candidate, reference)."""
    scores = [sentence_bleu(c, r, max_n) for c, r in zip(candidates, references)]
    return sum(scores) / len(scores) if scores else 0.0


if __name__ == "__main__":
    # Test BLEU
    ref = "increase irrigation and add organic mulch".split()
    cand_good = "increase irrigation and add organic mulch".split()
    cand_bad = "reduce shade cover monitor".split()

    print(f"BLEU (candidate parfait) : {sentence_bleu(cand_good, ref):.4f}")
    print(f"BLEU (candidate mauvais) : {sentence_bleu(cand_bad, ref):.4f}")

    # Test Perplexity (mini exemple synthetique)
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
    from models.rnn.seq2seq import Encoder, Decoder, Seq2Seq
    from models.rnn.vocab import Vocab, PAD_IDX
    from models.rnn.data import AgriSeq2SeqDataset, collate_fn
    from datasets.agri_recommendations import generate_pairs
    from torch.utils.data import DataLoader

    device = torch.device("cpu")
    pairs = generate_pairs(max_pairs=50)
    src_vocab = Vocab().build([s for s, _ in pairs])
    tgt_vocab = Vocab().build([t for _, t in pairs])
    ds = AgriSeq2SeqDataset(pairs, src_vocab, tgt_vocab)
    loader = DataLoader(ds, batch_size=16, collate_fn=collate_fn)

    model = Seq2Seq(Encoder(len(src_vocab)), Decoder(len(tgt_vocab)), device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    ppl = compute_perplexity(model, loader, criterion, device)
    print(f"\nPerplexite (modele NON entraine) : {ppl:.2f}  (doit etre proche de vocab_size={len(tgt_vocab)})")
