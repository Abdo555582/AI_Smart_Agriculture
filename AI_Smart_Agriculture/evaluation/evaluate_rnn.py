"""
evaluation/evaluate_rnn.py
=============================
Chargement du Seq2Seq sauvegarde et generation de recommandations sur de
nouvelles entrees (temperature/humidite/soil), avec Greedy et Beam Search.
"""

import os
import sys

import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from models.rnn.vocab import Vocab
from models.rnn.seq2seq import Encoder, Decoder, Seq2Seq
from models.rnn.decoding import greedy_decode, beam_search_decode
from utils.device import get_device

CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "checkpoints", "best_seq2seq.pt")


def _rebuild_vocab(word2idx: dict) -> Vocab:
    vocab = Vocab()
    vocab.word2idx = word2idx
    vocab.idx2word = {idx: word for word, idx in word2idx.items()}
    return vocab


def load_seq2seq_model(checkpoint_path: str = CHECKPOINT_PATH, device=None):
    if device is None:
        device = get_device(verbose=False)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    src_vocab = _rebuild_vocab(checkpoint["src_vocab_word2idx"])
    tgt_vocab = _rebuild_vocab(checkpoint["tgt_vocab_word2idx"])

    encoder = Encoder(len(src_vocab), checkpoint["embed_dim"], checkpoint["hidden_dim"], checkpoint["n_layers"])
    decoder = Decoder(len(tgt_vocab), checkpoint["embed_dim"], checkpoint["hidden_dim"], checkpoint["n_layers"])
    model = Seq2Seq(encoder, decoder, device).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, src_vocab, tgt_vocab, device


def generate_recommendation(model, src_vocab, tgt_vocab, device,
                             temperature: float, humidity: float, soil: str,
                             strategy: str = "beam", beam_width: int = 3) -> str:
    """
    Genere une recommandation agricole en langage naturel a partir de mesures brutes.

    Parameters
    ----------
    strategy : 'greedy' ou 'beam'
    """
    src_text = f"temperature = {int(temperature)} humidity = {int(humidity)} soil = {soil}"
    src_ids = src_vocab.encode(src_text, add_sos_eos=True)
    src_tensor = torch.tensor([src_ids], dtype=torch.long).to(device)

    if strategy == "greedy":
        out_ids = greedy_decode(model, src_tensor, device=device)
    else:
        out_ids = beam_search_decode(model, src_tensor, beam_width=beam_width, device=device)

    return tgt_vocab.decode(out_ids, skip_special=True)


if __name__ == "__main__":
    if not os.path.exists(CHECKPOINT_PATH):
        print("[Erreur] Aucun checkpoint trouve. Lancez d'abord training/train_rnn.py")
        sys.exit(1)

    model, src_vocab, tgt_vocab, device = load_seq2seq_model()
    print(f"[Load] Modele Seq2Seq recharge depuis : {CHECKPOINT_PATH}")

    # Exemples d'inference sur de nouvelles situations
    examples = [
        (35, 20, "dry"),
        (10, 50, "normal"),
        (25, 60, "wet"),
    ]

    for temp, hum, soil in examples:
        rec_greedy = generate_recommendation(model, src_vocab, tgt_vocab, device, temp, hum, soil, strategy="greedy")
        rec_beam = generate_recommendation(model, src_vocab, tgt_vocab, device, temp, hum, soil, strategy="beam")
        print(f"\nEntree : temperature={temp}, humidity={hum}, soil={soil}")
        print(f"  Greedy  : {rec_greedy}")
        print(f"  Beam(3) : {rec_beam}")
