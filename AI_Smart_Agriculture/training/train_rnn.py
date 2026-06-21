"""
training/train_rnn.py
=======================
Script d'entrainement complet pour la Tache 3 :
    1. Comparaison SimpleRNN / LSTM / GRU sur une tache de classification
       de sequence auxiliaire (urgence faible/moyenne/haute de la situation),
       pour illustrer concretement leurs differences de stabilite et de cout.
    2. Entrainement du Seq2Seq Encoder-Decoder (GRU) pour la generation de
       recommandations agricoles, avec Teacher Forcing, Gradient Clipping,
       Greedy Search, Beam Search, Perplexite et BLEU.

Respecte les limites imposees :
    - Epochs maximum : 5
    - Embedding dim  : 64
    - Hidden dim     : 128
    - Couches rec.   : 1
    - Seq max        : 30 tokens
    - Batch size     : 16
"""

import os
import sys
import time
import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from datasets.agri_recommendations import generate_pairs, TEMPERATURES, HUMIDITIES, SOILS
from models.rnn.vocab import Vocab, PAD_IDX, MAX_SEQ_LEN
from models.rnn.data import AgriSeq2SeqDataset, collate_fn
from models.rnn.recurrent_models import SimpleRNNClassifier, LSTMClassifier, GRUClassifier, clip_gradients
from models.rnn.seq2seq import Encoder, Decoder, Seq2Seq
from models.rnn.decoding import greedy_decode, beam_search_decode
from models.rnn.nlp_metrics import compute_perplexity, corpus_bleu
from utils.device import get_device, set_seed, count_parameters
from utils.metrics import classification_metrics, print_metrics
from utils.visualization import plot_training_curves, plot_bar_comparison

# --------------------------- Hyperparametres (limites imposees) ---------------------------
EPOCHS = 5
BATCH_SIZE = 16
EMBED_DIM = 64
HIDDEN_DIM = 128
N_LAYERS = 1
MAX_PAIRS = 300
GRAD_CLIP_NORM = 5.0
TEACHER_FORCING_RATIO = 0.5
LEARNING_RATE = 1e-3
SEED = 42

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
CHECKPOINT_SEQ2SEQ = os.path.join(OUT_DIR, "checkpoints", "best_seq2seq.pt")
PLOT_RNN_COMPARISON = os.path.join(OUT_DIR, "plots", "rnn_lstm_gru_comparison.png")
PLOT_SEQ2SEQ_CURVES = os.path.join(OUT_DIR, "plots", "seq2seq_training_curves.png")


# ============================================================================
# PARTIE A : Comparaison SimpleRNN / LSTM / GRU (classification "niveau d'urgence")
# ============================================================================

def build_urgency_classification_data(seed=SEED):
    """
    Construit une tache de classification auxiliaire : a partir de la
    sequence source (mesures), predire un niveau d'urgence (0=faible,
    1=moyen, 2=eleve) derive de la temperature/humidite -- utile pour
    comparer RNN/LSTM/GRU sur une tache de classification de sequence
    simple, complementaire au Seq2Seq.
    """
    pairs = generate_pairs(seed=seed, max_pairs=MAX_PAIRS)

    def urgency_label(src_text):
        # src_text : "temperature = T humidity = H soil = S"
        #              0           1 2 3         4 5 6    7 8
        parts = src_text.split()
        t = int(parts[2])
        h = int(parts[5])
        if t >= 35 or h <= 15:
            return 2  # urgence elevee
        elif t <= 15 or h >= 80:
            return 1  # urgence moyenne
        return 0      # urgence faible

    samples = [(src, urgency_label(src)) for src, _ in pairs]
    return samples


class UrgencyDataset(torch.utils.data.Dataset):
    def __init__(self, samples, vocab):
        self.samples = samples
        self.vocab = vocab

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        ids = self.vocab.encode(text, add_sos_eos=False, max_len=MAX_SEQ_LEN)
        return torch.tensor(ids, dtype=torch.long), label


def urgency_collate(batch):
    from torch.nn.utils.rnn import pad_sequence
    seqs, labels = zip(*batch)
    seqs_padded = pad_sequence(seqs, batch_first=True, padding_value=PAD_IDX)
    return seqs_padded, torch.tensor(labels, dtype=torch.long)


def run_classif_epoch(model, loader, criterion, optimizer, device, train: bool, clip: bool = True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    grad_norms = []
    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            if train:
                optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            if train:
                loss.backward()
                if clip:
                    norm = clip_gradients(model, GRAD_CLIP_NORM)
                    grad_norms.append(norm)
                optimizer.step()
            total_loss += loss.item() * X_batch.size(0)
            correct += (logits.argmax(dim=1) == y_batch).sum().item()
            total += X_batch.size(0)

    avg_grad_norm = sum(grad_norms) / len(grad_norms) if grad_norms else None
    return total_loss / total, correct / total, avg_grad_norm


def compare_rnn_lstm_gru(vocab, device):
    print("\n" + "=" * 70)
    print("PARTIE A : Comparaison SimpleRNN vs LSTM vs GRU")
    print("(tache auxiliaire : classification du niveau d'urgence)")
    print("=" * 70)

    samples = build_urgency_classification_data()
    n = len(samples)
    n_train = int(0.8 * n)
    train_samples, val_samples = samples[:n_train], samples[n_train:]

    train_ds = UrgencyDataset(train_samples, vocab)
    val_ds = UrgencyDataset(val_samples, vocab)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=urgency_collate)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=urgency_collate)

    n_classes = 3
    results = {}

    for name, ModelCls in [("SimpleRNN", SimpleRNNClassifier), ("LSTM", LSTMClassifier), ("GRU", GRUClassifier)]:
        set_seed(SEED)
        model = ModelCls(len(vocab), EMBED_DIM, HIDDEN_DIM, n_classes, N_LAYERS, PAD_IDX).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        start = time.time()
        final_val_acc = 0.0
        for epoch in range(1, EPOCHS + 1):
            tr_loss, tr_acc, grad_norm = run_classif_epoch(model, train_loader, criterion, optimizer, device, train=True)
            va_loss, va_acc, _ = run_classif_epoch(model, val_loader, criterion, optimizer, device, train=False)
            final_val_acc = va_acc
            print(f"  [{name}] Epoch {epoch}/{EPOCHS} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
                  f"| val_acc={va_acc:.4f} | grad_norm(avant clip)={grad_norm:.2f}")
        elapsed = time.time() - start

        results[name] = {
            "val_acc": final_val_acc,
            "train_time": elapsed,
            "n_params": count_parameters(model),
        }
        print(f"  [{name}] Termine en {elapsed:.2f}s | val_acc finale = {final_val_acc:.4f} "
              f"| nb params = {count_parameters(model)}\n")

    print("=== Tableau comparatif SimpleRNN / LSTM / GRU ===")
    print(f"{'Modele':<12s}{'Val Acc':>10s}{'Temps(s)':>12s}{'Nb params':>12s}")
    for name, r in results.items():
        print(f"{name:<12s}{r['val_acc']:>10.4f}{r['train_time']:>12.2f}{r['n_params']:>12d}")

    plot_bar_comparison(
        labels=list(results.keys()),
        values_dict={"Val Accuracy": [r["val_acc"] for r in results.values()]},
        ylabel="Accuracy", title="SimpleRNN vs LSTM vs GRU - Accuracy (classification urgence)",
        save_path=PLOT_RNN_COMPARISON,
    )
    return results


# ============================================================================
# PARTIE B : Seq2Seq Encoder-Decoder (generation de recommandations)
# ============================================================================

def train_seq2seq(src_vocab, tgt_vocab, device):
    print("\n" + "=" * 70)
    print("PARTIE B : Seq2Seq Encoder-Decoder (generation de recommandations)")
    print("=" * 70)

    pairs = generate_pairs(seed=SEED, max_pairs=MAX_PAIRS)
    full_ds = AgriSeq2SeqDataset(pairs, src_vocab, tgt_vocab)

    n = len(full_ds)
    n_train = int(0.8 * n)
    n_val = n - n_train
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(SEED))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    encoder = Encoder(len(src_vocab), EMBED_DIM, HIDDEN_DIM, N_LAYERS, PAD_IDX)
    decoder = Decoder(len(tgt_vocab), EMBED_DIM, HIDDEN_DIM, N_LAYERS, PAD_IDX)
    model = Seq2Seq(encoder, decoder, device).to(device)

    print(f"[Model] Seq2Seq (GRU) - Nb parametres = {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None

    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_tokens = 0.0, 0
        for src, tgt, _ in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            outputs = model(src, tgt, teacher_forcing_ratio=TEACHER_FORCING_RATIO)

            outputs_flat = outputs[:, 1:, :].reshape(-1, outputs.size(-1))
            tgt_flat = tgt[:, 1:].reshape(-1)
            loss = criterion(outputs_flat, tgt_flat)

            loss.backward()
            clip_gradients(model, GRAD_CLIP_NORM)   # BPTT + gradient clipping
            optimizer.step()

            n_tokens = (tgt_flat != PAD_IDX).sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens

        train_loss = total_loss / total_tokens

        # Validation (teacher forcing=1.0 pour une mesure deterministe)
        model.eval()
        val_loss_total, val_tokens = 0.0, 0
        with torch.no_grad():
            for src, tgt, _ in val_loader:
                src, tgt = src.to(device), tgt.to(device)
                outputs = model(src, tgt, teacher_forcing_ratio=1.0)
                outputs_flat = outputs[:, 1:, :].reshape(-1, outputs.size(-1))
                tgt_flat = tgt[:, 1:].reshape(-1)
                loss = criterion(outputs_flat, tgt_flat)
                n_tokens = (tgt_flat != PAD_IDX).sum().item()
                val_loss_total += loss.item() * n_tokens
                val_tokens += n_tokens
        val_loss = val_loss_total / val_tokens

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"  Epoch {epoch}/{EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    elapsed = time.time() - start
    print(f"[Train] Seq2Seq termine en {elapsed:.2f}s. Meilleure val_loss = {best_val_loss:.4f}")

    model.load_state_dict(best_state)

    # Sauvegarde
    os.makedirs(os.path.dirname(CHECKPOINT_SEQ2SEQ), exist_ok=True)
    torch.save({
        "model_state_dict": best_state,
        "src_vocab_word2idx": src_vocab.word2idx,
        "tgt_vocab_word2idx": tgt_vocab.word2idx,
        "embed_dim": EMBED_DIM, "hidden_dim": HIDDEN_DIM, "n_layers": N_LAYERS,
    }, CHECKPOINT_SEQ2SEQ)
    print(f"[Save] Meilleur Seq2Seq sauvegarde : {CHECKPOINT_SEQ2SEQ}")

    plot_training_curves(
        {"train_loss": history["train_loss"], "val_loss": history["val_loss"]},
        title="Seq2Seq - Recommandations agricoles", save_path=PLOT_SEQ2SEQ_CURVES,
    )

    # Perplexite finale
    ppl = compute_perplexity(model, val_loader, criterion, device)
    print(f"\n[Eval] Perplexite (validation) = {ppl:.2f}")

    # Demonstration Greedy vs Beam Search + BLEU sur quelques exemples de validation
    print("\n[Eval] Exemples de generation (Greedy vs Beam Search) :")
    candidates_greedy, candidates_beam, references = [], [], []

    sample_indices = list(val_ds.indices)[:5] if hasattr(val_ds, "indices") else range(5)
    for idx in sample_indices:
        src_text, tgt_text = pairs[idx]
        src_ids = src_vocab.encode(src_text, add_sos_eos=True)
        src_tensor = torch.tensor([src_ids], dtype=torch.long).to(device)

        greedy_ids = greedy_decode(model, src_tensor, device=device)
        beam_ids = beam_search_decode(model, src_tensor, beam_width=3, device=device)

        greedy_text = tgt_vocab.decode(greedy_ids, skip_special=True)
        beam_text = tgt_vocab.decode(beam_ids, skip_special=True)

        print(f"\n  SRC      : {src_text}")
        print(f"  REF      : {tgt_text}")
        print(f"  GREEDY   : {greedy_text}")
        print(f"  BEAM(3)  : {beam_text}")

        candidates_greedy.append(greedy_text.split())
        candidates_beam.append(beam_text.split())
        references.append(tgt_text.split())

    bleu_greedy = corpus_bleu(candidates_greedy, references)
    bleu_beam = corpus_bleu(candidates_beam, references)
    print(f"\n[Eval] BLEU score (Greedy) : {bleu_greedy:.4f}")
    print(f"[Eval] BLEU score (Beam=3) : {bleu_beam:.4f}")

    return model, history, ppl, bleu_greedy, bleu_beam


def train_rnn():
    set_seed(SEED)
    device = get_device()

    pairs = generate_pairs(seed=SEED, max_pairs=MAX_PAIRS)
    src_vocab = Vocab().build([s for s, _ in pairs])
    tgt_vocab = Vocab().build([t for _, t in pairs])
    print(f"\n[Data] Nb paires = {len(pairs)} | Vocab source = {len(src_vocab)} | Vocab cible = {len(tgt_vocab)}")

    rnn_results = compare_rnn_lstm_gru(src_vocab, device)
    seq2seq_model, history, ppl, bleu_greedy, bleu_beam = train_seq2seq(src_vocab, tgt_vocab, device)

    return rnn_results, seq2seq_model, ppl, bleu_greedy, bleu_beam


if __name__ == "__main__":
    train_rnn()
