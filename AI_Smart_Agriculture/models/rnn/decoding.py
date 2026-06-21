"""
models/rnn/decoding.py
========================
Strategies de decodage pour la generation autoregressive en INFERENCE
(pas de sequence cible disponible, contrairement a l'entrainement).

Concept Deep Learning :
------------------------
- Greedy Search : a chaque pas de temps, on choisit le token de plus haute
  probabilite. Rapide (O(seq_len)) mais peut rater la sequence globalement
  la plus probable (choix localement optimal != globalement optimal).
- Beam Search : on garde les k meilleures sequences partielles ("faisceaux"/
  beams) a chaque pas de temps, plutot qu'une seule. Plus couteux mais
  produit generalement des sequences de meilleure qualite globale.
"""

import torch
import torch.nn.functional as F

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from models.rnn.vocab import SOS_IDX, EOS_IDX, MAX_SEQ_LEN


@torch.no_grad()
def greedy_decode(model, src: torch.Tensor, max_len: int = MAX_SEQ_LEN, device=None):
    """
    Decodage glouton : genere la sequence token par token en choisissant
    toujours le token le plus probable (argmax).

    Parameters
    ----------
    src : (1, src_len) -- UNE seule sequence source (batch_size=1)

    Returns
    -------
    list[int] : indices des tokens generes (sans SOS, EOS inclus s'il est genere)
    """
    model.eval()
    hidden = model.encoder(src)
    input_token = torch.tensor([[SOS_IDX]], device=device)

    generated = []
    for _ in range(max_len):
        logits, hidden = model.decoder(input_token, hidden)
        next_token = logits.argmax(dim=1).item()
        if next_token == EOS_IDX:
            break
        generated.append(next_token)
        input_token = torch.tensor([[next_token]], device=device)

    return generated


@torch.no_grad()
def beam_search_decode(model, src: torch.Tensor, beam_width: int = 3, max_len: int = MAX_SEQ_LEN, device=None):
    """
    Decodage par faisceaux (Beam Search) : maintient les `beam_width`
    sequences partielles les plus probables a chaque pas de temps.

    Parameters
    ----------
    src : (1, src_len)

    Returns
    -------
    list[int] : la meilleure sequence trouvee (sans SOS/EOS)
    """
    model.eval()
    hidden = model.encoder(src)

    # Chaque beam : (sequence_tokens, log_prob_cumulee, hidden_state, est_terminee)
    beams = [([], 0.0, hidden, False)]

    for _ in range(max_len):
        all_candidates = []

        for tokens, log_prob, hid, done in beams:
            if done:
                # Le beam est deja termine (EOS atteint) -> on le propage tel quel
                all_candidates.append((tokens, log_prob, hid, done))
                continue

            last_token = tokens[-1] if tokens else SOS_IDX
            input_token = torch.tensor([[last_token]], device=device)
            logits, new_hidden = model.decoder(input_token, hid)
            log_probs = F.log_softmax(logits, dim=1).squeeze(0)  # (vocab_size,)

            topk_log_probs, topk_indices = log_probs.topk(beam_width)
            for lp, idx in zip(topk_log_probs.tolist(), topk_indices.tolist()):
                new_tokens = tokens + [idx]
                new_done = (idx == EOS_IDX)
                all_candidates.append((new_tokens, log_prob + lp, new_hidden, new_done))

        # On garde les `beam_width` meilleurs candidats (normalisation par longueur pour
        # eviter de favoriser systematiquement les sequences courtes)
        all_candidates.sort(key=lambda c: c[1] / max(len(c[0]), 1), reverse=True)
        beams = all_candidates[:beam_width]

        if all(done for _, _, _, done in beams):
            break

    best_tokens, _, _, _ = beams[0]
    # Retire EOS final s'il est present
    if best_tokens and best_tokens[-1] == EOS_IDX:
        best_tokens = best_tokens[:-1]
    return best_tokens


if __name__ == "__main__":
    from models.rnn.seq2seq import Encoder, Decoder, Seq2Seq
    from models.rnn.vocab import Vocab
    from datasets.agri_recommendations import generate_pairs

    device = torch.device("cpu")
    pairs = generate_pairs(max_pairs=50)
    src_vocab = Vocab().build([s for s, _ in pairs])
    tgt_vocab = Vocab().build([t for _, t in pairs])

    encoder = Encoder(len(src_vocab))
    decoder = Decoder(len(tgt_vocab))
    model = Seq2Seq(encoder, decoder, device)

    src_text = pairs[0][0]
    src_ids = src_vocab.encode(src_text, add_sos_eos=True)
    src_tensor = torch.tensor([src_ids], dtype=torch.long)

    print(f"SRC : {src_text}")
    print("(modele NON entraine -> sortie aleatoire, juste pour valider le mecanisme de decodage)")

    greedy_out = greedy_decode(model, src_tensor, device=device)
    print(f"\nGreedy  : {tgt_vocab.decode(greedy_out, skip_special=False)}")

    beam_out = beam_search_decode(model, src_tensor, beam_width=3, device=device)
    print(f"Beam(3) : {tgt_vocab.decode(beam_out, skip_special=False)}")
