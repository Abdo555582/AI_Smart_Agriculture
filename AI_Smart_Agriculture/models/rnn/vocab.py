"""
models/rnn/vocab.py
=====================
Tokenisation et construction du vocabulaire pour le corpus agricole.

Tokens speciaux requis par le cahier des charges :
    PAD : remplissage des sequences courtes (pour les regrouper en batch)
    SOS : Start Of Sequence (signale au decodeur de commencer a generer)
    EOS : End Of Sequence  (signale la fin de la generation)
    UNK : Unknown          (mot hors vocabulaire)

Concept Deep Learning :
------------------------
Un reseau de neurones ne traite pas du texte brut : chaque mot est mappe
vers un entier (indice dans le vocabulaire), puis vers un vecteur dense via
une couche nn.Embedding. Les tokens speciaux PAD/SOS/EOS/UNK doivent avoir
des indices fixes et reserves (0,1,2,3 ici) pour etre traites de maniere
coherente par toutes les couches du modele (ex: ignorer PAD dans la loss).
"""

from collections import Counter

PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN = "<pad>", "<sos>", "<eos>", "<unk>"
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3

MAX_SEQ_LEN = 30  # contrainte du cahier des charges


def tokenize(text: str) -> list:
    """Tokenisation simple par espaces (le corpus est deja en minuscules / mots simples)."""
    return text.lower().strip().split()


class Vocab:
    """Vocabulaire bidirectionnel mot <-> indice, avec tokens speciaux reserves."""

    def __init__(self):
        self.word2idx = {PAD_TOKEN: PAD_IDX, SOS_TOKEN: SOS_IDX, EOS_TOKEN: EOS_IDX, UNK_TOKEN: UNK_IDX}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}

    def build(self, sentences: list, min_freq: int = 1):
        """Construit le vocabulaire a partir d'une liste de phrases (strings)."""
        counter = Counter()
        for sent in sentences:
            counter.update(tokenize(sent))

        for word, freq in counter.items():
            if freq >= min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word
        return self

    def encode(self, text: str, add_sos_eos: bool = False, max_len: int = MAX_SEQ_LEN) -> list:
        """Convertit une phrase en liste d'indices, avec troncature a max_len."""
        tokens = tokenize(text)
        ids = [self.word2idx.get(tok, UNK_IDX) for tok in tokens]
        if add_sos_eos:
            ids = [SOS_IDX] + ids + [EOS_IDX]
        return ids[:max_len]

    def decode(self, ids: list, skip_special: bool = True) -> str:
        """Convertit une liste d'indices en phrase (string)."""
        words = []
        for idx in ids:
            word = self.idx2word.get(idx, UNK_TOKEN)
            if skip_special and word in (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN):
                if word == EOS_TOKEN:
                    break
                continue
            words.append(word)
        return " ".join(words)

    def __len__(self):
        return len(self.word2idx)


if __name__ == "__main__":
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
    from datasets.agri_recommendations import generate_pairs

    pairs = generate_pairs(max_pairs=400)
    src_sentences = [s for s, _ in pairs]
    tgt_sentences = [t for _, t in pairs]

    src_vocab = Vocab().build(src_sentences)
    tgt_vocab = Vocab().build(tgt_sentences)

    print(f"Taille vocabulaire source : {len(src_vocab)}")
    print(f"Taille vocabulaire cible  : {len(tgt_vocab)}")

    example_src, example_tgt = pairs[0]
    print(f"\nExemple SRC : '{example_src}'")
    encoded_src = src_vocab.encode(example_src, add_sos_eos=True)
    print(f"Encode      : {encoded_src}")
    print(f"Decode      : '{src_vocab.decode(encoded_src)}'")

    print(f"\nExemple TGT : '{example_tgt}'")
    encoded_tgt = tgt_vocab.encode(example_tgt, add_sos_eos=True)
    print(f"Encode      : {encoded_tgt}")
    print(f"Decode      : '{tgt_vocab.decode(encoded_tgt)}'")
