"""
datasets/agri_recommendations.py
===================================
Generation d'un corpus parallele (entree structuree -> recommandation en
langage naturel) pour la Tache 3 (NLP agricole, Seq2Seq).

Exemple :
    Entree  : "temperature=35 humidity=20 soil=dry"
    Sortie  : "increase irrigation and add organic mulch"

Le corpus est genere proceduralement a partir de regles agronomiques
simples combinees aleatoirement, ce qui garantit :
  - reproductibilite totale (pas de telechargement) ;
  - coherence semantique (chaque sortie est logiquement liee a l'entree) ;
  - volume controle (sous-ensemble reduit, conforme a la contrainte
    "longueur max 30 tokens" et a l'esprit "dataset reduit pour accelerer
    l'entrainement").
"""

import random

# Plages de valeurs realistes
TEMPERATURES = list(range(10, 41, 5))     # 10..40
HUMIDITIES = list(range(10, 91, 10))      # 10..90
SOILS = ["dry", "wet", "normal"]

# Regles agronomiques simplifiees -> recommandation textuelle
def _recommendation(temperature: int, humidity: int, soil: str) -> str:
    actions = []

    if soil == "dry" or humidity < 30:
        actions.append("increase irrigation")
    elif soil == "wet" or humidity > 70:
        actions.append("reduce irrigation")
    else:
        actions.append("maintain current irrigation")

    if temperature >= 35:
        actions.append("add organic mulch")
        actions.append("provide shade cover")
    elif temperature <= 15:
        actions.append("use frost protection")
    else:
        actions.append("monitor soil moisture")

    if humidity < 20:
        actions.append("apply mulch to retain moisture")

    return " and ".join(actions)


def generate_pairs(seed: int = 42, max_pairs: int = 400):
    """
    Genere des paires (sequence_source, sequence_cible) deterministes en
    parcourant systematiquement les combinaisons (temperature, humidity, soil),
    puis en limitant a `max_pairs` pour respecter la contrainte de dataset reduit.
    """
    rng = random.Random(seed)
    all_combos = [(t, h, s) for t in TEMPERATURES for h in HUMIDITIES for s in SOILS]
    rng.shuffle(all_combos)
    combos = all_combos[:max_pairs]

    pairs = []
    for t, h, s in combos:
        src = f"temperature = {t} humidity = {h} soil = {s}"
        tgt = _recommendation(t, h, s)
        pairs.append((src, tgt))
    return pairs


if __name__ == "__main__":
    pairs = generate_pairs(max_pairs=10)
    for src, tgt in pairs:
        print(f"SRC: {src}")
        print(f"TGT: {tgt}\n")

    all_pairs = generate_pairs(max_pairs=400)
    print(f"Nb paires generees : {len(all_pairs)}")
    src_lens = [len(s.split()) for s, _ in all_pairs]
    tgt_lens = [len(t.split()) for _, t in all_pairs]
    print(f"Longueur source : min={min(src_lens)} max={max(src_lens)}")
    print(f"Longueur cible  : min={min(tgt_lens)} max={max(tgt_lens)}")
