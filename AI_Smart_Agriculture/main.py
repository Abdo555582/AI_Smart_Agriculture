"""
main.py
========
Point d'entree principal du projet AI Smart Agriculture & Crop Intelligence.

Execute sequentiellement les 3 taches de Deep Learning :
    Tache 1 : MLP    - Recommandation de culture (donnees tabulaires)
    Tache 2 : CNN    - Detection de maladies des feuilles (images)
    Tache 3 : RNN/Seq2Seq - Generation de recommandations agricoles (texte)

Usage :
    python main.py                  # execute les 3 taches
    python main.py --task mlp       # execute uniquement la Tache 1
    python main.py --task cnn       # execute uniquement la Tache 2
    python main.py --task rnn       # execute uniquement la Tache 3
"""

import argparse
import sys
import time

from utils.device import get_device, set_seed


def print_banner(text: str):
    print("\n" + "#" * 78)
    print(f"#  {text}")
    print("#" * 78)


def main():
    parser = argparse.ArgumentParser(description="AI Smart Agriculture & Crop Intelligence")
    parser.add_argument("--task", choices=["mlp", "cnn", "rnn", "all"], default="all",
                         help="Tache a executer (defaut: all)")
    args = parser.parse_args()

    print_banner("AI SMART AGRICULTURE & CROP INTELLIGENCE")
    print("Projet academique Deep Learning - PyTorch")
    print("Taches : MLP (donnees tabulaires) | CNN (images) | RNN/Seq2Seq (texte)")

    set_seed(42)
    device = get_device()

    start_total = time.time()

    if args.task in ("mlp", "all"):
        print_banner("TACHE 1 : MLP - Recommandation de culture")
        from training.train_mlp import train_mlp
        train_mlp()

    if args.task in ("cnn", "all"):
        print_banner("TACHE 2 : CNN - Detection de maladies des feuilles")
        from training.train_cnn import train_cnn
        train_cnn()

    if args.task in ("rnn", "all"):
        print_banner("TACHE 3 : RNN/LSTM/GRU/Seq2Seq - Recommandations agricoles")
        from training.train_rnn import train_rnn
        train_rnn()

    total_time = time.time() - start_total
    print_banner(f"TERMINE - Temps total d'execution : {total_time:.2f}s")
    print("Resultats disponibles dans : outputs/checkpoints/ et outputs/plots/")


if __name__ == "__main__":
    main()
