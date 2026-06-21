# AI Smart Agriculture & Crop Intelligence

Projet academique de Deep Learning (PyTorch) demontrant la maitrise de trois familles d'architectures de reseaux de neurones, appliquees a des problematiques agricoles :

| Tache | Type de donnees | Architecture | Probleme |
|-------|------------------|--------------|----------|
| **1** | Tabulaires | MLP (`nn.Sequential` et `nn.Module`) | Recommander la culture optimale a partir de mesures du sol/climat |
| **2** | Images | CNN (inspire de LeNet) | Detecter les maladies des feuilles de plantes |
| **3** | Texte / sequences | SimpleRNN, LSTM, GRU, Seq2Seq | Generer des recommandations agricoles en langage naturel |

Le projet est concu pour s'executer **integralement en moins de 15 secondes sur CPU standard** (voir [Temps d'execution](#temps-dexecution-mesure)), tout en couvrant l'ensemble des concepts fondamentaux du module (nn.Module, initialisation des poids, GPU/CPU, correlation croisee 2D, pooling, BPTT, gradient clipping, Seq2Seq, Beam Search, BLEU, etc.).

---

## Sommaire

- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Tache 1 : MLP](#tache-1--mlp-sur-donnees-agricoles)
- [Tache 2 : CNN](#tache-2--cnn-sur-images-de-feuilles)
- [Tache 3 : RNN/LSTM/GRU/Seq2Seq](#tache-3--nlp-agricole-rnnlstmgruseq2seq)
- [Utilisation de donnees reelles](#utilisation-de-donnees-reelles-optionnel)
- [Temps d'execution mesure](#temps-dexecution-mesure)
- [Limites et pistes d'amelioration](#limites-et-pistes-damelioration)

---

## Structure du projet

```text
AI_Smart_Agriculture/
│
├── data/                       # (vide par defaut) donnees reelles optionnelles
├── datasets/                   # Generateurs / loaders de datasets
│   ├── crop_recommendation.py  # Tache 1 : dataset tabulaire
│   ├── plant_disease.py        # Tache 2 : dataset d'images
│   └── agri_recommendations.py # Tache 3 : corpus texte parallele
│
├── models/
│   ├── mlp/
│   │   ├── preprocessing.py    # Nettoyage, encodage, StandardScaler, split
│   │   └── architectures.py    # MLPSequential, MLPModule, initialisations
│   ├── cnn/
│   │   ├── manual_ops.py       # corr2d, max/avg pooling implementes manuellement
│   │   └── architectures.py    # LightLeNet, FlattenMLP (comparaison)
│   └── rnn/
│       ├── vocab.py            # Tokenisation, vocabulaire, PAD/SOS/EOS/UNK
│       ├── data.py             # Dataset + padding dynamique
│       ├── recurrent_models.py # SimpleRNN, LSTM, GRU, gradient clipping
│       ├── seq2seq.py          # Encoder, Decoder, Seq2Seq (teacher forcing)
│       ├── decoding.py         # Greedy Search, Beam Search
│       └── nlp_metrics.py      # Perplexite, BLEU score
│
├── training/                   # Scripts d'entrainement (un par tache)
│   ├── train_mlp.py
│   ├── train_cnn.py
│   └── train_rnn.py
│
├── evaluation/                 # Scripts de chargement + inference
│   ├── evaluate_mlp.py
│   ├── evaluate_cnn.py
│   └── evaluate_rnn.py
│
├── utils/                      # Utilitaires partages
│   ├── device.py                # Detection GPU/CPU, seed, comptage parametres
│   ├── metrics.py                # Accuracy/Precision/Recall/F1
│   └── visualization.py          # Courbes, matrices de confusion, feature maps
│
├── notebooks/
│   └── demo.ipynb               # Notebook de demonstration / synthese
│
├── outputs/
│   ├── checkpoints/              # Modeles sauvegardes (.pt)
│   ├── plots/                    # Courbes, matrices, comparaisons (.png)
│   └── predictions/
│
├── requirements.txt
├── README.md
└── main.py                      # Point d'entree (orchestre les 3 taches)
```

---

## Installation

```bash
cd AI_Smart_Agriculture
pip install -r requirements.txt
```

Aucune dependance reseau n'est requise : tous les datasets sont generes localement par defaut (voir [Utilisation de donnees reelles](#utilisation-de-donnees-reelles-optionnel) pour brancher les vrais datasets Kaggle si souhaite).

## Utilisation

```bash
# Executer les 3 taches sequentiellement
python main.py

# Executer une seule tache
python main.py --task mlp
python main.py --task cnn
python main.py --task rnn

# Entrainer une tache individuellement (equivalent, plus de details affiches)
python training/train_mlp.py
python training/train_cnn.py
python training/train_rnn.py

# Recharger un modele entraine et faire de l'inference
python evaluation/evaluate_mlp.py
python evaluation/evaluate_cnn.py
python evaluation/evaluate_rnn.py
```

Le device (GPU CUDA si disponible, sinon CPU) est detecte automatiquement par `utils/device.py`, aucune configuration manuelle n'est necessaire.

---

## Tache 1 : MLP sur donnees agricoles

**Objectif** : predire la culture optimale (`label`) a partir de 7 mesures : `N`, `P`, `K` (azote/phosphore/potassium du sol), `temperature`, `humidity`, `ph`, `rainfall`.

**Dataset** : sous-ensemble synthetique de 5 cultures (riz, mais, pois chiche, banane, cafe), genere a partir de profils agronomiques realistes inspires du *Crop Recommendation Dataset* (Kaggle). Le module detecte automatiquement un fichier `data/Crop_recommendation.csv` reel s'il est present.

**Pretraitement** (`models/mlp/preprocessing.py`) :
1. Nettoyage (suppression NaN / doublons)
2. Encodage de la cible (`LabelEncoder`)
3. Standardisation des features (`StandardScaler`, fit uniquement sur train)
4. Split stratifie Train (70%) / Validation (15%) / Test (15%)

**Architectures** (`models/mlp/architectures.py`) :
- `build_mlp_sequential()` — version `nn.Sequential`
- `MLPModule` — version classe heritee de `nn.Module`
- 2 couches cachees maximum, 128 neurones maximum (~9 600 parametres entrainables)

**Initialisations comparees** : Gaussienne, Constante, Xavier/Glorot (`apply_initialization()`).

**Inspection** : `inspect_model_parameters()` affiche `named_parameters()` et les cles de `state_dict()`.

**Resultats mesures** (10 epochs, batch=32) :

| Metrique | Valeur (Test set) |
|----------|--------------------|
| Accuracy | 0.991 |
| Precision | 0.992 |
| Recall | 0.991 |
| F1-score | 0.991 |
| Temps d'entrainement | ~0.25 s (CPU) |

Courbes et matrice de confusion : `outputs/plots/mlp_training_curves.png`, `outputs/plots/mlp_confusion_matrix.png`.

---

## Tache 2 : CNN sur images de feuilles

**Objectif** : classifier des images de feuilles (64x64, RGB) selon 3 classes : `healthy`, `bacterial_spot`, `leaf_mold`.

**Dataset** : images synthetiques generees proceduralement (texture verte + symptomes simules), imitant la structure du *PlantVillage Dataset* (Kaggle). Le module detecte automatiquement un dossier `data/PlantVillage/<classe>/*.jpg` reel s'il est present.

**Operations manuelles** (`models/cnn/manual_ops.py`, validees contre PyTorch) :
- `corr2d()` — correlation croisee 2D (l'operation reellement calculee par `nn.Conv2d`)
- `max_pool2d_manual()` / `avg_pool2d_manual()`
- `conv_output_size()` — formule generale de taille de sortie

**Architecture CNN** (`models/cnn/architectures.py`, classe `LightLeNet`) :

```
Conv2D(3→16, k=3) → ReLU → MaxPool(2) → Conv2D(16→32, k=3) → ReLU → MaxPool(2) → [Conv 1x1 optionnelle] → FC → Classification
```

Tous les hyperparametres (stride, padding, type de pooling, kernel_size, presence d'une conv 1x1) sont exposes comme parametres du constructeur pour l'etude experimentale.

**Comparaison CNN vs MLP (flatten)** (`models/cnn/architectures.py`, classe `FlattenMLP`) :

| Modele | Accuracy | F1-score | Temps (s) | Nb parametres |
|--------|----------|----------|-----------|----------------|
| **CNN (LightLeNet)** | **1.000** | **1.000** | 2.71 | **29 667** |
| MLP (flatten) | 0.382 | 0.249 | 1.64 | 1 573 379 |

→ Le CNN atteint une performance parfaite avec **53x moins de parametres** que le MLP flatten, illustrant concretement l'avantage du partage de poids et de la localite spatiale exploites par la convolution.

Feature maps de la premiere couche convolutionnelle : `outputs/plots/cnn_feature_maps.png`.

---

## Tache 3 : NLP agricole (RNN/LSTM/GRU/Seq2Seq)

**Objectif** : generer une recommandation agricole en langage naturel a partir de mesures structurees.

```
Entree : temperature = 35 humidity = 20 soil = dry
Sortie : increase irrigation and add organic mulch
```

**Corpus** : genere proceduralement (`datasets/agri_recommendations.py`) a partir de regles agronomiques combinant temperature / humidite / type de sol → texte de recommandation. ~190 paires, longueur max respectee (≤30 tokens).

**Pretraitement** (`models/rnn/vocab.py`) : tokenisation par espaces, vocabulaire avec tokens speciaux `<pad>` `<sos>` `<eos>` `<unk>` (indices reserves 0-3), padding dynamique par batch (`models/rnn/data.py`).

**Partie A — Comparaison SimpleRNN / LSTM / GRU** (`models/rnn/recurrent_models.py`) :
Tache auxiliaire de classification (niveau d'urgence : faible/moyen/eleve) permettant de comparer les 3 cellules recurrentes sur les memes donnees.

| Modele | Val Accuracy | Temps (s) | Nb parametres |
|--------|---------------|-----------|----------------|
| SimpleRNN | 0.789 | 0.14 | 26 691 |
| LSTM | 0.842 | 0.23 | 101 187 |
| GRU | **0.868** | 0.25 | 76 355 |

**Gradient Clipping et BPTT** : `clip_gradients()` applique un clipping de norme globale (max_norm=5.0) apres chaque `backward()`, illustrant la maitrise de la retropropagation a travers le temps sur sequences.

**Partie B — Seq2Seq Encoder-Decoder** (`models/rnn/seq2seq.py`, base sur GRU) :
- Teacher Forcing (ratio=0.5) pendant l'entrainement
- **Greedy Search** et **Beam Search** (largeur=3) en inference (`models/rnn/decoding.py`)
- **Perplexite** : 2.71 sur le set de validation (vs ~25 pour un modele non entraine, soit la taille du vocabulaire cible — comportement attendu d'une prediction quasi uniforme)
- **BLEU score** : 0.352 (Greedy) / 0.304 (Beam=3) sur echantillon de validation

Courbes d'entrainement : `outputs/plots/seq2seq_training_curves.png`.

---

## Utilisation de donnees reelles (optionnel)

Pour utiliser les datasets reels au lieu des versions synthetiques generees automatiquement :

1. **Tache 1** : telecharger [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) et placer `Crop_recommendation.csv` dans `data/`.
2. **Tache 2** : telecharger un sous-ensemble (3-5 classes) du [PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) et organiser les images dans `data/PlantVillage/<nom_classe>/*.jpg`.
3. **Tache 3** : le corpus etant genere par regles (pas de telechargement necessaire), aucune action requise. Un corpus reel (ex: extrait Tatoeba) peut etre branche en adaptant `datasets/agri_recommendations.py`.

Les scripts detectent automatiquement la presence de ces fichiers et basculent sur les donnees reelles sans aucune modification de code necessaire.

---

## Temps d'execution mesure

Execution complete (`python main.py`, CPU standard, sans GPU) :

| Tache | Temps d'entrainement |
|-------|------------------------|
| Tache 1 (MLP, 10 epochs) | ~0.25 s |
| Tache 2 (CNN + MLP flatten, 5 epochs chacun) | ~4.3 s |
| Tache 3 (3x RNN + Seq2Seq, 5 epochs chacun) | ~1.6 s |
| **Total (avec generation des donnees et plots)** | **~10.5 s** |

---

## Limites et pistes d'amelioration

- Les datasets synthetiques, bien que construits a partir de profils/regles realistes, ne capturent pas toute la variabilite et le bruit des donnees reelles (cf. section [Utilisation de donnees reelles](#utilisation-de-donnees-reelles-optionnel)).
- Le corpus NLP est de taille volontairement reduite (~190 paires) pour respecter les contraintes de temps d'execution ; un corpus plus large ameliorerait la generalisation du Seq2Seq.
- Les architectures sont volontairement legeres (contraintes du cahier des charges) : des architectures plus profondes (ResNet, Transformer) offriraient de meilleures performances sur donnees reelles complexes, au prix d'un temps d'entrainement et d'une consommation memoire bien superieurs.
- Le Beam Search utilise une normalisation simple par longueur ; des variantes plus sophistiquees (length penalty de Google NMT, coverage penalty) pourraient ameliorer la qualite du decodage.
