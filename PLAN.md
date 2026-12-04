# Tore : plan et état d'avancement

Copyright (c) 2026 Yann Souetre. À lire avec `SPEC.md` avant toute reprise du travail.

## État au 4 décembre 2026

Fait :

- `SPEC.md` : spécification (idée, architecture, décisions, limites, protocole, travaux voisins).
- `tore/model.py` : modèle v0 avec positions RoPE, quatre variantes appariées en paramètres.
- `tore/tasks.py` : somme cumulée modulo N (`zN`) et composition de permutations (`s5`).
- `train.py` : entraînement, évaluation par quart de séquence et par longueur, journal CSV, résumé JSON.
- `test_smoke.py` : formes, causalité, gradient, portée longue. Tout passe.
- Schéma d'architecture sur un Whiteboard : https://claude.ai/artifact/WBH6j1XzKTfxF2s8tZJBgx
- Dépôt GitHub privé `yannsouetre/tore` créé par Yann ; code poussé sur la branche `claude/prototype-v0`.
- Premier essai (ci-dessous).

## Premiers résultats

Tâche `z5` : somme cumulée modulo 5. Hasard = 0,20. Entraînement sur des séquences de 64 tokens. Modèles d'environ 300 k paramètres (d=64, K=8 slots, bloc de 8, fenêtre d'attention de 8), sur CPU, **une seule graine**.

Exactitude par quart de séquence (du début à la fin).

**Essai court, 2 000 pas, longueur 64 :**

| Variante | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|
| `tore` | 0,85 | 0,47 | 0,34 | 0,30 |
| `inertiel` (ablation) | 0,71 | 0,20 | 0,21 | 0,21 |
| `gpt_fenetre` | 0,93 | 0,36 | 0,20 | 0,20 |
| `gpt_complet` | 0,98 | 0,58 | 0,21 | 0,21 |

**Essai long, 6 000 pas :**

| Variante | Longueur testée | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|
| `tore` | 64 (entraînement) | 0,98 | 0,95 | 0,86 | 0,79 |
| `gpt_complet` | 64 (entraînement) | 0,98 | 1,00 | 0,92 | 0,48 |
| `tore` | 128 | 0,97 | 0,83 | 0,65 | 0,40 |
| `gpt_complet` | 128 | 0,99 | 0,69 | 0,21 | 0,21 |
| `tore` | 256 | 0,89 | 0,52 | 0,23 | 0,20 |
| `gpt_complet` | 256 | 0,85 | 0,20 | 0,20 | 0,20 |

Ce que cela montre :

- Le plasma est utilisé : `tore` dépasse le hasard là où l'ablation `inertiel` et le GPT fenêtré y restent. La persistance fait donc la différence, pas seulement les paramètres ajoutés.
- Sur cette tâche, `tore` tient l'état plus loin qu'un GPT à contexte entier de taille comparable, y compris un peu au-delà de la longueur d'entraînement.
- Le confinement fuit : l'exactitude de `tore` baisse avec la distance et retombe au hasard au-delà d'environ 150 tokens. Le temps de confinement est fini.

Ce que cela ne montre pas :

- Une seule graine, donc aucune mesure de la variance.
- Tâche facile, modèles minuscules, entraînements non convergés (les pertes baissaient encore).
- La référence GPT n'a pas été réglée ; l'appariement est en paramètres, pas en calcul.
- `inertiel` et `gpt_fenetre` n'ont pas eu l'essai long.
- Rien sur S5, sur le langage naturel, ni sur la lisibilité du plasma (perte J non testée).

Fichiers bruts : `runs/` (essai court) et `runs/long/` (essai long).

## Suite, par ordre de priorité

1. Trois graines par variante sur `z5`, essai long pour les quatre variantes.
2. Mesurer le temps de confinement τ (sonde linéaire sur `W`) et chercher ce qui le limite : porte, normalisation, `tbptt`, nombre de slots.
3. Entraîner sur des longueurs variables pour voir si la généralisation en longueur s'améliore.
4. Tâche `s5` (non abélienne, plus dure).
5. Appariement précis en calcul (FLOPs).
6. Addition longue sans brouillon, pour tester la perte J et la lisibilité.
7. Notebook Colab pour le protocole à 10 M de paramètres.
8. Divertor et mémoire longue (non commencés).

## GitHub

- Dépôt : `yannsouetre/tore`, privé, sans licence pour l'instant.
- Branche de travail : `claude/prototype-v0`. La branche `main` ne contient que le README initial. Fusion à faire ensuite.
- Dans cette session, PyTorch s'installe depuis PyPI (`pip install --break-system-packages torch`).

## Décisions en attente

- Fusionner `claude/prototype-v0` dans `main` ?
- Public ou privé à terme, et licence.
- Langue du README (français pour l'instant).
- Formulation de la mention d'auteur dans le README.

## Règles

- Mention « Copyright (c) 2026 Yann Souetre » en tête de chaque fichier.
- Tenir ce fichier à jour à la fin de chaque séance.
- Ne pas survendre : signaler ce qui n'est pas testé et ce qui existe déjà ailleurs.
- Ne rien rendre public sans accord explicite.
