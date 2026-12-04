# Tore : plan et état d'avancement

Copyright (c) 2026 Yann Souetre. À lire avec `SPEC.md` avant toute reprise du travail.

## État au 1er décembre 2026

Fait :

- `SPEC.md` : spécification complète (idée, architecture, décisions, limites, protocole, travaux voisins).
- `tore/model.py` : modèle complet v0 (voie tokens, tore, porte de confinement, sonde et perte J, quatre variantes).
- `tore/tasks.py` : tâche S5 (composition de permutations).
- `test_smoke.py` : tests de fumée. Ils passent (PyTorch 2.15, CPU) : formes, absence de fuite causale, gradient jusqu'au plasma, et le plasma transporte bien l'information au-delà de la portée de l'attention locale alors que `inertiel` et `gpt_fenetre` ne le font pas.

Pas fait : aucun entraînement. Rien ne prouve encore que le modèle apprend ni que le plasma aide.

## Travail planifié : vendredi 4 décembre 2026, 8 h (heure de Paris)


Par ordre de priorité :

1. Relire `SPEC.md` et ce fichier.
2. Mettre le schéma d'architecture sur un Whiteboard (accepté le 1er décembre).
3. Remplacer les positions absolues par RoPE (ou aucune position), sinon le test de généralisation en longueur est faussé.
4. Écrire `train.py` : boucle d'entraînement, `tbptt`, évaluation par longueur de séquence, journal CSV, graine fixée.
5. Premier essai minuscule sur CPU (S5, séquences courtes) pour vérifier que les quatre variantes apprennent.
6. Apparier les variantes en calcul : `tore` a plus de paramètres que les GPT de référence (324 k contre 215 k dans le test de fumée). Ajouter des couches aux références ou compter les FLOPs.
7. Sondes : temps de confinement τ et lisibilité (sonde linéaire sur `W`).
8. Tâches 2 et 3 : addition longue sans brouillon, suivi de variables. La perte J se teste sur l'addition.
9. Notebook Colab pour le vrai protocole (environ 10 M de paramètres, GPU gratuit).
10. `README.md` en vue du dépôt GitHub.

Si tout ne tient pas en une séance : faire 1 à 5, mettre ce fichier à jour, proposer la suite.

## GitHub

- Le compte `yannsouetre` est connecté à cette session, avec droit de pousser sur ses dépôts existants.
- Création d'un nouveau dépôt depuis cette session : non confirmée (l'outil en ligne de commande GitHub n'y est pas authentifié).
- Chemin sûr : créer un dépôt vide, l'attacher en écriture puis pousser le code.
- Ne rien créer ni publier sans accord explicite.

## Décisions en attente

- Nom du dépôt (proposition : `tore`).
- Public ou privé.
- Licence.
- Langue du README (français, anglais ou les deux).

## Règles

- Mention « Copyright (c) 2026 Yann Souetre » en tête de chaque fichier.
- Tenir ce fichier à jour à la fin de chaque séance.
- Ne pas survendre : signaler ce qui n'est pas testé et ce qui existe déjà ailleurs.
