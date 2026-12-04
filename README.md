# Tore

Un transformer à plasma latent persistant. Prototype de recherche, en cours.

Copyright (c) 2026 Yann Souetre. Idée et direction : Yann Souetre. Conception détaillée et code : Claude (Anthropic), à sa demande.

## L'idée en trois phrases

Un GPT calcule chaque token puis fige son état : c'est une fusion inertielle, faite de tirs brefs. Tore lui greffe une boucle récurrente qui entretient un état latent, le « plasma » `W`, d'un bloc de tokens au suivant, sans passer par le vocabulaire : c'est le tokamak. L'objectif est un état de pensée maintenu dans la durée, mais qui reste lisible.

La spécification complète est dans [`SPEC.md`](SPEC.md), l'état d'avancement dans [`PLAN.md`](PLAN.md).

## État

Stade très précoce. Le modèle tourne, les tests passent, un premier essai minuscule a été mené. Rien n'est encore démontré : voir la section « Premiers résultats » de `PLAN.md`, qui dit ce qui est mesuré et ce qui ne l'est pas.

Des architectures voisines existent déjà (transformers récurrents, mémoire latente persistante). Elles sont listées dans `SPEC.md`, section 8.

## Utilisation

```bash
pip install torch
python test_smoke.py                                  # formes, causalité, gradient, portée longue
python train.py --task z5 --variant tore --steps 2000 # somme cumulée modulo 5
```

Variantes : `tore`, `inertiel` (ablation : le plasma repart de zéro à chaque bloc), `gpt_fenetre`, `gpt_complet`.
Tâches : `z5` (ou `zN`, somme cumulée modulo N), `s5` (composition de permutations).

Les résultats sont écrits dans `runs/` : un journal CSV et un résumé JSON par essai, avec l'exactitude par quart de séquence.

## Fichiers

| Fichier | Contenu |
|---|---|
| `tore/model.py` | Le modèle et ses quatre variantes |
| `tore/tasks.py` | Les tâches de suivi d'état |
| `train.py` | Entraînement et évaluation par longueur |
| `test_smoke.py` | Tests de fumée |
| `runs/` | Résultats bruts des essais |
