# Tore : spécification

Transformer à plasma latent persistant. Prototype de recherche.
Copyright (c) 2026 Yann Souetre. Rédigé avec Claude le 1er décembre 2026.

Ce fichier est la référence du projet. `PLAN.md` contient l'état d'avancement et les tâches.

## 1. Origine de l'idée

Intuition de Yann : les raisonnements qui émergent dans un réseau avant la sortie ressemblent à un plasma de fusion ; le Graal serait de maintenir ce plasma.

Ce que la discussion a établi :

- Un GPT actuel est une fusion inertielle, pas un tokamak. Chaque token est un tir bref : un calcul feedforward, puis l'état est figé. Rien n'est entretenu.
- Le cerveau, récurrent, est le vrai tokamak (Dehaene parle d'« embrasement » de l'espace de travail global).
- Un GPT a déjà une mémoire, mais en écriture unique : un état calculé n'est jamais révisé. Il lui manque une mémoire vive réinscriptible.
- En IA, la paroi est le langage. Éloigner la pensée des mots fait perdre la lisibilité. Objectif : un plasma confiné mais lisible (« paroi transparente »).
- Le J-space (Anthropic, juillet 2026, Claude Opus 4.6) : mots présents en interne sans apparaître en sortie. Il loge dans une bande à mi-profondeur du flux résiduel.

## 2. Architecture

Deux voies.

**Voie tokens (GPT inchangé)** : embedding, positions rotatives (RoPE) dans l'attention des tokens, étage bas (N couches), étage haut (N couches), linéaire + softmax.

**Tore (ajout)** : un plasma `W` de K slots de dimension d, mis à jour une fois par bloc de `block` tokens par un cœur à poids partagés, itéré `n_laps` fois :

```
h = W + CrossAttn(W, tokens du bloc)      # chauffage : lit la sortie de l'étage bas
h = h + SelfAttn(h)                       # échanges entre slots
h = h + MLP(h)
g = sigmoid(Linear([W, h]))               # porte de confinement, biais initial -1
W = LayerNorm((1 - g) * W + g * h)
```

**Couplages** :

- Injection : la sortie de l'étage bas alimente le tore (mi-profondeur, là où loge le J-space).
- Extraction : chaque couche de l'étage haut a une attention croisée sur `W`.
- Sonde J-lens : `head(LayerNorm(W))`, max sur les slots. Lecture du plasma dans l'espace du vocabulaire, avec la même matrice que la sortie.
- Divertor + mémoire longue : purge des slots froids vers un stockage clé-valeur. **Non implémenté, hors périmètre v0.**

**Causalité** : les tokens du bloc b lisent `W_b`, construit uniquement à partir des blocs < b. La voie tokens reste parallèle à l'entraînement ; seule la récurrence du plasma est séquentielle (T / block pas).

## 3. Correspondance tokamak

| Tokamak | Tore | Code |
|---|---|---|
| Plasma | `W`, K slots | `Tore.w0`, `run_plasma` |
| Champ magnétique | Porte + normalisation | `PlasmaCore.gate`, `ln_out` |
| Chauffage | Attention croisée sur les tokens | `PlasmaCore.read` |
| Couverture | Attention croisée de l'étage haut | `TokenBlock.cross` |
| Diagnostics | Sonde J-lens | `Tore.j_lens`, `j_loss` |
| Divertor | Purge vers mémoire longue | à faire |
| Temps de confinement | τ (section 6) | à faire |

## 4. Décisions de conception et leur raison

1. **Mémoire vive réinscriptible.** C'est le cœur de l'idée et l'intuition de Yann.
2. **Branchement à mi-profondeur.** Cohérent avec la localisation du J-space.
3. **Tours silencieux** (`n_laps`). Le modèle calcule sans émettre de token.
4. **Attention locale bornée** (`window`). Sans elle, le modèle ignore le plasma car l'attention sur tout le contexte lui suffit. Attention : la portée réelle d'une attention locale empilée est `(window - 1) × nombre de couches`. Les séquences de test doivent dépasser cette portée, sinon la référence fenêtrée triche.
5. **Mise à jour par bloc** (`block = 8`) et rétropropagation tronquée (`tbptt`). Compromis pour garder un entraînement abordable.
6. **Lisibilité imposée** (`lambda_j`). Perte auxiliaire : `W_b` doit annoncer les tokens des `horizon` prochains pas (cible multi-étiquette). J-space par construction.

## 5. Limites connues

- **La perte J n'a pas de sens sur les tâches à entrées aléatoires** (S5) : les tokens futurs y sont imprévisibles. Sur ces tâches, `lambda_j = 0` et la lisibilité se mesure par une sonde linéaire qui décode l'état courant depuis `W`. La perte J se teste sur une tâche à structure prévisible (addition posée, texte).
- **Positions** : RoPE depuis le 4 décembre 2026 (relatives, sans longueur maximale). Les positions absolues apprises de la v0 auraient faussé le test de généralisation en longueur.
- **Risque d'effondrement** : le modèle peut apprendre à ignorer `W`. L'ablation inertielle le détecte.
- **Coût** : l'entraînement sera plus lent qu'un GPT (estimation non mesurée : 2 à 4 fois).
- **Nouveauté non vérifiée** : les briques existent (section 8). L'apport revendiqué est l'assemblage : J-space comme objectif d'entraînement, divertor, τ comme métrique.

## 6. Protocole de test

Matériel visé : GPU Colab gratuit. Environ 10 M de paramètres : d=256, 3+3 couches, K=16, n_laps=2, block=8, window=64.

**Quatre variantes** (`variants()` dans `model.py`). Appariement actuel, grossier : les deux références GPT reçoivent une couche de plus par étage, ce qui égalise à peu près les paramètres (309 k contre 299 k dans l'essai minuscule) et leur donne plutôt plus de calcul qu'à `tore`. Un appariement précis en FLOPs reste à faire.

| Nom | Description | Rôle |
|---|---|---|
| `tore` | Architecture complète | Candidat |
| `inertiel` | `W` repart de `w0` à chaque bloc | Ablation décisive |
| `gpt_fenetre` | Sans plasma, attention locale | Plancher |
| `gpt_complet` | Sans plasma, contexte entier | Référence |

**Tâches** :

0. Somme cumulée modulo N (`zN`, fait) : tâche facile, groupe cyclique. Sert à vérifier que le plasma est utilisé.
1. Composition de permutations S5 (`tasks.py`, fait, pas encore entraînée).
2. Addition longue sans brouillon (à faire).
3. Suivi de variables (à faire).

Entraînement sur des séquences courtes, test sur des longues (au-delà de la portée de l'attention locale).

**Métriques** :

- Exactitude selon la longueur de séquence.
- Temps de confinement τ : nombre de tokens pendant lesquels un fait écrit dans `W` reste décodable par une sonde linéaire.
- Lisibilité : précision de la sonde J sur les tokens futurs, avec et sans `lambda_j`.

**Critères de réfutation** :

- Si `inertiel` fait aussi bien que `tore`, le plasma ne sert à rien.
- Si `tore` ne bat pas `gpt_complet` à calcul égal sur le suivi d'état long, l'idée n'apporte rien en pratique.

## 7. Analogie de Lawson (spéculatif)

Critère de la pensée : richesse de l'état (K × d) × durée de cohérence (τ). Hypothèse à tester : il existe un seuil au-delà duquel les performances en suivi d'état décollent.

## 8. Travaux voisins (2026)

- J-space, Anthropic, juillet 2026 : https://technologyreview.com/2026/07/09/1140293/anthropic-found-a-hidden-space-where-claude-puzzles-over-concepts
- Transformers bouclés sous la lentille jacobienne (sept. 2026) : l'espace de travail survit à la récurrence, ses interfaces changent. https://arxiv.org/pdf/2609.01924
- Causal Latent Workspaces for Looped Transformers (oct. 2026) : https://arxiv.org/pdf/2610.22796
- Latent Recurrent Transformer, Microsoft (mai 2026) : https://www.alphaxiv.org/abs/2605.26797
- Maglev, mémoire récurrente de taille fixe (août 2026) : https://www.alphaxiv.org/abs/2608.02870.md
- State Stream Transformer V2 (avril 2026) : https://arxiv.org/html/2605.00206
- Recurrent Transformer (avril 2026) : https://arxiv.org/html/2604.21215
- Récurrence latente persistante rapide-lente, meilleure généralisation hors distribution (avril 2026) : https://www.alphaxiv.org/abs/2604.01577.md
- Limite du feedforward pour le suivi d'état (avril 2026) : https://arxiv.org/html/2604.17121v3
- Les modèles à raisonnement latent sont-ils interprétables ? Le raisonnement latent y est souvent superflu (avril 2026) : https://arxiv.org/html/2604.04902v1
- Planification interne, Anthropic (mars 2025) : https://www.anthropic.com/research/tracing-thoughts-language-model

À lire en priorité avant d'aller plus loin : les deux papiers sur les transformers bouclés et Maglev, pour situer Tore.
