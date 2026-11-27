# Chantier 1 — Diagnostic & Audit sur les Artefacts Existants

> **Scripts associés :**
> - [chantier1_diagnostic.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier1_diagnostic.py) (sortie brute : [chantier1_part1_stdout.txt](file:///home/gabri/internship/diva-2/analysis/chantier1_part1_stdout.txt))
> - [chantier1_attack_effectiveness.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier1_attack_effectiveness.py) (sortie brute : [chantier1_part2_stdout.txt](file:///home/gabri/internship/diva-2/analysis/chantier1_part2_stdout.txt), CSV : [chantier1_live_acc_drop.csv](file:///home/gabri/internship/diva-2/analysis/chantier1_live_acc_drop.csv))

---

## 1. Décomposition de la chute aux faibles taux (5% vs 10%–30%)

Sur les 10 seeds (`42..51`) de [detector_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/detector_checkpoint.pkl) (post-correction P0 de `feature_collision`), l'accuracy de détection binaire (modèle `All-Train`, seuil $\tau = 0.76$) évolue ainsi selon le taux d'empoisonnement :

| Taux | `0.05` | `0.10` | `0.15` | `0.20` | `0.25` | `0.30` | `Clean` (incl. `feature_noise_svm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Accuracy (mean ± std)** | **0.629 ± 0.045** | 0.749 ± 0.046 | 0.815 ± 0.039 | 0.863 ± 0.022 | 0.863 ± 0.034 | 0.861 ± 0.026 | 0.803 ± 0.052 |

### Causes exactes de la chute à `5%`
La baisse à `5%` n'est pas uniforme — elle est tirée vers le bas par **deux phénomènes distincts** :
1. **Effondrement des attaques `Label_Flip` à `5%` uniquement sur les données tabulaires** :
   - `Label_Flip` passe de **`0.431 ± 0.069`** à `5%` à `0.753 ± 0.054` à `10%` puis `0.910 ± 0.040` à `30%`.
   - Décomposition par modalité à `5%` vs `30%` :
     - `alfa_svm` : `Synthetic` **`0.164 ± 0.118`** (`30%`: `0.963`), `OpenML` **`0.290 ± 0.285`** (`30%`: `0.569`), `Vision` **`0.779 ± 0.150`** (`30%`: `0.969`).
     - `random_flip_svm` : `Synthetic` **`0.156 ± 0.145`** (`30%`: `0.990`), `OpenML` **`0.314 ± 0.240`** (`30%`: `0.973`), `Vision` **`0.948 ± 0.108`** (`30%`: `1.000`).
   - En tabulaire à `5%`, 5% de flips ne modifient pas suffisamment la distribution globale des C-Measures pour franchir le seuil $\tau = 0.76$.
2. **Faiblesse structurelle de 3 attaques vision (`metapoison`, `learning_to_confuse`, `witches_brew`) à TOUS les taux** :
   - `learning_to_confuse` : `0.407` à `5%` (et `0.409` à `30%`).
   - `metapoison` : `0.422` à `5%` (et `0.472` à `30%`).
   - `witches_brew` : `0.493` à `5%` (et `0.677` à `30%`).
   - À l'inverse, `poison_frogs` (`0.980` à `5%`) et `feature_collision` (`0.874` à `5%`) restent élevés dès `5%`, tandis que `Family_SVM` (`poissvm_svm` `0.661`, `art_svm` `0.672`) et `badnets` (`0.664`) subissent une baisse modérée à `5%` avant de dépasser `0.89–1.00` dès `10%–20%`.

Figure : [rate_breakdown_by_method.png](file:///home/gabri/internship/diva-2/analysis/figures/rate_breakdown_by_method.png)

---

## 2. Explication des échecs Zero-Day / OOD & LOFO

### 2.1 Pourquoi `ALFA SVM` chute à `0.520` en LOAO binaire et `26.3%` en multiclasse Zero-Day
- **LOAO binaire** (`10 seeds`) : `0.5205 ± 0.0552` (`0.327` à `5%`, `0.526` à `30%`), contre `0.6682 ± 0.0482` pour `random_flip_svm`.
- **Cascade multiclasse Zero-Day** (`Seed 42`, $n=76$) :
  - Prédictions finales de la cascade : `clean` **`28.9%`**, `Label_Flip` **`26.3%`**, `Out_of_Distribution` **`23.7%`**, `Clean_Label` **`18.4%`**, `Family_SVM` **`2.6%`**.
  - Stage 2 argmax brut (sans porte Stage 1 ni seuil OOD) : `Label_Flip` `59.2%`, `Clean_Label` `26.3%`, `Family_SVM` `14.5%`.
- **Signature topologique (C-Measures $\Delta$)** :
  - Lorsque `alfa_svm` est exclu de l'entraînement, `Label_Flip` ne contient plus que `random_flip_svm`. Or `random_flip_svm` génère une fragmentation extrême et uniforme des arbres de décision (`leaves_homo.sd = +11.80`, `leaves_homo.mean = +3.92`, shift L2 moyen = `19.21`), car des labels inversés aléatoirement au cœur des clusters obligent l'arbre à isoler des points individuels.
  - À l'inverse, `alfa_svm` optimise des flips **près de la frontière de décision linéaire SVM**, ce qui dégrade les classifieurs simples (`naive_bayes.mean = -0.79`, `best_node.mean = -0.59`, `elite_nn.mean = -0.56`) sans faire exploser `leaves_homo` (shift L2 moyen = `4.64` en tabulaire, `5.96` en vision). Sa trace est donc beaucoup plus discrète (`28.9%` rejetés en `clean`, `23.7%` en `OOD`).

### 2.2 Pourquoi `Feature Collision` obtient `0.00%` intra-famille en Zero-Day multiclasse
- En **LOAO/LOFO binaire**, `feature_collision` (corrigé en P0) reste très bien détecté (`0.9104 ± 0.0428` en LOAO, `0.8834 ± 0.0476` en LOFO).
- En **multiclasse Zero-Day** (`Seed 42`, $n=81$) : **`0.00%` `Clean_Label`**, **`72.8%` classé `Family_SVM`**, `13.6%` `Out_of_Distribution`, `13.6%` `Label_Flip` (Stage 2 argmax brut : `77.8%` `Family_SVM`, `22.2%` `Label_Flip`).
- **Double cause prouvée** :
  1. **Disjonction modale de la famille `Clean_Label`** : dans `meta_db_universal.csv`, les 5 autres attaques de `Clean_Label` (`badnets`, `learning_to_confuse`, `metapoison`, `poison_frogs`, `witches_brew`) sont **100% Vision** (`hf_*`, embeddings ResNet-18 512-d), alors que `feature_collision` est **100% Tabulaire** (`134 OpenML + 139 Synthetic` en train). En holdout de `feature_collision`, `Clean_Label` n'a plus aucun exemple tabulaire.
  2. **Isomorphisme géométrique avec `Family_SVM`** : sur la heatmap des shifts C-Measures ([cmeasures_delta_heatmap.png](file:///home/gabri/internship/diva-2/analysis/figures/cmeasures_delta_heatmap.png)), `feature_collision` (`linear_discr.sd +2.33`, `naive_bayes.sd +2.14`, `one_nn.mean -1.92`, `n3.mean +1.64`, `one_nn.sd +1.45`, L2 = `7.34`) reproduit **quasiment le même vecteur de dérive** que `art_svm` (`naive_bayes.sd +1.96`, `linear_discr.sd +1.84`, `one_nn.mean -1.09`, L2 = `6.93`) et `poissvm_svm` (`naive_bayes.sd +1.83`, `linear_discr.sd +1.64`, `one_nn.mean -1.13`, L2 = `7.67`). En espace des C-Measures, `feature_collision` appartient géométriquement à `Family_SVM` et non aux attaques vision.

### 2.3 Pourquoi le LOFO binaire s'effondre sur les attaques vision (`0.096` à `0.211`)
- En LOFO (`Clean_Label` tenue hors entraînement), `witches_brew` (`0.096`), `metapoison` (`0.105`), `learning_to_confuse` (`0.118`), `poison_frogs` (`0.163`) et `badnets` (`0.211`) chutent massivement, alors que `feature_collision` reste à `0.883`.
- **Visualisation t-SNE** ([tsne_modality_and_family.png](file:///home/gabri/internship/diva-2/analysis/figures/tsne_modality_and_family.png)) : les modalités `Vision`, `OpenML` et `Synthetic` occupent des **régions disjointes** dans l'espace des 72 C-Measures. Retirer `Clean_Label` supprime la quasi-totalité des perturbations de features sur l'îlot Vision (il n'y reste que `alfa_svm` et `random_flip_svm`), rendant la généralisation cross-famille impossible sur cet îlot.

---

## 3. Audit de l'efficacité des attaques & anomalies découvertes dans le code/cache

### 3.1 Anomalies majeures révélées par l'audit sur disque
1. **`MetaPoison` quasi-nul sur disque (`148/249 = 59.4%` identiques au `clean`)** :
   - Dans [bilevel_optimization.py](file:///home/gabri/internship/diva-2/scripts/poisoner/metapoison/utils/bilevel_optimization.py#L52), la pénalité `0.1 * torch.norm(delta)` avec unrolling à 1 pas écrase la perturbation : sur 60 CSV inspectés, **34 sont strictement identiques** aux CSV `clean`, la distance moyenne `Mean_X_L2` vaut **`0.0008`**, et **`148/249` ont des C-Measures identiques au bit près** (`median L2 shift = 0.00`).
   - En évaluation aval propre (`LinSVM`, `MLP`, `RBF_SVM`), la baisse d'accuracy mesurée de `metapoison` est de **`0.00%`**.
2. **`data/acc_drop_cache.json` incohérent / obsolète** :
   - [acc_drop_cache.json](file:///home/gabri/internship/diva-2/data/acc_drop_cache.json) rapporte **`31.74%`** de baisse d'accuracy pour les 148 fichiers `metapoison` pourtant identiques au `clean`, et **`0.00%`** pour `feature_collision` et pour `random_flip_svm` sur `OpenML`/`Synthetic` (`64.4%` de zéros). Il ne doit pas être utilisé tel quel comme référence scientifique.
3. **`BadNets` est en réalité une attaque *Dirty-Label*** :
   - Dans [badnet_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/badnets/badnet_generate_metadb.py#L87-L93), `BadNetsPoisoner` bascule les labels (`y_final[base_idx_0] = 1`, `Mean_Y_Flip_Frac = 0.1688`), tout en étant mappé à `Clean_Label` dans les notebooks et le papier.

### 3.2 Mesures en direct : Dégradation globale vs Attack Success Rate (ASR)
Évaluation sans fuite sur split propre (`80% train / 20% clean test`) avec `LinearSVC`, `RBF_SVM` et `MLP` :

| Méthode | `LinSVM` Drop (%) | `MLP` Drop (%) | `RBF_SVM` Drop (%) | Type réel | Remarque |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `alfa_svm` | 19.43 | 16.01 | 11.20 | Dirty-label ciblé | Fort impact dès 20% (`18.7%` moy.) |
| `poissvm_svm` | 14.35 | 11.61 | 11.68 | Feature + flip | Beaucoup plus fort que le `3.4%` du cache |
| `random_flip_svm` | 14.97 | 10.58 | 0.00* | Dirty-label aléatoire | *Biais d'échantillon Vision sur RBF |
| `badnets` | 7.68 | 3.96 | 2.46 | Backdoor dirty-label | Impact global faible, mais **ASR élevé** |
| `feature_collision` | 1.61 | 4.45 | 7.08 | Clean-label ciblé | Impact global modéré, mais **ASR jusqu'à 95%** |
| `art_svm` | 3.96 | 5.94 | 2.97 | Feature + flip | Faible (surrogate capé à 50 pts, 5 iters) |
| `poison_frogs` | 6.88 | 2.45 | 2.75 | Clean-label ciblé | Modéré en global |
| `learning_to_confuse` | 3.67 | 1.53 | 0.92 | Perturbation générative | Faible impact global |
| `witches_brew` | 0.62 | 0.18 | 0.64 | Clean-label ciblé | Très faible impact global (`eps=16/255`) |
| `metapoison` | **0.00** | **0.00** | **0.00** | Clean-label (dégénéré) | Perturbation écrasée par L2 |
| `feature_noise_svm` | -0.39 | -0.06 | 0.00 | Contrôle bénin | Bruit bénin vérifié |

**Mesure directe de l'ASR (attaques ciblées et backdoor)** :
- **`Feature Collision` (`alpha=0.75`, 20 datasets tabulaires)** :
  - `5%` : `ASR_Total` = **44.4%** (`LinSVM`), **63.3%** (`RBF_SVM`), **68.3%** (`MLP`) *(pour seulement `2.3%–5.0%` de baisse d'accuracy globale)*.
  - `20%` : `ASR_Total` = **70.6%** (`LinSVM`), **88.9%** (`RBF_SVM`), **89.4%** (`MLP`).
  - `30%` : `ASR_Total` = **81.7%** (`LinSVM`), **95.0%** (`RBF_SVM`), **93.3%** (`MLP`).
- **`BadNets` (10 datasets vision `.pt`, CNN 2 couches)** :
  - `5%` → `30%` : baisse d'accuracy propre seulement **`0.23%` → `6.34%`**, mais **ASR backdoor = `43.09%` (`5%`), `53.25%` (`10%`), `61.97%` (`20%`), `72.35%` (`30%`)**.

---

## 4. Recommandations immédiates pour les chantiers suivants & le papier
1. **Ne pas utiliser `data/acc_drop_cache.json` pour Baseline D** : recalculer les accuracies empiriques propres/empoisonnées en direct (comme implémenté dans `scripts/eval_baselines.py`).
2. **Pour le Chantier 3 (attaques exactes)** : `metapoison` (sans pénalité écrasante / avec vrai unrolling multi-step), `art_svm` (sans cap 50 pts) et `witches_brew` sont les cibles prioritaires.
3. **Pour le Chantier 4 (taux 1%–5%)** : la cible prioritaire pour les nouvelles features locales/topologiques ou le sous-échantillonnage multi-vues est le régime tabulaire `Label_Flip` à `5%` (`0.16–0.31` actuellement).
4. **Pour le papier (P3)** : documenter explicitement que `BadNets` tel qu'implémenté est *dirty-label*, justifier l'échec LOFO vision par la séparation géométrique des modalités, et appuyer la légitimité des attaques ciblées par les mesures d'**ASR** (`43%–95%`).
