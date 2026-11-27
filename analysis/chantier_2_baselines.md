# Chantier 2 — Benchmarks de Baselines (A–E) & Ablation des C-Measures

> **Scripts & artefacts associés :**
> - Utilitaires partagés (10 splits `GroupShuffleSplit`) : [benchmark_utils.py](file:///home/gabri/internship/diva-2/scripts/benchmark_utils.py)
> - Extraction stats simples (Baseline A) : [extract_simple_stats.py](file:///home/gabri/internship/diva-2/scripts/analysis/extract_simple_stats.py) → [simple_stats_cache.csv](file:///home/gabri/internship/diva-2/results/simple_stats_cache.csv)
> - Benchmark complet : [eval_baselines.py](file:///home/gabri/internship/diva-2/scripts/eval_baselines.py) & [eval_baseline_b_calibrated.py](file:///home/gabri/internship/diva-2/scripts/analysis/eval_baseline_b_calibrated.py)
> - Checkpoints & CSV : [baselines_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/baselines_checkpoint.pkl), [chantier2_baseline_b_calibrated.csv](file:///home/gabri/internship/diva-2/analysis/chantier2_baseline_b_calibrated.csv), [chantier2_baseline_de_eval.csv](file:///home/gabri/internship/diva-2/analysis/chantier2_baseline_de_eval.csv), [chantier2_feature_importance.csv](file:///home/gabri/internship/diva-2/analysis/chantier2_feature_importance.csv)

---

## 1. Baseline A — Statistiques simples de dataset + TabPFN (vs 72 C-Measures)

25 statistiques descriptives basiques extraites sur les `4 818` CSV (dimensions, ratio de classes, moyenne/std/min/max/variance/skewness/kurtosis des features, normes de corrélation et covariance) avec `TabPFNClassifier` sur les mêmes splits 10-seed :

| Représentation | Dim | ROC-AUC (10 seeds) | Acc (`@0.76`) | Clean Ret. (`@0.76`) | LOAO Target Acc | LOFO Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SimpleStats + TabPFN (`@0.76`)** | 25 | `0.7804 ± 0.0279` | `0.6213` | `0.8157` | `0.2425` | `0.1712` |
| **SimpleStats + TabPFN (`@0.50`)** | 25 | `0.7804 ± 0.0279` | `0.7646` | `0.3860` | `0.8447` | `0.3230` |
| **DIVA-X : 72 C-Measures + TabPFN (`@0.76`)** | **72** | **`0.8892 ± 0.0252`** | **`0.7949 ± 0.0226`** | **`0.8028`** | **`0.6429`** | **`0.3802`** |

**Conclusion :** Les 72 C-Measures apportent **+10.9 points de ROC-AUC** (`0.8892` vs `0.7804`), **+17.4 points d'accuracy** à rétention propre équivalente (`~80%`) et surtout **+40.0 points en généralisation Zero-Day LOAO** (`0.6429` vs `0.2425`). Les statistiques marginales simples ne capturent pas la géométrie des frontières de décision ni les flips de labels.

---

## 2. Baseline B — TabPFN vs Classifieurs alternatifs sur les 72 C-Measures (10 seeds)

Évaluation sur les 10 mêmes splits `GroupShuffleSplit`. Comme la MetaDB est déséquilibrée (~70% empoisonnés / ~30% propres), un seuil par défaut à `0.50` fait chuter la rétention propre à `44%–58%` (trop de faux positifs). Nous rapportons donc le **ROC-AUC** (sans seuil) et la comparaison **calibrée à rétention propre équivalente (`~80%`)** :

| Modèle | ROC-AUC (10 seeds) | Seuil (`~80% Clean`) | Acc (`@80% Clean`) | Clean Ret. | LOAO (`@80% Clean`) | Fit (s) | Pred (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DIVA-X (TabPFN)** | **`0.8892 ± 0.0252`** | `0.760` | **`0.7949`** | `0.8028` | **`0.6429`** | `25.28` | `59.30` |
| `HistGradientBoosting` | `0.8667 ± 0.0226` | `0.806` | `0.7740` | `0.7988` | `0.6310` | `0.50` | `0.004` |
| `LightGBM` | `0.8652 ± 0.0249` | `0.811` | `0.7686` | `0.7988` | `0.6255` | `22.08`* | `0.003` |
| `RandomForest` | `0.8617 ± 0.0231` | `0.714` | `0.7567` | `0.7983` | `0.5889` | `0.50` | `0.066` |
| `MLP` | `0.8396 ± 0.0297` | `0.746` | `0.7361` | `0.7988` | `0.5734` | `0.35` | `0.007` |
| `LogisticRegression` | `0.7925 ± 0.0192` | `0.744` | `0.6938` | `0.7988` | `0.4919` | `0.02` | `<0.001` |

*(\*`LightGBM` avec `n_jobs=-1` subissait une contention OpenMP ; `HistGradientBoosting` donne des performances GBDT quasi identiques en `0.50s`.)*
À titre de vérification à seuil `0.50` brut (`Clean = 56.4%`–`58.2%`), TabPFN obtient également le meilleur score (`Acc = 0.8285`, `LOAO = 0.8582` vs `0.8163` / `0.8478` pour `HistGradientBoosting`).

**Conclusion :** `TabPFN` bat systématiquement tous les classifieurs classiques (**+2.25 pts d'AUC**, **+2.09 pts d'accuracy** et **+1.19 pt en LOAO** vs le meilleur GBDT), au prix d'une inférence beaucoup plus lente (`~59s` pour `778` datasets contre `4 ms` pour `HistGradientBoosting` — un compromis coût/précision important à mentionner dans le papier).

Figure : [baseline_b_classifiers.png](file:///home/gabri/internship/diva-2/analysis/figures/baseline_b_classifiers.png)

---

## 3. Baseline C — Détection d'anomalies non supervisée (Zero-Poison Training, 10 seeds)

Entraînement **exclusivement** sur les C-Measures des datasets `clean` (`Is_Poisoned = 0`) :

| Détecteur One-Class | ROC-AUC (10 seeds) | PR-AUC | Acc (`@80% Clean Train`) | Clean Ret. |
| :--- | :---: | :---: | :---: | :---: |
| `LocalOutlierFactor` | `0.6455 ± 0.0243` | `0.8042` | `0.5598` | `0.7034` |
| `Mahalanobis (Ledoit-Wolf)` | `0.6101 ± 0.0292` | `0.7707` | `0.4991` | `0.7237` |
| `OneClassSVM` | `0.6007 ± 0.0357` | `0.7623` | `0.4991` | `0.7608` |
| `IsolationForest` | `0.5839 ± 0.0370` | `0.7436` | `0.4399` | `0.7887` |

**Conclusion :** Une approche purement non supervisée sans exemples d'attaques plafonne à `0.58–0.65` d'AUC (`-24` à `-30` pts sous DIVA-X). Les datasets propres étant eux-mêmes très hétérogènes (`OpenML`, `Synthetic`, `Vision`), la frontière de normalité englobe la plupart des attaques : l'entraînement supervisé sur la MetaDB empoisonnée est donc indispensable.

---

## 4. Baseline D (DIVA v1 Clean-Accuracy Gap) & Baseline E (Référence propre 30%)

Évaluation sur `174` datasets stratifiés du split test `Seed 42` (`35 clean`, `139 poisoned` couvrant les 11 méthodes), avec split `70% suspect / 30% référence propre` pour mesurer réellement l'accuracy empirique d'un `RBF-SVM` sans fuite :

| Méthode | Prérequis propre | ROC-AUC | Acc (`@80% Clean`) |
| :--- | :--- | :---: | :---: |
| **DIVA-X (TabPFN)** | **Aucun (Clean-Agnostic)** | **`0.8625`** | **`0.6897`** |
| Baseline E : `Ref_JointMMD_Z` *(40 permutations)* | Sous-ensemble propre (30%) | `0.6689` | `0.5172` |
| Baseline E : `Ref_JointMMD_1mP` *(p-value)* | Sous-ensemble propre (30%) | `0.6566` | `0.5172` |
| Baseline E : `Ref_Wasserstein` *(non calibré)* | Sous-ensemble propre (30%) | `0.6478` | `0.4943` |
| Baseline E : `Ref_MMD^2` *(non calibré)* | Sous-ensemble propre (30%) | `0.6424` | `0.4828` |
| Baseline E : `Ref_1NN` *(non calibré)* | Sous-ensemble propre (30%) | `0.5993` | `0.3736` |
| Baseline D : `DIVA v1 (SVR Gap)` | Jeu de test propre complet | `0.4395` | `0.4023` |
| Baseline D : `DIVA v1 (Ridge Gap)` | Jeu de test propre complet | `0.3688` | `0.3103` |

### Enseignements majeurs
1. **Pourquoi DIVA v1 (`Clean-Accuracy Gap`) échoue (`AUC = 0.37–0.44`)** : sur des datasets sains, `Ridge` (`RMSE = 0.0726`, `R² = 0.787`) et `SVR` (`RMSE = 0.1057`, `R² = 0.548`) prédisent correctement l'accuracy d'un `RBF-SVM`. Mais sur un dataset empoisonné, les C-Measures elles-mêmes se dégradent (ex. `one_nn.mean`, `naive_bayes.mean`), si bien que DIVA v1 **sous-prédit** l'accuracy propre attendue (`Ridge_Pred_Clean = 0.68–0.73` vs `Emp_Acc = 0.78–0.83`), produisant un **gap négatif** (`-0.107` sur `poissvm_svm`, `-0.101` sur `feature_collision`, `-0.084` sur `random_flip_svm`) !
2. **Compromis avec la référence propre (Baseline E)** : même calibré par test de permutation intra-dataset (`Ref_JointMMD_Z`), un test à deux échantillons sur `30%` de référence est très sensible aux shifts denses sur latents (`witches_brew Z = 7.27`, `badnets Z = 3.18`, `alfa_svm Z = 2.44`), mais manque de puissance statistique sur les perturbations éparses ou en haute dimension (`random_flip_svm Z = 0.72`, `art_svm Z = 1.04`). DIVA-X surpasse ainsi même la référence propre (`0.863` vs `0.669` AUC) tout en étant *clean-agnostic*.

---

## 5. Ablation sur les groupes de C-Measures & Importance des features

Ablation évaluée avec `TabPFNClassifier` (`10` seeds `All-Train`, `3` seeds `LOAO/LOFO`, seuil `0.76`) :

| Groupe de C-Measures | Nb cols | ROC-AUC (10 seeds) | Acc (`@0.76`) | Clean Ret. | LOAO | LOFO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`All-72` (DIVA-X)** | **72** | **`0.8892`** | `0.7949` | `0.8028` | `0.6429` | `0.3802` |
| `Complexity + Landmarking` | 48 | `0.8827 ± 0.0240` | **`0.7988`** | `0.7826` | **`0.6684`** | `0.3984` |
| `Complexity + Model-Based` | 58 | `0.8827 ± 0.0221` | `0.7857` | `0.8172` | `0.6429` | `0.4111` |
| `Complexity` seul | 34 | `0.8717 ± 0.0211` | `0.7828` | `0.7769` | `0.6450` | **`0.4149`** |
| `Model-Based + Landmarking` | 38 | `0.8635 ± 0.0258` | `0.7385` | **`0.8357`** | `0.5625` | `0.4117` |
| `Landmarking` seul | 14 | `0.8277 ± 0.0286` | `0.7051` | `0.8159` | `0.5281` | `0.4042` |
| `Model-Based` seul | 24 | `0.8005 ± 0.0194` | `0.6781` | `0.8039` | `0.4895` | `0.3736` |

### Importance des features (10-seed LightGBM & RandomForest Permutation AUC)
- **Somme d'importance par famille (`LGBM_Perm_AUC` / `LGBM_Gain`)** : **`Complexity` (`0.1066` / `17 710`)** > **`Landmarking` (`0.0694` / `11 778`)** > **`Model-Based` (`0.0425` / `9 320`)**.
- **Top 10 C-Measures les plus discriminantes (`LGBM_Perm_AUC`)** :
  1. `l3.mean` (`0.0345`, `Complexity` — non-linéarité par interpolation linéaire)
  2. `nodes_per_inst` (`0.0150`, `Model-Based` — fragmentation d'arbre par instance)
  3. `linear_discr.sd` (`0.0138`, `Landmarking`)
  4. `one_nn.mean` (`0.0124`, `Landmarking` — erreurs locales 1-NN)
  5. `one_nn.sd` (`0.0116`, `Landmarking`)
  6. `naive_bayes.sd` (`0.0100`, `Landmarking`)
  7. `n1` (`0.0095`, `Complexity` — fraction de points frontière dans le MST)
  8. `var_importance.mean` (`0.0093`, `Model-Based`)
  9. `l1.mean` (`0.0079`, `Complexity`)
  10. `t4` (`0.0059`, `Complexity`)

Figures : [ablation_cmeasure_groups.png](file:///home/gabri/internship/diva-2/analysis/figures/ablation_cmeasure_groups.png) et [feature_importance_top15.png](file:///home/gabri/internship/diva-2/analysis/figures/feature_importance_top15.png)
