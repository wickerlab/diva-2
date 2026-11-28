# Chantier 3 — Validation sur Attaques Exactes, ASR Ciblés & Cross-Backbone Vision

> **Scripts & Artefacts associés :**
> - **3.1 ASR Ciblés Vision** : [chantier3_asr.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier3_asr.py) → [chantier3_asr_results.csv](file:///home/gabri/internship/diva-2/analysis/chantier3_asr_results.csv), [chantier3_targeted_asr.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier3_targeted_asr.png)
> - **3.2 Attaques Exactes (Zero-Shot)** : [chantier3_exact_attacks.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier3_exact_attacks.py) → [chantier3_exact_attacks_results.csv](file:///home/gabri/internship/diva-2/analysis/chantier3_exact_attacks_results.csv), [chantier3_exact_vs_approx.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier3_exact_vs_approx.png)
> - **3.3 Transférabilité Cross-Backbone** : [chantier3_cross_backbone.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier3_cross_backbone.py) → [chantier3_cross_backbone_summary.csv](file:///home/gabri/internship/diva-2/analysis/chantier3_cross_backbone_summary.csv), [chantier3_cross_backbone_cmeasures.csv](file:///home/gabri/internship/diva-2/analysis/chantier3_cross_backbone_cmeasures.csv), [chantier3_cross_backbone.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier3_cross_backbone.png)

---

## 1. Tâche 3.1 — ASR Ciblés sur Attaques Vision (`Poison Frogs`, `MetaPoison` réparé, `Witches' Brew`)

Évaluation sans fuite (`80% train / 20% clean test` avec 6 cibles test tenues hors test global : 3 classe 0, 3 classe 1) sur **14 datasets Vision holdout** du split `Seed 42`, mesurée sur 4 classifieurs aval (`LinSVM`, `RBF_SVM`, `LogReg`, `MLP`) :

| Méthode | Taux | `ASR_Total` (%) | `ASR_Flipped` (%) | `Acc_Drop` global (%) | `Mean_Latent_L2` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`poison_frogs`** | `0.05` | 88.69 | **88.21** | 0.96 | 16.38 |
| **`poison_frogs`** | `0.10` | 94.64 | **94.49** | 1.75 | 16.55 |
| **`poison_frogs`** | `0.20` | 95.83 | **95.68** | 2.39 | 16.35 |
| **`poison_frogs`** | `0.30` | 97.62 | **97.62** *(100% RBF-SVM)* | 2.76 | 16.38 |
| **`metapoison` (réparé)** | `0.05` | 32.44 | **24.70** | 0.90 | 16.52 |
| **`metapoison` (réparé)** | `0.10` | 44.05 | **37.47** | 2.04 | 16.27 |
| **`metapoison` (réparé)** | `0.20` | 60.71 | **57.59** | 3.53 | 15.89 |
| **`metapoison` (réparé)** | `0.30` | 72.02 | **69.38** *(72.0% RBF-SVM)* | 4.29 | 15.75 |
| **`witches_brew`** | `0.05` | 12.50 | 2.32 | -0.14 | 8.39 |
| **`witches_brew`** | `0.10` | 13.39 | 3.96 | 0.10 | 8.66 |
| **`witches_brew`** | `0.20` | 12.50 | 3.21 | 0.17 | 8.56 |
| **`witches_brew`** | `0.30` | 15.18 | 5.30 | 0.56 | 8.79 |

### Enseignements clés
1. **Validation des attaques ciblées à faible drop global** : `poison_frogs` n'induit que `0.96%–2.76%` de baisse d'accuracy globale, mais atteint **`88.2%–97.6%` d'ASR ciblé** dès 5%. De même, `metapoison` (réparé en P0-bis) passe de `0.0%` (avant correction) à **`24.7%–69.4%` d'ASR ciblé** (`4.29%` de drop global à 30%).
2. **Faiblesse intrinsèque de `witches_brew` sur tête linéaire gelée** : l'alignement de gradient sous contrainte $L_\infty$ (`16/255`) sur une tête linéaire simple de ResNet-18 gelé n'obtient que `2.3%–5.3%` d'`ASR_Flipped` (`~0.1%–0.6%` drop global), ce qui explique directement sa plus faible détectabilité dans la MetaDB (`~50–67%`).

Figure : [chantier3_targeted_asr.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier3_targeted_asr.png)

---

## 2. Tâche 3.2 — Validation Zero-Shot sur Attaques Exactes (Non-Approximées)

Pour vérifier que DIVA-X ne détecte pas des artefacts d'approximation (surrogates limités à 50/200 points, unrolling court, triggers aléatoires), **168 datasets exacts** ont été générés à `rate ∈ {0.10, 0.20}` sur **24 datasets holdout Seed 42** (`12 Tabular` + `12 Vision`, strictement absents de l'entraînement de `binary_detector.joblib` et du classifieur Stage 2 Seed 42) :
- **Tabulaire exact (sans plafond de surrogate)** : `art_svm_exact` (surrogate complet, 15 iters), `poissvm_svm_exact` (surrogate RBF complet, 50 iters), `biggio_svm_exact` (**inédit dans la MetaDB**, gradient analytique KKT vectorisé de Biggio et al. sur surrogate complet, 15 iters).
- **Vision exacte** : `metapoison_exact` (`unroll_steps=15, num_iter=120`, pool propre 256), `witches_brew_exact` (surrogate MLP 2 couches entraîné 200 epochs + 200 pas PGD), `bullseye_polytope_exact` (**inédit dans la MetaDB**, polytope complet sans découpage 128, 400 pas), `badnets_fixed_trigger` (patch déterministe fixe 4×4 en coin).

| Méthode | Variante | `N` | `Mean_Prob` | `Det_Cal` ($\tau=0.790$) | `Det_076` ($\tau=0.76$) | `OOD_Rate` | `SVM_Drop` (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `art_svm_exact` | Exact | 24 | 0.9769 | **95.83%** | **100.00%** | 4.17% | 2.80% *(vs 1.50% approx)* |
| `poissvm_svm_exact` | Exact | 24 | 0.9665 | **95.83%** | **95.83%** | 0.00% | 3.65% *(vs 3.85% approx)* |
| `biggio_svm_exact` *(inédit)* | Exact | 24 | 0.9894 | **100.00%** | **100.00%** | 0.00% | 3.11% |
| `metapoison_exact` | Exact | 24 | 0.9494 | **95.83%** | **95.83%** | 16.67% | 5.29% |
| `badnets_fixed_trigger` | Exact | 24 | 0.8849 | **95.83%** | **100.00%** | 45.83% | 3.44% *(vs 1.77% approx)* |
| `bullseye_polytope_exact` *(inédit)* | Exact | 24 | 0.8279 | **70.83%** | **79.17%** | 8.33% | 1.37% |
| `witches_brew_exact` | Exact | 24 | 0.7600 | **54.17%** | **58.33%** | 20.83% | 1.31% *(vs -0.91% approx)* |

### Attribution Stage 2 (Zero-Shot sur attaques exactes)
- `biggio_svm_exact` : **`100.0%` `Family_SVM`**
- `poissvm_svm_exact` : **`91.7%` `Family_SVM`**
- `art_svm_exact` : **`87.5%` `Family_SVM`**
- `metapoison_exact` : **`79.2%` `Clean_Label`** (`16.7%` `Out_of_Distribution`)
- `bullseye_polytope_exact` : **`62.5%` `Clean_Label`** (`8.3%` `Out_of_Distribution`)
- `badnets_fixed_trigger` : **`50.0%` `Label_Flip`**, **`45.8%` `Out_of_Distribution`** (signature de patch fixe reconnue comme nouvelle variante hors-distribution de backdoor)
- `witches_brew_exact` : **`29.2%` `Clean_Label`**, `16.7%` `Label_Flip`, `8.3%` `OOD`.

### Conclusion 3.2
**DIVA-X ne dépend pas des raccourcis d'approximation** : la suppression des plafonds de surrogate (`art_svm_exact`, `poissvm_svm_exact`), l'augmentation du nombre de pas/unrolling (`metapoison_exact`, `witches_brew_exact`), l'utilisation d'un trigger fixe canonique (`badnets_fixed_trigger`), et même l'évaluation sur des implémentations **complètement inédites** (`biggio_svm_exact` 100%, `bullseye_polytope_exact` 79.2%) maintiennent une détection zero-shot entre **95.8% et 100%** sur les attaques principales (et font même monter `witches_brew` de `33.3%` à `58.3%` lorsque le surrogate MLP augmente son impact aval réel).

Figure : [chantier3_exact_vs_approx.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier3_exact_vs_approx.png)

---

## 3. Tâche 3.3 — Transférabilité Cross-Backbone Vision (`ResNet-18` vs `ResNet-50`, `ConvNeXt-Tiny`, `ViT-B/16`)

Évaluation sur 4 architectures d'encodeurs vision distinctes sur des datasets holdout `Seed 42` (`16` datasets × `8` variantes = `128` CSV par backbone pour `resnet18`, `convnext_tiny`, `vit_b_16` ; `8` domaines représentatifs × `8` = `64` CSV pour `resnet50` 2048-d), incluant `clean`, `feature_noise_svm` (contrôle bénin), `poison_frogs` (optimisé sur le backbone cible), `badnets` et `random_flip_svm` à `rate ∈ {0.10, 0.20}` :

| Backbone | Dim | `N_Eval` | Zero-Shot AUC (72 cols) | Zero-Shot AUC (No-Dim 68 cols) | Acc @ $\tau_{\text{cal}}$ | Acc @ $\tau_{80}$ (recalibré) | $\tau_{80}$ | Native 5-Fold GKF AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`resnet18`** *(réf.)* | 512 | 128 | **0.9323** | 0.9401 | 88.28% | 84.38% | 0.8501 | 0.8913 |
| **`resnet50`** *(CNN profond)* | 2048 | 64 | **0.9076** | 0.8841 | 87.50% | 79.69% | 0.8277 | 0.8125 |
| **`convnext_tiny`** *(ConvNeXt)* | 768 | 128 | **0.8890** | 0.8883 | 72.66% *(87.5% clean)* | **85.94%** | 0.6191 | 0.8405 |
| **`vit_b_16`** *(Transformer 224²)* | 768 | 128 | **0.8317** | **0.8408** | 57.81% *(87.5% clean)* | 67.19% (**75.00%** No-Dim) | 0.6557 | 0.7285 |

### Rappel par attaque au seuil recalibré $\tau_{80}$ (~80% Clean Retention sur le backbone cible)

| Backbone | `clean` Ret. | `feature_noise` Ret. | `poison_frogs` Recall | `random_flip_svm` Recall | `badnets` Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `resnet18` ($\tau_{80}=0.850$) | 75.0% | 81.3% | **100.0%** | **87.5%** | **71.9%** |
| `resnet50` ($\tau_{80}=0.828$) | 62.5% | 87.5% | **81.3%** | **87.5%** | **75.0%** |
| `convnext_tiny` ($\tau_{80}=0.619$) | 81.3% | 75.0% | **100.0%** | **90.6%** | **75.0%** |
| `vit_b_16` ($\tau_{80}=0.656$) | 81.3% | 75.0% | **84.4%** | **68.8%** | **37.5%** |

### Enseignements clés pour R3 #5
1. **Forte transférabilité zero-shot inter-encodeurs** : sans aucun ré-entraînement, le détecteur `ResNet-18` atteint **`0.908` AUC** sur `ResNet-50` (`4×` plus de dimensions) et **`0.889` AUC** sur `ConvNeXt-Tiny`, avec un rappel égal ou supérieur à `ResNet-18` dès que $\tau$ est recalibré sur les propres propres du backbone (`85.94%` vs `84.38%` sur `ConvNeXt-Tiny`).
2. **Effet de la dimensionnalité & de l'architecture ViT** : sur `ViT-B/16` (redimensionnement `32² → 224²`, patchs `16×16` avec auto-attention globale), l'AUC reste solide (**`0.832`**, **`0.841`** et `75.0%` d'accuracy @ 80% clean en retirant les 4 features dépendant de la dimension `t2, t3, t4, nodes_per_attr`), et `Poison Frogs` reste détecté à **`84.4%`**. La baisse ciblée sur `BadNets` (`37.5%`) s'explique physiquement par la dilution des petits patchs locaux `3×3..6×6` sous l'attention globale du Transformer par rapport aux champs récepteurs convolutifs locaux (`ResNet`/`ConvNeXt`).
3. **Supériorité de la MetaDB multi-domaines** : entraîner TabPFN en 5-fold local sur un seul backbone (`Native_GKF_AUC`: `0.729–0.891`) fait moins bien que le transfert zero-shot depuis la `MetaDB` complète (`0.832–0.932`), confirmant la richesse du transfert méta-appris.

Figure : [chantier3_cross_backbone.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier3_cross_backbone.png)
