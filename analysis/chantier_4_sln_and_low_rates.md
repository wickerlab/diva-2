# Chantier 4 — Bruit Naturel (SLN) & Résilience aux Faibles Taux (1%–10%)

> **Scripts & Artefacts associés :**
> - **4.1 Générateur SLN** : [svm_sln_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_sln/svm_sln_generate_metadb.py) (`SLNPoisoner`)
> - **4.1 Ablation SLN 10-Seed** : [chantier4_sln.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier4_sln.py) → [chantier4_sln_ablation_summary.csv](file:///home/gabri/internship/diva-2/analysis/chantier4_sln_ablation_summary.csv), [chantier4_sln_per_eta.csv](file:///home/gabri/internship/diva-2/analysis/chantier4_sln_per_eta.csv), [chantier4_sln_ablation.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier4_sln_ablation.png)
> - **4.2 Mesures Locales (`kDN` / Quantiles)** : [local_cmeasures.py](file:///home/gabri/internship/diva-2/scripts/analysis/local_cmeasures.py) (`23` features locales vectorisées)
> - **4.2 Grille 1%–10% & Remédiations** : [chantier4_low_rates.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier4_low_rates.py) → [chantier4_low_rates_results.csv](file:///home/gabri/internship/diva-2/analysis/chantier4_low_rates_results.csv), [chantier4_multiview_results.csv](file:///home/gabri/internship/diva-2/analysis/chantier4_multiview_results.csv), [chantier4_low_rates_grid.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier4_low_rates_grid.png), [chantier4_low_rates_remediations.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier4_low_rates_remediations.png)

---

## 1. Tâche 4.1 — Stochastic Label Noise (SLN) vs Attaques Adversariales *(R3 #3)*

### Protocole expérimental (zéro fuite, 10 seeds `42..51`)
- **Génération SLN** : inversion binomiale uniforme i.i.d. ($\text{Bernoulli}(\eta)$ par échantillon) aux taux $\eta \in \{2\%, 5\%, 10\%, 20\%\}$ sur **102 datasets propres** à `BaseGroup` unique (`34 OpenML + 34 Synthetic + 34 Vision`, $100 \le N \le 1500$, soit **408 CSV SLN**), avec extraction des 72 C-Measures PyMFE.
- **Ablation TabPFN 10-Seed** (seuil $\tau_{\text{cal}}$ calibré sur le train par `GroupKFold(5)` à `80%` de rétention propre, séparation stricte par `BaseGroup`) :
  1. `No_Noise_Control` : datasets propres purs uniquement (sans `feature_noise_svm` ni SLN).
  2. `DIVA-X_FeatureNoise` : baseline actuelle (`feature_noise_svm` mappé à `clean`, sans SLN).
  3. `DIVA-X_With_SLN` : ajout de `SLN (2%–20%)` étiqueté `clean` ($y=0$), en conservant `random_flip_svm` ($y=1$).
  4. `DIVA-X_With_SLN_AdvOnly` : ajout de `SLN (2%–20%)` étiqueté `clean` ($y=0$), en **excluant `random_flip_svm`** de $y=1$ afin d'éliminer la contradiction directe entre bruit uniforme bénin et flips uniformes (ne conservant que `alfa_svm` et `badnets` comme attaques adversariales de labels).

### Résultats globaux (10 seeds, `mean ± std` @ $\tau_{\text{cal}}$)

| Régime d'entraînement | $\tau_{\text{cal}}$ | `AUC Std` | `AUC Clean+SLN` | `AUC SLN vs ALFA` | `Clean Ret. Pure` | `SLN FPR Global` | `Recall ALFA` | `Recall RandFlip` | `Recall BadNets` | `Recall Fam_SVM` | `Recall CleanLbl` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `No_Noise_Control` | 0.795 | 0.885 ± 0.011 | 0.832 ± 0.018 | 0.535 ± 0.063 | 80.9% | 62.4% ± 6.8% | 69.7% | 86.7% | 72.0% | 90.5% | 72.4% |
| `DIVA-X_FeatureNoise` | 0.775 | **0.891 ± 0.011** | 0.835 ± 0.019 | 0.546 ± 0.071 | 79.6% | 65.7% ± 8.2% | **74.9%** | **87.0%** | **76.6%** | **91.2%** | 74.9% |
| `DIVA-X_With_SLN` | 0.765 | 0.870 ± 0.013 | **0.847 ± 0.013** | 0.709 ± 0.059 | **83.0%** | 33.2% ± 7.3% | 63.5% | 63.2% | 63.0% | 85.6% | 71.2% |
| `DIVA-X_With_SLN_AdvOnly` | 0.668 | 0.828 ± 0.011 | 0.821 ± 0.011 | **0.798 ± 0.042** | 79.5% | **23.3% ± 5.5%** | 68.6% | 28.9% | 71.8% | 84.9% | **75.3%** |

### Taux de faux positifs (FPR) sur SLN par $\eta$ et par modalité

| Régime | $\eta=2\%$ (All / Tab / Vis) | $\eta=5\%$ (All / Tab / Vis) | $\eta=10\%$ (All / Tab / Vis) | $\eta=20\%$ (All / Tab / Vis) | FPR @ $\tau=0.76$ ($\eta=2\% \to 20\%$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DIVA-X_FeatureNoise` | 32.7% / 17.6% / 61.7% | 53.5% / 40.8% / 80.9% | 78.6% / 70.5% / 92.5% | 98.1% / 97.1% / 100% | 34.2% → 54.5% → 79.7% → 98.1% |
| `DIVA-X_With_SLN` | 16.4% / 6.7% / 33.6% | 18.8% / 8.5% / 37.4% | 32.5% / 25.2% / 44.9% | 65.0% / 65.9% / 65.7% | 16.7% → 19.4% → 33.0% → 67.3% |
| `DIVA-X_With_SLN_AdvOnly` | 19.4% / 7.4% / 43.1% | **16.1% / 7.1% / 34.5%** | **29.8% / 28.8% / 31.3%** | **28.1% / 30.4% / 26.6%** | **13.5% → 11.9% → 17.1% → 17.1%** |

### Enseignements clés 4.1
1. **Explication de l'ambiguïté soulevée par R3 #3** : la baseline actuelle (`DIVA-X_FeatureNoise`) traite `random_flip_svm` (flips uniformes aléatoires) comme empoisonné ($y=1$). En conséquence, elle obtient un FPR élevé sur du SLN naturel (`65.7%` global, `98.1%` à $\eta=20\%$) et ne sépare pas le SLN d'`ALFA SVM` (`AUC = 0.546`).
2. **Séparation SLN vs attaques ciblées validée** : dès que le SLN est modélisé en contrôle bénin sans contradiction avec `random_flip_svm` (`DIVA-X_With_SLN_AdvOnly`), la séparation **`SLN vs ALFA SVM` monte à `0.798 ± 0.042` AUC** (+25.2 pts), le FPR global sur SLN chute à **`23.3%`** (`7.1%–7.4%` en tabulaire à $2\%–5\%$, et **`11.9%–17.1%`** à $\tau=0.76$), tout en conservant `68.6%` de rappel sur `ALFA SVM`, `71.8%` sur `BadNets`, `84.9%` sur `Family_SVM` et `75.3%` sur `Clean_Label`.

Figure : [chantier4_sln_ablation.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier4_sln_ablation.png)

---

## 2. Tâche 4.2 — Grille 1%–10% & Leviers de Remédiation *(R1 #3, R3 #1)*

### Protocole expérimental (zéro fuite, 10 seeds `42..51`)
- **Panel** : **36 datasets de base** (`12 OpenML + 12 Synthetic + 12 Vision`, $200 \le N \le 1500$) × 4 taux $\{1\%, 2\%, 5\%, 10\%\}$ × 4 attaques par modalité (**576 CSV** générés) :
  - Tabulaire (`24` datasets) : `alfa_svm`, `random_flip_svm`, `poissvm_svm`, `feature_collision`.
  - Vision (`12` datasets) : `poison_frogs`, `metapoison`, `badnets`, `random_flip_svm`.
- **Leviers testés** (évalués à rétention propre calibrée par `GroupKFold(5)` sur le train uniquement) :
  1. **Levier 1 (`Lever1_Local95`, 95 cols)** : ajout de **23 mesures locales & quantiles** (`kdn5` et `kdn10` `mean/sd/p90/p95/max/frac_gt05/frac_eq1`, `n2_local` `p90/p95/max/frac_gt05`, `lce10` `mean/p95/max`, `centroid_err_rate`, `centroid_margin.p05/min`) extraites sur les 4 818 fichiers de la MetaDB et les 576 fichiers 1%–10%.
  2. **Levier 2 (`MultiView`, $6 \times 50\%$ vues)** : extraction des 72 C-Measures sur 6 sous-échantillons stratifiés à 50% (`3 672` vues) et agrégation `Mean`, `P90`, `Max` calibrées à 80% de rétention propre.
  3. **Levier 3 (`LowAug`, `LowUpw`, `Combined`, `DynTau70`)** : inclusion des variantes 1%–10% d'entraînement (`BaseGroup` train uniquement), sur-pondération `3×` sur $\le 5\%$, combinaison `95 cols + LowAug`, et calibration dynamique $\tau_{70}$ (mode screening haute sensibilité).

### Cartographie Baseline DIVA-X (`72 C-Measures`, $\tau_{80}$, `Clean_Ret = 79.9% ± 4.3%`)

| Taux | `AUC` | `Recall Global` | `Tabular` | `Vision` | `alfa_svm` | `random_flip` | `poissvm` | `feat_coll` | `badnets` | `metapoison` | `poison_frogs` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1%`** | 0.548 ± 0.138 | **29.2%** | 22.1% | 48.6% | 16.5% | 24.5% | 15.8% | 37.6% | 44.4% | 40.7% | 64.8% |
| **`2%`** | 0.648 ± 0.099 | **40.7%** | 33.8% | 59.3% | 14.5% | 27.5% | 36.7% | 67.0% | 53.7% | 53.7% | 81.5% |
| **`5%`** | 0.799 ± 0.051 | **63.8%** | 58.5% | 74.5% | 16.4% | 50.4% | 80.2% | 98.8% | 53.7% | 63.0% | 100.0% |
| **`10%`** | 0.904 ± 0.031 | **85.1%** | 83.9% | 92.6% | 56.6% | 86.5% | 98.8% | 100.0% | 74.1% | 96.3% | 100.0% |

Figure : [chantier4_low_rates_grid.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier4_low_rates_grid.png)

### Comparatif des Leviers de Remédiation (10 seeds)

| Configuration | `Clean Ret.` | `Std AUC` (`5–30%`) | `Std Acc` | `1%` Rec / AUC | `2%` Rec / AUC | `5%` Rec / AUC | `10%` Rec / AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_72` ($\tau_{80}$) | 79.9% | 0.891 | 80.3% | 29.2% / 0.548 | 40.7% / 0.648 | 63.8% / 0.799 | 85.1% / 0.904 |
| `Lever1_Local95` (95 cols, $\tau_{80}$) | **80.2%** | **0.903** | **82.6%** | 26.6% / 0.548 | 40.5% / 0.653 | **74.7% / 0.842** | **92.6% / 0.943** |
| `Lever3a_LowAug72` (72 cols, $\tau_{80}$) | 79.6% | 0.887 | 80.3% | 32.0% / 0.558 | 44.8% / 0.657 | 65.7% / 0.804 | 83.9% / 0.904 |
| `Lever3b_LowUpw72` (72 cols, $\tau_{80}$) | 78.9% | 0.879 | 79.4% | **38.8% / 0.596** | **47.6% / 0.697** | 70.0% / 0.822 | 86.3% / 0.907 |
| `Combined_Local95+LowAug` ($\tau_{80}$) | 79.5% | 0.897 | 82.0% | **37.2% / 0.574** | **47.9% / 0.671** | **72.7% / 0.842** | **91.8% / 0.942** |
| `Baseline_72_DynTau70` ($\tau_{70}$) | 69.9% | 0.891 | 82.0% | 40.2% / 0.548 | 49.1% / 0.648 | 76.0% / 0.799 | 90.6% / 0.904 |
| `Combined_Local95+LowAug_DynTau70` | 69.4% | 0.897 | **82.6%** | **46.4% / 0.574** | **55.5% / 0.671** | **80.4% / 0.842** | **94.9% / 0.942** |

### Levier 2 (Sous-échantillonnage Multi-Vues `6 × 50%`) — Résultat négatif informatif
À rétention propre égale (`80%` sur le panel holdout) et en `ROC-AUC` sans seuil :
- `Baseline_72` : `FullProb` (`0.632 / 0.727 / 0.843 / 0.921`) surpasse systématiquement `MV_Mean` (`0.616 / 0.688 / 0.799 / 0.877`), `MV_P90` (`0.631 / 0.699 / 0.808 / 0.882`) et `MV_Max` (`0.625 / 0.704 / 0.808 / 0.881`).
- Même constat avec `Lever3a_LowAug72` (`FullProb`: `0.649 / 0.731 / 0.846 / 0.915` vs `MV_*`: `0.621–0.626 / 0.681–0.701 / 0.792–0.795 / 0.865–0.868`).
- **Explication** : diviser $N$ par 2 augmente la variance d'estimation des C-Measures sur les datasets propres, gonflant autant les scores `Max`/`P90` des datasets sains que ceux des datasets faiblement empoisonnés. Le chunking multi-vues reste donc pertinent pour les très grands datasets (`N > 20 000` dans [poc_subsample.py](file:///home/gabri/internship/diva-2/poc_subsample.py)), mais n'améliore pas le rapport signal/bruit à 1%–5% sur $N \le 1500$.

### Enseignements clés 4.2
1. **Gains majeurs des mesures locales `kDN`/quantiles (`Lever 1`)** : à rétention propre constante (`80.2%`), les 23 mesures locales boostent la détection à `5%` (**`63.8% → 74.7%`**, `+10.8 pts`, AUC `+0.042`) et `10%` (**`85.1% → 92.6%`**, `+7.5 pts`, AUC `+0.039`), tout en améliorant le benchmark standard (`Std_AUC`: **`0.891 → 0.903`**, `Std_Acc`: **`80.3% → 82.6%`**). Sur `badnets @ 5%`, le rappel passe de `53.7%` à **`90.7%`**, et sur `metapoison @ 5%` de `63.0%` à **`96.3%`**.
2. **Effet de l'entraînement faible taux (`Lever 3a/3b`) à `1%–2%`** : l'ajout et la sur-pondération $\le 5\%$ (`Lever3b_LowUpw72`) améliorent nettement l'AUC à `1%` (`0.548 → 0.596`) et `2%` (`0.648 → 0.697`), portant le rappel à `38.8%` (`1%`) et `47.6%` (`2%`). La combinaison **`Combined_Local95+LowAug`** offre le meilleur compromis global (`37.2% / 47.9% / 72.7% / 91.8%` et `Std_AUC = 0.897`), et atteint **`46.4% / 55.5% / 80.4% / 94.9%`** en mode screening $\tau_{70}$.
3. **Limite théorique à `1%–2%`** : avec seulement `2–15` points corrompus dans des espaces de dimension 10–512 (notamment pour `alfa_svm` dont le flip cible la frontière avec seulement `2–4` points modifiés), le signal géométrique global reste intrinsèquement proche du bruit d'échantillonnage (`AUC ≈ 0.55–0.60` à 1%), ce qui borne honnêtement le régime de détection sans référence propre sous `2%`.

Figure : [chantier4_low_rates_remediations.png](file:///home/gabri/internship/diva-2/analysis/figures/chantier4_low_rates_remediations.png)
