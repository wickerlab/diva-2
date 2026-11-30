# TODO — Plan d'action complet pour la révision de DIVA-X / DIVA-2

Ce document synthétise l'ensemble des actions techniques, expérimentales et rédactionnelles à mener suite aux retours des 3 reviewers (ICDM'26 : R1 `-6`, R2 `+3`, R3 `-4`) et à l'audit complet du code source par rapport au manuscrit [diva_2026__Copy_ (2).pdf](file:///home/gabriel/Polytechnique/3A/internship/diva_2026__Copy_%20(2).pdf).

> **Rappel workflow (`AGENTS.md`)** : Travailler sur la branche `better_pipeline`, implémenter d'abord dans le code source (`scripts/`, notebooks, scripts d'évaluation dédiés) avec des commits atomiques, puis régénérer les résultats et figures avant de mettre à jour le manuscrit et la documentation.

---

## P0 — Bugs critiques (Code) à corriger avant de relancer les benchmarks

Ces points affectent directement la validité du code expérimental et doivent être corrigés **avant** de relancer les benchmarks :

- [x] **Corriger la stratégie de remplacement dans `feature_collision`** ([svm_featurecollision.py](file:///home/gabriel/Polytechnique/3A/internship/diva-2/scripts/poisoner/svm_feature_collision/svm_featurecollision.py#L85-L88))
  - *Constat* : `X_final = np.vstack([X, malicious_x])` **ajoute** les points empoisonnés au lieu de remplacer `n_poison` points propres, augmentant la taille $N$ du dataset contrairement à la stratégie de remplacement stricte ($N$ constant). Cela fausse potentiellement la détection (notamment le `0.99` / `0.89` LOFO).
  - *Action* : Remplacer par un tirage sans remise + suppression des points remplacés (comme dans `art_svm` et `poissvm_svm`), régénérer les CSV `feature_collision` et resynchroniser `meta_db_universal.csv`.
- [x] **Corriger les bugs de `poc_subsample.py`** ([poc_subsample.py](file:///home/gabriel/Polytechnique/3A/internship/diva-2/poc_subsample.py#L37-L145))
  - *Constats* :
    1. `feature_noise_svm` est inclus dans `VALID_METHODS` et évalué avec `true_label = 1` (poisoned) au lieu de `0` (clean).
    2. Le script applique 4 attaques aléatoires à taux aléatoires (`0.05..0.30`) et agrège par **vote majoritaire** (`np.mean(chunk_predictions) > 0.50`), alors que le protocole cible repose sur **20% sur PoisSVM et Random Label Flip** agrégé par **moyenne des probabilités**.
    3. `data/temp/evaluation_results.csv` ne contient actuellement que l'en-tête.
  - *Action* : Exclure `feature_noise_svm` des attaques (ou le tester avec `true_label = 0`), aligner la méthode d'agrégation (probabilité moyenne vs vote majoritaire, comparer les deux en ablation), exécuter le script et sauvegarder les résultats complets.
- [x] **Vérifier le décompte exact des C-Measures (`72`) dans le code**
  - *Constat* : [meta_db_universal.csv](file:///home/gabriel/Polytechnique/3A/internship/diva-2/meta_db_universal.csv) contient exactement **72** colonnes de features (`77` colonnes dont `5` métadonnées).
  - *Action* : Vérifier la liste exacte des features extraites par `pymfe==0.4.3` dans `scripts/cmeasures.py` par rapport aux colonnes du CSV.
- [x] **Corriger l'alignement statistique Seed 42 vs 10-Seed dans `detector.ipynb`**
  - *Constat* : Les figures `accuracy_all_train_per_method.png`, `standalone_roc_curve.png`, `accuracy_all_train_by_rate_avg.png` et `accuracy_vs_threshold_steps.png` n'utilisent que `all_test_preds[0]` (`Seed 42`), au lieu de la moyenne ± écart-type sur les 10 seeds de `results/detector_checkpoint.pkl`.
  - *Action* : Calculer et tracer systématiquement les courbes ROC, taux par contamination, seuils et accuracies par méthode en **moyenne ± écart-type sur les 10 seeds** dans `detector.ipynb`, puis relancer les checkpoints (`detector_checkpoint.pkl`, `multiclass_checkpoint.pkl`) après correction de `feature_collision`.

---

## P0-bis — Aberrations & fuites critiques détectées lors de l'audit (Chantiers 1–2)

> Ces défauts majeurs ont été mis en évidence lors des Chantiers 1–2 (voir [analysis/chantier_1_diagnostic.md](file:///home/gabri/internship/diva-2/analysis/chantier_1_diagnostic.md) et [analysis/chantier_2_baselines.md](file:///home/gabri/internship/diva-2/analysis/chantier_2_baselines.md)). Ils doivent être résolus avant toute ré-exécution finale des benchmarks et soumission du papier.

### Fuites de données & protocole (Critique)
- [x] **Corriger la fuite massive de `extract_base_dataset_name` (`38.69% ± 5.96%` du test fuité sur 10 seeds)**
  - *Fichiers concernés* : [detector.ipynb](file:///home/gabri/internship/diva-2/detector.ipynb#L150-L155), [multiclass.ipynb](file:///home/gabri/internship/diva-2/multiclass.ipynb#L113-L118), [scripts/benchmark_utils.py](file:///home/gabri/internship/diva-2/scripts/benchmark_utils.py#L69-L73), [scripts/analysis/chantier1_diagnostic.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier1_diagnostic.py#L61-L65).
  - *Constat* : `extract_base_dataset_name` ne coupe que sur `_vs_` (Vision `hf_*`). Sur les datasets tabulaires (`OpenML` + `Synthetic`), `random_flip_svm` et `feature_noise_svm` conservent les suffixes `_randomlabelflip_svm` et `_featurenoiseinjection_svm` dans `Data` de [meta_db_universal.csv](file:///home/gabri/internship/diva-2/meta_db_universal.csv) (`feature_noise_svm` : seulement `61/298` groupes partagés avec `clean` ; `random_flip_svm` : `57/342`). En `GroupShuffleSplit`, `59/96` contrôles `feature_noise_svm` et `62/100` `random_flip_svm` (Seed 42) fuient entre train et test.
  - *Action* : Normaliser `extract_base_dataset_name` en retirant d'abord les suffixes `_randomlabelflip_svm`, `_featurenoiseinjection_svm` et `_clean` avant de couper `_vs_`, puis vérifier l'invariant `overlap_with_clean_BG == total_BG` pour toutes les méthodes (`0` fuite sur les 10 seeds + assertion ajoutée dans `prepare_benchmark_data`).
- [x] **Corriger la fuite Zero-Day dans Stage 1 de `multiclass.ipynb` (+ passer à 10 seeds)**
  - *Fichier concerné* : [multiclass.ipynb](file:///home/gabri/internship/diva-2/multiclass.ipynb#L251) et [multiclass.ipynb#L476](file:///home/gabri/internship/diva-2/multiclass.ipynb#L476).
  - *Constat* : Dans la boucle *Zero-Day Generalization & OOD* (`holdout in poisoners`), `clf_multi` (Stage 2) exclut bien `holdout`, mais Stage 1 utilise [binary_detector.joblib](file:///home/gabri/internship/diva-2/data/binary_detector.joblib) entraîné sur **toutes** les données (y compris `holdout`, sauvegardé à `holdout == "None"` dans [detector.ipynb](file:///home/gabri/internship/diva-2/detector.ipynb#L498-L501)). De plus, l'évaluation multiclasse n'utilise que `seed = 42`.
  - *Action* : Utiliser le détecteur binaire LOAO correspondant à `holdout` (entraîné sans `holdout`, via `get_stage1_probs` sur `results/detector_checkpoint.pkl` ou fallback `TabPFNClassifier` sans `holdout`) pour la porte Stage 1 de chaque itération Zero-Day, et étendre l'évaluation multiclasse sur les 10 seeds (`42..51`).
- [x] **Calibrer les seuils (`0.76` et `0.60`) via une boucle de validation imbriquée (sans fuite sur `test_df`)**
  - *Fichiers concernés* : [detector.ipynb](file:///home/gabri/internship/diva-2/detector.ipynb#L473), [multiclass.ipynb](file:///home/gabri/internship/diva-2/multiclass.ipynb#L181-L182).
  - *Action* : Calibrer $\tau_{\text{bin}}$ (`0.8003 ± 0.0083`, cible `80%` Clean Retention sur validation interne) et $\tau_{\text{OOD}}$ (`~0.62–0.64`, cible `85%` Known-Family Retention sur validation interne) par `GroupKFold(5)` sur `train_df_full` à chaque seed sans toucher `test_df`.

### Qualité des attaques, taxonomie & caches corrompus
- [x] **Réparer `MetaPoison` dégénéré (`148/249 = 59.4%` identiques au `clean`)**
  - *Fichiers concernés* : [scripts/poisoner/metapoison/utils/bilevel_optimization.py](file:///home/gabri/internship/diva-2/scripts/poisoner/metapoison/utils/bilevel_optimization.py), [scripts/poisoner/metapoison/metapoison_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/metapoison/metapoison_generate_metadb.py).
  - *Constat* : La pénalité `0.1 * torch.norm(delta)` avec unrolling à 1 pas sans classe opposée provoquait un underflow à `0.0000` de l'`outer_loss` (`148/249` identiques au `clean`, `0.00%` drop aval).
  - *Action réalisée* : Remplacé par un unrolling multi-pas (`5` pas) sur latents L2-normalisés avec pool de référence propre des deux classes, borne $L_\infty$ (`eps=0.28`) et graine MD5 déterministe. Régénéré les `249` CSV (`0/249` identiques au `clean`, drop réel `6.58%` LinSVM / `4.08%` RBF-SVM) et resynchronisé `meta_db_universal.csv`.
- [x] **Reconstruire ou déprécier `data/acc_drop_cache.json` (corrompu/obsolète)**
  - *Fichiers concernés* : [data/acc_drop_cache.json](file:///home/gabri/internship/diva-2/data/acc_drop_cache.json), [scripts/rebuild_acc_drop_cache.py](file:///home/gabri/internship/diva-2/scripts/rebuild_acc_drop_cache.py), [results/acc_drop_full.csv](file:///home/gabri/internship/diva-2/results/acc_drop_full.csv).
  - *Action réalisée* : Reconstruit proprement les `4 818` entrées sur split strict `train/clean_test` (LinSVM + RBF-SVM) via `scripts/rebuild_acc_drop_cache.py` (`MetaPoison` `6.58%/4.08%`, `PoisonFrogs` `7.61%/4.82%`, `Feature Collision` `1.90%/5.27%`, `feature_noise_svm` `0.23%/0.17%`).
- [x] **Résoudre l'incohérence taxonomique de `BadNets` et le biais Modalité ↔ Famille**
  - *Fichiers concernés* : [scripts/benchmark_utils.py](file:///home/gabri/internship/diva-2/scripts/benchmark_utils.py), [detector.ipynb](file:///home/gabri/internship/diva-2/detector.ipynb), [multiclass.ipynb](file:///home/gabri/internship/diva-2/multiclass.ipynb), [scripts/analysis/chantier1_diagnostic.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier1_diagnostic.py), [AGENTS.md](file:///home/gabri/internship/diva-2/AGENTS.md).
  - *Action réalisée* : Reclassé `badnets` (dirty-label backdoor) en `Label_Flip`, rendant `Clean_Label` strictement sans flip de label (`0.00%`), centralisé `FAMILY_MAPPING` comme source unique dans `scripts/benchmark_utils.py`, et documenté explicitement `MODALITY_SCOPE` (périmètre modal de chaque macro-famille).
- [x] **Corriger le taux divisé par 2 dans `poison_frogs` et le bug `torch.cat` dans `bullseye_polytope`**
  - *Fichiers concernés* : [scripts/poisoner/poison_frogs/poison_frogs_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/poison_frogs/poison_frogs_generate_metadb.py#L46), [scripts/poisoner/poison_frogs/utils/feature_collision.py](file:///home/gabri/internship/diva-2/scripts/poisoner/poison_frogs/utils/feature_collision.py), [scripts/poisoner/bullseye_polytope/bullseye_polytope_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/bullseye_polytope/bullseye_polytope_generate_metadb.py#L77-L80), [scripts/poisoner/bullseye_polytope/utils/polytope_optimization.py](file:///home/gabri/internship/diva-2/scripts/poisoner/bullseye_polytope/utils/polytope_optimization.py), [scripts/poisoner/svm_art/svm_art_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_art/svm_art_generate_metadb.py).
  - *Action réalisée* : Supprimé `/2` dans `poison_frogs`, supprimé les 225 anciens CSV à demi-taux obsolètes et régénéré les `230` CSV `poison_frogs` à taux plein + resync MetaDB ; remplacé `torch.cat` par un remplacement strict ($N$ constant) et corrigé `.flatten(1)` dans `bullseye_polytope` ; ajouté graine MD5 et paramètres `surrogate_limit`/`max_iter` configurables dans `svm_art`.
- [x] **Re-générer tous les checkpoints après correction des fuites (`P0-bis`)**
  - *Fichiers concernés* : [results/detector_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/detector_checkpoint.pkl), [results/multiclass_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/multiclass_checkpoint.pkl), [results/baselines_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/baselines_checkpoint.pkl).
  - *Action réalisée* : Ré-exécuté sur 10 seeds (`DIVA_RETRAIN=1`): Stage 1 ROC-AUC `0.8910 ± 0.0101`, Acc `80.27% ± 1.22%`, Clean Retention `79.74% ± 4.32%` ($\tau_{\text{bin}} = 0.7732 \pm 0.0130$), `MetaPoison` `87.69%`, `PoisonFrogs` `98.39%`.

---

## P1 — Nouvelles expériences indispensables (Critiques majeures R1, R2, R3)

> **Organisation en Chantiers** : Les travaux de P1 sont structurés en 4 chantiers alignés avec [analysis/README.md](file:///home/gabri/internship/diva-2/analysis/README.md).  
> **Tous les chantiers de P1 (Chantiers 1, 2, 3 et 4) sont désormais terminés.**

### Synthèse des temps d'exécution estimés (P1 restante, une fois le code prêt)

| Chantier | Tâches incluses | Charge GPU / CPU | Nombre de datasets / runs | Temps d'exécution estimé |
| :--- | :--- | :--- | :--- | :--- |
| **Chantier 4**<br>Bruit naturel (SLN) & Faibles taux (1%–5%) | 4.1 Stochastic Label Noise (SLN) + ablation<br>4.2 Grille 1%–5% + remédiations (topologie / seuils) | CPU multi-processus (PyMFE) + GPU/CPU (TabPFN 10 seeds) | ~400 CSV SLN + ~300 CSV faibles taux + 2 ablations 10 seeds TabPFN | **~1h30 à 2h05** |
| **Total P1 restante** | **Chantier 4 complet** | **Hybride GPU / CPU multi-threads** | **~700 datasets / variantes générées + benchmarks** | **~1h30 à 2h05** |

---

### [Terminé] Chantiers 1 & 2 — Baselines, Diagnostic & Ablations (R1, R2, R3)

- [x] **Chantier 1 — Diagnostic des échecs, efficacité réelle des attaques & ASR préliminaire** *(R1 #3, R2 #2, R3 #1, R3 #4)*
  - Documenté dans [analysis/chantier_1_diagnostic.md](file:///home/gabri/internship/diva-2/analysis/chantier_1_diagnostic.md) et scripts associés.
  - Décomposition du drop à `5%` (`alfa_svm`, `random_flip_svm`, attaques vision faibles).
  - Diagnostic géométrique de l'échec `ALFA SVM` (`L2 = 4.64` tabulaire vs `leaves_homo`), `Feature Collision` (isomorphe à `Family_SVM`) et LOFO Vision (îlots disjoints).
  - Audit d'efficacité et ASR : `BadNets` (`43%–72%` ASR), `Feature Collision` (`44%–95%` ASR).
- [x] **Chantier 2 — Benchmarks de Baselines (A–E) & Ablation des 72 C-Measures** *(R1 #2, R2 #1, R3 #2)*
  - Documenté dans [analysis/chantier_2_baselines.md](file:///home/gabri/internship/diva-2/analysis/chantier_2_baselines.md) et [scripts/eval_baselines.py](file:///home/gabri/internship/diva-2/scripts/eval_baselines.py).
  - Baseline A (Stats simples + TabPFN) : `0.780` AUC vs `0.889` DIVA-X (+10.9 pts).
  - Baseline B (Classifieurs alternatifs) : TabPFN bat `HistGB` (`0.867`), `LightGBM` (`0.865`), `RF` (`0.862`), `MLP` (`0.840`), `LogReg` (`0.793`).
  - Baseline C (One-Class non supervisé) : plafonne à `0.584–0.646` AUC.
  - Baseline D (Ancien DIVA v1 Gap) : `0.369–0.440` AUC (échec du gap négatif).
  - Baseline E (Référence propre 30% `JointMMD_Z`) : `0.669` AUC vs `0.863` DIVA-X.
  - Ablation groupes C-Measures : `Complexity` (`0.872`) > `Landmarking` (`0.828`) > `Model-Based` (`0.801`) ; `All-72` optimal (`0.889`).

---

### [Terminé] Chantier 3 — Attaques exactes (non-approximées), ASR complémentaires & Cross-Backbone Vision *(R2 #2, R3 #1, R3 #5)*

Documenté dans [analysis/chantier_3_exact_and_backbone.md](file:///home/gabri/internship/diva-2/analysis/chantier_3_exact_and_backbone.md).

- [x] **3.1. ASR complémentaires & validation d'efficacité sur split propre** *(R2 #2, R3 #1)*
  - Réalisé dans [scripts/analysis/chantier3_asr.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier3_asr.py) sur 14 datasets Vision holdout (`Seed 42`) : `poison_frogs` **`88.2%–97.6%` `ASR_Flipped`** (`100%` RBF-SVM à 30%), `metapoison` réparé **`24.7%–69.4%`** (vs `0.0%` avant P0-bis), `witches_brew` `2.3%–5.3%` sur tête linéaire gelée.
- [x] **3.2. Validation sur attaques exactes non-approximées (Évaluation Zero-Shot)** *(R2 #2, R3 #1)*
  - Réalisé dans [scripts/analysis/chantier3_exact_attacks.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier3_exact_attacks.py) sur 168 datasets exacts (`24` holdout Seed 42) : `art_svm_exact` (`95.8%–100%`), `poissvm_svm_exact` (`95.8%`), `biggio_svm_exact` inédit (`100.0%`, `100% Family_SVM`), `metapoison_exact` (`95.8%`), `badnets_fixed_trigger` (`95.8%–100%`), `bullseye_polytope_exact` inédit (`70.8%–79.2%`), `witches_brew_exact` (`54.2%–58.3%`).
- [x] **3.3. Transférabilité cross-backbone Vision (Effet du choix d'encodeur)** *(R3 #5)*
  - Réalisé dans [scripts/analysis/chantier3_cross_backbone.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier3_cross_backbone.py) (`ResNet-18`, `ResNet-50`, `ConvNeXt-Tiny`, `ViT-B/16`) : transfert zero-shot AUC **`0.908`** (`ResNet-50`), **`0.889`** (`ConvNeXt-Tiny`, `85.9%` Acc recalibrée) et **`0.832`** (`ViT-B/16`, `0.841` AUC / `75.0%` Acc sans `t2/t3/t4/nodes_per_attr`).

---

### [Terminé] Chantier 4 — Bruit naturel (SLN vs Feature Noise) & Résilience aux faibles taux (1%–5%) *(R1 #3, R3 #1, R3 #3)*

Documenté dans [analysis/chantier_4_sln_and_low_rates.md](file:///home/gabri/internship/diva-2/analysis/chantier_4_sln_and_low_rates.md).

- [x] **4.1. Traitement rigoureux du bruit naturel : Stochastic Label Noise (SLN)** *(R3 #3)*
  - Implémenté dans [svm_sln_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_sln/svm_sln_generate_metadb.py) (`SLNPoisoner` binomial i.i.d.) et [chantier4_sln.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier4_sln.py) (`408` CSV SLN à $\eta \in \{2\%, 5\%, 10\%, 20\%\}$ sur `102` datasets à `BaseGroup` unique).
  - Ablation TabPFN 10 seeds (`4` régimes) : la baseline `DIVA-X_FeatureNoise` subit `65.7% ± 8.2%` FPR sur SLN (`AUC SLN vs ALFA = 0.546`) car `random_flip_svm` est labellisé `Is_Poisoned=1` ; l'ajout de SLN en contrôle bénin réduit le FPR à `33.2%` (`AUC SLN vs ALFA = 0.709`), et l'exclusion de `random_flip_svm` (`DIVA-X_With_SLN_AdvOnly`) abaisse le FPR SLN à **`23.3% ± 5.5%`** (`7.1%–7.4%` en tabulaire à `2%–5%`, `11.9%–17.1%` à $\tau=0.76$) tout en portant **`AUC(SLN vs ALFA)` à `0.798 ± 0.042`**.

- [x] **4.2. Grille fine aux faibles taux de contamination (`1%`, `2%`, `5%`, `10%`) & Remédiations** *(R1 #3, R3 #1)*
  - Implémenté dans [local_cmeasures.py](file:///home/gabri/internship/diva-2/scripts/analysis/local_cmeasures.py) (`23` mesures locales `kDN`/`N2-local`/`LCE`/marges) et [chantier4_low_rates.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier4_low_rates.py) (`576` CSV sur `36` datasets × `4` taux × `4` attaques/modalité + `3 672` vues multi-échantillonnages `6 × 50%`).
  - Baseline `72 cols` ($\tau_{80}$, 10 seeds) : `29.2%` (`1%`, AUC `0.548`), `40.7%` (`2%`, AUC `0.648`), `63.8%` (`5%`, AUC `0.799`), `85.1%` (`10%`, AUC `0.904`).
  - Remédiations 10 seeds : **Levier 1 (`+23` locales `kDN`/quantiles, `95 cols`)** améliore `5%` (`63.8% → 74.7%`, AUC `0.842`), `10%` (`85.1% → 92.6%`, AUC `0.943`) et le benchmark standard (`Std_AUC: 0.891 → 0.903`, `Std_Acc: 80.3% → 82.6%`) ; **Levier 3 (`LowUpw` / `Combined 95+LowAug`)** porte `1%` à `37.2%–38.8%` (AUC `0.596`) et `2%` à `47.6%–47.9%` (AUC `0.697`), ou `46.4% / 55.5% / 80.4% / 94.9%` à $\tau_{70}$ ; **Levier 2 (`MultiView 6×50%`)** montre que `FullProb` surpasse l'agrégation multi-vues à rétention propre égale.

---

## P2 — Améliorations techniques & hygiène du code source

> **Organisation en Chantiers** : Dans la continuité des Chantiers 1–4 (P1), les travaux de P2 sont découpés en **4 chantiers indépendants ou séquentiels** (`Chantier 5` à `Chantier 8`) afin de séparer le refactoring d'évaluation, la fiabilisation des générateurs, les choix méthodologiques sur les attaques faibles et la couverture de tests.  
> **Tous les chantiers de P2 (Chantiers 5, 6, 7 et 8) sont désormais terminés.**

### Vue d'ensemble des chantiers (P2)

| Chantier | Périmètre & tâches incluses | Fichiers principaux | Dépendances |
| :--- | :--- | :--- | :--- |
| **Chantier 5**<br>Consolidation évaluation & notebooks | 5.1 Centralisation notebooks → `benchmark_utils.py`<br>5.2 CLI, exécution & archivage `poc_subsample.py` | [benchmark_utils.py](file:///home/gabri/internship/diva-2/scripts/benchmark_utils.py), [detector.ipynb](file:///home/gabri/internship/diva-2/detector.ipynb), [multiclass.ipynb](file:///home/gabri/internship/diva-2/multiclass.ipynb), [poc_subsample.py](file:///home/gabri/internship/diva-2/poc_subsample.py) | Aucune (immédiat) |
| **Chantier 6**<br>Fiabilisation & reproductibilité des poisoners | 6.1 Bug `rate == 0` (`random_flip_svm`)<br>6.2 Graines MD5 & RNG locaux<br>6.3 Alignement `MODALITY_CONFIG` (`generate_data_folder.py`) | [svm_randomlabelflip_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_randomlabelflip/svm_randomlabelflip_generate_metadb.py), `scripts/poisoner/*`, [generate_data_folder.py](file:///home/gabri/internship/diva-2/generate_data_folder.py) | Aucune (immédiat) |
| **Chantier 7**<br>Stratégie attaques vision faibles | 7.1 Arbitrage `witches_brew` & `learning_to_confuse`<br>7.2 Implémentation / régénération MetaDB *(si renforcement)* | `scripts/poisoner/witches_brew/`, `scripts/poisoner/learning_to_confuse/`, [meta_db_universal.csv](file:///home/gabri/internship/diva-2/meta_db_universal.csv) | Idéalement après 6.2 ; impacte P3 |
| **Chantier 8**<br>Tests unitaires & non-régression | 8.1 Invariants poisoners ($N$ constant, labels, `rate == 0`, seeds)<br>8.2 Schéma MetaDB (`72` cols), anti-fuite `BaseGroup` & `pymfe` | `tests/`, [scripts/cmeasures.py](file:///home/gabri/internship/diva-2/scripts/cmeasures.py), [scripts/benchmark_utils.py](file:///home/gabri/internship/diva-2/scripts/benchmark_utils.py) | Après Chantiers 5 & 6 |

---

### [Terminé] Chantier 5 — Consolidation du code partagé & scripts d'évaluation

- [x] **5.1. Centraliser et brancher les fonctions dupliquées des notebooks sur [scripts/benchmark_utils.py](file:///home/gabri/internship/diva-2/scripts/benchmark_utils.py)**
  - *Réalisé* : Ajouté les helpers d'affichage (`METHOD_DISPLAY_NAMES`, `METHOD_ORDER`, `METHOD_DISPLAY_ORDER`, `display_method_name`, `ordered_methods`) à [scripts/benchmark_utils.py](file:///home/gabri/internship/diva-2/scripts/benchmark_utils.py) et remplacé les définitions dupliquées (`extract_base_dataset_name`, `calibrate_binary_threshold`, `calibrate_ood_threshold`, `prepare_benchmark_data`, constantes `SEEDS`/`TARGET_*`) dans [detector.ipynb](file:///home/gabri/internship/diva-2/detector.ipynb) et [multiclass.ipynb](file:///home/gabri/internship/diva-2/multiclass.ipynb) par des imports directs.
  - *Vérification* : Exécution complète des deux notebooks avec `DIVA_RETRAIN=0` sans erreur, splits 10 seeds (`42..51`) identiques bit à bit aux checkpoints et correspondance exacte des seuils Seed 42 (`tau_bin=0.789576` vs `results/detector_checkpoint.pkl`, `tau_ood=0.604998` vs `results/multiclass_checkpoint.pkl`).
- [x] **5.2. Finaliser, exécuter et valider les résultats de [poc_subsample.py](file:///home/gabri/internship/diva-2/poc_subsample.py)**
  - *Réalisé* : Ajouté `--threshold` (défaut `BINARY_THRESHOLD = 0.76` depuis `scripts/benchmark_utils.py`), `--summary_json`, fallback cache local OpenML et archivage par défaut dans `results/` (en complément de `--rate`, `--methods`, `--chunk_size`, `--agg {mean_prob,majority_vote}`).
  - *Résultats (`20` datasets OpenML `>20k` lignes, `80` évaluations à `20%`, chunk `3000`, archivés dans [results/poc_subsample_results.csv](file:///home/gabri/internship/diva-2/results/poc_subsample_results.csv) et [results/poc_subsample_summary.json](file:///home/gabri/internship/diva-2/results/poc_subsample_summary.json))* : `mean_prob` **`72.50%`** (`58/80`) bat `majority_vote` **`71.25%`** (`57/80`) (`clean` `60.0%` vs `55.0%`, `feature_noise_svm` `55.0%`, `poissvm_svm` `80.0%`, `random_flip_svm` `95.0%`).

---

### [Terminé] Chantier 6 — Reproductibilité, correctifs & couverture des poisoners

- [x] **6.1. Corriger le bug `rate == 0` dans [svm_randomlabelflip_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_randomlabelflip/svm_randomlabelflip_generate_metadb.py)**
  - *Réalisé* : Supprimé le `continue` sur `rate == 0` au profit d'un bloc `if / else` afin de toujours enregistrer `path_poison_data` dans `path_poison_data_list` et garder la synchronisation `zip(path_poison_data_list, advx_range)`.
- [x] **6.2. Corriger la reproductibilité des graines dans tous les poisoners**
  - *Réalisé* : Remplacé `hash(path_output_base)` par `hashlib.md5(...)` dans [svm_poissvm_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_poissvm/svm_poissvm_generate_metadb.py) et [svm_biggio_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_biggio/svm_biggio_generate_metadb.py) ; isolé les générateurs locaux (`np.random.default_rng`, `torch.Generator`, `torch.random.fork_rng`, isolation en `ProcessPoolExecutor` + sauvegarde/restauration RNG pour ART/Biggio) dans `badnets`, `poison_frogs`, `metapoison` ([bilevel_optimization.py](file:///home/gabri/internship/diva-2/scripts/poisoner/metapoison/utils/bilevel_optimization.py)), `witches_brew`, `bullseye_polytope`, `learning_to_confuse`, `svm_art`, `svm_randomlabelflip`, `svm_featurenoiseinjection`, `svm_feature_collision`, `svm_poissvm` et `svm_biggio` ([utils/poisoning.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_biggio/utils/poisoning.py)), avec context manager `_deterministic_cudnn()` dans [base_poisoner.py](file:///home/gabri/internship/diva-2/scripts/base_poisoner.py).
  - *Vérification* : Exécution multi-processus (`PYTHONHASHSEED=1` vs `99999`, graines externes distinctes et répertoires distincts) : les 12 poisoners (dont `random_flip` à `0.0` et `0.2`) produisent des CSV strictement identiques octet par octet tout en préservant intégralement les états globaux `np.random`, `torch` et `cudnn`.
- [x] **6.3. Mettre à jour [generate_data_folder.py](file:///home/gabri/internship/diva-2/generate_data_folder.py)**
  - *Réalisé* : Enregistré `biggio_svm` (`BiggioSvmPoisoner`) et `falfa_nn` (`FalfaNNPoisoner`) dans `POISONER_MAP` aux côtés de `bullseye_polytope`, tout en conservant `MODALITY_CONFIG` strictement aligné sur [meta_db_universal.csv](file:///home/gabri/internship/diva-2/meta_db_universal.csv) et en documentant `HELD_OUT_POISONERS` (`bullseye_polytope`, `biggio_svm` réservés aux évaluations inédites/OOD du Chantier 3 ; `falfa_nn` variante expérimentale NN non retenue dans la MetaDB).

---

### [Terminé] Chantier 7 — Stratégie pour les attaques vision faibles (`witches_brew` & `learning_to_confuse`)

- [x] **7.1. Arbitrer le positionnement de `witches_brew` et `learning_to_confuse`**
  - *Décision retenue* : **Option (a)** — renforcer les deux générateurs sur substituts non linéaires (MLP 2 couches) et budget normalisé ImageNet ($\epsilon = 0.28$, équivalent $16/255$).
- [x] **7.2. Appliquer l'arbitrage et resynchroniser les artefacts (option a)**
  - *Réalisé* : Mis à jour [gradient_matching.py](file:///home/gabri/internship/diva-2/scripts/witches_brew/utils/gradient_matching.py), [witches_brew_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/witches_brew/witches_brew_generate_metadb.py) (MLP 2 couches, $\epsilon=0.28$, `90` pas cosinus, regroupement $\le 3$ cibles) et [learning_to_confude_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/learning_to_confuse/learning_to_confude_generate_metadb.py) (`ResidualAE` 64 canaux + MLP 2 couches + alignement voisin opposé + raffinement `25` pas, $\epsilon=0.28$) ; régénéré les `244` CSV `witches_brew` (`877.3s`) et `261` CSV `learning_to_confuse` (`497.7s`), recalculé les `505` C-Measures dans [meta_db_universal.csv](file:///home/gabri/internship/diva-2/meta_db_universal.csv) (`4818 × 77`), reconstruit [results/acc_drop_full.csv](file:///home/gabri/internship/diva-2/results/acc_drop_full.csv) + [data/acc_drop_cache.json](file:///home/gabri/internship/diva-2/data/acc_drop_cache.json), et ré-entraîné les 10 seeds (`DIVA_RETRAIN=1`) de [detector.ipynb](file:///home/gabri/internship/diva-2/detector.ipynb) et [multiclass.ipynb](file:///home/gabri/internship/diva-2/multiclass.ipynb) ([data/binary_detector.joblib](file:///home/gabri/internship/diva-2/data/binary_detector.joblib), [results/detector_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/detector_checkpoint.pkl), [results/multiclass_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/multiclass_checkpoint.pkl)).
  - *Résultats ([chantier_7_vision_upgrade.md](file:///home/gabri/internship/diva-2/analysis/chantier_7_vision_upgrade.md))* : `LinSVM / RBF_Acc_Drop` montent à `5.16% / 1.29%` (`witches_brew`, `56.19%` `ASR_Flipped` sur pilote) et `5.99% / 3.49%` (`learning_to_confuse`) ; en détection 10 seeds, **Global Acc `0.8027 → 0.8534 ± 0.0090`**, **Global AUC `0.8910 → 0.9233 ± 0.0118`**, `witches_brew` **`44.4% → 93.2%`** (`LOAO 84.0%`, Intra-Family `49.7%`), `learning_to_confuse` **`41.0% → 81.0%`** (`LOAO 58.7%`, Intra-Family `38.5%`).

---

### [Terminé] Chantier 8 — Suite de tests unitaires & garde-fous de non-régression (`tests/`)

- [x] **8.1. Tests d'invariants sur tous les poisoners**
  - Implémenté dans [tests/test_poisoners.py](file:///home/gabri/internship/diva-2/tests/test_poisoners.py) (`TestPoisonerRegistry`, `TestTabularPoisonerInvariants`, `TestVisionPoisonerInvariants`) couvrant les `8` poisoners tabulaires (`alfa_svm`, `art_svm`, `biggio_svm`, `poissvm_svm`, `feature_collision`, `feature_noise_svm`, `random_flip_svm`, `sln`) et les `6` poisoners vision (`badnets`, `bullseye_polytope`, `learning_to_confuse`, `metapoison`, `poison_frogs`, `witches_brew`).
  - Vérifie l'invariant $N_{\text{poisoned}} = N_{\text{clean}}$, le comportement nominal à `rate == 0`, l'absence de flip sur `Clean_Label` / `feature_noise_svm`, la préservation des états RNG globaux (`np.random` et `cudnn`) et le déterminisme strict octet par octet ; corrigé au passage le `SVC(kernel='linear', random_state=42)` dans [svm_alfa_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_alfa/svm_alfa_generate_metadb.py#L29) qui consommait le RNG global `np.random`.
- [x] **8.2. Tests d'intégrité MetaDB, anti-fuite & extraction `pymfe`**
  - Implémenté dans [tests/test_metadb_and_cmeasures.py](file:///home/gabri/internship/diva-2/tests/test_metadb_and_cmeasures.py) (`TestMetaDBIntegrityAndAntiLeakage`, `TestPyMFEExtractionDeterminism`).
  - Vérifie le schéma exact de [meta_db_universal.csv](file:///home/gabri/internship/diva-2/meta_db_universal.csv) (`72` C-Measures + `5` métadonnées = `77` colonnes), l'absence de NaN/Inf après `prepare_benchmark_data`, l'invariant `overlap == 0` et `overlap_with_clean_BG == total_BG` sur les 10 seeds (`42..51`), ainsi que `pymfe==0.4.3`, la normalisation `{-1, 1} -> {0, 1}`, le pruning `>= 20000` lignes et le déterminisme dans [scripts/cmeasures.py](file:///home/gabri/internship/diva-2/scripts/cmeasures.py).
  - *Validation* : `/home/gabri/miniconda3/envs/diva/bin/python -m unittest discover -s tests -v` (`11` tests, `OK` en `24.924s`).

---

## P3 — Réécriture du papier, présentation & reproductibilité *(R1 #1, R3 #5)*

### Cohérence Code ↔ Papier (éléments rédactionnels déplacés de P0)
- [ ] **Lever l'ambiguïté SLN (Stochastic Label Noise) vs Feature Noise dans le texte du papier** *(Algorithme 1, Sections II-B / IV-D)* :
  - *Constat* : L'Algorithme 1 et les Sections II-B / IV-D mentionnent un **Stochastic Label Noise (SLN)** mappé à $y=0$ en citant des travaux sur le bruit de labels [36]–[38], alors que le contrôle implémenté dans le code est `feature_noise_svm` (bruit gaussien sur $X$ à $\sigma = 0.05$, labellisé `clean`) tandis que `random_flip_svm` est labellisé `Is_Poisoned = 1`.
  - *Action* : Clarifier formellement dans le manuscrit la frontière entre *bruit naturel / stochastique* (faible bruit de features et/ou SLN calibré à faible taux issu des ablations P1 #4) et *empoisonnement adversarial*.
- [ ] **Corriger le décompte des C-Measures (`73` → `72`) dans le papier** *(Résumé R3, Section V-D, Table II)* :
  - Mettre à jour le décompte dans le texte et vérifier la Table II par rapport aux **72** colonnes effectives de [meta_db_universal.csv](file:///home/gabriel/Polytechnique/3A/internship/diva-2/meta_db_universal.csv).
- [ ] **Aligner les statistiques du papier sur les 10 seeds (au lieu de Seed 42)** *(Fig. 3, Fig. 5, Section V)* :
  - Remplacer les chiffres issus du seul `run_idx = 0` (`Seed 42`) par les valeurs **moyenne ± écart-type sur les 10 seeds** calculées dans `detector.ipynb`.
- [ ] **Corriger la contradiction Section V-C ↔ Figure 6 (`cascade_cm_all_data.png`)** :
  - Mettre à jour le texte de la Section V-C pour correspondre exactement aux valeurs de la matrice issue de `results/multiclass_checkpoint.pkl` (et ajouter un tableau récapitulatif `mean ± std`).

### Qualité rédactionnelle & cohérence
- [ ] **Nuancer et calibrer les affirmations (*claims*)** *(R3 #4, R3 #5)* :
  - Remplacer *"fully model-agnostic / data-agnostic"* par des formulations rigoureuses précisant le périmètre réel (classification binaire, dépendance à `ResNet-18` pour les images, hypothèse de distribution couverte par la MetaDB).
  - Présenter le pipeline multiclasse / OOD comme une capacité exploratoire/complémentaire aux résultats nuancés (*preliminary* / *promising on structured families, limited on idiosyncratic attacks*), plutôt que comme une détection zero-day infaillible.
  - Nuancer *"stable across poisoning rates"* en reconnaissant explicitement la baisse observée à `5%` (et montrer les améliorations apportées ou discuter les limites théoriques à très faible taux).
  - Discuter explicitement le **compromis latence / précision** de `TabPFN` (`59.3s` sur `778` datasets pour `0.889` AUC, modèle ~280 Mo) vs `HistGradientBoosting` (`4 ms` pour `0.867` AUC), ainsi que la nature *dirty-label* de l'implémentation `BadNets` (si elle n'est pas reclassée).
- [ ] **Corriger toutes les références figures / algorithmes / sections** *(R1 #1)* :
  - Remplacer `"the training is given in 1"` (Section IV) par `"Algorithm 1"`.
  - Corriger `"two primary operational modalities"` (Section II-C) vs `"three operational modalities"` (Section V-B).
  - Introduire et commenter explicitement **Figure 1** et **Figure 5** dans les paragraphes adjacents avant leur apparition.
  - Mettre à jour la description des bornes OpenML en Section V-A (plafonds de troncature SVD/sous-échantillonnage jusqu'à `600-6000` × `100-1000`, pas bornes strictes).

### Figures & Qualité visuelle
- [ ] **Régénérer Figure 2 en haute résolution (vectoriel PDF/SVG ou ≥ 300–600 DPI)** *(R1 #1)* :
  - La Figure 2 actuelle (`meta_db_universal_method_dist.png`) apparaît floue dans le PDF. L'exporter en PDF vectoriel via Matplotlib (`savefig(..., format="pdf", bbox_inches="tight")`) comme toutes les autres figures du papier.
- [ ] **Uniformiser les figures (polices, DPI, labels lisibles)** :
  - Agrandir les labels de la Figure 4 (actuellement très petits) et harmoniser la dénomination des méthodes (ex. `PoisSVM` vs `poissvm_svm`, `Clean` vs `Pristine`).
  - Ajouter les figures des nouvelles expériences : comparaison avec les baselines (bar plot / ROC comparatif), ablation des C-Measures, courbe d'efficacité des attaques (`Acc Drop` / `ASR`), et visualisation 2D (UMAP/t-SNE) de l'espace des C-Measures.

### Reproductibilité & Artefacts
- [ ] **Documenter précisément tous les datasets et hyperparamètres** *(R1 #13, #17 ; R2 #17)* :
  - Lister les IDs/critères de sélection exacts OpenML et Hugging Face (ou fournir un manifeste `data/dataset_manifest.csv` dans le dépôt) et préciser les hyperparamètres exacts de TabPFN (`n_estimators=32`, seuil $\tau=0.76$, seuil OOD $0.60$), de `pymfe` (version `0.4.3`, liste des 72 mesures, imputation `fillna(0)`) et de chaque approximation d'attaque.
- [ ] **Mettre à jour le dépôt public / anonyme avant soumission** :
  - Synchroniser le lien de code avec la version propre incluant les scripts de baselines, d'ablation, de validation d'efficacité d'attaque et la reproduction 1-clic des tableaux/figures.
