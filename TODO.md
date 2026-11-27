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

### 1. Benchmarks de Baselines & Études d'Ablation *(R1 #2, R2 #1, R3 #2)*
Aucun papier ne peut être accepté sans comparaison quantitative. Créer un script/notebook dédié (`scripts/eval_baselines.py`) évalué sur les **mêmes 10 splits `GroupShuffleSplit`** *(implémenté et documenté dans [analysis/chantier_2_baselines.md](file:///home/gabri/internship/diva-2/analysis/chantier_2_baselines.md) ; à relancer après correction P0-bis)* :
- [x] **Baseline A — Statistiques simples de dataset + TabPFN** *(suggestion explicite R2 & R3)* :
  - Extraire des features statistiques basiques par dataset (`25` features dans [results/simple_stats_cache.csv](file:///home/gabri/internship/diva-2/results/simple_stats_cache.csv) via [scripts/analysis/extract_simple_stats.py](file:///home/gabri/internship/diva-2/scripts/analysis/extract_simple_stats.py)) et entraîner `TabPFNClassifier` (`0.780` AUC vs `0.889` DIVA-X ; `0.243` LOAO vs `0.643`).
- [x] **Baseline B — Classifieurs alternatifs sur les 72 C-Measures** *(R1)* :
  - Comparer TabPFN (`0.889` AUC) à `HistGradientBoosting` (`0.867`), `LightGBM` (`0.865`), `RandomForest` (`0.862`), `MLP` (`0.840`) et `LogisticRegression` (`0.793`) en AUC, temps fit/inférence et à rétention propre calibrée (~80% dans [analysis/chantier2_baseline_b_calibrated.csv](file:///home/gabri/internship/diva-2/analysis/chantier2_baseline_b_calibrated.csv)).
- [x] **Baseline C — Détection d'anomalies non supervisée (Zero-Poison Training)** *(R1, R3)* :
  - Entraîner `IsolationForest` (`0.584` AUC), `OneClassSVM` (`0.601`), `LocalOutlierFactor` (`0.646`) et `Mahalanobis` Ledoit-Wolf (`0.610`) **uniquement sur les C-Measures des datasets propres**.
- [x] **Baseline D — Comparaison avec l'ancien DIVA (Clean-Accuracy Gap)** *(R3)* :
  - Évalué sur `174` datasets test sans dépendre du cache corrompu (`Ridge` / `SVR` sur C-Measures propres vs accuracy empirique RBF-SVM) : `AUC = 0.369–0.440` contre `0.863` pour DIVA-X.
- [x] **Baseline E — Méthode avec référence propre (Upper-bound favorable)** *(R3)* :
  - Comparé DIVA-X (`0.863` AUC) à un sous-ensemble propre de référence `30%` via `1-NN`, `Wasserstein`, `MMD²` et `JointMMD_Z` calibré par permutations (`0.669` AUC).
- [x] **Ablation sur les groupes de C-Measures** *(R1)* :
  - Évalué séparément et par paires (`Complexity` `0.872` > `Landmarking` `0.828` > `Model-Based` `0.801` vs `All-72` `0.889`) + importance par permutation sur 10 seeds (`l3.mean`, `nodes_per_inst`, `linear_discr.sd`, `one_nn.mean/sd`, `naive_bayes.sd`).

### 2. Validation de l'efficacité réelle des attaques & Attaques exactes non-approximées *(R2 #2, R3 #1)*
- [x] **Audit & Publication de l'efficacité des attaques (`acc_drop_cache.json` + ASR)** *(réalisé dans [scripts/analysis/chantier1_attack_effectiveness.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier1_attack_effectiveness.py) et [analysis/chantier_1_diagnostic.md](file:///home/gabri/internship/diva-2/analysis/chantier_1_diagnostic.md))* :
  - Audit complet de `data/acc_drop_cache.json` (anomalies détectées) et mesure en direct sur split propre (`LinSVM`, `RBF_SVM`, `MLP`) + **ASR** ciblé/backdoor (`Feature Collision` : `44%–95%` ASR ; `BadNets` : `43%–72%` ASR).
  - *(À compléter au Chantier 3 : ASR pour `Poison Frogs`, `MetaPoison` réparé, `Witches' Brew`.)*
- [ ] **Validation sur attaques exactes (non-approximées)** *(R2 #2, R3 #1)* :
  - Sélectionner un sous-ensemble de ~20 à 50 datasets (tabulaires + vision) et générer des attaques **sans raccourcis d'approximation** :
    - `ART SVM` / `PoisSVM` complets (sur tout le dataset d'entraînement sans cap à 50/200 points, avec gradient analytique ou `svm_biggio` exact),
    - `MetaPoison` avec vrai unrolling multi-step (ou `Witches' Brew` / `Bullseye Polytope` complets),
    - `BadNets` avec trigger fixe standard en plus du trigger dynamique.
  - Évaluer le détecteur entraîné (sur les attaques approchées) en **zero-shot sur ces attaques exactes** pour prouver que DIVA-X ne détecte pas de simples artefacts d'approximation !

### 3. Amélioration et analyse aux faibles taux de contamination (1% – 5%) *(R1 #3, R3 #1)*
- [ ] **Étendre la grille vers les faibles taux réalistes (`1%`, `2%`, `5%`, `10%`)** :
  - Le drop à `5%` (`58.7%` en moyenne 10-seed) est une critique majeure de R1 et R3.
  - Analyser la performance à `5%` **par famille et par attaque** (identifier quelles attaques tirent la moyenne vers le bas à `5%`).
  - Tester des pistes d'amélioration pour les faibles taux :
    - Ajout de mesures locales/topologiques sensibles aux points isolés ou outliers (`kDN`, `N1`, `N3`, `LSC`, quantiles `min/max/p95` en plus de `mean/sd` dans `pymfe`),
    - Entraînement pondéré ou sur-échantillonnage des faibles taux (`1%–10%`) dans la `MetaDB`,
    - Détection via **sous-échantillonnage multi-vues / bootstrap** (même sur datasets moyens) ou calibrage du seuil $\tau$ spécifique aux faibles taux.

### 4. Traitement rigoureux du bruit naturel (SLN vs Feature Noise) *(R3 #3)*
- [ ] **Évaluer le comportement face au vrai Stochastic Label Noise (SLN)** :
  - Générer des variantes propres avec SLN réel à différents taux ($2\%, 5\%, 10\%, 20\%$) en plus du `feature_noise_svm` (qui varie `noise_scale` au-delà de `0.05` pour ne pas être trivial).
  - Réaliser une **ablation dédiée** : modèle entraîné *avec* contrôle bruité (`clean`) vs *sans* contrôle bruité (`clean`), et mesurer le taux de faux positifs (FPR) sur des datasets bruités propres.
  - Expliquer clairement la distinction conceptuelle entre *bruit aléatoire uniforme* et *label flipping adversarial ciblé* (`ALFA`), notamment pourquoi `random_flip_svm` à fort taux reste proche du SLN et comment le détecteur réagit selon le taux.

### 5. Analyse approfondie des résultats Zero-Day / OOD & Explicabilité *(R2 #3, R3 #4)*
- [x] **Comprendre et expliquer les échecs Zero-Day** *(réalisé dans [scripts/analysis/chantier1_diagnostic.py](file:///home/gabri/internship/diva-2/scripts/analysis/chantier1_diagnostic.py) et [analysis/chantier_1_diagnostic.md](file:///home/gabri/internship/diva-2/analysis/chantier_1_diagnostic.md))* :
  - `ALFA SVM` (`0.52` LOAO, `26.3%` multiclasse) : flips près de l'hyperplan SVM (`L2 = 4.64` tabulaire) sans explosion de `leaves_homo`, contre `random_flip_svm` (`leaves_homo.sd +11.80`, `L2 = 19.21`).
  - `Feature Collision` (`0.00%` intra-famille, `72.8%` vers `Family_SVM`) : seule attaque tabulaire de `Clean_Label` et profil de shifts isomorphe à `Family_SVM` ; LOFO Vision (`0.096–0.211`) causé par la séparation géométrique des îlots `Vision`/`OpenML`/`Synthetic`.
  - Visualisations PCA / t-SNE / heatmap des shifts sauvegardées dans [analysis/figures/](file:///home/gabri/internship/diva-2/analysis/figures).
- [ ] **Tester l'effet du choix d'encodeur vision (`ResNet-18`)** *(R3 #5)* :
  - Evaluer la transférabilité cross-backbone (ex. extraire les embeddings avec `ViT`, `CLIP` ou `ResNet-50` au lieu de `ResNet-18` sur un sous-ensemble) pour justifier ou nuancer la dépendance à `ResNet-18`.

---

## P2 — Améliorations techniques & hygiène du code source

- [ ] **Centraliser et brancher les fonctions dupliquées des notebooks sur `scripts/benchmark_utils.py`** :
  - [scripts/benchmark_utils.py](file:///home/gabri/internship/diva-2/scripts/benchmark_utils.py) a été créé ; il reste à y intégrer le correctif `extract_base_dataset_name` (P0-bis) et à remplacer les fonctions dupliquées dans [detector.ipynb](file:///home/gabri/internship/diva-2/detector.ipynb#L150-L202) et [multiclass.ipynb](file:///home/gabri/internship/diva-2/multiclass.ipynb#L113-L165).
- [ ] **Corriger la reproductibilité des graines dans tous les poisoners** :
  - Remplacer `hash(path_output_base)` (non déterministe entre exécutions Python à cause de `PYTHONHASHSEED`) par `hashlib.md5(...)` dans [svm_art_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_art/svm_art_generate_metadb.py#L77), [svm_poissvm_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_poissvm/svm_poissvm_generate_metadb.py#L81) et [svm_biggio_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_biggio/svm_biggio_generate_metadb.py#L27), comme dans [openml_fetcher.py](file:///home/gabri/internship/diva-2/scripts/data_generator/openml_fetcher.py#L64).
  - Fixer des graines déterministes locales (au lieu de l'état global `np.random` / `torch.randperm`) dans `badnets`, `poison_frogs`, `metapoison`, `witches_brew`, `svm_randomlabelflip` et `svm_featurenoiseinjection`.
- [ ] **Corriger le bug `rate == 0` dans [svm_randomlabelflip_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_randomlabelflip/svm_randomlabelflip_generate_metadb.py#L33-L35)** :
  - Si `rate == 0`, le `continue` saute `path_poison_data_list.append(path_poison_data)` à la ligne 48.
- [ ] **Mettre à jour [generate_data_folder.py](file:///home/gabri/internship/diva-2/generate_data_folder.py)** :
  - Aligner `MODALITY_CONFIG` avec la liste exacte des méthodes documentées (vérifier `bullseye_polytope`, `svm_biggio`, `svm_falfa` qui sont dans `scripts/poisoner/` mais non utilisés dans `meta_db_universal.csv`).
  - Corriger le log final (`"900 Datasets"` vs `250 + 250 + 467 = 967`).
- [ ] **Tester et valider les résultats de `poc_subsample.py`** :
  - Ajouter la gestion d'arguments CLI (`--rate`, `--methods`, `--chunk_size`, `--agg {mean_prob,majority_vote}`), ré-exécuter et archiver les résultats dans `results/`.
- [ ] **Créer une suite de tests unitaires (`tests/`)** :
  - Vérifier l'invariant $N_{\text{poisoned}} = N_{\text{clean}}$ pour **tous** les poisoners (aurait immédiatement attrapé le bug de `feature_collision` et `bullseye_polytope`).
  - Vérifier le schéma de `meta_db_universal.csv`, l'absence totale de fuite `TrueBG` dans `GroupShuffleSplit`, et le déterminisme de l'extraction `pymfe`.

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
