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
> Les **Chantiers 1, 2 et 3** sont terminés. Le **Chantier 4** constitue la **P1 restante** à exécuter après implémentation dans `scripts/`.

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

### [À faire] Chantier 4 — Bruit naturel (SLN vs Feature Noise) & Résilience aux faibles taux (1%–5%) *(R1 #3, R3 #1, R3 #3)*

Ce chantier comble les deux réserves expérimentales majeures des reviewers : la robustesse face au bruit stochastique de labels et l'amélioration de la détection à 1%–5%.

- [ ] **4.1. Traitement rigoureux du bruit naturel : Stochastic Label Noise (SLN)** *(R3 #3)*
  - *Objectif* : Valider expérimentalement la séparation entre bruit naturel de labels et attaques contradictoires :
    - Implémenter un générateur de vrai **Stochastic Label Noise (SLN)** par inversion binomiale uniforme de labels aux taux $\eta \in \{2\%, 5\%, 10\%, 20\%\}$ sur un ensemble de ~100 datasets propres tabulaires et vision.
    - Extraire les 72 C-Measures de ces variantes bruitées via `scripts/cmeasures.py`.
    - **Ablation dédiée TabPFN (10 seeds)** :
      1. Modèle entraîné *avec* contrôle bruité SLN étiqueté `clean` ($y=0$),
      2. Modèle entraîné *sans* contrôle bruité (datasets purs uniquement).
    - Mesurer le taux de faux positifs (FPR) sur données bruitées et vérifier que DIVA-X distingue le SLN non corrélé des attaques contradictoires optimisées (`ALFA SVM`, `random_flip_svm`).
  - *Temps d'exécution estimé une fois le code prêt* :
    - Génération des CSV SLN (~100 datasets × 4 taux = ~400 CSV) : **~3 à 5 min**.
    - Extraction PyMFE (4 workers, ~400 CSV) : **~15 à 20 min**.
    - Entraînement / évaluation TabPFN sur 10 seeds (ablation avec/sans SLN) : **~15 à 20 min**.
    - *Total Tâche 4.1* : **~35 à 45 min**.

- [ ] **4.2. Grille fine aux faibles taux de contamination (`1%`, `2%`, `5%`, `10%`) & Remédiations** *(R1 #3, R3 #1)*
  - *Objectif* : Résoudre la baisse de détection constatée à 5% (`58.7%` moyenne 10-seed au Chantier 1) et investiguer la limite basse ($1\%$ et $2\%$) :
    - Générer les variantes empoisonnées à $1\%$, $2\%$, $5\%$ et $10\%$ sur un panel représentatif (~50 datasets de base × 4 taux × attaques clés tabulaires et vision = ~300 CSV).
    - Extraire les 72 C-Measures correspondantes.
    - Établir la cartographie précise de performance 10-seed TabPFN par famille et par attaque à chaque taux de contamination.
    - **Expérimenter des leviers d'amélioration ciblés** :
      1. *Mesures locales & quantiles* : évaluer l'apport de features PyMFE sensibles aux outliers locaux (`kDN`, `N1`, `N3`, `LSC`, quantiles `min/max/p95` en complément de `mean/sd`).
      2. *Sous-échantillonnage multi-vues / chunking* : tester l'agrégation de probabilités sur sous-échantillons multiples pour amplifier le signal des faibles contaminations.
      3. *Étalonnage dynamique du seuil* : calibrer un seuil $\tau$ spécifique ou pondérer l'apprentissage sur la tranche $1\%–10\%$.
  - *Temps d'exécution estimé une fois le code prêt* :
    - Génération des variantes à faibles taux (~300 CSV) : **~20 à 30 min**.
    - Extraction PyMFE (4 workers, ~300 CSV) : **~12 à 18 min**.
    - Benchmark TabPFN 10-seed sur la grille & évaluation comparative des remédiations : **~20 à 30 min**.
    - *Total Tâche 4.2* : **~55 min à 1h20**.

> **Temps d'exécution estimé Chantier 4 une fois le code prêt : ~1h30 à 2h05**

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
  - Vérifier s'il faut intégrer `bullseye_polytope`, `svm_biggio`, `svm_falfa` (présents dans `scripts/poisoner/` mais absents de `meta_db_universal.csv`) dans `MODALITY_CONFIG` *(les noms `poissvm_svm`, `learning_to_confuse` et le log de comptage ont déjà été alignés)*.
- [ ] **Décider de la stratégie pour `witches_brew` et `learning_to_confuse` (efficacité aval quasi nulle dans la MetaDB)** :
  - *Constat* : Bien que physiquement différents du `clean` (`0/60` identiques), leur impact aval est quasi nul (`witches_brew` : `0.0%–1.1%` drop RBF-SVM, `2.3%–5.3%` `ASR_Flipped` sur tête linéaire gelée, `24%–57%` détection ; `learning_to_confuse` : `0.4%–1.3%` drop RBF-SVM, `35%–48%` détection).
  - *Action (à discuter)* : Décider si l'on renforce ces deux attaques (ex. surrogate MLP/non-gelé, budget $\epsilon$ / itérations accrus) puis régénère la MetaDB, ou si on les conserve en les documentant explicitement dans le manuscrit comme attaques faibles sous-optimales en espace figé.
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
