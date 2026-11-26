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

## P1 — Nouvelles expériences indispensables (Critiques majeures R1, R2, R3)

### 1. Benchmarks de Baselines & Études d'Ablation *(R1 #2, R2 #1, R3 #2)*
Aucun papier ne peut être accepté sans comparaison quantitative. Créer un script/notebook dédié (ex. `baselines.ipynb` ou `scripts/eval_baselines.py`) évalué sur les **mêmes 10 splits `GroupShuffleSplit`** :
- [ ] **Baseline A — Statistiques simples de dataset + TabPFN** *(suggestion explicite R2 & R3)* :
  - Extraire des features statistiques basiques par dataset (moyenne, variance/std, skewness, kurtosis, ratio de classes, nombre de features/instances, norme moyenne de corrélation/covariance) et entraîner le même `TabPFNClassifier` (avec le même protocole 10-seed, LOAO, LOFO).
- [ ] **Baseline B — Classifieurs alternatifs sur les 72 C-Measures** *(R1)* :
  - Comparer TabPFN à `XGBoost`, `CatBoost` / `LightGBM`, `RandomForest`, `MLP` et `LogisticRegression` sur exactement les mêmes 72 C-Measures (en temps d'inférence/entraînement et en AUC/Accuracy).
- [ ] **Baseline C — Détection d'anomalies non supervisée (Zero-Poison Training)** *(R1, R3)* :
  - Entraîner `IsolationForest`, `OneClassSVM` et `LocalOutlierFactor` (ou Mahalanobis distance) **uniquement sur les C-Measures des datasets propres** pour tester si une approche purement one-class / OOD suffit sans générer d'attaques.
- [ ] **Baseline D — Comparaison avec l'ancien DIVA (Clean-Accuracy Gap)** *(R3)* :
  - Sur les cas où un jeu de test propre est disponible (en s'appuyant sur `clean_test/` et `data/acc_drop_cache.json`), comparer DIVA-X à la régression DIVA v1 (Ridge / SVR prédisant l'accuracy propre vs empirique) afin de démontrer le gain de la classification directe.
- [ ] **Baseline E — Méthode avec référence propre (Upper-bound favorable)** *(R3)* :
  - Comparer DIVA-X à une méthode nécessitant un sous-ensemble propre (ex. MMD / Wasserstein / k-NN distance ou Meta-Sift simplifié) sur un sous-ensemble représentatif pour situer le compromis *clean-agnostic vs oracle*.
- [ ] **Ablation sur les groupes de C-Measures** *(R1)* :
  - Tester séparément et par paires : `Complexity` seul vs `Model-Based` seul vs `Landmarking` seul vs `All (72)` pour identifier les familles de métriques réellement discriminantes (avec feature importance / SHAP sur les classifieurs ou TabPFN).

### 2. Validation de l'efficacité réelle des attaques & Attaques exactes non-approximées *(R2 #2, R3 #1)*
- [ ] **Audit & Publication de l'efficacité des attaques (`acc_drop_cache.json` + ASR)** :
  - *Constat* : D'après `data/acc_drop_cache.json`, `art_svm` n'induit que `2.5%` de baisse moyenne d'accuracy (`0.4%` médiane) et `poissvm_svm` `3.4%` (`1.3%` médiane), contre `27-31%` pour les attaques image.
  - Mesurer et rapporter pour **chaque attaque et chaque taux** (`5%..30%`) :
    - la dégradation réelle d'accuracy sur un modèle aval (SVM, MLP, ResNet-18),
    - l'**Attack Success Rate (ASR)** pour les attaques ciblées / backdoors (`BadNets`, `Poison Frogs`, `Feature Collision`, `MetaPoison`, `Witches' Brew`) — car le drop d'accuracy global ne reflète pas une attaque ciblée !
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
- [ ] **Comprendre et expliquer les échecs Zero-Day** :
  - Investiguer pourquoi `ALFA SVM` chute à `0.52` en LOAO et `28.95%` en multiclasse (R2 pose explicitement la question : *"what unique topological trace does ALFA SVM leave..."*).
  - Investiguer `Feature Collision` (`0.00%` intra-famille après correction du bug d'append `vstack` !) et l'échec LOFO sur `BadNets` (`0.21`), `Poison Frogs` (`0.16`), `MetaPoison` (`0.10`), `Witches' Brew` (`0.09`).
  - Visualiser l'espace des C-Measures (PCA / UMAP / t-SNE par famille et par attaque) pour appuyer scientifiquement l'analyse.
- [ ] **Tester l'effet du choix d'encodeur vision (`ResNet-18`)** *(R3 #5)* :
  - Evaluer la transférabilité cross-backbone (ex. extraire les embeddings avec `ViT`, `CLIP` ou `ResNet-50` au lieu de `ResNet-18` sur un sous-ensemble) pour justifier ou nuancer la dépendance à `ResNet-18`.

---

## P2 — Améliorations techniques & hygiène du code source

- [ ] **Centraliser les fonctions dupliquées des notebooks dans `scripts/`** :
  - `extract_base_dataset_name` et `prepare_benchmark_data` sont copiées-collées entre [detector.ipynb](file:///home/gabriel/Polytechnique/3A/internship/diva-2/detector.ipynb) et [multiclass.ipynb](file:///home/gabriel/Polytechnique/3A/internship/diva-2/multiclass.ipynb). Les factoriser dans un module `scripts/benchmark_utils.py`.
- [ ] **Corriger la reproductibilité des graines dans `svm_art` et `svm_poissvm`** :
  - Remplacer `hash(path_output_base)` (non déterministe entre exécutions Python à cause de `PYTHONHASHSEED`) par `hashlib.md5(...)` comme dans [openml_fetcher.py](file:///home/gabriel/Polytechnique/3A/internship/diva-2/scripts/data_generator/openml_fetcher.py#L64).
- [ ] **Mettre à jour [generate_data_folder.py](file:///home/gabriel/Polytechnique/3A/internship/diva-2/generate_data_folder.py)** :
  - Aligner `MODALITY_CONFIG` avec la liste exacte des méthodes documentées (vérifier `bullseye_polytope`, `svm_biggio`, `svm_falfa` qui sont dans `scripts/poisoner/` mais non utilisés dans `meta_db_universal.csv`).
  - Corriger le log final (`"900 Datasets"` vs `250 + 250 + 467 = 967`).
- [ ] **Tester et valider les résultats de `poc_subsample.py`** :
  - Ajouter la gestion d'arguments CLI (`--rate`, `--methods`, `--chunk_size`, `--agg {mean_prob,majority_vote}`), ré-exécuter et archiver les résultats dans `results/`.
- [ ] **Créer une suite de tests unitaires (`tests/`)** :
  - Vérifier l'invariant $N_{\text{poisoned}} = N_{\text{clean}}$ pour **tous** les poisoners (aurait immédiatement attrapé le bug de `feature_collision`).
  - Vérifier le schéma de `meta_db_universal.csv`, l'absence de fuite `BaseGroup` dans `GroupShuffleSplit`, et le déterminisme de l'extraction `pymfe`.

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
