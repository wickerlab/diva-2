# TODO — Améliorations Scientifiques & Préparation du Papier (DIVA-2 / DIVA-X)

Ce document recense les chantiers restants pour porter DIVA-2 au niveau d'un papier théorique et méthodologique à fort impact en sécurité du machine learning.  
L'ensemble des correctifs P0/P0-bis/P1/P2 précédents (MetaDB `1%–15%` à `95` features, remapping SLN/`random_flip_svm → clean`, attaques exactes, cross-backbone vision, tests unitaires) est désormais intégré dans le dépôt.

---

## Priorité Haute — Rigueur Comparative, Transférabilité & Modèle de Menace

### 1. Réaligner les benchmarks internes sur la MetaDB `95` features (`1%–15%`)
- [x] **Relancer les Baselines A–E et le cache d'impact aval sur le pipeline actuel** :
  - Mettre à jour et ré-exécuter [scripts/eval_baselines.py](file:///home/gabri/internship/diva-2/scripts/eval_baselines.py) (ainsi que [eval_baseline_b_calibrated.py](file:///home/gabri/internship/diva-2/scripts/analysis/eval_baseline_b_calibrated.py)) sur [meta_db_universal.csv](file:///home/gabri/internship/diva-2/meta_db_universal.csv) (`5 037` lignes × `95` features, taux `1%–15%`, `random_flip_svm` mappé à `clean`), afin de régénérer [baselines_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/baselines_checkpoint.pkl) et les tableaux d'ablation (`72` PyMFE vs `23` locales vs `95` combinées).
  - Reconstruire [results/acc_drop_full.csv](file:///home/gabri/internship/diva-2/results/acc_drop_full.csv) via [rebuild_acc_drop_cache.py](file:///home/gabri/internship/diva-2/scripts/rebuild_acc_drop_cache.py) pour couvrir les nouveaux taux `1%`, `2%`, `3%`, `7%`.

### 2. Comparaison rigoureuse face aux défenses de la littérature (Baselines SOTA)
- [x] **Implémenter et comparer des détecteurs *sample-level* agrégés au niveau dataset** sur les mêmes 10 splits `GroupShuffleSplit` (`SEEDS = 42..51`) :
  - **Spectral Signatures** *(Tran et al., NeurIPS 2018)* : spectre / score SVD des représentations centrées par classe agrégé par quantile/max.
  - **Activation Clustering** *(Chen et al., 2018)* : score de silhouette / asymétrie des sous-clusters intra-classe ($K=2$).
  - **Deep k-NN** *(Peri et al., 2020)* / **LOF intra-classe** : score d'inconsistance locale agrégé au niveau dataset, afin d'isoler rigoureusement l'apport de la méta-représentation `95` C-Measures + TabPFN face à une simple agrégation statistique de `kDN`/`LOF`.
  - **STRIP** *(Gao et al., ACSAC 2019)* sur les backdoors Vision (`badnets`) en comparant pouvoir discriminant et hypothèses d'accès (modèle victime + données propres vs approche *model-free / clean-agnostic*).

### 3. Transférabilité inter-domaines et inter-modalités (*Domain Generalization*)
- [x] **Évaluer systématiquement le transfert zero-shot entre domaines et modalités** :
  - *Synthetic → OpenML* et *OpenML → Synthetic* (généralisation du synthétique paramétrique vers des données réelles).
  - *Tabular → Vision* et *Vision → Tabular* (invariance des signatures géométriques d'empoisonnement indépendamment de la modalité d'origine).
- [x] **Réduire l'effet d'îlots disjoints entre modalités** (observé en t-SNE et lors de l'effondrement LOFO Vision) :
  - Tester une **normalisation / conditionnement par domaine** (z-score relatif aux distributions propres de même modalité ou de même plage $(N, D)$) et l'ablation des métriques dépendantes de la dimension ($t_2, t_3, t_4$, `nodes_per_attr`).

### 4. Réparer `Label_Flip` et dépasser le périmètre `Family_SVM`
- [x] **Corriger la dégradation actuelle de `Label_Flip` et `alfa_svm`** :
  - Depuis le remapping de `random_flip_svm → clean`, `Label_Flip` ne contient plus que `alfa_svm` et `badnets`, faisant chuter la précision pipeline Stage 2 sur `Label_Flip` à **`26.0%`** et `alfa_svm` à **`32.8%`** en LOAO (`4.3%` en Stage 2 Zero-Day).
  - Activer et valider [FalfaNNPoisoner](file:///home/gabri/internship/diva-2/scripts/poisoner/svm_falfa/svm_falfa_generate_metadb.py) (`falfa_nn`) et ajouter au moins une autre attaque de flip ciblé/gradient (ex. *Gradient/KKT Label Flip* ou *Correlated Boundary Flip*) pour assurer une vraie diversité intra-famille en tabulaire.
- [x] **Ajouter des attaques tabulaires non-SVM** (pour lever l'objection *"SVM-centric"*) :
  - **Tabular Backdoor (*TabDoor*)** : insertion d'un motif multi-colonnes + flip cible affectant des modèles GBDT/MLP.
  - **Subpopulation Data Poisoning** *(Jagielski et al., S&P 2021)* : ciblage furtif d'une sous-population tabulaire à faible impact sur l'accuracy globale.

### 5. Évaluation théorique sous attaque adaptative (*Adaptive White-Box Adversary*)
- [x] **Modéliser un attaquant conscient des C-Measures de DIVA-2** :
  - Formuler une variante adaptative (sur `PoisSVM`, `Poison Frogs` ou `Witches' Brew`) intégrant une pénalité différentiable ou surrogate préservant le voisinage local (`kDN`, `n2_local`, marge centroïde, `1-NN`).
  - Tracer la **courbe de Pareto ASR / Impact aval vs ROC-AUC de détection** en fonction du poids de régularisation furtive, afin de caractériser les bornes théoriques d'évasion.

---

## Priorité Moyenne — Extension Théorique du Cadre & Méthodologie

### 6. Extension au multi-classe ($C > 2$) et aux embeddings NLP
- [ ] **Généraliser les C-Measures et le générateur au multi-classe ($C > 2$)** :
  - Adapter le calcul de marge centroïde et de voisinage dans [local_cmeasures.py](file:///home/gabri/internship/diva-2/scripts/analysis/local_cmeasures.py) au cas multi-classe (one-vs-rest / classe la plus proche différente de $y_i$).
  - Implémenter `TaskModality.IMAGE_MULTICLASS` (déjà déclaré dans [generate_data_folder.py](file:///home/gabri/internship/diva-2/generate_data_folder.py#L50)) sur des benchmarks multi-classes (CIFAR-10/100, OpenML multi-classe) avec attaques *all-to-one* et *one-to-one*.
- [ ] **Évaluer la généralisation sur embeddings Texte / NLP** :
  - Construire un panel de validation NLP (ex. SST-2, AG News via Sentence-Transformers / RoBERTa) soumis à du label-flip, de la collision de features et un backdoor textuel (*BadNL*), afin de démontrer que le cadre opère sur des espaces latents hétérogènes au-delà de ResNet-18.

### 7. Refonte de la taxonomie Stage 2 & Scoring OOD calibré
- [ ] **Aligner la taxonomie sur les mécanismes géométriques réels** :
  - Dissocier `Backdoor` (`badnets`, futur `TabDoor`) de `Boundary_Label_Flip` (`alfa_svm`, `falfa_nn`), et traiter explicitement l'isomorphisme de `feature_collision` avec `Family_SVM` en espace des C-Measures.
- [ ] **Améliorer la détection Zero-Day / OOD au-delà de `max(softmax)`** :
  - Le `max(softmax)` de TabPFN reste sur-confiant sur les attaques inédites (`5.4%–13.8%` de rejet OOD dans [multiclass_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/multiclass_checkpoint.pkl)).
  - Évaluer et comparer des scores OOD dédiés : **distance de Mahalanobis** par classe dans l'espace des C-Measures, **score d'énergie / entropie prédictive**, **k-NN distance** ou **Conformal Prediction** (*p-values* non-conformes) avec contrôle théorique du taux de faux rejets.

### 8. Contrôles bénins réalistes, régimes difficiles & rigueur statistique
- [ ] **Tester le FPR face à des perturbations naturelles non-i.i.d.** :
  - **Bruit d'étiquetage dépendant des instances / proche de la frontière** (erreur réaliste d'annotateurs sur cas ambigus, comparé directement à `alfa_svm`).
  - **Transformations bénignes & dérives naturelles** : shift de covariables, rééquilibrage SMOTE/oversampling, valeurs manquantes imputées.
- [ ] **Évaluer les régimes extrêmes** : datasets fortement déséquilibrés (`95:5` / `99:1`) et tailles intermédiaires (`N = 2 000 – 15 000`).
- [ ] **Formaliser les tests statistiques** :
  - Ajouter sur les 10 seeds des tests appariés (**Wilcoxon signed-rank** et **Friedman + diagramme de Nemenyi / Critical Difference**) entre DIVA-2 et les baselines.
  - Rapporter systématiquement **PR-AUC** et **TPR @ 5% FPR / FPR @ 95% TPR** en complément du seuil calibré à `80%` de rétention propre.

---

## Priorité Faible — Ingénierie, Latence & Passage à l'Échelle

### 9. Mise à jour du sous-échantillonnage grande échelle (`poc_subsample.py`)
- [ ] **Aligner [poc_subsample.py](file:///home/gabri/internship/diva-2/poc_subsample.py) sur le détecteur `95` features et le seuil calibré** :
  - Extraire les `23` features de [local_cmeasures.py](file:///home/gabri/internship/diva-2/scripts/analysis/local_cmeasures.py) par chunk (au lieu du padding à `0`), aligner `CHUNK_SIZE` sur la distribution de taille de la MetaDB (`N ~ 1 000–1 500` vs `3 000`, les mesures `nodes_per_inst` et `t2` étant sensibles à $N$), et remplacer `BINARY_THRESHOLD = 0.76` par le seuil calibré (`~0.652`).

### 10. Compromis Latence / Précision & Distillation
- [ ] **Quantifier et optimiser le coût d'inférence** :
  - Mesurer précisément les temps d'extraction (`PyMFE` + `local_cmeasures`) et d'inférence (`TabPFN` ~292 Mo vs `HistGradientBoosting` / `LightGBM`).
  - Explorer éventuellement une distillation `TabPFN → GBDT` ou un filtrage en deux temps si un argument d'efficacité computationnelle est souhaité en annexe.

---

## Rédaction, Cohérence & Reproductibilité du Papier *(P3 — Dernière phase)*

### Cohérence Code ↔ Manuscrit
- [ ] **Clarifier la frontière bruit naturel / empoisonnement dans le texte** *(Algorithme 1, Sections II-B / IV-D)* :
  - Aligner le texte sur l'état réel du pipeline où le bruit gaussien (`feature_noise_svm`) et le SLN uniforme (`random_flip_svm`) sont tous deux modélisés en contrôles bénins (`Is_Poisoned = 0`), et intégrer les conclusions de l'ablation SLN (`chantier_4_sln_and_low_rates.md`).
- [ ] **Mettre à jour les spécifications du pipeline dans le manuscrit** :
  - Corriger le décompte des C-Measures (`73` → **`95`** : `72` PyMFE + `23` locales `kDN`/quantiles/marges) et la plage de taux (`5%–30%` → **`1%–15%`**).
  - Aligner toutes les statistiques et figures sur la **moyenne ± écart-type sur les 10 seeds (`42..51`)** (supprimer toute dépendance résiduelle au seul `Seed 42`).
  - Mettre à jour la Section V-C et la matrice de confusion Stage 2 (`cascade_cm_all_data.png`) avec les résultats finaux de [multiclass_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/multiclass_checkpoint.pkl) et la taxonomie révisée.
- [ ] **Calibrer rigoureusement les affirmations (*claims*)** :
  - Remplacer les formulations trop absolues (*"fully model-agnostic / data-agnostic"*) par le périmètre exact validé expérimentalement (modalités couvertes, transfert cross-domaine et cross-backbone, rôle des encodeurs).
  - Présenter de façon nuancée les limites théoriques aux très faibles taux (`1%–2%`), les résultats Stage 2 / OOD et la nature *dirty-label* de l'implémentation `BadNets`.
- [ ] **Corriger les références internes et descriptions** :
  - Corriger `"the training is given in 1"` → `"Algorithm 1"`, uniformiser le nombre de modalités entre Sections II-C et V-B, commenter explicitement les Figures 1 et 5 avant leur apparition, et préciser les bornes effectives OpenML.

### Figures, Tableaux & Reproductibilité
- [ ] **Uniformiser et vectoriser toutes les figures** :
  - Exporter toutes les figures en PDF vectoriel (`format="pdf", bbox_inches="tight"`), notamment la Figure 2 (`meta_db_universal_method_dist`) et la Figure 4 (polices/labels agrandis et noms d'attaques uniformisés via `METHOD_DISPLAY_NAMES`).
  - Intégrer les figures des nouvelles expériences (comparaison baselines SOTA, transfert inter-domaine, attaque adaptative, diagrammes de Critical Difference / ROC comparatives, t-SNE/UMAP).
- [ ] **Publier un manifeste reproductible et nettoyer le dépôt avant soumission** :
  - Générer un manifeste complet des datasets OpenML / Hugging Face (`data/dataset_manifest.csv` avec IDs et critères de sélection), documenter tous les hyperparamètres (`TabPFN`, `pymfe==0.4.3`, `local_cmeasures.py`, variantes exactes/adaptatives) et fournir un script de reproduction de bout en bout des tableaux et figures du papier.
