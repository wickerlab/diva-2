# AGENTS.md — AI Agent & Developer Reference Guide for DIVA-2

> **Repository**: [diva-2](file:///home/gabriel/Polytechnique/3A/internship/diva-2)  
> **Scientific Domain**: Adversarial Machine Learning, Data Poisoning Detection, Meta-Learning, Dataset Complexity Measures  
> **Target Audience**: AI Agents (Antigravity, Cursor, Copilot, autonomous subagents) and Core Contributors

---

## 1. Executive Summary & Core Concept

**DIVA-2** (**D**etection of **I**ntrusions and **V**ulnerability **A**ttributions via Complexity Measures) is a meta-learning framework designed to detect adversarial data poisoning and classify attack families without training models on unverified data or relying on test accuracy drops.

### The Scientific Thesis
Standard data poisoning defenses usually require:
1. Training an unverified model and monitoring test set degradation (which fails against clean-label or targeted attacks), or
2. High-dimensional inspection of every training sample (computationally prohibitive for big data).

**DIVA-2 solves this by analyzing the intrinsic geometry and complexity of datasets**:
- Datasets are summarized into **95 Intrinsic Complexity Measures (C-Measures)**: **72 PyMFE features** (feature distribution, linearity, neighborhood graph topologies, model-based tree landmarks) plus **23 vectorized local `kDN`/quantile/centroid measures** ([local_cmeasures.py](file:///home/gabri/internship/diva-2/scripts/analysis/local_cmeasures.py)).
- A Prior-Data Fitted Network (**TabPFN**) is trained on these complexity vectors across a meta-database of clean, poisoned, and benign-noise datasets (`1%–15%` rates, $N \ge 100$).
- **Two-Stage Cascading Pipeline**:
  - **Stage 1 (Binary Detector)**: Predicts whether a dataset is clean or poisoned (GroupKFold-calibrated decision threshold targeting 80% clean retention: $\tau_{\text{bin}} \approx 0.652$).
  - **Stage 2 (Multiclass Family Attribution + OOD)**: Categorizes poisoned datasets into macro-families (`Family_SVM`, `Clean_Label`, `Label_Flip`) and flags unseen zero-day attacks as `Out_of_Distribution` when maximum posterior probability $< \tau_{\text{ood}}$ ($\approx 0.583$).

---

## 2. Environment & Execution Guidelines

### Python Environment
- **Conda Environment**: `diva`
- **Default Python Executable**: `/home/gabriel/miniconda3/envs/diva/bin/python`
- **Base Python Version**: `3.10.20`
- **CUDA Version**: `13.0` (NVIDIA Driver `580.159.03`, GPU: RTX 3050)

> [!IMPORTANT]
> **Do not use system `python3`!** Always use the active conda environment Python:
> ```bash
> # Either activate the conda environment:
> conda activate diva
> 
> # Or invoke the Python binary directly:
> /home/gabriel/miniconda3/envs/diva/bin/python -m <module>
> ```

### Module Invocation Rule
Always run scripts as Python modules from the repository root:
```bash
# Correct:
/home/gabriel/miniconda3/envs/diva/bin/python -m scripts.meta_db stats

# Incorrect (will trigger ModuleNotFoundError: No module named 'scripts'):
python scripts/meta_db.py stats
```

---

## 3. Core Operational Directives & Git Rules

### Git Branch Rule
> [!IMPORTANT]
> **Branche de travail obligatoire :** Sur GitHub et en local, on travaille **toujours** sur la branche `better_pipeline`. Ne jamais basculer ou merger sur une autre branche sans instruction explicite.

### Directives de Développement et d'Agent

1. **CODE FIRST & SYNCHRONISATION DOCUMENTAIRE CIBLÉE :**
   - Toute fonctionnalité ou correction doit être **implémentée dans le code source (`src/` / `scripts/`)**.
   - **Mise à jour de `README.md` et `AGENTS.md` :** autorisée et requise **uniquement** lorsqu'une fonctionnalité a été **implémentée, modifiée ou supprimée** (ou si un nouveau service/fichier structurel est introduit dans `src/`). Interdite pour les petites tâches (corrections de bugs mineurs, ajustements cosmétiques, micro-refactoring).

2. **COMMITS ATOMIQUES SYSTÉMATIQUES :**
   - Chaque commit Git doit être **strictement atomique** (une seule responsabilité logique, autonome, auto-contenu et validé par les tests).
   - Ne mélangez jamais plusieurs évolutions indépendantes, du refactoring cosmétique et des corrections de bugs dans un même commit.
   - Privilégiez des messages de commit explicites et conventionnels (ex: `feat(...)`, `fix(...)`, `docs(...)`, `refactor(...)`, `test(...)`).

3. **NAVIGATION AST, ÉCONOMIE DE TOKENS & VITESSE :**
   - **Outils de recherche rapides obligatoires (`fd`/`fdfind`, `rg`, `ast-grep`) :** N'utilisez jamais `find`, `grep` ou `cat` sur des fichiers entiers pour explorer le code. Utilisez exclusivement :
     - **`fdfind`** (ou `fd`) pour localiser des fichiers (ex: `fdfind -e ts -e tsx Stock src/` ou `fdfind -e py scripts/`).
     - **`rg`** (`ripgrep`) pour rechercher du texte ou des imports rapidement (ex: `rg -n "handleVocabularyCascade" src/` ou `rg -n "compute_cmeasures" scripts/`).
     - **`ast-grep`** (`sg`) pour cibler la structure syntaxique (fonctions, hooks, classes, props, interfaces) sans lire tout le fichier (ex: `sg -p 'const { $$$ } = useTheme()' -l tsx src/` ou `sg -p 'class $NAME(BasePoisoner): $$$' scripts/`).
   - **Respect strict de `.geminiignore` :** Ne lisez **jamais** les fichiers de seed massifs (`src/data/initialRecipes.ts`, `package-lock.json`) sauf instruction explicite. Pour connaître la structure des données, lisez uniquement `src/types/`.
   - **Éditions chirurgicales :** Utilisez des patchs ciblés. Ne réécrivez jamais un fichier entier pour modifier quelques lignes.
   - **Réponses concises :** Pas de longs préambules ni de résumés narratifs. En fin de tâche, listez uniquement les fichiers modifiés et le statut des tests en 3 à 5 lignes maximum.

---

## 4. Repository Architecture & File Map

```text
diva-2/
├── AGENTS.md                         # This file: definitive guide for AI agents & contributors
├── README.md                         # Project overview, quickstart, and scientific results
├── environment.yml                   # Minimal Conda environment specification (diva, py3.10)
├── requirements.txt                  # Full pip dependencies (TabPFN, PyMFE, PyTorch, OpenML)
│
├── meta_db_universal.csv             # Centralized Meta-Database: 5,037 datasets × 100 columns (1%–15%, N >= 100)
│
├── detector.ipynb                    # Stage 1: Binary Poisoning Detection benchmark (LOAO / LOFO)
├── multiclass.ipynb                  # Stage 2: Cascading Multiclass Family & OOD Zero-Day benchmark
├── generate_data_folder.py           # Synthetic generator, OpenML/HF fetcher & multi-poison orchestrator
├── poc_subsample.py                  # PoC for large dataset detection (>20k rows) via chunking
│
├── clean_test/                       # Historical & experimental meta-learner playground
│   ├── README.md                     # Initial project conceptual overview
│   ├── new_metalearner.py            # Regression meta-learner with Aim logging
│   └── testv2.py                     # Baseline evaluation on standard datasets (MNIST, Spambase, etc.)
│
├── scripts/                          # Core codebase package
│   ├── __init__.py
│   ├── base_poisoner.py              # Base class for all adversarial attack implementations
│   ├── benchmark_utils.py            # Shared splits, FAMILY_MAPPING, and GroupKFold threshold calibration
│   ├── cmeasures.py                  # PyMFE extraction engine with PyArrow CSV acceleration & pruning
│   ├── meta_db.py                    # MetaDB sync, identical-to-clean guard, PyMFE batch computation & stats
│   ├── rebuild_low_rates_metadb.py   # Resumable MetaDB builder for uniform 1%–15% poisoning rates
│   ├── retrain_checkpoints.py        # Resumable 10-seed Stage 1 & Stage 2 retraining script
│   ├── analysis/
│   │   └── local_cmeasures.py        # 23 vectorized local kDN/quantile/centroid features
│   ├── utils/
│   │   ├── utils.py                  # Data I/O, binarization, format conversion utilities
│   │   ├── plots.py                  # Visualization utilities (heatmaps, confusion matrices, ROC)
│   │   └── balance_metapoison.py     # Metapoison dataset balancing
│   ├── data_generator/               # Ingestion engines for tabular and vision benchmarks
│   │   ├── openml_fetcher.py         # OpenML dataset scraper & binary standardizer
│   │   ├── hf_dataset_scraper.py     # Hugging Face image dataset sizer & scraper
│   │   ├── image_fetcher.py          # Vision embedder (ResNet latent feature binarizer)
│   │   └── download_raw_datasets.py  # Bulk raw image dataset loader
│   ├── poisoner/                     # Poisoning attack implementations (subclasses of BasePoisoner)
│   │   ├── badnets/                  # Clean-label / Backdoor trigger insertion
│   │   ├── bullseye_polytope/        # Polytope-based clean-label attack
│   │   ├── learning_to_confuse/      # Autoencoder-based confusion poisoning
│   │   ├── metapoison/               # Bilevel optimization meta-poisoning
│   │   ├── poison_frogs/             # Targeted feature-collision backdoor attack
│   │   ├── svm_alfa/                 # Adversarial Label Flip Attack (ALFA)
│   │   ├── svm_art/                  # Adversarial Robustness Toolbox SVM poisoning
│   │   ├── svm_biggio/               # Gradient-based SVM poisoning (Biggio et al.)
│   │   ├── svm_falfa/                # Fast Adversarial Label Flip Attack
│   │   ├── svm_feature_collision/    # Feature collision poisoning
│   │   ├── svm_featurenoiseinjection/# Benign feature noise injection (control baseline)
│   │   ├── svm_poissvm/              # PoisSVM optimization attack
│   │   └── svm_randomlabelflip/      # Uniform random label noise
│   └── witches_brew/                 # Witches' Brew clean-label gradient alignment attack
│
├── data/                             # Data artifacts & storage
│   ├── binary_detector.joblib        # Pre-trained Stage 1 TabPFN binary classifier checkpoint
│   ├── clean_data/                   # Stored clean base datasets (CSV format)
│   ├── poisoned_data/                # Generated poisoned datasets organized by attack method
│   ├── raw_images/                   # Cached PyTorch vision embeddings (.pt)
│   ├── plots_detector/               # Evaluation figures for Stage 1 binary detection
│   ├── plots_multiclass/             # Confusion matrices, OOD curves & tables for Stage 2
│   └── plots_metadb/                 # Meta-database distribution and rate heatmaps
│
└── results/                          # Precomputed evaluation caches for zero-retrain plot generation
    ├── detector_checkpoint.pkl       # 10-seed LOAO/LOFO evaluation results for detector.ipynb
    └── multiclass_checkpoint.pkl     # Two-stage cascade & zero-day holdout results for multiclass.ipynb
```

---

## 5. Attack Taxonomy & Family Hierarchy

DIVA-2 organizes 11 adversarial attacks and 1 benign control into 3 macro-families:

| Method Name in MetaDB | Macro-Family | Target Modality | Attack Mechanism |
| :--- | :--- | :--- | :--- |
| `art_svm` | `Family_SVM` | Tabular | Adversarial Robustness Toolbox heuristic SVM poisoning |
| `poissvm_svm` | `Family_SVM` | Tabular | Optimization-based SVM decision boundary perturbation |
| `badnets` | `Label_Flip` *(Dirty-Label Backdoor)* | Vision Embeddings | Trigger pattern insertion with label flip |
| `bullseye_polytope` | `Clean_Label` | Vision Embeddings | Convex polytope encirclement in latent feature space |
| `learning_to_confuse` | `Clean_Label` | Vision Embeddings | Autoencoder latent confusion injection |
| `metapoison` | `Clean_Label` | Vision Embeddings | Unrolled multi-step bilevel optimization clean-label attack |
| `poison_frogs` | `Clean_Label` | Vision Embeddings | Feature collision against target instance |
| `witches_brew` | `Clean_Label` | Vision Embeddings | Gradient matching clean-label poisoning |
| `feature_collision` | `Clean_Label` | Tabular | Induces intermediate representation collision |
| `alfa_svm` | `Label_Flip` | Tabular / Vision | Adversarial optimization of label flipping |
| `random_flip_svm` | `clean` *(Control)* | Tabular / Vision | Random uniform label noise injection (SLN) |
| `feature_noise_svm` | `clean` *(Control)* | Tabular / Vision | Gaussian noise added to features without flipping labels |

> [!NOTE]
> **Benign Controls**: In [benchmark_utils.py](file:///home/gabri/internship/diva-2/scripts/benchmark_utils.py), both `feature_noise_svm` and `random_flip_svm` (uniform SLN) are re-labeled as `clean` (`Is_Poisoned = 0`). This ensures that the detector learns actual adversarial poisoning rather than triggering on benign feature or label noise.

---

## 6. Intrinsic Complexity Measures (C-Measures) Reference

DIVA-2 uses **72 PyMFE features** extracted exclusively from the dataset's features and binary labels:
- **Feature Distribution (`f1`, `f2`, `f3`, `f4`, etc.)**: Maximum Fisher's discriminant ratio, directional overlap, feature efficiency.
- **Neighborhood & Topology (`n1`, `n2`, `n3`, `n4`, `t1`, etc.)**: Fraction of borderline points, intra/inter-class nearest neighbor distance ratios, hypersphere coverage.
- **Linearity (`l1`, `l2`, `l3`)**: Linear classifier error, distance to separating hyperplane.
- **Model-Based & Landmarking (`best_node`, `worst_node`, `elite_nn`, `tree_depth`, `tree_imbalance`, `tree_shape`, `var_importance`)**: Decision tree depth, node purity, landmark classifier performances.

### Extraction Rules (`scripts/cmeasures.py`)
- **Fast CSV parsing**: PyArrow multi-threaded reader converts CSVs directly to numpy arrays.
- **Pruning**: Datasets with $\ge 20,000$ samples or $\ge 10,000$ features are skipped to prevent memory exhaustion.
- **Label Normalization**: Labels are automatically normalized to binary $\{0, 1\}$.

---

## 7. Key Agent Workflows

### Workflow 1: Inspecting Database Statistics & Syncing
When new CSV files are generated under `data/clean_data` or `data/poisoned_data`:
```bash
# 1. Inspect current database statistics:
/home/gabriel/miniconda3/envs/diva/bin/python -m scripts.meta_db stats --db_path meta_db_universal.csv

# 2. Sync new filesystem CSVs into the MetaDB (extracts C-Measures with parallel workers):
/home/gabriel/miniconda3/envs/diva/bin/python -m scripts.meta_db sync --db_path meta_db_universal.csv --workers 4
```

### Workflow 2: Generating Synthetic and Poisoned Datasets
To create new synthetic tabular datasets, fetch OpenML/HuggingFace datasets, and apply attacks:
```bash
/home/gabriel/miniconda3/envs/diva/bin/python generate_data_folder.py
```
*Note: This script uses parallel execution to apply attacks across configured poisoning rates ($0.05$ to $0.30$).*

### Workflow 3: Running Benchmark Evaluation & Re-Plotting
Both `detector.ipynb` and `multiclass.ipynb` have their heavy TabPFN 10-seed training loops commented out by default, loading serialized checkpoints from `results/*.pkl`:
- **`detector.ipynb`**:
  - Checkpoint: `results/detector_checkpoint.pkl`
  - Model: `data/binary_detector.joblib`
  - Generates: `data/plots_detector/loao_target_centric_summary.png`, `standalone_roc_curve.png`, `accuracy_vs_threshold_steps.png`, `accuracy_all_train_per_method.png`.
- **`multiclass.ipynb`**:
  - Checkpoint: `results/multiclass_checkpoint.pkl`
  - Generates: `data/plots_multiclass/cascade_cm_all_data.png`, `cascade_cm_holdouts.png`, `ood_rate_vs_threshold_per_family.png`, `holdout_accuracies_table.csv`.

> [!TIP]
> To reproduce or rerun plots without retrain overhead, execute the notebook cells sequentially using the existing checkpoints. Only uncomment the training blocks if you intend to re-train the TabPFN models from scratch.

### Workflow 4: Adding a New Attack Method
To implement a new poisoning attack:
1. Create a subfolder under `scripts/poisoner/<new_attack_name>/`.
2. Inherit from `BasePoisoner` in [scripts/base_poisoner.py](file:///home/gabriel/Polytechnique/3A/internship/diva-2/scripts/base_poisoner.py):
   ```python
   from scripts.base_poisoner import BasePoisoner

   class NewPoisoner(BasePoisoner):
       def __init__(self, base_folder="data"):
           super().__init__(name="new_attack_name", base_folder=base_folder)

       def apply_poisoning(self, file_path, advx_range):
           # 1. Read clean dataset
           # 2. Generate poisoned variants for rate in advx_range
           # 3. Save to self.poisoned_dir
           # 4. Return list of metadata dicts
           return [{"Path": p, "Data": d, "Method": self.name, "Rate": r, "Is_Poisoned": 1}]
   ```
3. Register the class in `POISONER_MAP` and `MODALITY_CONFIG` in [generate_data_folder.py](file:///home/gabriel/Polytechnique/3A/internship/diva-2/generate_data_folder.py).
4. Assign its macro-family in `family_mapping` inside `multiclass.ipynb` and `FAMILY_MAPPING` inside `detector.ipynb`.
5. Run `generate_data_folder.py` and sync the MetaDB via `python -m scripts.meta_db sync`.

### Workflow 5: Evaluating Large Datasets via Subsampling
For datasets exceeding TabPFN's context window or PyMFE's complexity limit (>20k rows):
```bash
/home/gabriel/miniconda3/envs/diva/bin/python poc_subsample.py
```
This partitions the dataset into 3,000-instance chunks, computes complexity vectors per chunk, queries `data/binary_detector.joblib`, and aggregates predictions across slices.

---

## 8. Critical Pitfalls & Invariants for Agents

| Rule | Rationale |
| :--- | :--- |
| **Data Leakage Guard** | Always group by `BaseGroup` using `extract_base_dataset_name` before splitting train/test. Multi-rate attacked variants and image pairs must never span across train and test sets. |
| **TabPFN Limits** | TabPFN operates on in-context tabular transformers. Do not pass $>10,000$ samples or $>100$ features directly into `TabPFNClassifier.fit()`. The 72 C-measures are within this limit. |
| **Threshold Calibration** | Do not change the binary threshold $\tau = 0.76$ or OOD threshold $\tau_{\text{OOD}} = 0.60$ without running full threshold sweep validation (cell 17 in `detector.ipynb`). |
| **Handling NaN values** | Always run `df[feature_cols] = df[feature_cols].fillna(0)` before model ingestion, as certain edge C-measures (e.g. standard deviations on degenerate features) can yield `NaN`. |
| **Git Large File Caution** | `data/binary_detector.joblib` is ~280MB and `meta_db_universal.csv` is ~5.7MB. Do not stage unnecessary large model dumps or temporary data directories to Git. |

---

## 9. Summary of Benchmark Results

- **Stage 1 (Binary Detector, `1%–15%`, `95` features, `10` seeds)**:
  - **Overall ROC-AUC**: `0.851 ± 0.027` (`0.864 ± 0.029` on the minimum viable regime `art_svm` & `poissvm_svm` $\ge 5\%$)
  - **All-Data / LOAO Accuracy**: `75.9% ± 2.1%` (`74.4%–75.6%` in LOAO)
  - **Clean Retention**: `81.7% ± 4.4%` true negative rate on clean, feature-noise, and uniform SLN controls
- **Stage 2 (Multiclass Cascade & OOD)**:
  - **4-Class Pipeline Accuracy**: `67.8% ± 2.7%` (`clean: 81.5%`, `Clean_Label: 75.5%`, `Family_SVM: 59.8%`, `Label_Flip: 26.0%`)
  - **Zero-Day OOD Detection**: Up to `13.8%` flagged as OOD (`feature_collision`) and `42.6%–63.8%` intra-family attribution on unseen structured attacks (`poison_frogs`, `art_svm`, `learning_to_confuse`, `poissvm_svm`, `witches_brew`).
