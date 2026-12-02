# DIVA-2: Data Poisoning Detection via Dataset Complexity Measures

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Model-TabPFN-brightgreen.svg)](https://github.com/automl/TabPFN)
[![Feature-Extraction](https://img.shields.io/badge/Features-PyMFE-orange.svg)](https://github.com/ealcobaca/pymfe)
[![License](https://img.shields.io/badge/License-Academic-lightgrey.svg)]()

**DIVA-2** (**D**etection of **I**ntrusions and **V**ulnerability **A**ttributions via Complexity Measures) is an adversarial machine learning research framework. It detects training set data poisoning and attributes attack families purely by extracting **dataset-level intrinsic complexity measures (C-Measures)**, bypassing the need to train candidate models on unverified data or inspect millions of individual sample points.

---

## 📌 Key Highlights

- **Model-Free & Test-Set Independent**: Extracts **95 intrinsic complexity measures** (`72` PyMFE + `23` local `kDN`/quantile measures) directly from datasets without needing a trained target model.
- **Universal Meta-Database**: **5,037 datasets** (`N >= 100`, poisoning rates `1%–15%`) encompassing synthetic distributions, real-world OpenML tabular benchmarks, and binarized Hugging Face image embeddings.
- **Comprehensive Attack Suite**: Evaluates 9 active adversarial poisoning attacks across 3 macro-families alongside benign controls (`feature_noise_svm` and uniform `random_flip_svm` / SLN).
- **Two-Stage Cascading Pipeline**:
  1. **Stage 1 (Binary Detection)**: Identifies whether a dataset is clean or corrupted using a Prior-Data Fitted Network (**TabPFN**), achieving an **ROC-AUC of 0.851** (`0.864` on the minimum viable attack regime where `art_svm`/`poissvm_svm` $\ge 5\%$) and `81.7%` clean retention.
  2. **Stage 2 (Multiclass Attribution & OOD)**: Identifies the attack family (`Family_SVM`, `Clean_Label`, `Label_Flip`) with **67.8% 4-class pipeline accuracy** and flags unseen zero-day attacks as `Out_of_Distribution`.
- **Scalable to Big Data**: Includes chunk-based subsampling (`poc_subsample.py`) enabling fast poisoning detection on datasets exceeding 20,000+ instances.

---

## 🏗️ System Architecture

```text
                                Raw Dataset (Tabular or Image Embeddings)
                                                   │
                                                   ▼
                         ┌──────────────────────────────────────────────────┐
                         │   Feature Extraction (95 C-Measures)             │
                         │   - 72 PyMFE (Fisher, N1-N4, L1-L3, Trees/NN)    │
                         │   - 23 Local kDN / Quantiles / Centroid Margins  │
                         └──────────────────────────────────────────────────┘
                                                   │
                                                   ▼
                                       [Stage 1: Binary Detector]
                                          TabPFN Meta-Model
                                       (Calibrated τ_bin ≈ 0.652)
                                            /              \
                                     Clean /                \ Poisoned
                                          ▼                  ▼
                                     [Benign Data]   [Stage 2: Multiclass Classifier]
                                                        TabPFN Family Attributor
                                                               /        \
                                                   Max Prob ≥ τ_ood       Max Prob < τ_ood
                                                             /            \
                                                            ▼              ▼
                                                [Family Attribution]  [Out-of-Distribution]
                                                - Family_SVM          (Zero-Day Attack)
                                                - Clean_Label
                                                - Label_Flip
```

---

## 📁 Repository Structure

```text
diva-2/
├── AGENTS.md                         # Detailed system manual and instructions for AI agents
├── README.md                         # Project documentation and benchmarks
├── environment.yml                   # Conda environment definition (diva)
├── requirements.txt                  # Complete Python dependencies
│
├── meta_db_universal.csv             # Master Meta-Database (5,037 datasets × 100 columns, 1%–15%)
├── generate_data_folder.py           # Generation & poisoning pipeline orchestrator
├── poc_subsample.py                  # Subsampling proof-of-concept for large datasets (>20k rows)
├── detector.ipynb                    # Stage 1: Binary Poisoning Detection & LOAO/LOFO evaluation
├── multiclass.ipynb                  # Stage 2: Cascading Multiclass Attribution & Zero-Day OOD evaluation
│
├── scripts/                          # Core source code
│   ├── base_poisoner.py              # Abstract base class for attack modules
│   ├── benchmark_utils.py            # Shared splits, mappings, and GroupKFold threshold calibration
│   ├── cmeasures.py                  # PyMFE parallel complexity measure extraction engine
│   ├── meta_db.py                    # MetaDB sync, identical-to-clean guard & statistics CLI
│   ├── rebuild_low_rates_metadb.py   # Resumable MetaDB builder for 1%–15% uniform rates
│   ├── retrain_checkpoints.py        # Resumable 10-seed Stage 1 & Stage 2 retraining runner
│   ├── analysis/
│   │   └── local_cmeasures.py        # 23 vectorized local kDN/quantile/centroid features
│   ├── utils/
│   │   ├── plots.py                  # Visualization functions (ROC, heatmaps, confusion matrices)
│   │   ├── utils.py                  # I/O, binarization, format conversion helpers
│   │   └── balance_metapoison.py     # Metapoison dataset balancing
│   ├── data_generator/               # Dataset collection & embedding scrapers
│   │   ├── openml_fetcher.py         # OpenML tabular dataset collector
│   │   ├── hf_dataset_scraper.py     # Hugging Face image dataset sizer & scraper
│   │   ├── image_fetcher.py          # ResNet embedding extractor for vision tasks
│   │   └── download_raw_datasets.py  # Bulk image downloader
│   └── poisoner/                     # Poisoning attack implementations
│       ├── badnets/                  # Backdoor trigger insertion
│       ├── bullseye_polytope/        # Convex polytope clean-label poisoning
│       ├── learning_to_confuse/      # Autoencoder-based confusion poisoning
│       ├── metapoison/               # Bilevel gradient meta-poisoning
│       ├── poison_frogs/             # Targeted feature collision
│       ├── svm_alfa/                 # Adversarial Label Flip Attack (ALFA)
│       ├── svm_art/                  # Adversarial Robustness Toolbox SVM attack
│       ├── svm_biggio/               # Gradient-based SVM poisoning (Biggio et al.)
│       ├── svm_falfa/                # Fast Adversarial Label Flip Attack
│       ├── svm_feature_collision/    # Intermediate representation collision
│       ├── svm_featurenoiseinjection/# Benign feature noise injection (control baseline)
│       ├── svm_poissvm/              # PoisSVM optimization attack
│       └── svm_randomlabelflip/      # Uniform random label flip
│
├── data/                             # Data storage and artifacts
│   ├── binary_detector.joblib        # Pre-trained Stage 1 binary TabPFN classifier
│   ├── clean_data/                   # Clean base datasets
│   ├── poisoned_data/                # Poisoned datasets organized by attack method
│   ├── raw_images/                   # Cached vision embeddings (.pt)
│   ├── plots_detector/               # Binary detector benchmark figures
│   ├── plots_multiclass/             # Multiclass confusion matrices & OOD curves
│   └── plots_metadb/                 # Meta-database distribution heatmaps
│
├── results/                          # Checkpoints for instant evaluation & plotting
│   ├── detector_checkpoint.pkl       # 10-seed LOAO/LOFO evaluation results
│   └── multiclass_checkpoint.pkl     # Two-stage cascade & zero-day holdout results
│
└── clean_test/                       # Legacy meta-learning experiments and early benchmarks
    ├── README.md
    ├── new_metalearner.py
    └── testv2.py
```

---

## 🛡️ Attack Taxonomy & Families

Attacks in DIVA-2 are categorized into three distinct adversarial families, alongside a benign control:

| Macro-Family | Attacks Included | Target Modality | Description |
| :--- | :--- | :--- | :--- |
| **`Family_SVM`** | `art_svm`, `poissvm_svm`, `svm_biggio` | Tabular | Optimization & gradient attacks targeting SVM decision hyperplanes. |
| **`Clean_Label`** | `bullseye_polytope`, `feature_collision`, `learning_to_confuse`, `metapoison`, `poison_frogs`, `witches_brew` | Vision / Tabular | Covert poisoning where labels remain correct, but latent representations are perturbed. |
| **`Label_Flip`** | `alfa_svm`, `badnets`, `svm_falfa` | Tabular / Vision | Adversarial label inversion and dirty-label backdoors. |
| **`clean`** *(Control)* | `clean`, `feature_noise_svm`, `random_flip_svm` | All | Benign datasets, Gaussian feature noise, and uniform stochastic label noise (SLN). |

---

## 🚀 Getting Started

### Prerequisites & Setup

1. **Clone the repository**:
   ```bash
   git clone <repo-url> diva-2
   cd diva-2
   ```

2. **Create and activate the Conda environment**:
   ```bash
   conda env create -f environment.yml
   conda activate diva
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Hardware Specifications
Testing and evaluation were performed on:
- **CPU**: 13th Gen Intel® Core™ i7-13620H (10 Cores, 16 Threads)
- **RAM**: 16 GB
- **GPU**: NVIDIA GeForce RTX 3050 (6 GB VRAM, CUDA 13.0)
- **OS**: Linux Mint 22.2 / Ubuntu-compatible Linux

---

## 📊 Core Workflows

### 1. Exploring Evaluation Results (Zero-Retrain Mode)
The repository includes precomputed 10-seed evaluation checkpoints in `results/`. You can immediately inspect, analyze, and regenerate all publication figures without re-running heavy TabPFN training:

- Open and run **[detector.ipynb](file:///home/gabriel/Polytechnique/3A/internship/diva-2/detector.ipynb)** to visualize:
  - Global accuracy across poisoning rates ($0.05$ to $0.30$)
  - Standalone ROC curves and AUC scores
  - Leave-One-Attack-Out (LOAO) and Leave-One-Family-Out (LOFO) generalization bars
  - Decision threshold sensitivity curves ($\tau = 0.0 \to 1.0$)
- Open and run **[multiclass.ipynb](file:///home/gabriel/Polytechnique/3A/internship/diva-2/multiclass.ipynb)** to visualize:
  - Two-stage cascade confusion matrices
  - OOD rejection rate vs. confidence threshold curves
  - Zero-day holdout evaluation table

### 2. Inspecting and Syncing the Meta-Database
The CLI utility `scripts.meta_db` allows you to inspect statistics or synchronize newly generated CSV files:

```bash
# Print database breakdown, class balance, and generate distribution plots:
python -m scripts.meta_db stats --db_path meta_db_universal.csv

# Scan filesystem for new datasets, extract C-Measures in parallel, and update the DB:
python -m scripts.meta_db sync --db_path meta_db_universal.csv --workers 4
```

### 3. Generating New Datasets & Attacks
To generate new synthetic datasets, download OpenML benchmarks, binarize Hugging Face image embeddings, and run poisoning attacks:

```bash
python generate_data_folder.py
```

### 4. Running Subsampled Inference on Large Datasets (>20k rows)
For large-scale datasets, run the chunked subsampling detector:

```bash
python poc_subsample.py
```

---

## 📈 Benchmark Results

### Stage 1: Binary Detection Performance (`1%–15%`, `95` features, `10` seeds)
- **ROC-AUC**: **0.851 ± 0.027** across all rates (`1%–15%`), and **0.864 ± 0.029** on the minimum viable attack regime (`art_svm` & `poissvm_svm` $\ge 5\%$).
- **Global Accuracy / LOAO**: **75.9% ± 2.1%** (`74.4%–75.6%` in Leave-One-Attack-Out).
- **Benign Control Retention**: Correctly classifies **81.7% ± 4.4%** of clean and benign control datasets (`feature_noise_svm` and uniform `random_flip_svm` / SLN).

### Stage 2: Multiclass Family Attribution & Zero-Day OOD Performance (`67.8%` 4-class pipeline acc.)

| Holdout Poisoner | True Macro-Family | Known Family Acc. | Zero-Day Intra-Family Acc. | Zero-Day OOD Rate | Clean Retention |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `alfa_svm` | `Label_Flip` | 65.62% | 4.27% | 6.75% | 86.73% |
| `art_svm` | `Family_SVM` | 56.97% | **50.58%** | 5.47% | 83.74% |
| `badnets` | `Label_Flip` | 61.67% | 12.29% | 7.35% | 83.75% |
| `feature_collision`| `Clean_Label` | 55.16% | 0.00% | **13.76%** | 82.94% |
| `learning_to_confuse`| `Clean_Label`| 55.81% | **49.57%** | 5.56% | 83.58% |
| `metapoison` | `Clean_Label` | 58.25% | 8.70% | 5.39% | 83.87% |
| `poison_frogs` | `Clean_Label` | 55.63% | **63.78%** | 10.33% | 82.18% |
| `poissvm_svm` | `Family_SVM` | 57.81% | **45.50%** | 10.53% | 84.00% |
| `witches_brew` | `Clean_Label` | 57.05% | **42.63%** | 9.09% | 82.95% |

---

## 🤖 Guide for Autonomous Agents

AI agents and automated tools working on this codebase should consult [AGENTS.md](file:///home/gabriel/Polytechnique/3A/internship/diva-2/AGENTS.md) for strict architectural invariants, execution constraints, and implementation recipes.
