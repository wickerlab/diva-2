# DIVA-2: Data Poisoning Detection via Dataset Complexity Measures

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Model-TabPFN-brightgreen.svg)](https://github.com/automl/TabPFN)
[![Feature-Extraction](https://img.shields.io/badge/Features-PyMFE-orange.svg)](https://github.com/ealcobaca/pymfe)
[![License](https://img.shields.io/badge/License-Academic-lightgrey.svg)]()

**DIVA-2** (**D**etection of **I**ntrusions and **V**ulnerability **A**ttributions via Complexity Measures) is an adversarial machine learning research framework. It detects training set data poisoning and attributes attack families purely by extracting **dataset-level intrinsic complexity measures (C-Measures)**, bypassing the need to train candidate models on unverified data or inspect millions of individual sample points.

---

## 📌 Key Highlights

- **Model-Free & Test-Set Independent**: Extracts 72 intrinsic complexity measures (PyMFE) directly from datasets without needing a trained target model.
- **Universal Meta-Database**: Over **4,800 datasets** encompassing synthetic distributions, real-world OpenML tabular benchmarks, and binarized Hugging Face image embeddings.
- **Comprehensive Attack Suite**: Evaluates 11 state-of-the-art poisoning attacks across 3 macro-families plus a benign feature noise control.
- **Two-Stage Cascading Pipeline**:
  1. **Stage 1 (Binary Detection)**: Identifies whether a dataset is clean or corrupted using a Prior-Data Fitted Network (**TabPFN**), achieving an **ROC-AUC of 0.884** and robust generalization under Leave-One-Attack-Out (LOAO) regimes.
  2. **Stage 2 (Multiclass Attribution & OOD)**: Identifies the attack family (`Family_SVM`, `Clean_Label`, `Label_Flip`) and flags unseen zero-day attacks as `Out_of_Distribution`.
- **Scalable to Big Data**: Includes chunk-based subsampling (`poc_subsample.py`) enabling fast poisoning detection on datasets exceeding 20,000+ instances.

---

## 🏗️ System Architecture

```text
                                Raw Dataset (Tabular or Image Embeddings)
                                                   │
                                                   ▼
                         ┌──────────────────────────────────────────────────┐
                         │   PyMFE Feature Extraction (72 C-Measures)       │
                         │   - Feature Distribution (Fisher Ratio, F1-F4)   │
                         │   - Neighborhood & Topology (N1-N4, T1)          │
                         │   - Linearity & Boundary (L1-L3)                 │
                         │   - Model-Based & Landmarking (Trees, Elite NN)  │
                         └──────────────────────────────────────────────────┘
                                                   │
                                                   ▼
                                       [Stage 1: Binary Detector]
                                          TabPFN Meta-Model
                                            (Threshold 0.76)
                                            /              \
                                     Clean /                \ Poisoned
                                          ▼                  ▼
                                     [Benign Data]   [Stage 2: Multiclass Classifier]
                                                        TabPFN Family Attributor
                                                               /        \
                                                   Max Prob ≥ 0.60       Max Prob < 0.60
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
├── meta_db_universal.csv             # Master Meta-Database (4,818 datasets × 77 columns)
├── generate_data_folder.py           # Generation & poisoning pipeline orchestrator
├── poc_subsample.py                  # Subsampling proof-of-concept for large datasets (>20k rows)
├── detector.ipynb                    # Stage 1: Binary Poisoning Detection & LOAO/LOFO evaluation
├── multiclass.ipynb                  # Stage 2: Cascading Multiclass Attribution & Zero-Day OOD evaluation
│
├── scripts/                          # Core source code
│   ├── base_poisoner.py              # Abstract base class for attack modules
│   ├── cmeasures.py                  # PyMFE parallel complexity measure extraction engine
│   ├── meta_db.py                    # MetaDB synchronization, filesystem scan & statistics CLI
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
| **`Clean_Label`** | `badnets`, `bullseye_polytope`, `feature_collision`, `learning_to_confuse`, `metapoison`, `poison_frogs`, `witches_brew` | Vision / Tabular | Covert poisoning where labels remain correct, but latent representations are perturbed. |
| **`Label_Flip`** | `alfa_svm`, `random_flip_svm`, `svm_falfa` | Tabular / Vision | Adversarial or stochastic inversion of true class labels. |
| **`clean`** *(Control)* | `clean`, `feature_noise_svm` | All | Benign datasets and datasets injected with non-adversarial Gaussian noise. |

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

### Stage 1: Binary Detection Performance
- **ROC-AUC**: **0.884** across all tested domains.
- **Global LOAO Accuracy**: **79.5%** average accuracy when evaluated against previously unseen attack algorithms.
- **Benign Control Retention**: Correctly classifies **76.2%** of clean and noisy control datasets, verifying that the detector detects adversarial structure rather than random feature noise.

### Stage 2: Multiclass Family Attribution & Zero-Day OOD Performance

| Holdout Poisoner | True Macro-Family | Known Family Acc. | Zero-Day Intra-Family Acc. | Zero-Day OOD Rate | Clean Retention |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `alfa_svm` | `Label_Flip` | 70.70% | 28.95% | 21.05% | 76.21% |
| `art_svm` | `Family_SVM` | 67.17% | 46.27% | **32.84%** | 76.21% |
| `badnets` | `Clean_Label` | 65.41% | **59.26%** | 14.81% | 76.21% |
| `feature_collision`| `Clean_Label` | 61.69% | 0.00% | 12.35% | 76.21% |
| `learning_to_confuse`| `Clean_Label`| 66.19% | 47.22% | 8.33% | 76.21% |
| `metapoison` | `Clean_Label` | 65.74% | **60.71%** | 3.57% | 76.21% |
| `poison_frogs` | `Clean_Label` | 63.96% | **64.00%** | 20.00% | 76.21% |
| `poissvm_svm` | `Family_SVM` | 65.45% | **57.81%** | 12.50% | 76.21% |
| `random_flip_svm` | `Label_Flip` | 72.79% | 29.00% | 18.00% | 76.21% |
| `witches_brew` | `Clean_Label` | 65.08% | **65.38%** | 7.69% | 76.21% |

---

## 🤖 Guide for Autonomous Agents

AI agents and automated tools working on this codebase should consult [AGENTS.md](file:///home/gabriel/Polytechnique/3A/internship/diva-2/AGENTS.md) for strict architectural invariants, execution constraints, and implementation recipes.
