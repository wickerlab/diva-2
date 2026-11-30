# Chantier 7 — Renforcement de `witches_brew` & `learning_to_confuse` (Option a)

> **Artefacts mis à jour :**
> - Générateurs : [gradient_matching.py](file:///home/gabri/internship/diva-2/scripts/witches_brew/utils/gradient_matching.py), [witches_brew_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/witches_brew/witches_brew_generate_metadb.py), [learning_to_confude_generate_metadb.py](file:///home/gabri/internship/diva-2/scripts/poisoner/learning_to_confuse/learning_to_confude_generate_metadb.py)
> - Base & caches : [meta_db_universal.csv](file:///home/gabri/internship/diva-2/meta_db_universal.csv) (`4818 × 77`), [results/acc_drop_full.csv](file:///home/gabri/internship/diva-2/results/acc_drop_full.csv), [data/acc_drop_cache.json](file:///home/gabri/internship/diva-2/data/acc_drop_cache.json)
> - Modèles & checkpoints : [data/binary_detector.joblib](file:///home/gabri/internship/diva-2/data/binary_detector.joblib), [results/detector_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/detector_checkpoint.pkl), [results/multiclass_checkpoint.pkl](file:///home/gabri/internship/diva-2/results/multiclass_checkpoint.pkl)

---

## 1. Cause physique de la faiblesse initiale & corrections appliquées

Les tenseurs bruts Vision (`data/raw_images/*.pt`) sont normalisés ImageNet (`min = -2.118`, `max = +2.640`, écart-type $\sigma \approx 0.226$), ce qui rendait les budgets précédents (`16/255 = 0.0627` dans `witches_brew`, `0.15` dans `learning_to_confuse`) 2× à 4.5× plus faibles que le budget standard $16/255$ en espace pixel ($\epsilon_{\text{norm}} \approx (16/255)/0.226 \approx 0.28$, déjà utilisé par `metapoison`), et les deux attaques ciblaient une tête linéaire simple figée (`nn.Linear(512, 2)`).

1. **`witches_brew` (`244` CSV sur `210` datasets Vision régénérés en `877.3s`)** :
   - Surrogate non linéaire **MLP 2 couches (`512 → 128 → 2`, ReLU)** entraîné 150 epochs (`Adam lr=5e-3, weight_decay=1e-4`).
   - Signed-PGD calibré en espace normalisé (`epsilon=0.28`, `steps=90`, décroissance cosinus `lr=0.04 → 0.004`), alignement du gradient de `mlp_head` sur $\le 3$ groupes de cibles par classe avec contrôle déterministe (`hashlib.md5`, `torch.Generator`, `fork_rng`, `_deterministic_cudnn`).
2. **`learning_to_confuse` (`261` CSV sur `225` datasets Vision régénérés en `497.7s`)** :
   - Surrogate **MLP 2 couches (`512 → 128 → 2`, ReLU)** + `ResidualAE` élargi (`64` canaux convolutifs sans saturation `Tanh` avant projection `[-0.28, 0.28]`).
   - Objectif combinant entropie croisée vers la classe opposée (`mlp_head`) et alignement cosinus (`3.0 × (1 - cos)`) vers le plus proche voisin réel de classe opposée en espace `ResNet-18` normalisé (`55` epochs AE + `25` pas de raffinement `Adam`).

---

## 2. Impact aval mesuré (`results/acc_drop_full.csv`, `961` groupes)

| Méthode | `LinSVM_Acc_Drop` (Avant → Après) | `RBF_Acc_Drop` (Avant → Après) |
| :--- | :---: | :---: |
| **`witches_brew`** | `0.62%` → **`5.16%`** | `0.18%` → **`1.29%`** |
| **`learning_to_confuse`** | `3.67%` → **`5.99%`** | `0.92%` → **`3.49%`** |

Sur pilote de `5` datasets Vision à `rate = 0.20`, `witches_brew` atteint désormais **`56.19%` d'`ASR_Flipped`** et un déplacement latent `Mean_Latent_L2 = 15.44` (contre `2.3%–5.3%` et `~8.5` auparavant).

---

## 3. Impact sur les benchmarks DIVA-X (`10` seeds `42..51`)

### Stage 1 — Détection binaire ([detector.ipynb](file:///home/gabri/internship/diva-2/detector.ipynb))

| Métrique (10 seeds, All-Data `Holdout='None'`) | Avant | Après | Écart |
| :--- | :---: | :---: | :---: |
| **Global Accuracy** | `0.8027` | **`0.8534 ± 0.0090`** | **`+5.07 pts`** |
| **Global ROC-AUC** | `0.8910` | **`0.9233 ± 0.0118`** | **`+3.23 pts`** |
| **Clean Retention** ($\tau_{\text{bin}} = 0.7506 \pm 0.0193$) | `0.7974` | **`0.8051 ± 0.0398`** | `+0.77 pt` |
| **`witches_brew` Detection (Acc / Mean Prob)** | `0.4440` / `0.6891` | **`0.9322 ± 0.0477`** / **`0.9099`** | **`+48.8 pts`** |
| **`learning_to_confuse` Detection (Acc / Mean Prob)** | `0.4098` / `0.6626` | **`0.8099 ± 0.0650`** / **`0.8423`** | **`+40.0 pts`** |

- **Zero-Day LOAO** : `witches_brew = 0.8397 ± 0.0645`, `learning_to_confuse = 0.5867 ± 0.0807`.
- **LOFO (`Clean_Label` tenue hors entraînement)** : `witches_brew = 0.3405 ± 0.0608` *(vs `0.096` avant)*, `learning_to_confuse = 0.2707 ± 0.1016` *(vs `0.118` avant)*.

### Stage 2 — Attribution multiclasse & OOD ([multiclass.ipynb](file:///home/gabri/internship/diva-2/multiclass.ipynb))

- **All-Data 4-Class Pipeline Acc** ($\tau_{\text{ood}} = 0.6267 \pm 0.0088$) : **`0.7157 ± 0.0235`** (`clean: 80.51%`, `Clean_Label: 77.18%`, `Family_SVM: 67.88%`, `Label_Flip: 58.27%`).
- **Zero-Day Cascade Holdout (Intra-Family Acc / OOD Rate)** :
  - `witches_brew` : **`49.70% ± 9.47%`** (`14.95%` OOD)
  - `learning_to_confuse` : **`38.47% ± 6.27%`** (`9.39%` OOD)
