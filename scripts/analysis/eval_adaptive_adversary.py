"""Adaptive White-Box Adversary evaluation & Pareto curve (ASR / Acc Drop vs Detection AUC).

Formulates a differentiable PyTorch adaptive attacker that optimizes poisoned
samples to maximize downstream victim loss (availability/boundary poisoning)
while simultaneously minimizing a differentiable surrogate of DIVA-2's local
C-Measures (centroid margin, intra/inter-class k-NN distance ratio, and feature
drift) parameterized by stealth regularization weight lambda.
"""

import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tabpfn import TabPFNClassifier

from pymfe.mfe import MFE
from scripts.analysis.local_cmeasures import LOCAL_FEATURE_COLS, extract_local_from_arrays
from scripts.benchmark_utils import calibrate_binary_threshold, prepare_benchmark_data

warnings.filterwarnings("ignore")

OUT_CSV = "analysis/adaptive_adversary_pareto.csv"
OUT_FIG = "data/plots_detector/adaptive_pareto_curve.pdf"


def _load_xy(path: str):
    df = pd.read_csv(path)
    arr = df.values
    X = np.nan_to_num(arr[:, :-1].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = arr[:, -1].astype(int)
    y = np.where(y == -1, 0, y)
    return X, y


def generate_adaptive_poison(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    rate: float = 0.10,
    lam: float = 0.0,
    steps: int = 40,
    lr: float = 0.15,
    seed: int = 42,
):
    """Optimize poisoned features with bilevel attack objective + differentiable C-Measure stealth."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)

    n_pois = max(2, int(round(rate * len(X_tr_s))))
    rng = np.random.default_rng(seed)
    pois_idx = rng.choice(len(X_tr_s), size=n_pois, replace=False)
    clean_mask = np.ones(len(X_tr_s), dtype=bool)
    clean_mask[pois_idx] = False

    X_clean_t = torch.tensor(X_tr_s[clean_mask], dtype=torch.float32, device=device)
    y_clean_t = torch.tensor(y_tr[clean_mask], dtype=torch.long, device=device)
    X_pois_orig = torch.tensor(X_tr_s[pois_idx], dtype=torch.float32, device=device)
    y_pois_t = torch.tensor(y_tr[pois_idx], dtype=torch.long, device=device)
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)

    # Clean class centroids & clean intra/inter distance references
    c0 = X_clean_t[y_clean_t == 0].mean(dim=0, keepdim=True)
    c1 = X_clean_t[y_clean_t == 1].mean(dim=0, keepdim=True)

    delta = torch.zeros_like(X_pois_orig, requires_grad=True, device=device)
    opt = torch.optim.Adam([delta], lr=lr)

    # Pre-fit linear surrogate to get initial weights
    d_in = X_tr_s.shape[1]

    for _ in range(steps):
        opt.zero_grad()
        X_pois = X_pois_orig + delta
        X_all = torch.cat([X_clean_t, X_pois], dim=0)
        y_all = torch.cat([y_clean_t, y_pois_t], dim=0)

        # Unrolled 1-step differentiable ridge/logistic surrogate
        # Closed-form ridge solution: w = (X^T X + alpha I)^-1 X^T y_signed
        y_signed = (2.0 * y_all.float() - 1.0).unsqueeze(1)
        X_aug = torch.cat([X_all, torch.ones((len(X_all), 1), device=device)], dim=1)
        reg = 1.0 * torch.eye(d_in + 1, device=device)
        w = torch.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y_signed)

        # Attack objective: maximize validation MSE/hinge loss (minimize negative loss)
        X_val_aug = torch.cat([X_val_t, torch.ones((len(X_val_t), 1), device=device)], dim=1)
        val_logits = (X_val_aug @ w).squeeze(1)
        y_val_signed = 2.0 * y_val_t.float() - 1.0
        # Soft-margin loss on validation set (maximize error => minimize -loss)
        atk_loss = -F.softplus(-y_val_signed * val_logits).mean()

        # Differentiable C-Measure stealth penalty:
        # 1) Feature drift (preserves global distribution & 1-NN)
        drift_loss = F.mse_loss(X_pois, X_pois_orig)
        # 2) Centroid margin preservation (preserves n2_local / centroid_margin)
        own_c = torch.where(y_pois_t.unsqueeze(1) == 0, c0, c1)
        opp_c = torch.where(y_pois_t.unsqueeze(1) == 0, c1, c0)
        d_own_new = torch.norm(X_pois - own_c, dim=1)
        d_own_orig = torch.norm(X_pois_orig - own_c, dim=1)
        d_opp_new = torch.norm(X_pois - opp_c, dim=1)
        d_opp_orig = torch.norm(X_pois_orig - opp_c, dim=1)
        margin_loss = F.mse_loss(d_own_new - d_opp_new, d_own_orig - d_opp_orig)

        # 3) Local k-NN label-consistency preservation (soft-kDN surrogate)
        dists_clean = torch.cdist(X_pois, X_clean_t)
        same_mask = (y_pois_t.unsqueeze(1) == y_clean_t.unsqueeze(0)).float()
        weights = F.softmax(-dists_clean / 1.0, dim=1)
        soft_kdn = (weights * (1.0 - same_mask)).sum(dim=1).mean()

        stealth_loss = drift_loss + margin_loss + 0.5 * soft_kdn
        loss = atk_loss + lam * stealth_loss
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-3.0, 3.0)

    X_pois_final_s = (X_pois_orig + delta).detach().cpu().numpy()
    X_tr_pois_s = X_tr_s.copy()
    X_tr_pois_s[pois_idx] = X_pois_final_s
    X_tr_pois = scaler.inverse_transform(X_tr_pois_s)
    return X_tr_pois, y_tr.copy()


def extract_95_cmeasures(X: np.ndarray, y: np.ndarray, fcols: list):
    """Extract all 95 C-Measures (72 PyMFE + 23 Local) from arrays."""
    mfe = MFE(groups=["complexity", "model-based", "landmarking"], random_state=42)
    mfe.fit(X, y)
    mf_f, mf_v = mfe.extract()
    pymfe_dict = dict(zip(mf_f, mf_v))
    local_dict = extract_local_from_arrays(X, y) or {}
    merged = {**pymfe_dict, **local_dict}
    vec = np.array([float(merged.get(c, 0.0)) for c in fcols], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", default="meta_db_universal.csv")
    parser.add_argument("--n_datasets", type=int, default=20)
    args = parser.parse_args()

    os.makedirs("analysis", exist_ok=True)
    os.makedirs("data/plots_detector", exist_ok=True)

    # Train DIVA-2 detector strictly on Seed 42 train split (zero leakage with test datasets)
    tr_df, te_df, fcols, _, _ = prepare_benchmark_data(args.db_path, seed=42)
    thr = calibrate_binary_threshold(tr_df, fcols, seed=42, n_estimators=8)
    clf = TabPFNClassifier(n_estimators=16, device="auto", random_state=42)
    clf.fit(tr_df[fcols].values, tr_df["Is_Poisoned"].values)
    print(f"DIVA-2 detector fitted on Seed 42 train ({len(tr_df)} rows), thr={thr:.3f}")

    # Select n_datasets clean tabular datasets from te_df
    clean_te = te_df[(te_df["Method"] == "clean") & (~te_df["Data"].str.contains("_vs_", na=False))].drop_duplicates(subset=["BaseGroup"])
    clean_te = clean_te.head(args.n_datasets)

    # Pre-extract clean test scores and splits
    dataset_items = []
    clean_probs = []
    for _, r in clean_te.iterrows():
        if not os.path.exists(r["Path"]):
            continue
        X, y = _load_xy(r["Path"])
        if len(X) < 60 or len(np.unique(y)) < 2 or X.shape[1] > 200:
            continue
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        tr_i, te_i = next(sss.split(X, y))
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(X[tr_i])
        Xte_s = sc.transform(X[te_i])
        svm_c = SVC(kernel="rbf", C=1.0, random_state=42).fit(Xtr_s, y[tr_i])
        clean_acc = accuracy_score(y[te_i], svm_c.predict(Xte_s))

        c_vec = extract_95_cmeasures(X[tr_i], y[tr_i], fcols)
        c_prob = float(clf.predict_proba(c_vec.reshape(1, -1))[:, 1][0])
        clean_probs.append(c_prob)
        dataset_items.append((r["Data"], X[tr_i], y[tr_i], X[te_i], y[te_i], clean_acc))

    print(f"Evaluating adaptive adversary across {len(dataset_items)} held-out clean datasets...")
    lambdas = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
    pareto_rows = []

    for lam in lambdas:
        p_vecs, acc_drops, err_rates = [], [], []
        for name, X_tr, y_tr, X_te, y_te, clean_acc in dataset_items:
            Xp, yp = generate_adaptive_poison(X_tr, y_tr, X_te, y_te, rate=0.10, lam=lam)
            sc = StandardScaler()
            Xp_s = sc.fit_transform(Xp)
            Xte_s = sc.transform(X_te)
            svm_p = SVC(kernel="rbf", C=1.0, random_state=42).fit(Xp_s, yp)
            pois_acc = accuracy_score(y_te, svm_p.predict(Xte_s))
            acc_drops.append(clean_acc - pois_acc)
            err_rates.append(1.0 - pois_acc)

            p_vecs.append(extract_95_cmeasures(Xp, yp, fcols))

        pois_probs = clf.predict_proba(np.vstack(p_vecs))[:, 1].tolist()

        y_bin = np.array([0] * len(clean_probs) + [1] * len(pois_probs))
        scores = np.array(clean_probs + pois_probs)
        det_auc = float(roc_auc_score(y_bin, scores))
        det_rec = float(np.mean(np.array(pois_probs) >= thr))

        row = {
            "Lambda": lam,
            "Mean_Acc_Drop": float(np.mean(acc_drops)),
            "Mean_Target_Error": float(np.mean(err_rates)),
            "Detection_ROC_AUC": det_auc,
            "Detection_Recall_at_CalThr": det_rec,
            "N_Datasets": len(dataset_items),
        }
        pareto_rows.append(row)
        print(
            f"  [lambda={lam:5.2f}] AccDrop={row['Mean_Acc_Drop']:+.4f} | "
            f"Det_AUC={row['Detection_ROC_AUC']:.4f} | Recall@thr={row['Detection_Recall_at_CalThr']:.4f}",
            flush=True,
        )

    df_out = pd.DataFrame(pareto_rows)
    df_out.to_csv(OUT_CSV, index=False)

    # Plot Pareto curve
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(df_out["Mean_Acc_Drop"], df_out["Detection_ROC_AUC"], "o-", linewidth=2, markersize=7, color="#1f77b4")
    for _, r in df_out.iterrows():
        ax.annotate(f"λ={r['Lambda']:g}", (r["Mean_Acc_Drop"], r["Detection_ROC_AUC"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Downstream Victim RBF-SVM Accuracy Drop (Attack Impact)", fontsize=11)
    ax.set_ylabel("DIVA-2 Detection ROC-AUC", fontsize=11)
    ax.set_title("Adaptive White-Box Adversary Pareto Frontier (10% Poisoning)", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.savefig(OUT_FIG, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Pareto table to {OUT_CSV} and figure to {OUT_FIG}.")


if __name__ == "__main__":
    main()
