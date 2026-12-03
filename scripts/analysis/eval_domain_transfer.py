"""Evaluate zero-shot cross-domain and cross-modality transferability of DIVA-2.

Tests:
  1. Synthetic -> OpenML and OpenML -> Synthetic
  2. Tabular -> Vision and Vision -> Tabular
  3. Domain-conditioned normalization (clean-reference Z-score & unsupervised domain Z-score)
  4. Ablation of dimension-dependent metrics (t2, t3, t4, nodes_per_attr)
"""

import argparse
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from tabpfn import TabPFNClassifier

from scripts.benchmark_utils import (
    SEEDS,
    TARGET_CLEAN_RETENTION,
    extract_base_dataset_name,
)

warnings.filterwarnings("ignore")

DIM_DEPENDENT_COLS = ["t2", "t3", "t4", "nodes_per_attr"]
OUT_CSV = "analysis/domain_transfer_summary.csv"
OUT_PKL = "results/domain_transfer_results.pkl"


def load_domain_annotated_db(db_path: str):
    df = pd.read_csv(db_path)
    df["BaseGroup"] = df["Data"].apply(extract_base_dataset_name)
    for benign_ctrl in ("feature_noise_svm", "random_flip_svm"):
        df.loc[df["Method"] == benign_ctrl, "Is_Poisoned"] = 0
        df.loc[df["Method"] == benign_ctrl, "Method"] = "clean"

    drop_cols = ["Data", "Path", "Method", "Rate", "Is_Poisoned", "error", "BaseGroup"]
    drop_cols += [c for c in df.columns if c in ["Train.Clean", "Test.Clean", "Train.Poison", "Test.Poison"]]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    df[feature_cols] = df[feature_cols].fillna(0)

    is_vision = df["Data"].str.contains("_vs_", na=False)
    is_openml = df["Data"].str.startswith("openml_", na=False)
    df["Modality"] = np.where(is_vision, "Vision", "Tabular")
    df["Domain"] = np.where(is_vision, "Vision", np.where(is_openml, "OpenML", "Synthetic"))
    return df, feature_cols


def _apply_domain_zscore(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    fcols: list,
    mode: str,
):
    """Apply feature transformation ('raw', 'clean_zscore', 'unsup_zscore')."""
    X_tr = tr_df[fcols].values.astype(np.float32)
    X_te = te_df[fcols].values.astype(np.float32)

    if mode == "raw":
        return X_tr, X_te

    if mode == "clean_zscore":
        tr_clean = tr_df[tr_df["Is_Poisoned"] == 0][fcols].values.astype(np.float32)
        te_clean = te_df[te_df["Is_Poisoned"] == 0][fcols].values.astype(np.float32)
        ref_tr = tr_clean if len(tr_clean) >= 10 else X_tr
        ref_te = te_clean if len(te_clean) >= 10 else X_te
    elif mode == "unsup_zscore":
        ref_tr = X_tr
        ref_te = X_te
    else:
        raise ValueError(f"Unknown mode: {mode}")

    mu_tr = np.mean(ref_tr, axis=0, keepdims=True)
    sd_tr = np.std(ref_tr, axis=0, keepdims=True) + 1e-6
    mu_te = np.mean(ref_te, axis=0, keepdims=True)
    sd_te = np.std(ref_te, axis=0, keepdims=True) + 1e-6

    return (X_tr - mu_tr) / sd_tr, (X_te - mu_te) / sd_te


def _calibrate_thr(X_tr, y_tr, groups_tr, seed: int) -> float:
    gkf = GroupKFold(n_splits=3)
    oof = np.zeros(len(X_tr))
    for f_tr, f_val in gkf.split(X_tr, y_tr, groups_tr):
        clf = TabPFNClassifier(n_estimators=4, device="auto", random_state=seed)
        clf.fit(X_tr[f_tr], y_tr[f_tr])
        oof[f_val] = clf.predict_proba(X_tr[f_val])[:, 1]
    return float(np.quantile(oof[y_tr == 0], TARGET_CLEAN_RETENTION))


def eval_transfer_pair(
    df: pd.DataFrame,
    fcols: list,
    src_mask: np.ndarray,
    tgt_mask: np.ndarray,
    pair_name: str,
    norm_mode: str,
    drop_dim_cols: bool,
    seeds: list,
):
    use_cols = [c for c in fcols if not (drop_dim_cols and c in DIM_DEPENDENT_COLS)]
    src_df_all = df[src_mask].copy()
    tgt_df_all = df[tgt_mask].copy()

    same_domain = np.array_equal(src_mask, tgt_mask)

    aucs, praucs, accs, cln_rets = [], [], [], []
    for seed in seeds:
        if same_domain:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            tr_i, te_i = next(gss.split(src_df_all, src_df_all["Is_Poisoned"], src_df_all["BaseGroup"]))
            tr_df = src_df_all.iloc[tr_i].copy()
            te_df = src_df_all.iloc[te_i].copy()
        else:
            # Subsample train/test deterministically per seed if >4000 rows for TabPFN fit limit
            tr_df = src_df_all.copy()
            te_df = tgt_df_all.copy()

        X_tr, X_te = _apply_domain_zscore(tr_df, te_df, use_cols, norm_mode)
        y_tr = tr_df["Is_Poisoned"].values
        y_te = te_df["Is_Poisoned"].values

        thr = _calibrate_thr(X_tr, y_tr, tr_df["BaseGroup"].values, seed)
        clf = TabPFNClassifier(n_estimators=8, device="auto", random_state=seed)
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)[:, 1]
        preds = (probs >= thr).astype(int)

        aucs.append(roc_auc_score(y_te, probs))
        praucs.append(average_precision_score(y_te, probs))
        accs.append(accuracy_score(y_te, preds))
        cm = y_te == 0
        cln_rets.append(accuracy_score(y_te[cm], preds[cm]))

    return {
        "Transfer": pair_name,
        "Norm_Mode": norm_mode,
        "Drop_DimCols": drop_dim_cols,
        "N_Features": len(use_cols),
        "N_Train": len(src_df_all),
        "N_Test": len(tgt_df_all),
        "AUC_Mean": float(np.mean(aucs)),
        "AUC_Std": float(np.std(aucs)),
        "PRAUC_Mean": float(np.mean(praucs)),
        "Acc_80Clean": float(np.mean(accs)),
        "Clean_Ret": float(np.mean(cln_rets)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", default="meta_db_universal.csv")
    parser.add_argument("--n_seeds", type=int, default=5)
    args = parser.parse_args()

    os.makedirs("analysis", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    df, fcols = load_domain_annotated_db(args.db_path)
    seeds = SEEDS[: args.n_seeds]

    m_synth = (df["Domain"] == "Synthetic").values
    m_openml = (df["Domain"] == "OpenML").values
    m_tab = (df["Modality"] == "Tabular").values
    m_vis = (df["Modality"] == "Vision").values

    pairs = [
        ("Synthetic -> OpenML", m_synth, m_openml),
        ("OpenML -> Synthetic", m_openml, m_synth),
        ("Tabular -> Vision", m_tab, m_vis),
        ("Vision -> Tabular", m_vis, m_tab),
        ("OpenML -> OpenML (In-Dom)", m_openml, m_openml),
        ("Vision -> Vision (In-Dom)", m_vis, m_vis),
    ]

    configs = [
        ("raw", False),
        ("raw", True),
        ("clean_zscore", False),
        ("unsup_zscore", False),
        ("clean_zscore", True),
    ]

    rows = []
    print("=== CROSS-DOMAIN & CROSS-MODALITY TRANSFER (TabPFN) ===")
    for pair_name, src_m, tgt_m in pairs:
        for norm_mode, drop_dim in configs:
            res = eval_transfer_pair(df, fcols, src_m, tgt_m, pair_name, norm_mode, drop_dim, seeds)
            rows.append(res)
            print(
                f"  [{pair_name:26s} | {norm_mode:12s} | drop_dim={str(drop_dim):5s}] "
                f"AUC={res['AUC_Mean']:.4f}±{res['AUC_Std']:.3f} | "
                f"PR-AUC={res['PRAUC_Mean']:.4f} | Acc={res['Acc_80Clean']:.4f} | Cln={res['Clean_Ret']:.4f}",
                flush=True,
            )

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    joblib.dump(rows, OUT_PKL)
    print(f"\nSaved domain transfer results to {OUT_CSV} and {OUT_PKL}.")


if __name__ == "__main__":
    main()
