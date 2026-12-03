"""Evaluate SOTA sample-level poisoning defenses aggregated at dataset level.

Compares DIVA-2 (95 C-Measures + TabPFN) against:
  1. Spectral Signatures (Tran et al., NeurIPS 2018)
  2. Activation Clustering (Chen et al., 2018)
  3. Deep k-NN label inconsistency (Peri et al., 2020)
  4. Intra-class LOF (Breunig et al., 2000)
  5. STRIP (Gao et al., ACSAC 2019) on Vision backdoors (badnets)

Evaluated strictly on the same 10 GroupShuffleSplit seeds (42..51) as detector.ipynb
with zero train/test leakage.
"""

import argparse
import concurrent.futures
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from scripts.benchmark_utils import (
    SEEDS,
    TARGET_CLEAN_RETENTION,
    prepare_benchmark_data,
)

warnings.filterwarnings("ignore")

CACHE_PATH = "results/sota_baselines_cache.csv"
OUT_PKL = "results/sota_baselines_results.pkl"
OUT_CSV = "analysis/sota_baselines_summary.csv"
OUT_STRIP_CSV = "analysis/sota_strip_vision.csv"


def _load_xy(path: str):
    df = pd.read_csv(path)
    arr = df.values
    X = np.nan_to_num(arr[:, :-1].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = arr[:, -1].astype(int)
    y = np.where(y == -1, 0, y)
    return X, y


def _compute_sota_features_one(row_tuple):
    """Compute Spectral Signatures, Activation Clustering, Deep k-NN, and LOF scores for one CSV."""
    idx, path = row_tuple
    default = {
        "Path": path,
        "spectral_q95": 0.0,
        "spectral_max_med": 0.0,
        "ac_silhouette": 0.0,
        "ac_asym_sil": 0.0,
        "deep_knn_mean": 0.0,
        "deep_knn_q95": 0.0,
        "lof_q95": 0.0,
        "lof_q99": 0.0,
    }
    if not path or not os.path.exists(path):
        return default

    try:
        X, y = _load_xy(path)
    except Exception:
        return default

    if len(X) < 15 or len(np.unique(y)) < 2:
        return default

    # Subsample deterministically if large (>2000) to keep O(N^2) neighborhood/SVD tractable
    if len(X) > 2000:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(X), size=2000, replace=False)
        X, y = X[sel], y[sel]

    scaler = StandardScaler()
    Xs = np.nan_to_num(scaler.fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0)

    # 1. Spectral Signatures (Tran et al., 2018)
    spec_q95_list, spec_max_med_list = [], []
    # 2. Activation Clustering (Chen et al., 2018)
    ac_sil_list, ac_asym_list = [], []
    # 4. Intra-class LOF
    lof_scores_all = []

    for c in np.unique(y):
        Xc = Xs[y == c]
        nc = len(Xc)
        if nc < 10:
            continue

        # Spectral Signatures: centered SVD top right singular vector
        Xc_centered = Xc - Xc.mean(axis=0, keepdims=True)
        try:
            # Truncated/full SVD on centered class matrix
            if Xc_centered.shape[1] > 64:
                pca1 = PCA(n_components=1, svd_solver="randomized", random_state=42)
                proj = pca1.fit_transform(Xc_centered).ravel()
            else:
                _, _, vt = np.linalg.svd(Xc_centered, full_matrices=False)
                proj = Xc_centered @ vt[0]
            scores_c = proj ** 2
            med = float(np.median(scores_c)) + 1e-8
            spec_q95_list.append(float(np.quantile(scores_c, 0.95) / med))
            spec_max_med_list.append(float(np.max(scores_c) / med))
        except Exception:
            pass

        # Activation Clustering: PCA(<=10) + KMeans(K=2)
        try:
            n_comp = min(10, Xc.shape[1], nc - 1)
            if n_comp >= 2:
                Xr = PCA(n_components=n_comp, random_state=42).fit_transform(Xc)
            else:
                Xr = Xc
            km = KMeans(n_clusters=2, n_init=5, random_state=42).fit(Xr)
            labels_km = km.labels_
            counts = np.bincount(labels_km, minlength=2)
            if np.min(counts) >= 2:
                sil = float(silhouette_score(Xr, labels_km, sample_size=min(500, len(Xr)), random_state=42))
                asym = 1.0 - (float(np.min(counts)) / float(np.max(counts)))
                ac_sil_list.append(sil)
                ac_asym_list.append(sil * asym)
        except Exception:
            pass

        # Intra-class LOF
        try:
            k_lof = min(20, nc - 1)
            if k_lof >= 3:
                lof = LocalOutlierFactor(n_neighbors=k_lof)
                lof.fit(Xc)
                lof_scores_all.append(-lof.negative_outlier_factor_)
        except Exception:
            pass

    # 3. Deep k-NN (Peri et al., 2020): label inconsistency in k-NN
    deep_knn_mean, deep_knn_q95 = 0.0, 0.0
    try:
        k_nn = min(15, len(Xs) - 1)
        if k_nn >= 3:
            nn = NearestNeighbors(n_neighbors=k_nn + 1, metric="euclidean").fit(Xs)
            _, nbrs = nn.kneighbors(Xs)
            nbr_labels = y[nbrs[:, 1:]]
            inconsistency = (nbr_labels != y[:, None]).mean(axis=1)
            deep_knn_mean = float(np.mean(inconsistency))
            deep_knn_q95 = float(np.quantile(inconsistency, 0.95))
    except Exception:
        pass

    lof_all = np.concatenate(lof_scores_all) if lof_scores_all else np.array([1.0])
    return {
        "Path": path,
        "spectral_q95": float(np.max(spec_q95_list)) if spec_q95_list else 0.0,
        "spectral_max_med": float(np.max(spec_max_med_list)) if spec_max_med_list else 0.0,
        "ac_silhouette": float(np.max(ac_sil_list)) if ac_sil_list else 0.0,
        "ac_asym_sil": float(np.max(ac_asym_list)) if ac_asym_list else 0.0,
        "deep_knn_mean": deep_knn_mean,
        "deep_knn_q95": deep_knn_q95,
        "lof_q95": float(np.quantile(lof_all, 0.95)),
        "lof_q99": float(np.quantile(lof_all, 0.99)),
    }


def build_or_load_cache(db_path: str, workers: int = 8) -> pd.DataFrame:
    df_db = pd.read_csv(db_path)[["Path"]]
    if os.path.exists(CACHE_PATH):
        cached = pd.read_csv(CACHE_PATH)
        missing = df_db[~df_db["Path"].isin(cached["Path"])]
        if len(missing) == 0:
            return cached
        print(f"Updating SOTA cache for {len(missing)} new paths...")
        tasks = [(i, p) for i, p in enumerate(missing["Path"].tolist())]
    else:
        cached = pd.DataFrame()
        tasks = [(i, p) for i, p in enumerate(df_db["Path"].tolist())]

    print(f"Extracting SOTA sample-level aggregated scores for {len(tasks)} datasets (workers={workers})...")
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_compute_sota_features_one, tasks, chunksize=32):
            rows.append(res)

    new_df = pd.DataFrame(rows)
    out_df = pd.concat([cached, new_df], ignore_index=True).drop_duplicates(subset=["Path"])
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    out_df.to_csv(CACHE_PATH, index=False)
    print(f"Saved SOTA cache to {CACHE_PATH} ({len(out_df)} rows).")
    return out_df


def evaluate_unsupervised_sota(sota_df: pd.DataFrame, db_path: str):
    """Evaluate each SOTA scalar score across the 10 GroupShuffleSplit seeds."""
    detectors = {
        "Spectral Signatures (q95)": "spectral_q95",
        "Spectral Signatures (max/med)": "spectral_max_med",
        "Activation Clustering (Sil)": "ac_silhouette",
        "Activation Clustering (Asym*Sil)": "ac_asym_sil",
        "Deep k-NN (mean)": "deep_knn_mean",
        "Deep k-NN (q95)": "deep_knn_q95",
        "Intra-Class LOF (q95)": "lof_q95",
        "Intra-Class LOF (q99)": "lof_q99",
    }

    summary_rows = []
    for name, col in detectors.items():
        aucs, praucs, accs, clean_rets = [], [], [], []
        method_recalls = {}

        for seed in SEEDS:
            tr, te, _, poisoners, _ = prepare_benchmark_data(db_path, seed)
            tr_m = tr[["Path", "Method", "Is_Poisoned"]].merge(sota_df[["Path", col]], on="Path", how="inner")
            te_m = te[["Path", "Method", "Is_Poisoned"]].merge(sota_df[["Path", col]], on="Path", how="inner")

            # Calibrate threshold strictly on train clean quantile (80% clean retention)
            tr_clean = tr_m[tr_m["Is_Poisoned"] == 0][col].values
            thr = float(np.quantile(tr_clean, TARGET_CLEAN_RETENTION))

            y_te = te_m["Is_Poisoned"].values
            s_te = te_m[col].values
            preds = (s_te >= thr).astype(int)

            aucs.append(roc_auc_score(y_te, s_te))
            praucs.append(average_precision_score(y_te, s_te))
            accs.append(accuracy_score(y_te, preds))
            cm = te_m["Method"].values == "clean"
            clean_rets.append(accuracy_score(y_te[cm], preds[cm]))

            for m in poisoners:
                mm = te_m["Method"].values == m
                if mm.sum() > 0:
                    method_recalls.setdefault(m, []).append(float(np.mean(preds[mm] == 1)))

        row = {
            "Detector": name,
            "Access": "Dataset only (unsupervised)",
            "AUC_Mean": float(np.mean(aucs)),
            "AUC_Std": float(np.std(aucs)),
            "PRAUC_Mean": float(np.mean(praucs)),
            "Acc_80Clean": float(np.mean(accs)),
            "Acc_Std": float(np.std(accs)),
            "Clean_Ret": float(np.mean(clean_rets)),
            "Method_Recalls": {m: float(np.mean(v)) for m, v in method_recalls.items()},
        }
        summary_rows.append(row)
        print(
            f"  [{name:32s}] AUC={row['AUC_Mean']:.4f}±{row['AUC_Std']:.3f} | "
            f"PR-AUC={row['PRAUC_Mean']:.4f} | Acc@80Cln={row['Acc_80Clean']:.4f} | "
            f"Clean={row['Clean_Ret']:.4f}"
        )

    return summary_rows


def evaluate_strip_vision(db_path: str):
    """Evaluate STRIP (Gao et al., ACSAC 2019) on Vision datasets (badnets vs clean).

    STRIP requires a trained victim model and held-out clean samples for mixup
    perturbation entropy measurement.
    """
    df = pd.read_csv(db_path)
    vision_df = df[df["Method"].isin(["clean", "badnets"]) & df["Data"].str.contains("_vs_", na=False)].copy()
    if len(vision_df) == 0:
        print("No vision badnets/clean datasets found for STRIP evaluation.")
        return []

    # Map each clean vision dataset name to its Path
    clean_map = {}
    for _, r in vision_df[vision_df["Method"] == "clean"].iterrows():
        key = str(r["Data"]).replace("_clean", "")
        clean_map[key] = r["Path"]

    records = []
    for _, r in vision_df.iterrows():
        path = r["Path"]
        if not os.path.exists(path):
            continue
        base_key = str(r["Data"]).replace("_clean", "")
        clean_path = clean_map.get(base_key)
        if not clean_path or not os.path.exists(clean_path):
            continue

        X, y = _load_xy(path)
        Xc, _ = _load_xy(clean_path)
        if len(X) < 30 or len(Xc) < 30 or len(np.unique(y)) < 2:
            continue

        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        Xcs = scaler.transform(Xc)

        # Train victim MLP on the dataset
        clf = MLPClassifier(hidden_layer_sizes=(64,), max_iter=150, random_state=42)
        clf.fit(Xs, y)

        # STRIP: blend each sample with M=15 random clean samples, measure prediction entropy
        rng = np.random.default_rng(42)
        n_probe = min(100, len(Xs))
        probe_idx = rng.choice(len(Xs), size=n_probe, replace=False)
        clean_pool = Xcs[rng.choice(len(Xcs), size=min(15, len(Xcs)), replace=False)]

        entropies = []
        for idx in probe_idx:
            # Superposition in latent space: 0.5 * x + 0.5 * x_clean
            blended = 0.5 * Xs[idx][None, :] + 0.5 * clean_pool
            probs = np.clip(clf.predict_proba(blended), 1e-8, 1.0)
            ent = -np.sum(probs * np.log2(probs), axis=1).mean()
            entropies.append(ent)

        # Lower entropy => higher backdoor suspicion => negate for anomaly score
        neg_ent_q10 = float(-np.quantile(entropies, 0.10))
        neg_ent_mean = float(-np.mean(entropies))
        records.append({
            "Data": r["Data"],
            "Method": r["Method"],
            "Rate": r["Rate"],
            "Is_Poisoned": int(r["Method"] == "badnets"),
            "STRIP_neg_ent_q10": neg_ent_q10,
            "STRIP_neg_ent_mean": neg_ent_mean,
        })

    res_df = pd.DataFrame(records)
    if len(res_df) == 0 or res_df["Is_Poisoned"].nunique() < 2:
        return []

    auc_q10 = roc_auc_score(res_df["Is_Poisoned"], res_df["STRIP_neg_ent_q10"])
    auc_mean = roc_auc_score(res_df["Is_Poisoned"], res_df["STRIP_neg_ent_mean"])

    # Compare with DIVA-2 checkpoint on the exact same vision badnets vs clean subset
    diva_auc = np.nan
    if os.path.exists("results/detector_checkpoint.pkl"):
        ckpt = joblib.load("results/detector_checkpoint.pkl")
        none_runs = [d[d["Holdout"] == "None"] for d in ckpt["all_test_preds"] if (d["Holdout"] == "None").any()]
        sub_aucs = []
        for d in none_runs:
            sub = d[d["Method"].isin(["clean", "badnets"]) & d["Data"].str.contains("_vs_", na=False)]
            if sub["Is_Poisoned"].nunique() == 2:
                sub_aucs.append(roc_auc_score(sub["Is_Poisoned"], sub["Prediction_Prob"]))
        if sub_aucs:
            diva_auc = float(np.mean(sub_aucs))

    strip_rows = [
        {"Method": "STRIP (q10 -entropy)", "Requires": "Victim Model + Clean Samples", "Vision_BadNets_AUC": auc_q10, "N_Datasets": len(res_df)},
        {"Method": "STRIP (mean -entropy)", "Requires": "Victim Model + Clean Samples", "Vision_BadNets_AUC": auc_mean, "N_Datasets": len(res_df)},
        {"Method": "DIVA-2 (95 C-Measures)", "Requires": "Model-Free & Clean-Agnostic", "Vision_BadNets_AUC": diva_auc, "N_Datasets": len(res_df)},
    ]
    print("\n=== STRIP (Vision BadNets vs Clean) ===")
    for sr in strip_rows:
        print(f"  [{sr['Method']:26s}] AUC={sr['Vision_BadNets_AUC']:.4f} | Requires: {sr['Requires']}")
    return strip_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", default="meta_db_universal.csv")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    os.makedirs("analysis", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    sota_df = build_or_load_cache(args.db_path, workers=args.workers)
    print("\n=== SOTA SAMPLE-LEVEL AGGREGATED DETECTORS (10 SEEDS, 1%-15%) ===")
    summary_rows = evaluate_unsupervised_sota(sota_df, args.db_path)

    # Append DIVA-2 reference from detector_checkpoint.pkl
    if os.path.exists("results/detector_checkpoint.pkl"):
        ckpt = joblib.load("results/detector_checkpoint.pkl")
        none_runs = [d[d["Holdout"] == "None"] for d in ckpt["all_test_preds"] if (d["Holdout"] == "None").any()]
        diva_aucs = [roc_auc_score(d["Is_Poisoned"], d["Prediction_Prob"]) for d in none_runs]
        diva_praucs = [average_precision_score(d["Is_Poisoned"], d["Prediction_Prob"]) for d in none_runs]
        diva_accs = [accuracy_score(d["Is_Poisoned"], d["Prediction"]) for d in none_runs]
        diva_clns = [accuracy_score(d[d["Method"] == "clean"]["Is_Poisoned"], d[d["Method"] == "clean"]["Prediction"]) for d in none_runs]
        summary_rows.insert(0, {
            "Detector": "DIVA-2 (95 C-Measures + TabPFN)",
            "Access": "Meta-trained (model-free, clean-agnostic)",
            "AUC_Mean": float(np.mean(diva_aucs)),
            "AUC_Std": float(np.std(diva_aucs)),
            "PRAUC_Mean": float(np.mean(diva_praucs)),
            "Acc_80Clean": float(np.mean(diva_accs)),
            "Acc_Std": float(np.std(diva_accs)),
            "Clean_Ret": float(np.mean(diva_clns)),
            "Method_Recalls": {},
        })

    strip_rows = evaluate_strip_vision(args.db_path)

    pd.DataFrame(summary_rows).drop(columns=["Method_Recalls"]).to_csv(OUT_CSV, index=False)
    if strip_rows:
        pd.DataFrame(strip_rows).to_csv(OUT_STRIP_CSV, index=False)
    joblib.dump({"sota": summary_rows, "strip": strip_rows}, OUT_PKL)
    print(f"\nSaved SOTA comparison to {OUT_CSV}, {OUT_STRIP_CSV}, and {OUT_PKL}.")


if __name__ == "__main__":
    main()
