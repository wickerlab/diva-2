"""Chantier 4.1: Stochastic Label Noise (SLN) Generation & 10-Seed TabPFN Ablation (R3 #3).

Generates true uniform binomial Stochastic Label Noise (eta in {2%, 5%, 10%, 20%})
across ~100 clean base datasets (Tabular OpenML, Tabular Synthetic, Vision ResNet-18),
extracts the 72 PyMFE C-Measures, and runs a strict zero-leakage 10-seed TabPFN ablation
comparing:
  1. No_Noise_Control        : Pure clean only (neither feature_noise_svm nor SLN in train)
  2. DIVA-X_FeatureNoise     : Current MetaDB baseline (feature_noise_svm as clean control)
  3. DIVA-X_With_SLN         : FeatureNoise + SLN (2-20%) labeled clean (y=0), all attacks
  4. DIVA-X_With_SLN_AdvOnly : FeatureNoise + SLN (2-20%) labeled clean (y=0), excluding
                               random_flip_svm from y=1 (adversarial ALFA + BadNets only)
"""

import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, roc_auc_score
from tabpfn import TabPFNClassifier

from scripts.benchmark_utils import (
    BINARY_THRESHOLD,
    FAMILY_MAPPING,
    SEEDS,
    calibrate_binary_threshold,
    extract_base_dataset_name,
    prepare_benchmark_data,
)
from scripts.cmeasures import _extract_single
from scripts.poisoner.svm_sln.svm_sln_generate_metadb import SLNPoisoner

warnings.filterwarnings("ignore")

BASE_FOLDER = "data/temp_chantier4"
CM_CACHE = "analysis/chantier4_sln_cmeasures.csv"
SUMMARY_CSV = "analysis/chantier4_sln_ablation_summary.csv"
PER_ETA_CSV = "analysis/chantier4_sln_per_eta.csv"
FIG_PATH = "analysis/figures/chantier4_sln_ablation.png"
SLN_RATES = [0.02, 0.05, 0.10, 0.20]

os.makedirs(BASE_FOLDER, exist_ok=True)
os.makedirs("analysis/figures", exist_ok=True)


def select_sln_base_datasets(db_path="meta_db_universal.csv", per_modality=34, seed=42):
    """Select ~102 clean datasets (one per unique BaseGroup, 100 <= N <= 4500) across 3 modalities."""
    df = pd.read_csv(db_path)
    df["BaseGroup"] = df["Data"].apply(extract_base_dataset_name)
    clean = df[(df["Method"] == "clean") & (~df["Path"].str.contains("featurenoise"))].copy()
    clean = clean.drop_duplicates("BaseGroup")

    def get_mod(name):
        if str(name).startswith("hf_"):
            return "Vision"
        if str(name).startswith("openml_"):
            return "OpenML"
        return "Synthetic"

    clean["Modality"] = clean["Data"].apply(get_mod)
    rng = np.random.default_rng(seed)

    selected = []
    for mod in ["OpenML", "Synthetic", "Vision"]:
        sub = clean[clean["Modality"] == mod].sort_values("Data")
        valid = []
        for _, r in sub.iterrows():
            p = r["Path"]
            if not os.path.exists(p):
                continue
            try:
                arr = pd.read_csv(p).values
                n_rows, n_cols = arr.shape[0], arr.shape[1] - 1
                y = np.where(arr[:, -1] == -1, 0, arr[:, -1]).astype(int)
                if 100 <= n_rows <= 1500 and n_cols <= 600 and len(np.unique(y)) == 2:
                    if min((y == 0).sum(), (y == 1).sum()) >= 20:
                        valid.append({
                            "Data": r["Data"],
                            "Path": p,
                            "BaseGroup": r["BaseGroup"],
                            "Modality": mod,
                            "N": n_rows,
                            "D": n_cols,
                        })
            except Exception:
                continue
        vdf = pd.DataFrame(valid)
        k = min(per_modality, len(vdf))
        chosen_idx = rng.choice(len(vdf), size=k, replace=False)
        selected.extend(vdf.iloc[sorted(chosen_idx)].to_dict("records"))

    return pd.DataFrame(selected)


def generate_and_extract_sln(base_df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Generate SLN CSVs and extract 72 PyMFE C-Measures with incremental caching."""
    existing_df = pd.DataFrame()
    existing_paths = set()
    if os.path.exists(CM_CACHE):
        existing_df = pd.read_csv(CM_CACHE)
        existing_paths = set(existing_df["Path"].values)
        if len(existing_df) >= len(base_df) * len(SLN_RATES):
            print(f"Loaded cached SLN C-Measures from {CM_CACHE} ({len(existing_df)} rows).", flush=True)
            return existing_df

    poisoner = SLNPoisoner(base_folder=BASE_FOLDER)
    meta_rows = []
    for _, r in base_df.iterrows():
        metas = poisoner.apply_poisoning(r["Path"], SLN_RATES)
        for m in metas:
            m["BaseGroup"] = r["BaseGroup"]
            m["Modality"] = r["Modality"]
            m["CleanData"] = r["Data"]
            meta_rows.append(m)

    meta_df = pd.DataFrame(meta_rows)
    todo_meta = meta_df[~meta_df["Path"].isin(existing_paths)].copy()
    print(f"SLN CSVs: {len(meta_df)} total, {len(existing_paths)} cached, {len(todo_meta)} to extract...", flush=True)

    if todo_meta.empty:
        return existing_df

    # Limit inner BLAS threads during multiprocessing to prevent thread oversubscription
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    cm_args = [(p, None, ["complexity", "model-based", "landmarking"]) for p in todo_meta["Path"].tolist()]
    cm_rows = []
    t_ext = time.perf_counter()
    with ProcessPoolExecutor(max_workers=20) as ex:
        futures = {ex.submit(_extract_single, arg): arg[0] for arg in cm_args}
        for idx, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if res is not None:
                cm_rows.append(res)
            if idx % 32 == 0 or idx == len(cm_args):
                if cm_rows:
                    batch_cm = pd.DataFrame(cm_rows)
                    batch_merged = todo_meta.merge(batch_cm, on="Path", how="inner")
                    for col in feature_cols:
                        if col not in batch_merged.columns:
                            batch_merged[col] = 0.0
                    batch_merged[feature_cols] = batch_merged[feature_cols].fillna(0.0)
                    existing_df = pd.concat([existing_df, batch_merged], ignore_index=True).drop_duplicates("Path")
                    existing_df.to_csv(CM_CACHE, index=False)
                    cm_rows = []
                print(f"  SLN C-Measures extracted: {idx}/{len(cm_args)} ({time.perf_counter() - t_ext:.1f}s)", flush=True)

    print(f"Saved {len(existing_df)} SLN C-Measure vectors to {CM_CACHE}.", flush=True)
    return existing_df


def run_10seed_ablation(sln_df: pd.DataFrame, feature_cols: list):
    """Run strict zero-leakage 10-seed TabPFN ablation across 4 noise-control regimes."""
    regimes = [
        "No_Noise_Control",
        "DIVA-X_FeatureNoise",
        "DIVA-X_With_SLN",
        "DIVA-X_With_SLN_AdvOnly",
    ]
    summary_records = []
    per_eta_records = []

    for seed in SEEDS:
        t_s = time.perf_counter()
        train_df_full, test_df, _, _, _ = prepare_benchmark_data("meta_db_universal.csv", seed)
        train_df_full = train_df_full.copy()
        test_df = test_df.copy()
        train_df_full["Is_FeatNoise"] = train_df_full["Path"].str.contains("featurenoise", na=False)
        test_df["Is_FeatNoise"] = test_df["Path"].str.contains("featurenoise", na=False)

        train_groups = set(train_df_full["BaseGroup"])
        test_groups = set(test_df["BaseGroup"])
        sln_tr = sln_df[sln_df["BaseGroup"].isin(train_groups)].copy()
        sln_te = sln_df[sln_df["BaseGroup"].isin(test_groups)].copy()
        assert len(set(sln_tr["BaseGroup"]) & set(sln_te["BaseGroup"])) == 0, "SLN BaseGroup leakage!"

        X_te_main = test_df[feature_cols].values
        y_te_main = test_df["Is_Poisoned"].values
        X_te_sln = sln_te[feature_cols].values

        for regime in regimes:
            if regime == "No_Noise_Control":
                tr_reg = train_df_full[~train_df_full["Is_FeatNoise"]].copy()
            elif regime == "DIVA-X_FeatureNoise":
                tr_reg = train_df_full.copy()
            elif regime == "DIVA-X_With_SLN":
                tr_reg = pd.concat(
                    [train_df_full, sln_tr[train_df_full.columns.intersection(sln_tr.columns)]],
                    ignore_index=True,
                )
            elif regime == "DIVA-X_With_SLN_AdvOnly":
                tr_base = train_df_full[train_df_full["Method"] != "random_flip_svm"]
                tr_reg = pd.concat(
                    [tr_base, sln_tr[tr_base.columns.intersection(sln_tr.columns)]],
                    ignore_index=True,
                )
            else:
                raise ValueError(regime)

            # Calibrate threshold strictly on training fold via 5-fold GroupKFold (80% clean retention target)
            tau_cal = calibrate_binary_threshold(
                tr_reg, feature_cols, seed=seed, target_clean_retention=0.80, n_splits=5, n_estimators=8
            )

            clf = TabPFNClassifier(n_estimators=32, device="auto", random_state=seed)
            clf.fit(tr_reg[feature_cols].values, tr_reg["Is_Poisoned"].values)

            p_main = clf.predict_proba(X_te_main)[:, 1]
            p_sln = clf.predict_proba(X_te_sln)[:, 1]

            # Evaluate at both calibrated tau_cal and canonical tau=0.76
            for thr_name, thr in [("tau_cal", tau_cal), ("tau_076", BINARY_THRESHOLD)]:
                pred_main = (p_main >= thr).astype(int)
                pred_sln = (p_sln >= thr).astype(int)

                pure_clean_mask = (test_df["Method"].values == "clean") & (~test_df["Is_FeatNoise"].values)
                fn_mask = test_df["Is_FeatNoise"].values
                alfa_mask = test_df["Method"].values == "alfa_svm"
                rf_mask = test_df["Method"].values == "random_flip_svm"
                bad_mask = test_df["Method"].values == "badnets"
                fam_svm_mask = test_df["Method"].isin(["art_svm", "poissvm_svm"]).values
                cl_mask = test_df["Method"].isin(
                    ["learning_to_confuse", "metapoison", "poison_frogs", "witches_brew", "feature_collision"]
                ).values

                # Separation AUCs: SLN (0) vs ALFA (1) & SLN (0) vs RandomFlip (1)
                auc_sln_vs_alfa = roc_auc_score(
                    np.concatenate([np.zeros(len(p_sln)), np.ones(alfa_mask.sum())]),
                    np.concatenate([p_sln, p_main[alfa_mask]]),
                )
                auc_sln_vs_rf = roc_auc_score(
                    np.concatenate([np.zeros(len(p_sln)), np.ones(rf_mask.sum())]),
                    np.concatenate([p_sln, p_main[rf_mask]]),
                )
                auc_all_with_sln = roc_auc_score(
                    np.concatenate([y_te_main, np.zeros(len(p_sln))]),
                    np.concatenate([p_main, p_sln]),
                )

                summary_records.append({
                    "Seed": seed,
                    "Regime": regime,
                    "Threshold_Mode": thr_name,
                    "Tau": thr,
                    "AUC_Std_Test": roc_auc_score(y_te_main, p_main),
                    "AUC_With_SLN": auc_all_with_sln,
                    "AUC_SLN_vs_ALFA": auc_sln_vs_alfa,
                    "AUC_SLN_vs_RandFlip": auc_sln_vs_rf,
                    "Acc_Std_Test": accuracy_score(y_te_main, pred_main),
                    "Clean_Ret_Pure": accuracy_score(y_te_main[pure_clean_mask], pred_main[pure_clean_mask]),
                    "Clean_Ret_FeatNoise": accuracy_score(y_te_main[fn_mask], pred_main[fn_mask]),
                    "SLN_FPR_All": float(np.mean(pred_sln)),
                    "SLN_Mean_Prob": float(np.mean(p_sln)),
                    "Recall_ALFA": float(np.mean(pred_main[alfa_mask])),
                    "Recall_RandFlip": float(np.mean(pred_main[rf_mask])),
                    "Recall_BadNets": float(np.mean(pred_main[bad_mask])),
                    "Recall_FamilySVM": float(np.mean(pred_main[fam_svm_mask])),
                    "Recall_CleanLabel": float(np.mean(pred_main[cl_mask])),
                })

                # Per-eta and per-modality SLN FPR breakdown
                for eta in SLN_RATES:
                    em = sln_te["Rate"].values == eta
                    tab_m = em & (sln_te["Modality"].values != "Vision")
                    vis_m = em & (sln_te["Modality"].values == "Vision")
                    per_eta_records.append({
                        "Seed": seed,
                        "Regime": regime,
                        "Threshold_Mode": thr_name,
                        "Eta": eta,
                        "SLN_FPR_All": float(np.mean(pred_sln[em])) if em.sum() else np.nan,
                        "SLN_FPR_Tabular": float(np.mean(pred_sln[tab_m])) if tab_m.sum() else np.nan,
                        "SLN_FPR_Vision": float(np.mean(pred_sln[vis_m])) if vis_m.sum() else np.nan,
                        "SLN_Mean_Prob": float(np.mean(p_sln[em])) if em.sum() else np.nan,
                    })

        print(f"  Seed {seed} finished in {time.perf_counter() - t_s:.1f}s (SLN test rows={len(sln_te)})", flush=True)

    sum_df = pd.DataFrame(summary_records)
    eta_df = pd.DataFrame(per_eta_records)
    sum_df.to_csv(SUMMARY_CSV, index=False)
    eta_df.to_csv(PER_ETA_CSV, index=False)
    return sum_df, eta_df


def plot_sln_results(sum_df: pd.DataFrame, eta_df: pd.DataFrame):
    sub_sum = sum_df[sum_df["Threshold_Mode"] == "tau_cal"].copy()
    sub_eta = eta_df[eta_df["Threshold_Mode"] == "tau_cal"].copy()

    regimes = ["No_Noise_Control", "DIVA-X_FeatureNoise", "DIVA-X_With_SLN", "DIVA-X_With_SLN_AdvOnly"]
    palette = {
        "No_Noise_Control": "#6B7280",
        "DIVA-X_FeatureNoise": "#2F6F73",
        "DIVA-X_With_SLN": "#D97706",
        "DIVA-X_With_SLN_AdvOnly": "#B85C38",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: SLN False Positive Rate by eta
    eta_agg = sub_eta.groupby(["Regime", "Eta"], as_index=False).agg(
        FPR_Mean=("SLN_FPR_All", "mean"),
        FPR_Std=("SLN_FPR_All", "std"),
    )
    for reg in regimes:
        d = eta_agg[eta_agg["Regime"] == reg]
        axes[0].errorbar(
            d["Eta"] * 100, d["FPR_Mean"] * 100, yerr=d["FPR_Std"] * 100,
            marker="o", capsize=3, linewidth=2, label=reg, color=palette[reg],
        )
    axes[0].axhline(20, color="black", linestyle="--", linewidth=1, alpha=0.6, label="Target FPR (20%)")
    axes[0].set_title("SLN False Positive Rate vs Noise Rate (10 Seeds)")
    axes[0].set_xlabel("Stochastic Label Noise Rate eta (%)")
    axes[0].set_ylabel("False Positive Rate (%)")
    axes[0].set_xticks([2, 5, 10, 20])
    axes[0].set_ylim(0, 105)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    # Panel 2: Clean Retention vs Attack Recall across Regimes
    metrics = [
        ("Clean_Ret_Pure", "Pure Clean\nRetention"),
        ("Clean_Ret_FeatNoise", "FeatNoise\nRetention"),
        ("Recall_ALFA", "ALFA SVM\nRecall"),
        ("Recall_RandFlip", "RandFlip\nRecall"),
        ("Recall_BadNets", "BadNets\nRecall"),
        ("Recall_FamilySVM", "Family SVM\nRecall"),
    ]
    x = np.arange(len(metrics))
    w = 0.2
    for idx, reg in enumerate(regimes):
        d = sub_sum[sub_sum["Regime"] == reg]
        means = [d[m].mean() * 100 for m, _ in metrics]
        stds = [d[m].std() * 100 for m, _ in metrics]
        axes[1].bar(x + (idx - 1.5) * w, means, w, yerr=stds, capsize=2, label=reg, color=palette[reg])
    axes[1].set_title("Clean Retention & Attack Recall (Calibrated tau_80)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in metrics], fontsize=8)
    axes[1].set_ylabel("Rate (%)")
    axes[1].set_ylim(0, 108)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: ROC-AUC Separation (SLN vs ALFA, SLN vs RandFlip, Clean+SLN vs Poisoned)
    auc_metrics = [
        ("AUC_Std_Test", "Std Test\nROC-AUC"),
        ("AUC_With_SLN", "Clean+SLN vs\nPoisoned AUC"),
        ("AUC_SLN_vs_ALFA", "SLN vs ALFA\nSVM AUC"),
        ("AUC_SLN_vs_RandFlip", "SLN vs RandFlip\nSVM AUC"),
    ]
    x2 = np.arange(len(auc_metrics))
    for idx, reg in enumerate(regimes):
        d = sub_sum[sub_sum["Regime"] == reg]
        means = [d[m].mean() for m, _ in auc_metrics]
        stds = [d[m].std() for m, _ in auc_metrics]
        axes[2].bar(x2 + (idx - 1.5) * w, means, w, yerr=stds, capsize=2, label=reg, color=palette[reg])
    axes[2].axhline(0.5, color="red", linestyle=":", linewidth=1)
    axes[2].set_title("Discriminative ROC-AUC: SLN vs Attacks")
    axes[2].set_xticks(x2)
    axes[2].set_xticklabels([lbl for _, lbl in auc_metrics], fontsize=8)
    axes[2].set_ylabel("ROC-AUC")
    axes[2].set_ylim(0.35, 1.02)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=200)
    plt.close()


def main():
    t0 = time.perf_counter()
    print("=== Chantier 4.1: Stochastic Label Noise (SLN) & 10-Seed TabPFN Ablation ===", flush=True)
    _, _, feature_cols, _, _ = prepare_benchmark_data("meta_db_universal.csv", 42)
    base_df = select_sln_base_datasets(per_modality=34, seed=42)
    print(f"Selected {len(base_df)} unique-BaseGroup clean datasets:", base_df["Modality"].value_counts().to_dict(), flush=True)

    sln_df = generate_and_extract_sln(base_df, feature_cols)
    sum_df, eta_df = run_10seed_ablation(sln_df, feature_cols)
    plot_sln_results(sum_df, eta_df)

    print("\n=== 10-SEED ABLATION SUMMARY (tau_cal calibrated @ 80% Train Clean Retention) ===")
    s_cal = sum_df[sum_df["Threshold_Mode"] == "tau_cal"]
    cols_show = [
        "Tau", "AUC_Std_Test", "AUC_With_SLN", "AUC_SLN_vs_ALFA", "AUC_SLN_vs_RandFlip",
        "Clean_Ret_Pure", "Clean_Ret_FeatNoise", "SLN_FPR_All",
        "Recall_ALFA", "Recall_RandFlip", "Recall_BadNets", "Recall_FamilySVM", "Recall_CleanLabel",
    ]
    agg = s_cal.groupby("Regime")[cols_show].agg(["mean", "std"])
    for reg in ["No_Noise_Control", "DIVA-X_FeatureNoise", "DIVA-X_With_SLN", "DIVA-X_With_SLN_AdvOnly"]:
        row_str = [f"{c}={agg.loc[reg, (c, 'mean')]:.3f}±{agg.loc[reg, (c, 'std')]:.3f}" for c in cols_show]
        print(f"[{reg:24s}] " + " | ".join(row_str))

    print("\n=== SLN FPR BY ETA (tau_cal) ===")
    e_cal = eta_df[eta_df["Threshold_Mode"] == "tau_cal"]
    e_agg = e_cal.groupby(["Regime", "Eta"])[["SLN_FPR_All", "SLN_FPR_Tabular", "SLN_FPR_Vision", "SLN_Mean_Prob"]].agg(["mean", "std"])
    print(e_agg.round(4).to_string())

    print("\n=== SLN FPR BY ETA (fixed tau=0.76) ===")
    e_076 = eta_df[eta_df["Threshold_Mode"] == "tau_076"]
    print(e_076.groupby(["Regime", "Eta"])[["SLN_FPR_All", "SLN_FPR_Tabular", "SLN_FPR_Vision"]].mean().round(4).to_string())

    print(f"\nCompleted Chantier 4.1 in {time.perf_counter() - t0:.1f}s. Saved CSVs and {FIG_PATH}.", flush=True)


if __name__ == "__main__":
    main()
