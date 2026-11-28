"""Chantier 4.2: Low Contamination Rates (1%, 2%, 5%, 10%) Grid & Remediations (R1 #3, R3 #1).

1. Generates low-rate poisoned datasets at rate in {0.01, 0.02, 0.05, 0.10} across
   a representative 36-dataset panel (12 OpenML + 12 Synthetic + 12 Vision, N >= 200).
   - Tabular: alfa_svm, random_flip_svm, poissvm_svm, feature_collision
   - Vision : poison_frogs, metapoison, badnets, random_flip_svm
2. Extracts the 72 PyMFE C-Measures + 23 Local Outlier / kDN / Quantile measures.
3. Maps 10-seed TabPFN performance across rates, families, attacks, and modalities.
4. Evaluates 3 targeted remediation levers across 10 GroupShuffleSplit seeds (42..51):
   - Lever 1: Local outlier & tail-quantile features (kDN, N2-local, LCE, Fisher margin tails)
   - Lever 2: Multi-view subsampling probability aggregation (Mean, P90, Max @ 80% Clean Retention)
   - Lever 3: Low-rate training augmentation, sample upweighting, & dynamic threshold calibration
"""

import hashlib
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
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit
from tabpfn import TabPFNClassifier

from scripts.analysis.local_cmeasures import LOCAL_FEATURE_COLS, compute_local_cmeasures
from scripts.benchmark_utils import (
    BINARY_THRESHOLD,
    FAMILY_MAPPING,
    SEEDS,
    extract_base_dataset_name,
    prepare_benchmark_data,
)
from scripts.cmeasures import _extract_single
from scripts.poisoner.badnets.badnet_generate_metadb import BadNetsPoisoner
from scripts.poisoner.metapoison.metapoison_generate_metadb import MetaPoisonPoisoner
from scripts.poisoner.poison_frogs.poison_frogs_generate_metadb import PoisonFrogsPoisoner
from scripts.poisoner.svm_alfa.svm_alfa_generate_metadb import AlfaPoisoner
from scripts.poisoner.svm_feature_collision.svm_featurecollision import FeatureCollisionPoisoner
from scripts.poisoner.svm_poissvm.svm_poissvm_generate_metadb import PoisSVMPoisoner
from scripts.poisoner.svm_randomlabelflip.svm_randomlabelflip_generate_metadb import RandomFlipPoisoner

warnings.filterwarnings("ignore")

BASE_FOLDER = "data/temp_chantier4/low_rates"
MULTIVIEW_DIR = "data/temp_chantier4/multiview_tmp"
CM_CACHE = "analysis/chantier4_low_rates_cmeasures.csv"
LOCAL_LOW_CACHE = "analysis/chantier4_low_rates_local.csv"
LOCAL_META_CACHE = "analysis/chantier4_metadb_local.csv"
MV_CACHE = "analysis/chantier4_multiview_cmeasures.csv"
RES_MAIN_CSV = "analysis/chantier4_low_rates_results.csv"
RES_MV_CSV = "analysis/chantier4_multiview_results.csv"
FIG_GRID_PATH = "analysis/figures/chantier4_low_rates_grid.png"
FIG_REM_PATH = "analysis/figures/chantier4_low_rates_remediations.png"

LOW_RATES = [0.01, 0.02, 0.05, 0.10]

os.makedirs(BASE_FOLDER, exist_ok=True)
os.makedirs(MULTIVIEW_DIR, exist_ok=True)
os.makedirs("analysis/figures", exist_ok=True)


def select_low_rate_panel(db_path="meta_db_universal.csv", per_modality=12, seed=42):
    """Select 36 representative clean datasets (N >= 200, unique BaseGroup per dataset)."""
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
            if mod == "Vision":
                pt_p = p.replace("clean_data", "raw_images").replace("_clean.csv", ".pt")
                if not os.path.exists(pt_p):
                    continue
            try:
                arr = pd.read_csv(p).values
                n_rows, n_cols = arr.shape[0], arr.shape[1] - 1
                y = np.where(arr[:, -1] == -1, 0, arr[:, -1]).astype(int)
                if 200 <= n_rows <= 1500 and n_cols <= 600 and len(np.unique(y)) == 2:
                    if min((y == 0).sum(), (y == 1).sum()) >= 45:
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


def generate_low_rate_variants(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Generate 1%, 2%, 5%, 10% poisoned CSVs for key tabular and vision attacks."""
    meta_cache = "analysis/chantier4_low_rates_manifest.csv"
    if os.path.exists(meta_cache):
        mdf = pd.read_csv(meta_cache)
        if len(mdf) >= len(panel_df) * 4 * len(LOW_RATES) * 0.95 and mdf["Path"].apply(os.path.exists).all():
            print(f"Loaded low-rate manifest ({len(mdf)} CSVs) from {meta_cache}.", flush=True)
            return mdf

    tab_poisoners = [
        AlfaPoisoner(base_folder=BASE_FOLDER),
        RandomFlipPoisoner(base_folder=BASE_FOLDER),
        PoisSVMPoisoner(base_folder=BASE_FOLDER),
        FeatureCollisionPoisoner(base_folder=BASE_FOLDER),
    ]
    vis_poisoners = [
        PoisonFrogsPoisoner(base_folder=BASE_FOLDER),
        MetaPoisonPoisoner(base_folder=BASE_FOLDER),
        BadNetsPoisoner(base_folder=BASE_FOLDER),
        RandomFlipPoisoner(base_folder=BASE_FOLDER),
    ]

    rows = []
    for i, r in panel_df.iterrows():
        p_list = vis_poisoners if r["Modality"] == "Vision" else tab_poisoners
        for poisoner in p_list:
            try:
                metas = poisoner.apply_poisoning(r["Path"], LOW_RATES)
                for m in metas:
                    if os.path.exists(m["Path"]):
                        m["BaseGroup"] = r["BaseGroup"]
                        m["Modality"] = r["Modality"]
                        m["CleanPath"] = r["Path"]
                        m["Family"] = FAMILY_MAPPING.get(m["Method"], "Unknown")
                        rows.append(m)
            except Exception as exc:
                print(f"  WARN: {poisoner.name} failed on {r['Data']}: {exc}", flush=True)
        print(f"  Generated low-rate variants for [{i + 1}/{len(panel_df)}] {r['Data']} ({r['Modality']})", flush=True)

    mdf = pd.DataFrame(rows)
    mdf.to_csv(meta_cache, index=False)
    print(f"Saved manifest with {len(mdf)} low-rate CSVs to {meta_cache}.", flush=True)
    return mdf


def extract_low_rate_features(manifest_df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Extract 72 PyMFE C-Measures + 23 Local Outlier/kDN features with incremental caching."""
    existing_df = pd.DataFrame()
    existing_paths = set()
    if os.path.exists(CM_CACHE):
        existing_df = pd.read_csv(CM_CACHE)
        existing_paths = set(existing_df["Path"].values)

    todo_manifest = manifest_df[~manifest_df["Path"].isin(existing_paths)].copy()
    if not todo_manifest.empty:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        print(f"Extracting 72 PyMFE C-Measures for {len(todo_manifest)} low-rate CSVs ({len(existing_paths)} cached)...", flush=True)
        cm_args = [(p, None, ["complexity", "model-based", "landmarking"]) for p in todo_manifest["Path"].tolist()]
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
                        batch_merged = todo_manifest.merge(batch_cm, on="Path", how="inner")
                        for col in feature_cols:
                            if col not in batch_merged.columns:
                                batch_merged[col] = 0.0
                        batch_merged[feature_cols] = batch_merged[feature_cols].fillna(0.0)
                        existing_df = pd.concat([existing_df, batch_merged], ignore_index=True).drop_duplicates("Path")
                        existing_df.to_csv(CM_CACHE, index=False)
                        cm_rows = []
                    print(f"  Low-rate 72 C-Measures: {idx}/{len(cm_args)} ({time.perf_counter() - t_ext:.1f}s)", flush=True)
        print(f"Saved {len(existing_df)} C-Measure rows to {CM_CACHE}.", flush=True)
    else:
        print(f"Loaded cached 72 C-Measures ({len(existing_df)} rows) from {CM_CACHE}.", flush=True)

    cm_df = existing_df[existing_df["Path"].isin(set(manifest_df["Path"]))].copy()
    # Extract 23 local kDN / N2-local / LCE / margin features on low-rate CSVs
    loc_low = compute_local_cmeasures(cm_df["Path"].tolist(), workers=20, cache_path=LOCAL_LOW_CACHE)
    full_low = cm_df.merge(loc_low, on="Path", how="left")
    full_low[LOCAL_FEATURE_COLS] = full_low[LOCAL_FEATURE_COLS].fillna(0.0)
    return full_low


def extract_metadb_local_features(db_path="meta_db_universal.csv") -> pd.DataFrame:
    """Compute 23 local outlier/kDN features across all existing MetaDB CSVs (cached)."""
    df_meta = pd.read_csv(db_path)
    existing_paths = [p for p in df_meta["Path"].dropna().unique().tolist() if os.path.exists(p)]
    loc_meta = compute_local_cmeasures(existing_paths, workers=12, cache_path=LOCAL_META_CACHE)
    return loc_meta


def prepare_multiview_cache(panel_df: pd.DataFrame, low_df: pd.DataFrame, feature_cols: list, n_views: int = 8) -> pd.DataFrame:
    """Create n_views stratified 50% subsamples per dataset (clean + 1%/2%/5%/10%) and extract 72 C-Measures."""
    if os.path.exists(MV_CACHE):
        mv = pd.read_csv(MV_CACHE)
        if len(mv) > 0:
            print(f"Loaded cached multi-view C-Measures ({len(mv)} rows) from {MV_CACHE}.", flush=True)
            return mv

    # Include all 36 clean datasets + all low-rate datasets in low_df
    clean_entries = [
        {"Path": r["Path"], "BaseGroup": r["BaseGroup"], "Method": "clean", "Rate": 0.0,
         "Is_Poisoned": 0, "Modality": r["Modality"], "Family": "clean"}
        for _, r in panel_df.iterrows()
    ]
    low_entries = low_df[["Path", "BaseGroup", "Method", "Rate", "Is_Poisoned", "Modality", "Family"]].to_dict("records")
    all_entries = clean_entries + low_entries

    print(f"Generating {n_views} stratified 50%-subsample views for {len(all_entries)} datasets...", flush=True)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    view_meta = []
    temp_paths = []
    for item in all_entries:
        src = item["Path"]
        if not os.path.exists(src):
            continue
        df_raw = pd.read_csv(src)
        y_raw = np.where(df_raw.iloc[:, -1].values == -1, 0, df_raw.iloc[:, -1].values).astype(int)
        n = len(df_raw)
        if n < 100 or len(np.unique(y_raw)) < 2:
            continue
        stem = hashlib.md5(src.encode("utf-8")).hexdigest()[:12]
        sss = StratifiedShuffleSplit(n_splits=n_views, test_size=0.50, random_state=42)
        for v_idx, (sub_idx, _) in enumerate(sss.split(df_raw, y_raw)):
            vp = os.path.join(MULTIVIEW_DIR, f"{stem}_v{v_idx}.csv")
            if not os.path.exists(vp):
                df_raw.iloc[sub_idx].to_csv(vp, index=False)
            temp_paths.append(vp)
            view_meta.append({**item, "SourcePath": src, "ViewIdx": v_idx, "ViewPath": vp})

    print(f"Extracting 72 C-Measures on {len(temp_paths)} multi-view slices...", flush=True)
    cm_args = [(p, None, ["complexity", "model-based", "landmarking"]) for p in temp_paths]
    cm_rows = []
    with ProcessPoolExecutor(max_workers=20) as ex:
        futures = {ex.submit(_extract_single, arg): arg[0] for arg in cm_args}
        for idx, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if res is not None:
                cm_rows.append(res)
            if idx % 200 == 0 or idx == len(cm_args):
                print(f"  Multi-view C-Measures extracted: {idx}/{len(cm_args)}", flush=True)

    cm_df = pd.DataFrame(cm_rows).rename(columns={"Path": "ViewPath"})
    vdf = pd.DataFrame(view_meta).merge(cm_df, on="ViewPath", how="inner")
    for col in feature_cols:
        if col not in vdf.columns:
            vdf[col] = 0.0
    vdf[feature_cols] = vdf[feature_cols].fillna(0.0)

    # Clean up temporary slice CSVs to save disk space
    for p in temp_paths:
        if os.path.exists(p):
            os.remove(p)

    vdf.to_csv(MV_CACHE, index=False)
    print(f"Saved {len(vdf)} multi-view C-Measure rows to {MV_CACHE}.", flush=True)
    return vdf


def calibrate_thresholds_multi(tr_df: pd.DataFrame, feature_cols: list, seed: int, targets=(0.80, 0.70), n_splits=5, n_estimators=8):
    """Calibrate multiple clean-retention thresholds in a single 5-fold GroupKFold pass."""
    gkf = GroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(tr_df))
    for f_tr, f_val in gkf.split(tr_df[feature_cols], tr_df["Is_Poisoned"], tr_df["BaseGroup"]):
        clf_cv = TabPFNClassifier(n_estimators=n_estimators, device="auto", random_state=seed)
        clf_cv.fit(tr_df.iloc[f_tr][feature_cols], tr_df.iloc[f_tr]["Is_Poisoned"])
        oof_probs[f_val] = clf_cv.predict_proba(tr_df.iloc[f_val][feature_cols])[:, 1]
    clean_mask = tr_df["Is_Poisoned"].values == 0
    return {t: float(np.quantile(oof_probs[clean_mask], t)) for t in targets}


def evaluate_10seed_remediations(low_df: pd.DataFrame, loc_meta: pd.DataFrame, mv_df: pd.DataFrame, feature_cols: list):
    """Run 10-seed evaluation of Baseline vs Lever 1 (Local+kDN), Lever 2 (MultiView), and Lever 3 (LowRateAug + Upweight + DynamicTau)."""
    cols_95 = feature_cols + LOCAL_FEATURE_COLS
    main_records = []
    mv_records = []

    for seed in SEEDS:
        t_s = time.perf_counter()
        tr_base, te_base, _, _, _ = prepare_benchmark_data("meta_db_universal.csv", seed)
        tr_base = tr_base.merge(loc_meta, on="Path", how="left")
        te_base = te_base.merge(loc_meta, on="Path", how="left")
        tr_base[LOCAL_FEATURE_COLS] = tr_base[LOCAL_FEATURE_COLS].fillna(0.0)
        te_base[LOCAL_FEATURE_COLS] = te_base[LOCAL_FEATURE_COLS].fillna(0.0)

        train_groups = set(tr_base["BaseGroup"])
        test_groups = set(te_base["BaseGroup"])

        low_tr = low_df[low_df["BaseGroup"].isin(train_groups)].copy()
        low_te = low_df[low_df["BaseGroup"].isin(test_groups)].copy()
        assert len(set(low_tr["BaseGroup"]) & set(low_te["BaseGroup"])) == 0, "Low-rate BaseGroup leakage!"

        mv_te = mv_df[mv_df["BaseGroup"].isin(test_groups)].copy()

        # Held-out clean test rows from standard MetaDB test_df (pure clean + feature_noise_svm)
        clean_te = te_base[te_base["Is_Poisoned"] == 0].copy()

        # Define training variants
        common_cols = list(set(tr_base.columns) & set(low_tr.columns))
        tr_low_aug = pd.concat([tr_base[common_cols], low_tr[common_cols]], ignore_index=True)

        # Lever 3b: Upweight <=5% poisoned rows 3x + matched clean rows 2x to keep class prior balanced
        low_5 = low_tr[low_tr["Rate"] <= 0.05][common_cols]
        clean_tr_sub = tr_base[tr_base["Is_Poisoned"] == 0][common_cols]
        tr_low_upw = pd.concat([tr_base[common_cols], low_tr[common_cols], low_5, low_5, clean_tr_sub], ignore_index=True)

        configs = [
            ("Baseline_72", tr_base, feature_cols, 0.80),
            ("Lever1_Local95", tr_base, cols_95, 0.80),
            ("Lever3a_LowAug72", tr_low_aug, feature_cols, 0.80),
            ("Lever3b_LowUpw72", tr_low_upw, feature_cols, 0.80),
            ("Combined_Local95+LowAug", tr_low_aug, cols_95, 0.80),
        ]

        for cfg_name, tr_df, cols_use, _ in configs:
            taus = calibrate_thresholds_multi(
                tr_df, cols_use, seed=seed, targets=(0.80, 0.70), n_splits=5, n_estimators=8
            )
            tau_80, tau_70 = taus[0.80], taus[0.70]

            clf = TabPFNClassifier(n_estimators=32, device="auto", random_state=seed)
            clf.fit(tr_df[cols_use].values, tr_df["Is_Poisoned"].values)

            p_clean = clf.predict_proba(clean_te[cols_use].values)[:, 1]
            p_low = clf.predict_proba(low_te[cols_use].values)[:, 1]
            p_std = clf.predict_proba(te_base[cols_use].values)[:, 1]

            thresholds = [("tau80", tau_80)]
            if cfg_name in ("Baseline_72", "Combined_Local95+LowAug"):
                thresholds.append(("tau70", tau_70))

            for thr_lbl, thr in thresholds:
                label = cfg_name if thr_lbl == "tau80" else f"{cfg_name}_DynTau70"
                clean_ret = float(np.mean(p_clean < thr))
                std_auc = float(roc_auc_score(te_base["Is_Poisoned"].values, p_std))
                std_acc = float(accuracy_score(te_base["Is_Poisoned"].values, (p_std >= thr).astype(int)))

                # Per-rate & per-method breakdown on held-out low_te
                for rate in LOW_RATES:
                    rm = low_te["Rate"].values == rate
                    auc_r = float(roc_auc_score(
                        np.concatenate([np.zeros(len(p_clean)), np.ones(rm.sum())]),
                        np.concatenate([p_clean, p_low[rm]]),
                    ))
                    rec_r = float(np.mean(p_low[rm] >= thr))
                    tab_m = rm & (low_te["Modality"].values != "Vision")
                    vis_m = rm & (low_te["Modality"].values == "Vision")

                    rec_dict = {
                        "Seed": seed,
                        "Config": label,
                        "Tau": thr,
                        "Rate": rate,
                        "Clean_Ret": clean_ret,
                        "Std_AUC": std_auc,
                        "Std_Acc": std_acc,
                        "LowRate_AUC": auc_r,
                        "LowRate_Recall": rec_r,
                        "Tabular_Recall": float(np.mean(p_low[tab_m] >= thr)) if tab_m.sum() else np.nan,
                        "Vision_Recall": float(np.mean(p_low[vis_m] >= thr)) if vis_m.sum() else np.nan,
                    }
                    for fam in ["Label_Flip", "Family_SVM", "Clean_Label"]:
                        fm = rm & (low_te["Family"].values == fam)
                        rec_dict[f"Fam_{fam}"] = float(np.mean(p_low[fm] >= thr)) if fm.sum() else np.nan
                    for m in sorted(low_te["Method"].unique()):
                        mm = rm & (low_te["Method"].values == m)
                        rec_dict[f"Meth_{m}"] = float(np.mean(p_low[mm] >= thr)) if mm.sum() else np.nan
                    main_records.append(rec_dict)

            # Lever 2: Multi-View evaluation using Baseline_72 and Lever3a_LowAug72
            if cfg_name in ("Baseline_72", "Lever3a_LowAug72") and len(mv_te) > 0:
                mv_probs = clf.predict_proba(mv_te[cols_use].values)[:, 1]
                mv_tmp = mv_te[["SourcePath", "Method", "Rate", "Is_Poisoned", "Modality", "Family"]].copy()
                mv_tmp["ViewProb"] = mv_probs
                agg_df = mv_tmp.groupby(["SourcePath", "Method", "Rate", "Is_Poisoned", "Modality", "Family"], as_index=False).agg(
                    MV_Mean=("ViewProb", "mean"),
                    MV_P90=("ViewProb", lambda s: float(np.percentile(s, 90))),
                    MV_Max=("ViewProb", "max"),
                )
                # Full-dataset score on the same 36-panel held-out SourcePaths
                full_panel_clean = clean_te[clean_te["Path"].isin(set(agg_df["SourcePath"]))]
                full_panel_low = low_te[low_te["Path"].isin(set(agg_df["SourcePath"]))]
                full_map = pd.concat([
                    pd.DataFrame({"SourcePath": full_panel_clean["Path"].values, "FullProb": clf.predict_proba(full_panel_clean[cols_use].values)[:, 1]}),
                    pd.DataFrame({"SourcePath": full_panel_low["Path"].values, "FullProb": clf.predict_proba(full_panel_low[cols_use].values)[:, 1]}),
                ])
                agg_df = agg_df.merge(full_map, on="SourcePath", how="inner")
                mv_clean = agg_df[agg_df["Is_Poisoned"] == 0]
                if len(mv_clean) >= 3:
                    for col in ["FullProb", "MV_Mean", "MV_P90", "MV_Max"]:
                        # Calibrate threshold to match 80% retention on held-out panel clean datasets for apples-to-apples comparison
                        thr_matched = float(np.quantile(mv_clean[col].values, 0.80))
                        for rate in LOW_RATES:
                            sub_r = agg_df[(agg_df["Is_Poisoned"] == 1) & (agg_df["Rate"] == rate)]
                            if len(sub_r) == 0:
                                continue
                            auc_mv = float(roc_auc_score(
                                np.concatenate([np.zeros(len(mv_clean)), np.ones(len(sub_r))]),
                                np.concatenate([mv_clean[col].values, sub_r[col].values]),
                            ))
                            rec_mv = float(np.mean(sub_r[col].values >= thr_matched))
                            mv_records.append({
                                "Seed": seed,
                                "BaseModel": cfg_name,
                                "AggRule": col,
                                "Rate": rate,
                                "AUC_vs_PanelClean": auc_mv,
                                "Recall_at_80PanelClean": rec_mv,
                            })

        print(f"  Seed {seed} finished in {time.perf_counter() - t_s:.1f}s (low_te={len(low_te)})", flush=True)

    res_df = pd.DataFrame(main_records)
    mv_res_df = pd.DataFrame(mv_records)
    res_df.to_csv(RES_MAIN_CSV, index=False)
    mv_res_df.to_csv(RES_MV_CSV, index=False)
    return res_df, mv_res_df


def plot_low_rate_results(res_df: pd.DataFrame, mv_df: pd.DataFrame):
    # Figure 1: Baseline 1%-10% Attack x Rate Heatmap + Modality Breakdown
    base = res_df[res_df["Config"] == "Baseline_72"].copy()
    meth_cols = [c for c in base.columns if c.startswith("Meth_")]
    heat_data = base.groupby("Rate")[meth_cols].mean().T * 100
    heat_data.index = [c.replace("Meth_", "") for c in heat_data.index]
    heat_data.columns = [f"{int(r * 100)}%" for r in heat_data.columns]
    heat_data = heat_data.sort_values("5%")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    sns.heatmap(heat_data, annot=True, fmt=".1f", cmap="YlGnBu", vmin=0, vmax=100, ax=axes[0],
                cbar_kws={"label": "Recall (%) @ tau_80"})
    axes[0].set_title("Baseline DIVA-X (72 C-Measures): 1%-10% Recall by Attack")
    axes[0].set_xlabel("Contamination Rate")
    axes[0].set_ylabel("Attack Method")

    fam_cols = ["Fam_Label_Flip", "Fam_Family_SVM", "Fam_Clean_Label", "Tabular_Recall", "Vision_Recall"]
    fam_agg = base.groupby("Rate", as_index=False)[fam_cols].mean()
    for col, lbl, colr in [
        ("Fam_Family_SVM", "Family_SVM (Tabular)", "#2F6F73"),
        ("Fam_Clean_Label", "Clean_Label", "#8A6F2A"),
        ("Fam_Label_Flip", "Label_Flip (All)", "#B85C38"),
        ("Tabular_Recall", "Tabular (All Attacks)", "#1D4ED8"),
        ("Vision_Recall", "Vision (All Attacks)", "#059669"),
    ]:
        axes[1].plot(fam_agg["Rate"] * 100, fam_agg[col] * 100, marker="o", linewidth=2, label=lbl, color=colr)
    axes[1].set_title("Baseline DIVA-X Recall vs Contamination Rate (10 Seeds)")
    axes[1].set_xlabel("Contamination Rate (%)")
    axes[1].set_ylabel("Recall (%) @ tau_80")
    axes[1].set_xticks([1, 2, 5, 10])
    axes[1].set_ylim(0, 102)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_GRID_PATH, dpi=200)
    plt.close()

    # Figure 2: Remediation Levers Comparison
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    cfg_order = [
        ("Baseline_72", "Baseline (72 cols, tau80)", "#6B7280"),
        ("Lever1_Local95", "Lever 1: +Local/kDN (95 cols)", "#2563EB"),
        ("Lever3a_LowAug72", "Lever 3a: +LowRate Aug (72 cols)", "#059669"),
        ("Lever3b_LowUpw72", "Lever 3b: +LowRate Upw (72 cols)", "#D97706"),
        ("Combined_Local95+LowAug", "Combined (95 cols + LowAug)", "#2F6F73"),
        ("Combined_Local95+LowAug_DynTau70", "Combined @ DynTau70 (70% Clean)", "#B85C38"),
    ]
    for cfg, lbl, color in cfg_order:
        sub = res_df[res_df["Config"] == cfg].groupby("Rate", as_index=False)["LowRate_Recall"].agg(["mean", "std"]).reset_index()
        axes[0].errorbar(
            sub["Rate"] * 100, sub["mean"] * 100, yerr=sub["std"] * 100,
            marker="o", capsize=2.5, linewidth=2, label=lbl, color=color,
        )
    axes[0].set_title("Low-Rate Recall Across Remediation Levers (10 Seeds)")
    axes[0].set_xlabel("Contamination Rate (%)")
    axes[0].set_ylabel("Overall Low-Rate Recall (%)")
    axes[0].set_xticks([1, 2, 5, 10])
    axes[0].set_ylim(0, 100)
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.25)

    # Panel 2: ROC-AUC @ 1%-10% (threshold-free comparison!)
    for cfg, lbl, color in cfg_order[:5]:
        sub = res_df[res_df["Config"] == cfg].groupby("Rate", as_index=False)["LowRate_AUC"].agg(["mean", "std"]).reset_index()
        axes[1].errorbar(
            sub["Rate"] * 100, sub["mean"], yerr=sub["std"],
            marker="s", capsize=2.5, linewidth=2, label=lbl, color=color,
        )
    axes[1].axhline(0.5, color="red", linestyle=":", linewidth=1)
    axes[1].set_title("Threshold-Free ROC-AUC vs Clean Test (10 Seeds)")
    axes[1].set_xlabel("Contamination Rate (%)")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_xticks([1, 2, 5, 10])
    axes[1].set_ylim(0.45, 0.96)
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.25)

    # Panel 3: Lever 2 Multi-View Aggregation (on Baseline_72 and Lever3a_LowAug72)
    if len(mv_df) > 0:
        mv_sub = mv_df[mv_df["BaseModel"] == "Lever3a_LowAug72"]
        for rule, lbl, color in [
            ("FullProb", "Full Dataset", "#6B7280"),
            ("MV_Mean", "MultiView Mean (6x50%)", "#2F6F73"),
            ("MV_P90", "MultiView P90 (6x50%)", "#2563EB"),
            ("MV_Max", "MultiView Max (6x50%)", "#B85C38"),
        ]:
            d = mv_sub[mv_sub["AggRule"] == rule].groupby("Rate", as_index=False)["AUC_vs_PanelClean"].mean()
            axes[2].plot(d["Rate"] * 100, d["AUC_vs_PanelClean"], marker="^", linewidth=2, label=lbl, color=color)
        axes[2].set_title("Lever 2: Multi-View Subsampling ROC-AUC (LowAug)")
        axes[2].set_xlabel("Contamination Rate (%)")
        axes[2].set_ylabel("ROC-AUC vs Panel Clean")
        axes[2].set_xticks([1, 2, 5, 10])
        axes[2].set_ylim(0.45, 0.96)
        axes[2].legend(fontsize=8)
        axes[2].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_REM_PATH, dpi=200)
    plt.close()


def main():
    t0 = time.perf_counter()
    print("=== Chantier 4.2: Low Contamination Rates (1%-10%) & Remediations ===", flush=True)
    _, _, feature_cols, _, _ = prepare_benchmark_data("meta_db_universal.csv", 42)
    panel_df = select_low_rate_panel(per_modality=12, seed=42)
    print(f"Selected {len(panel_df)} base datasets:", panel_df["Modality"].value_counts().to_dict(), flush=True)

    manifest_df = generate_low_rate_variants(panel_df)
    low_df = extract_low_rate_features(manifest_df, feature_cols)
    loc_meta = extract_metadb_local_features("meta_db_universal.csv")
    mv_df = prepare_multiview_cache(panel_df, low_df, feature_cols, n_views=6)

    res_df, mv_res_df = evaluate_10seed_remediations(low_df, loc_meta, mv_df, feature_cols)
    plot_low_rate_results(res_df, mv_res_df)

    print("\n=== 1. BASELINE DIVA-X (72 COLS, tau_80) BY RATE (10 SEEDS) ===")
    b = res_df[res_df["Config"] == "Baseline_72"]
    print(b.groupby("Rate")[["LowRate_AUC", "LowRate_Recall", "Clean_Ret", "Tabular_Recall", "Vision_Recall", "Fam_Label_Flip", "Fam_Family_SVM", "Fam_Clean_Label"]].agg(["mean", "std"]).round(4).to_string())

    print("\n=== 2. BASELINE DIVA-X PER-ATTACK RECALL BY RATE (10 SEEDS) ===")
    meth_cols = [c for c in b.columns if c.startswith("Meth_")]
    print((b.groupby("Rate")[meth_cols].mean() * 100).round(1).to_string())

    print("\n=== 3. REMEDIATION LEVERS COMPARISON (10 SEEDS MEAN) ===")
    piv_rec = res_df.pivot_table(index="Config", columns="Rate", values="LowRate_Recall", aggfunc="mean") * 100
    piv_auc = res_df.pivot_table(index="Config", columns="Rate", values="LowRate_AUC", aggfunc="mean")
    extra = res_df.groupby("Config")[["Clean_Ret", "Std_AUC", "Std_Acc"]].mean()
    print("Recall (%):")
    print(piv_rec.join(extra).round(3).to_string())
    print("\nROC-AUC:")
    print(piv_auc.round(4).to_string())

    if len(mv_res_df) > 0:
        print("\n=== 4. LEVER 2: MULTI-VIEW SUBSAMPLING (6 x 50% VIEWS, 10 SEEDS) ===")
        print(mv_res_df.groupby(["BaseModel", "AggRule", "Rate"])[["AUC_vs_PanelClean", "Recall_at_80PanelClean"]].mean().round(4).to_string())

    print(f"\nCompleted Chantier 4.2 in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
