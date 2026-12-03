"""Chantier 2: Comprehensive Baselines (A-E) and C-Measure Group Ablation + Feature Importance.
Evaluated strictly on the same 10 GroupShuffleSplit seeds (42..51) as detector.ipynb
using the 95-feature (72 PyMFE + 23 Local) 1%-15% MetaDB and GroupKFold-calibrated thresholds.
"""

import argparse
import json
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import wasserstein_distance
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM, SVC, SVR
from lightgbm import LGBMClassifier
from tabpfn import TabPFNClassifier

from scripts.analysis.local_cmeasures import LOCAL_FEATURE_COLS
from scripts.benchmark_utils import (
    CMEASURE_GROUPS,
    FAMILY_MAPPING,
    SEEDS,
    TARGET_CLEAN_RETENTION,
    calibrate_binary_threshold,
    extract_base_dataset_name,
    prepare_benchmark_data,
)

warnings.filterwarnings("ignore")

FIG_DIR = "analysis/figures"
OUT_DIR = "results"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs("analysis", exist_ok=True)


def match_threshold_acc(y_true, scores, clean_target_tpr=0.80):
    """Calibrate threshold on clean scores or find best F1/Youden & clean-matched acc."""
    clean_scores = scores[y_true == 0]
    thr = np.quantile(clean_scores, clean_target_tpr)
    preds = (scores >= thr).astype(int)
    return accuracy_score(y_true, preds), thr


def calibrate_classifier_threshold(
    clf_fn,
    train_df_full: pd.DataFrame,
    feature_cols: list,
    seed: int,
    target_clean_retention: float = TARGET_CLEAN_RETENTION,
    n_splits: int = 5,
) -> float:
    """Calibrate decision threshold strictly on train_df_full via GroupKFold (zero test leakage)."""
    gkf = GroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(train_df_full))
    X_vals = train_df_full[feature_cols].fillna(0).values
    y_vals = train_df_full["Is_Poisoned"].values
    for f_tr, f_val in gkf.split(X_vals, y_vals, train_df_full["BaseGroup"]):
        clf_cv = clf_fn(seed)
        clf_cv.fit(X_vals[f_tr], y_vals[f_tr])
        oof_probs[f_val] = clf_cv.predict_proba(X_vals[f_val])[:, 1]
    clean_mask = y_vals == 0
    return float(np.quantile(oof_probs[clean_mask], target_clean_retention))


def eval_classifier_protocol(clf_fn, name, df_override=None, feature_cols_override=None, calibrate_clean: bool = True):
    """Run full 10-seed All-Train, LOAO, and LOFO evaluation for a probabilistic binary classifier."""
    all_auc, all_acc, all_clean_acc, thr_list = [], [], [], []
    loao_target_accs = {}
    lofo_accs = {}
    fit_times, pred_times = [], []

    families = sorted([f for f in set(FAMILY_MAPPING.values()) if f != "clean"])

    for seed in SEEDS:
        train_df_full, test_df, fcols, poisoners, _ = prepare_benchmark_data("meta_db_universal.csv", seed)
        if df_override is not None:
            train_df_full = train_df_full[["Data", "Path", "Method", "Rate", "Is_Poisoned", "BaseGroup"]].merge(
                df_override, on="Path", how="inner"
            )
            test_df = test_df[["Data", "Path", "Method", "Rate", "Is_Poisoned", "BaseGroup"]].merge(
                df_override, on="Path", how="inner"
            )
            fcols = feature_cols_override

        thr = (
            calibrate_classifier_threshold(clf_fn, train_df_full, fcols, seed)
            if calibrate_clean
            else 0.50
        )
        thr_list.append(thr)

        X_tr, y_tr = train_df_full[fcols].fillna(0).values, train_df_full["Is_Poisoned"].values
        X_te, y_te = test_df[fcols].fillna(0).values, test_df["Is_Poisoned"].values

        # 1. All-Train
        t0 = time.perf_counter()
        clf = clf_fn(seed)
        clf.fit(X_tr, y_tr)
        t1 = time.perf_counter()
        probs = clf.predict_proba(X_te)[:, 1]
        t2 = time.perf_counter()
        fit_times.append(t1 - t0)
        pred_times.append(t2 - t1)

        all_auc.append(roc_auc_score(y_te, probs))
        preds = (probs >= thr).astype(int)
        all_acc.append(accuracy_score(y_te, preds))
        clean_mask = test_df["Method"].values == "clean"
        all_clean_acc.append(accuracy_score(y_te[clean_mask], preds[clean_mask]))

        # 2. LOAO
        for holdout in poisoners:
            m_mask = test_df["Method"].values == holdout
            if m_mask.sum() == 0:
                continue
            tr_h = train_df_full[train_df_full["Method"] != holdout]
            clf_h = clf_fn(seed)
            clf_h.fit(tr_h[fcols].fillna(0).values, tr_h["Is_Poisoned"].values)
            p_h = clf_h.predict_proba(X_te[m_mask])[:, 1]
            pred_h = (p_h >= thr).astype(int)
            loao_target_accs.setdefault(holdout, []).append(accuracy_score(y_te[m_mask], pred_h))

        # 3. LOFO
        for fam in families:
            fam_methods = [m for m, f in FAMILY_MAPPING.items() if f == fam]
            fam_mask = test_df["Method"].isin(fam_methods).values
            if fam_mask.sum() == 0:
                continue
            tr_f = train_df_full[~train_df_full["Method"].isin(fam_methods)]
            clf_f = clf_fn(seed)
            clf_f.fit(tr_f[fcols].fillna(0).values, tr_f["Is_Poisoned"].values)
            p_f = clf_f.predict_proba(X_te[fam_mask])[:, 1]
            pred_f = (p_f >= thr).astype(int)
            y_fam = y_te[fam_mask]
            m_fam = test_df.loc[fam_mask, "Method"].values
            for m in fam_methods:
                mm = m_fam == m
                if mm.sum() > 0:
                    lofo_accs.setdefault(m, []).append(accuracy_score(y_fam[mm], pred_f[mm]))

    loao_mean_per_method = {m: float(np.mean(v)) for m, v in loao_target_accs.items()}
    lofo_mean_per_method = {m: float(np.mean(v)) for m, v in lofo_accs.items()}

    summary = {
        "Model": name,
        "Thr_Cal_Mean": float(np.mean(thr_list)),
        "AUC_Mean": float(np.mean(all_auc)),
        "AUC_Std": float(np.std(all_auc)),
        "Acc_Mean": float(np.mean(all_acc)),
        "Acc_Std": float(np.std(all_acc)),
        "Clean_Ret_Mean": float(np.mean(all_clean_acc)),
        "Clean_Ret_Std": float(np.std(all_clean_acc)),
        "LOAO_Mean": float(np.mean(list(loao_mean_per_method.values()))),
        "LOFO_Mean": float(np.mean(list(lofo_mean_per_method.values()))),
        "Fit_s": float(np.mean(fit_times)),
        "Pred_s": float(np.mean(pred_times)),
        "LOAO_per_method": loao_mean_per_method,
        "LOFO_per_method": lofo_mean_per_method,
    }
    print(f"  [{name:24s}] (tau={summary['Thr_Cal_Mean']:.3f}) AUC={summary['AUC_Mean']:.4f}±{summary['AUC_Std']:.4f} | "
          f"Acc={summary['Acc_Mean']:.4f}±{summary['Acc_Std']:.4f} | "
          f"Clean={summary['Clean_Ret_Mean']:.4f} | "
          f"LOAO={summary['LOAO_Mean']:.4f} | LOFO={summary['LOFO_Mean']:.4f} | "
          f"Fit={summary['Fit_s']:.2f}s Pred={summary['Pred_s']:.3f}s")
    return summary


def run_baseline_a():
    print("\n=== BASELINE A: SIMPLE DATASET STATS + TABPFN (10 SEEDS ALL-TRAIN, 3 SEEDS LOAO/LOFO) ===", flush=True)
    stats_df = pd.read_csv("results/simple_stats_cache.csv")
    stats_df["NormPath"] = stats_df["Path"].apply(os.path.normpath)
    simple_cols = [c for c in stats_df.columns if c not in ("Path", "NormPath")]

    all_auc, all_acc_cal, all_clean_cal, all_acc50, all_clean50, cal_thrs = [], [], [], [], [], []
    loao_target_cal, loao_target_50 = {}, {}
    lofo_target_cal, lofo_target_50 = {}, {}
    fit_times, pred_times = [], []
    families = sorted([f for f in set(FAMILY_MAPPING.values()) if f != "clean"])

    for seed in SEEDS:
        tr, te, _, poisoners, _ = prepare_benchmark_data("meta_db_universal.csv", seed)
        tr["NormPath"] = tr["Path"].apply(os.path.normpath)
        te["NormPath"] = te["Path"].apply(os.path.normpath)
        tr_m = tr[["Path", "NormPath", "Is_Poisoned", "Method", "BaseGroup"]].merge(
            stats_df.drop(columns=["Path"]), on="NormPath", how="inner"
        )
        te_m = te[["Path", "NormPath", "Is_Poisoned", "Method", "BaseGroup"]].merge(
            stats_df.drop(columns=["Path"]), on="NormPath", how="inner"
        )
        tau_cal = calibrate_binary_threshold(
            tr_m, simple_cols, seed, target_clean_retention=TARGET_CLEAN_RETENTION, n_estimators=8
        )
        cal_thrs.append(tau_cal)

        X_tr, y_tr = tr_m[simple_cols].fillna(0).values, tr_m["Is_Poisoned"].values
        X_te, y_te = te_m[simple_cols].fillna(0).values, te_m["Is_Poisoned"].values
        cm = te_m["Method"].values == "clean"

        t0 = time.perf_counter()
        clf = TabPFNClassifier(n_estimators=16, device="auto", random_state=seed)
        clf.fit(X_tr, y_tr)
        t1 = time.perf_counter()
        probs = clf.predict_proba(X_te)[:, 1]
        t2 = time.perf_counter()
        fit_times.append(t1 - t0)
        pred_times.append(t2 - t1)

        all_auc.append(roc_auc_score(y_te, probs))
        p_cal = (probs >= tau_cal).astype(int)
        p50 = (probs >= 0.50).astype(int)
        all_acc_cal.append(accuracy_score(y_te, p_cal))
        all_clean_cal.append(accuracy_score(y_te[cm], p_cal[cm]))
        all_acc50.append(accuracy_score(y_te, p50))
        all_clean50.append(accuracy_score(y_te[cm], p50[cm]))

        if seed in SEEDS[:3]:
            for h in poisoners:
                mm = te_m["Method"].values == h
                if mm.sum() == 0:
                    continue
                tr_h = tr_m[tr_m["Method"] != h]
                ch = TabPFNClassifier(n_estimators=8, device="auto", random_state=seed)
                ch.fit(tr_h[simple_cols].fillna(0).values, tr_h["Is_Poisoned"].values)
                ph = ch.predict_proba(X_te[mm])[:, 1]
                loao_target_cal.setdefault(h, []).append(accuracy_score(y_te[mm], (ph >= tau_cal).astype(int)))
                loao_target_50.setdefault(h, []).append(accuracy_score(y_te[mm], (ph >= 0.50).astype(int)))

            for fam in families:
                fms = [m for m, f in FAMILY_MAPPING.items() if f == fam]
                fm = te_m["Method"].isin(fms).values
                if fm.sum() == 0:
                    continue
                tr_f = tr_m[~tr_m["Method"].isin(fms)]
                cf = TabPFNClassifier(n_estimators=8, device="auto", random_state=seed)
                cf.fit(tr_f[simple_cols].fillna(0).values, tr_f["Is_Poisoned"].values)
                pf = cf.predict_proba(X_te[fm])[:, 1]
                y_f, m_f = y_te[fm], te_m.loc[fm, "Method"].values
                for m in fms:
                    mm = m_f == m
                    if mm.sum() > 0:
                        lofo_target_cal.setdefault(m, []).append(accuracy_score(y_f[mm], (pf[mm] >= tau_cal).astype(int)))
                        lofo_target_50.setdefault(m, []).append(accuracy_score(y_f[mm], (pf[mm] >= 0.50).astype(int)))

    res = {
        "Model": "SimpleStats+TabPFN",
        "N_Cols": len(simple_cols),
        "Thr_Cal_Mean": float(np.mean(cal_thrs)),
        "AUC_Mean": float(np.mean(all_auc)), "AUC_Std": float(np.std(all_auc)),
        "Acc_Cal_Mean": float(np.mean(all_acc_cal)), "Acc_Cal_Std": float(np.std(all_acc_cal)),
        "Clean_Cal_Mean": float(np.mean(all_clean_cal)),
        "Acc_050_Mean": float(np.mean(all_acc50)), "Acc_050_Std": float(np.std(all_acc50)),
        "Clean_050_Mean": float(np.mean(all_clean50)),
        "LOAO_Cal_Mean": float(np.mean([np.mean(v) for v in loao_target_cal.values()])),
        "LOAO_050_Mean": float(np.mean([np.mean(v) for v in loao_target_50.values()])),
        "LOFO_Cal_Mean": float(np.mean([np.mean(v) for v in lofo_target_cal.values()])),
        "LOFO_050_Mean": float(np.mean([np.mean(v) for v in lofo_target_50.values()])),
        "Fit_s": float(np.mean(fit_times)), "Pred_s": float(np.mean(pred_times)),
    }
    print(f"  [SimpleStats+TabPFN@cal  ] (tau={res['Thr_Cal_Mean']:.3f}) AUC={res['AUC_Mean']:.4f}±{res['AUC_Std']:.4f} | "
          f"Acc={res['Acc_Cal_Mean']:.4f} | Clean={res['Clean_Cal_Mean']:.4f} | "
          f"LOAO={res['LOAO_Cal_Mean']:.4f} | LOFO={res['LOFO_Cal_Mean']:.4f}", flush=True)
    print(f"  [SimpleStats+TabPFN@0.50 ] AUC={res['AUC_Mean']:.4f}±{res['AUC_Std']:.4f} | "
          f"Acc={res['Acc_050_Mean']:.4f} | Clean={res['Clean_050_Mean']:.4f} | "
          f"LOAO={res['LOAO_050_Mean']:.4f} | LOFO={res['LOFO_050_Mean']:.4f}", flush=True)
    return res


def run_baseline_b(det_ckpt):
    print("\n=== BASELINE B: ALTERNATIVE CLASSIFIERS ON 95 C-MEASURES (10 SEEDS, GROUPKFOLD-CALIBRATED) ===")
    all_preds = det_ckpt["all_test_preds"]
    none_runs = [df[df["Holdout"] == "None"] for df in all_preds if (df["Holdout"] == "None").any()]
    diva_auc = [roc_auc_score(d["Is_Poisoned"], d["Prediction_Prob"]) for d in none_runs]
    diva_acc = [accuracy_score(d["Is_Poisoned"], d["Prediction"]) for d in none_runs]
    diva_clean = [accuracy_score(d[d["Method"] == "clean"]["Is_Poisoned"], d[d["Method"] == "clean"]["Prediction"]) for d in none_runs]
    diva_loao = {m: float(np.mean(det_ckpt["loao_results"][m][m])) for m in det_ckpt["loao_results"] if m != "None"}
    diva_lofo = {m: float(np.mean(v)) for m, v in det_ckpt["lofo_results"].items()}
    cal_thrs = det_ckpt.get("calibrated_thresholds", {})
    mean_tau = float(np.mean(list(cal_thrs.values()))) if cal_thrs else 0.65

    tr0, te0, fcols0, _, _ = prepare_benchmark_data("meta_db_universal.csv", 42)
    t0 = time.perf_counter()
    tclf = TabPFNClassifier(n_estimators=32, device="auto", random_state=42)
    tclf.fit(tr0[fcols0], tr0["Is_Poisoned"])
    t1 = time.perf_counter()
    _ = tclf.predict_proba(te0[fcols0])[:, 1]
    t2 = time.perf_counter()

    diva_summary = {
        "Model": f"DIVA-2 (TabPFN@cal)",
        "Thr_Cal_Mean": mean_tau,
        "AUC_Mean": float(np.mean(diva_auc)), "AUC_Std": float(np.std(diva_auc)),
        "Acc_Mean": float(np.mean(diva_acc)), "Acc_Std": float(np.std(diva_acc)),
        "Clean_Ret_Mean": float(np.mean(diva_clean)), "Clean_Ret_Std": float(np.std(diva_clean)),
        "LOAO_Mean": float(np.mean(list(diva_loao.values()))),
        "LOFO_Mean": float(np.mean(list(diva_lofo.values()))),
        "Fit_s": t1 - t0, "Pred_s": t2 - t1,
        "LOAO_per_method": diva_loao, "LOFO_per_method": diva_lofo,
    }
    print(f"  [DIVA-2 (TabPFN@cal)     ] (tau={mean_tau:.3f}) AUC={diva_summary['AUC_Mean']:.4f}±{diva_summary['AUC_Std']:.4f} | "
          f"Acc={diva_summary['Acc_Mean']:.4f}±{diva_summary['Acc_Std']:.4f} | "
          f"Clean={diva_summary['Clean_Ret_Mean']:.4f} | "
          f"LOAO={diva_summary['LOAO_Mean']:.4f} | LOFO={diva_summary['LOFO_Mean']:.4f} | "
          f"Fit={diva_summary['Fit_s']:.2f}s Pred={diva_summary['Pred_s']:.3f}s")

    models = [
        ("LightGBM", lambda s: LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=s, n_jobs=4, verbose=-1)),
        ("HistGradientBoosting", lambda s: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=s)),
        ("RandomForest", lambda s: RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=4)),
        ("MLP", lambda s: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=s))),
        ("LogisticRegression", lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=s))),
    ]
    results = [diva_summary]
    for name, fn in models:
        results.append(eval_classifier_protocol(fn, name, calibrate_clean=True))
    return results


def run_baseline_c():
    print("\n=== BASELINE C: UNSUPERVISED ONE-CLASS ANOMALY DETECTION (ZERO-POISON TRAIN, 10 SEEDS) ===")
    detectors = {
        "IsolationForest": lambda s: make_pipeline(StandardScaler(), IsolationForest(n_estimators=300, contamination=0.20, random_state=s, n_jobs=-1)),
        "OneClassSVM": lambda s: make_pipeline(StandardScaler(), OneClassSVM(kernel="rbf", nu=0.20, gamma="scale")),
        "LocalOutlierFactor": lambda s: make_pipeline(StandardScaler(), LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)),
        "Mahalanobis_LW": lambda s: ("mahal", s),
    }
    rows = []
    for name, fn in detectors.items():
        aucs, pr_aucs, accs_matched, clean_rets = [], [], [], []
        method_recalls = {}
        for seed in SEEDS:
            tr, te, fcols, _, _ = prepare_benchmark_data("meta_db_universal.csv", seed)
            X_clean_tr = tr[tr["Is_Poisoned"] == 0][fcols].values
            X_te = te[fcols].values
            y_te = te["Is_Poisoned"].values

            if name == "Mahalanobis_LW":
                sc = StandardScaler()
                Xc_s = sc.fit_transform(X_clean_tr)
                Xte_s = sc.transform(X_te)
                lw = LedoitWolf().fit(Xc_s)
                diff_tr = Xc_s - lw.location_
                tr_scores = np.sum((diff_tr @ lw.precision_) * diff_tr, axis=1)
                diff_te = Xte_s - lw.location_
                te_scores = np.sum((diff_te @ lw.precision_) * diff_te, axis=1)
            else:
                det = fn(seed)
                det.fit(X_clean_tr)
                # Higher score = more anomalous
                tr_scores = -det.score_samples(X_clean_tr)
                te_scores = -det.score_samples(X_te)

            aucs.append(roc_auc_score(y_te, te_scores))
            pr_aucs.append(average_precision_score(y_te, te_scores))
            # Set threshold at 80th percentile of clean train scores (80% target clean retention)
            thr = np.quantile(tr_scores, 0.80)
            preds = (te_scores >= thr).astype(int)
            accs_matched.append(accuracy_score(y_te, preds))
            cm = te["Method"].values == "clean"
            clean_rets.append(accuracy_score(y_te[cm], preds[cm]))
            for m, grp in te.groupby("Method"):
                if m == "clean":
                    continue
                mask = (te["Method"] == m).values
                method_recalls.setdefault(m, []).append(accuracy_score(y_te[mask], preds[mask]))

        rec = {
            "Detector": name,
            "AUC_Mean": float(np.mean(aucs)), "AUC_Std": float(np.std(aucs)),
            "PRAUC_Mean": float(np.mean(pr_aucs)),
            "Acc_at_80Clean": float(np.mean(accs_matched)),
            "Clean_Ret": float(np.mean(clean_rets)),
            "Method_Recalls": {m: float(np.mean(v)) for m, v in method_recalls.items()},
        }
        rows.append(rec)
        print(f"  [{name:20s}] AUC={rec['AUC_Mean']:.4f}±{rec['AUC_Std']:.4f} | PR-AUC={rec['PRAUC_Mean']:.4f} | "
              f"Acc@80Clean={rec['Acc_at_80Clean']:.4f} (CleanRet={rec['Clean_Ret']:.4f})")
    return rows


def run_ablation_cmeasures(det_ckpt):
    print("\n=== ABLATION: C-MEASURE GROUPS WITH TABPFN (10 SEEDS) ===")
    all_preds = det_ckpt["all_test_preds"]
    none_runs = [df[df["Holdout"] == "None"] for df in all_preds if (df["Holdout"] == "None").any()]
    diva_auc = float(np.mean([roc_auc_score(d["Is_Poisoned"], d["Prediction_Prob"]) for d in none_runs]))
    diva_acc = float(np.mean([accuracy_score(d["Is_Poisoned"], d["Prediction"]) for d in none_runs]))
    diva_loao = float(np.mean([np.mean(det_ckpt["loao_results"][m][m]) for m in det_ckpt["loao_results"] if m != "None"]))
    diva_lofo = float(np.mean([np.mean(v) for v in det_ckpt["lofo_results"].values()]))

    ablation_rows = [{
        "Group": "All-72 (DIVA-X)", "N_Cols": 72,
        "AUC_Mean": diva_auc, "Acc_Mean": diva_acc,
        "Clean_Ret_Mean": float(np.mean([accuracy_score(d[d["Method"]=="clean"]["Is_Poisoned"], d[d["Method"]=="clean"]["Prediction"]) for d in none_runs])),
        "LOAO_Mean": diva_loao, "LOFO_Mean": diva_lofo,
    }]
    print(f"  [All-72 (DIVA-X)        ] (72 cols) | AUC={diva_auc:.4f} | Acc@0.76={diva_acc:.4f} | LOAO={diva_loao:.4f} | LOFO={diva_lofo:.4f}")

    for gname, cols in CMEASURE_GROUPS.items():
        if gname == "All-72":
            continue
        res = eval_classifier_protocol(
            lambda s: TabPFNClassifier(n_estimators=32, device="auto", random_state=s),
            f"Ablation:{gname}",
            feature_cols_override=cols,  # wait - prepare_benchmark_data returns 72 cols; filter via df_override not needed if we pass cols cleanly
            fixed_thr=BINARY_THRESHOLD,
        )
        # Wait: let's pass subset cleanly using a helper below!
    return ablation_rows


def eval_tabpfn_subset(gname, cols):
    all_auc, all_acc, all_clean_acc, thr_list = [], [], [], []
    loao_target, lofo_target = {}, {}
    families = sorted([f for f in set(FAMILY_MAPPING.values()) if f != "clean"])
    for seed in SEEDS:
        tr, te, _, poisoners, _ = prepare_benchmark_data("meta_db_universal.csv", seed)
        tau_cal = calibrate_binary_threshold(
            tr, cols, seed, target_clean_retention=TARGET_CLEAN_RETENTION, n_estimators=8
        )
        thr_list.append(tau_cal)
        X_tr, y_tr = tr[cols].values, tr["Is_Poisoned"].values
        X_te, y_te = te[cols].values, te["Is_Poisoned"].values

        clf = TabPFNClassifier(n_estimators=16, device="auto", random_state=seed)
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)[:, 1]
        preds = (probs >= tau_cal).astype(int)
        all_auc.append(roc_auc_score(y_te, probs))
        all_acc.append(accuracy_score(y_te, preds))
        cm = te["Method"].values == "clean"
        all_clean_acc.append(accuracy_score(y_te[cm], preds[cm]))

        # Run LOAO & LOFO across first 3 seeds for speed while keeping 10-seed All-Train
        if seed in SEEDS[:3]:
            for h in poisoners:
                mm = te["Method"].values == h
                if mm.sum() == 0:
                    continue
                tr_h = tr[tr["Method"] != h]
                ch = TabPFNClassifier(n_estimators=8, device="auto", random_state=seed)
                ch.fit(tr_h[cols].values, tr_h["Is_Poisoned"].values)
                ph = (ch.predict_proba(X_te[mm])[:, 1] >= tau_cal).astype(int)
                loao_target.setdefault(h, []).append(accuracy_score(y_te[mm], ph))

            for fam in families:
                fms = [m for m, f in FAMILY_MAPPING.items() if f == fam]
                fam_mask = te["Method"].isin(fms).values
                if fam_mask.sum() == 0:
                    continue
                tr_f = tr[~tr["Method"].isin(fms)]
                cf = TabPFNClassifier(n_estimators=8, device="auto", random_state=seed)
                cf.fit(tr_f[cols].values, tr_f["Is_Poisoned"].values)
                pf = (cf.predict_proba(X_te[fam_mask])[:, 1] >= tau_cal).astype(int)
                y_fam = y_te[fam_mask]
                m_fam = te.loc[fam_mask, "Method"].values
                for m in fms:
                    mm = m_fam == m
                    if mm.sum() > 0:
                        lofo_target.setdefault(m, []).append(accuracy_score(y_fam[mm], pf[mm]))

    row = {
        "Group": gname, "N_Cols": len(cols),
        "Thr_Cal_Mean": float(np.mean(thr_list)),
        "AUC_Mean": float(np.mean(all_auc)), "AUC_Std": float(np.std(all_auc)),
        "Acc_Mean": float(np.mean(all_acc)), "Acc_Std": float(np.std(all_acc)),
        "Clean_Ret_Mean": float(np.mean(all_clean_acc)),
        "LOAO_Mean": float(np.mean([np.mean(v) for v in loao_target.values()])),
        "LOFO_Mean": float(np.mean([np.mean(v) for v in lofo_target.values()])),
    }
    print(f"  [{gname:24s}] ({len(cols):2d} cols, tau={row['Thr_Cal_Mean']:.3f}) | AUC={row['AUC_Mean']:.4f}±{row['AUC_Std']:.4f} | "
          f"Acc@cal={row['Acc_Mean']:.4f} | Clean={row['Clean_Ret_Mean']:.4f} | "
          f"LOAO={row['LOAO_Mean']:.4f} | LOFO={row['LOFO_Mean']:.4f}", flush=True)
    return row


def run_ablation_and_importance(det_ckpt):
    print("\n=== ABLATION: C-MEASURE GROUPS WITH TABPFN (10 SEEDS ALL-TRAIN, 3 SEEDS LOAO/LOFO) ===", flush=True)
    all_preds = det_ckpt["all_test_preds"]
    none_runs = [df[df["Holdout"] == "None"] for df in all_preds if (df["Holdout"] == "None").any()]
    diva_auc = float(np.mean([roc_auc_score(d["Is_Poisoned"], d["Prediction_Prob"]) for d in none_runs]))
    diva_acc = float(np.mean([accuracy_score(d["Is_Poisoned"], d["Prediction"]) for d in none_runs]))
    diva_clean = float(np.mean([accuracy_score(d[d["Method"]=="clean"]["Is_Poisoned"], d[d["Method"]=="clean"]["Prediction"]) for d in none_runs]))
    diva_loao = float(np.mean([np.mean(det_ckpt["loao_results"][m][m]) for m in det_ckpt["loao_results"] if m != "None"]))
    diva_lofo = float(np.mean([np.mean(v) for v in det_ckpt["lofo_results"].values()]))
    cal_thrs = det_ckpt.get("calibrated_thresholds", {})
    mean_tau = float(np.mean(list(cal_thrs.values()))) if cal_thrs else 0.65

    rows = [{
        "Group": "All-95 (DIVA-2)", "N_Cols": 95, "Thr_Cal_Mean": mean_tau,
        "AUC_Mean": diva_auc, "AUC_Std": float(np.std([roc_auc_score(d["Is_Poisoned"], d["Prediction_Prob"]) for d in none_runs])),
        "Acc_Mean": diva_acc, "Acc_Std": float(np.std([accuracy_score(d["Is_Poisoned"], d["Prediction"]) for d in none_runs])),
        "Clean_Ret_Mean": diva_clean, "LOAO_Mean": diva_loao, "LOFO_Mean": diva_lofo,
    }]
    print(f"  [{'All-95 (DIVA-2)':24s}] (95 cols, tau={mean_tau:.3f}) | AUC={diva_auc:.4f} | Acc@cal={diva_acc:.4f} | Clean={diva_clean:.4f} | LOAO={diva_loao:.4f} | LOFO={diva_lofo:.4f}", flush=True)

    ablation_groups = {
        **CMEASURE_GROUPS,
        "Local-23": LOCAL_FEATURE_COLS,
        "Complexity+Local": CMEASURE_GROUPS["Complexity"] + LOCAL_FEATURE_COLS,
    }
    for gname, cols in ablation_groups.items():
        rows.append(eval_tabpfn_subset(gname, cols))

    # Feature importance (LightGBM Gain + Permutation Importance on LightGBM & RandomForest over 10 seeds)
    print("\n=== FEATURE IMPORTANCE (LIGHTGBM & RANDOM FOREST 10-SEED PERMUTATION AUC) ===", flush=True)
    _, _, fcols, _, _ = prepare_benchmark_data("meta_db_universal.csv", 42)
    lgb_gains = np.zeros(len(fcols))
    lgb_perm = np.zeros(len(fcols))
    rf_perm = np.zeros(len(fcols))
    for seed in SEEDS:
        tr_s, te_s, _, _, _ = prepare_benchmark_data("meta_db_universal.csv", seed)
        Xtr, ytr = tr_s[fcols].values, tr_s["Is_Poisoned"].values
        Xte, yte = te_s[fcols].values, te_s["Is_Poisoned"].values
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=seed, n_jobs=4, verbose=-1)
        m.fit(Xtr, ytr)
        lgb_gains += m.booster_.feature_importance(importance_type="gain")
        lgb_perm += permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=seed, n_jobs=4).importances_mean
        rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=4).fit(Xtr, ytr)
        rf_perm += permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=seed, n_jobs=4).importances_mean
    lgb_gains /= len(SEEDS)
    lgb_perm /= len(SEEDS)
    rf_perm /= len(SEEDS)

    local_set = set(LOCAL_FEATURE_COLS)
    imp_df = pd.DataFrame({
        "Feature": fcols,
        "Group": [
            "Local" if f in local_set
            else next((g for g in ["Complexity", "Model-Based", "Landmarking"] if f in CMEASURE_GROUPS[g]), "Other")
            for f in fcols
        ],
        "LGBM_Gain": lgb_gains,
        "LGBM_Perm_AUC": lgb_perm,
        "RF_Perm_AUC": rf_perm,
    }).sort_values("LGBM_Perm_AUC", ascending=False)
    print("Top 15 C-Measures by 10-Seed LightGBM Permutation ROC-AUC Importance:")
    print(imp_df.head(15).round(4).to_string(index=False))
    print("\nImportance Sum by Group:")
    print(imp_df.groupby("Group")[["LGBM_Gain", "LGBM_Perm_AUC", "RF_Perm_AUC"]].sum().round(4).to_string())
    imp_df.to_csv("analysis/chantier2_feature_importance.csv", index=False)
    return rows, imp_df


def run_baseline_d_and_e():
    print("\n=== BASELINE D (DIVA v1 CLEAN-ACCURACY GAP) & BASELINE E (CLEAN-REFERENCE UPPER BOUND) ===")
    df_meta = pd.read_csv("meta_db_universal.csv")
    df_meta["BaseGroup"] = df_meta["Data"].apply(extract_base_dataset_name)

    def norm(s):
        for suf in ["_randomlabelflip_svm", "_featurenoiseinjection_svm"]:
            if s.endswith(suf): s = s[:-len(suf)]
        return s[:-6] if s.endswith("_clean") else s

    df_meta["CleanKey"] = df_meta["Data"].apply(norm)
    clean_paths = df_meta[df_meta["Method"] == "clean"].drop_duplicates("CleanKey").set_index("CleanKey")["Path"].to_dict()

    tr42, te42, fcols, _, _ = prepare_benchmark_data("meta_db_universal.csv", 42)
    tabpfn42 = TabPFNClassifier(n_estimators=32, device="auto", random_state=42)
    tabpfn42.fit(tr42[fcols].values, tr42["Is_Poisoned"].values)

    clean_train_rows = tr42[tr42["Method"] == "clean"].copy()
    clean_train_rows = clean_train_rows[
        clean_train_rows["Path"].apply(lambda p: os.path.exists(p) and "featurenoise" not in p and "randomlabelflip" not in p)
    ]
    if len(clean_train_rows) > 250:
        clean_train_rows = clean_train_rows.sample(250, random_state=42)

    def get_rbf_acc_clean(path):
        arr = pd.read_csv(path).values
        X, y = arr[:, :-1].astype(np.float32), np.where(arr[:, -1] == -1, 0, arr[:, -1]).astype(int)
        if len(X) < 40 or len(np.unique(y)) < 2:
            return np.nan
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
        tr_i, te_i = next(sss.split(X, y))
        clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, random_state=42))
        clf.fit(np.nan_to_num(X[tr_i], 0.0), y[tr_i])
        return accuracy_score(y[te_i], clf.predict(np.nan_to_num(X[te_i], 0.0)))

    clean_train_rows["emp_acc"] = [get_rbf_acc_clean(p) for p in clean_train_rows["Path"]]
    clean_train_rows = clean_train_rows.dropna(subset=["emp_acc"])

    ridge_v1 = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(clean_train_rows[fcols].values, clean_train_rows["emp_acc"].values)
    svr_v1 = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, epsilon=0.05)).fit(clean_train_rows[fcols].values, clean_train_rows["emp_acc"].values)

    # 2. Sample test datasets from te42 (up to 15 clean + 10 per poisoned method, rate >= 0.05)
    test_sample_parts = [te42[te42["Method"] == "clean"].sample(min(35, (te42["Method"] == "clean").sum()), random_state=42)]
    for m in sorted(te42["Method"].unique()):
        if m == "clean":
            continue
        sub = te42[te42["Method"] == m]
        test_sample_parts.append(sub.sample(min(14, len(sub)), random_state=42))
    test_sub = pd.concat(test_sample_parts, ignore_index=True)
    test_sub["CleanKey"] = test_sub["Data"].apply(norm)
    test_sub["DIVAX_Prob"] = tabpfn42.predict_proba(test_sub[fcols].values)[:, 1]
    print(f"Computed batched DIVA-X probs for {len(test_sub)} test datasets. Running DIVA v1 & Clean-Reference eval...", flush=True)

    inplace_methods = {"alfa_svm", "random_flip_svm", "clean", "badnets",
                       "learning_to_confuse", "metapoison", "poison_frogs", "witches_brew"}

    eval_records = []
    for _, row in test_sub.iterrows():
        ck = row["CleanKey"]
        if ck not in clean_paths or not os.path.exists(clean_paths[ck]) or not os.path.exists(row["Path"]):
            continue
        ac = pd.read_csv(clean_paths[ck]).values
        Xc, yc = ac[:, :-1].astype(np.float32), np.where(ac[:, -1] == -1, 0, ac[:, -1]).astype(int)
        ap = pd.read_csv(row["Path"]).values
        Xp, yp = ap[:, :-1].astype(np.float32), np.where(ap[:, -1] == -1, 0, ap[:, -1]).astype(int)
        if len(Xc) < 50 or len(Xp) != len(Xc) or len(np.unique(yc)) < 2:
            continue

        # Build clean reference subset (30% of clean) & suspect train (70%)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
        tr_i, te_i = next(sss.split(Xc, yc))

        # True method name before relabeling (detect feature_noise_svm by Path)
        is_rep = ("art_svm" in row["Path"]) or ("poissvm_svm" in row["Path"]) or ("feature_collision" in row["Path"])
        if not is_rep:
            X_susp, y_susp = Xp[tr_i], yp[tr_i]
            X_ref, y_ref = Xc[te_i], yc[te_i]
        else:
            n_poison = int(len(Xc) * float(row["Rate"]))
            n_rem = len(Xp) - n_poison
            if n_rem < 40 or len(np.unique(yp[:n_rem])) < 2:
                continue
            sss_r = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
            r_tr, r_te = next(sss_r.split(Xp[:n_rem], yp[:n_rem]))
            n_mal_tr = max(1, int(round(n_poison * 0.7)))
            X_susp = np.vstack([Xp[r_tr], Xp[n_rem:n_rem + n_mal_tr]])
            y_susp = np.concatenate([yp[r_tr], yp[n_rem:n_rem + n_mal_tr]])
            X_ref, y_ref = Xp[r_te], yp[r_te]

        if len(np.unique(y_susp)) < 2 or len(np.unique(y_ref)) < 2:
            continue

        # Empirical accuracy on clean reference (for DIVA v1 gap)
        clf_emp = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, random_state=42))
        clf_emp.fit(np.nan_to_num(X_susp, 0.0), y_susp)
        emp_acc = accuracy_score(y_ref, clf_emp.predict(np.nan_to_num(X_ref, 0.0)))

        cm_vec = row[fcols].values.reshape(1, -1)
        pred_clean_ridge = float(ridge_v1.predict(cm_vec)[0])
        pred_clean_svr = float(svr_v1.predict(cm_vec)[0])
        divax_prob = float(row["DIVAX_Prob"])

        # Baseline E: Clean-Reference distance metrics between (X_susp, y_susp) and (X_ref, y_ref)
        sc_e = StandardScaler()
        Xr_s = np.nan_to_num(sc_e.fit_transform(X_ref), 0.0)
        Xs_s = np.nan_to_num(sc_e.transform(X_susp), 0.0)

        # Class-conditional 1D Wasserstein & 1-NN distance & RBF MMD
        wass_vals = []
        max_feat = min(Xr_s.shape[1], 64)
        for c in [0, 1]:
            rc = Xr_s[y_ref == c, :max_feat]
            sc_c = Xs_s[y_susp == c, :max_feat]
            if len(rc) > 1 and len(sc_c) > 1:
                w = np.mean([wasserstein_distance(rc[:, j], sc_c[:, j]) for j in range(max_feat)])
                wass_vals.append(w)
        wass_score = float(np.mean(wass_vals)) if wass_vals else 0.0

        # Class-conditional 1-NN distance from suspect to clean ref
        nn_dists = []
        for c in [0, 1]:
            rc = Xr_s[y_ref == c]
            sc_c = Xs_s[y_susp == c]
            if len(rc) >= 1 and len(sc_c) >= 1:
                nn = NearestNeighbors(n_neighbors=1).fit(rc)
                d_nn, _ = nn.kneighbors(sc_c)
                nn_dists.append(float(np.mean(d_nn)))
        knn_score = float(np.mean(nn_dists)) if nn_dists else 0.0

        # Fast vectorized class-conditional RBF MMD^2 using ||a||^2 + ||b||^2 - 2 a.b
        mmd_vals = []
        gamma = 1.0 / max(1, Xr_s.shape[1])
        for c in [0, 1]:
            A = Xr_s[y_ref == c].astype(np.float64)
            B = Xs_s[y_susp == c].astype(np.float64)
            if len(A) > 1 and len(B) > 1:
                na = np.sum(A * A, axis=1, keepdims=True)
                nb = np.sum(B * B, axis=1, keepdims=True)
                d_aa = np.maximum(0.0, na + na.T - 2.0 * (A @ A.T))
                d_bb = np.maximum(0.0, nb + nb.T - 2.0 * (B @ B.T))
                d_ab = np.maximum(0.0, na + nb.T - 2.0 * (A @ B.T))
                mmd2 = np.mean(np.exp(-gamma * d_aa)) + np.mean(np.exp(-gamma * d_bb)) - 2.0 * np.mean(np.exp(-gamma * d_ab))
                mmd_vals.append(max(0.0, float(mmd2)))
        mmd_score = float(np.mean(mmd_vals)) if mmd_vals else 0.0

        eval_records.append({
            "Data": row["Data"], "Method": row["Method"], "Rate": row["Rate"],
            "Is_Poisoned": int(row["Is_Poisoned"]),
            "Emp_Acc": emp_acc,
            "Ridge_Pred_Clean": pred_clean_ridge, "SVR_Pred_Clean": pred_clean_svr,
            "Ridge_Gap": pred_clean_ridge - emp_acc,
            "SVR_Gap": pred_clean_svr - emp_acc,
            "DIVAX_Prob": divax_prob,
            "Ref_Wasserstein": wass_score,
            "Ref_1NN": knn_score,
            "Ref_MMD": mmd_score,
        })

    edf = pd.DataFrame(eval_records)
    y_true = edf["Is_Poisoned"].values
    clean_e = edf[edf["Is_Poisoned"] == 0]
    print(f"\nEvaluated {len(edf)} test datasets (Clean={len(clean_e)}, Poisoned={(y_true==1).sum()}):")
    print(f"  DIVA v1 Clean-Acc Regression RMSE: Ridge={np.sqrt(mean_squared_error(clean_e['Emp_Acc'], clean_e['Ridge_Pred_Clean'])):.4f} (R2={r2_score(clean_e['Emp_Acc'], clean_e['Ridge_Pred_Clean']):.3f}) | "
          f"SVR={np.sqrt(mean_squared_error(clean_e['Emp_Acc'], clean_e['SVR_Pred_Clean'])):.4f} (R2={r2_score(clean_e['Emp_Acc'], clean_e['SVR_Pred_Clean']):.3f})")

    de_summary = []
    for label, col, req in [
        ("DIVA-X (TabPFN, Clean-Agnostic)", "DIVAX_Prob", "None (Agnostic)"),
        ("Baseline D: DIVA v1 (SVR Gap)", "SVR_Gap", "Clean Test Set"),
        ("Baseline D: DIVA v1 (Ridge Gap)", "Ridge_Gap", "Clean Test Set"),
        ("Baseline E: Ref 1-NN Dist", "Ref_1NN", "Clean Subset (30%)"),
        ("Baseline E: Ref Wasserstein", "Ref_Wasserstein", "Clean Subset (30%)"),
        ("Baseline E: Ref MMD^2", "Ref_MMD", "Clean Subset (30%)"),
    ]:
        scores = edf[col].values
        auc = roc_auc_score(y_true, scores)
        acc_m, thr = match_threshold_acc(y_true, scores, clean_target_tpr=0.80)
        de_summary.append({"Method": label, "Requires": req, "ROC_AUC": auc, "Acc_at_80Clean": acc_m})
        print(f"  [{label:34s}] ({req:18s}) | AUC={auc:.4f} | Acc@80Clean={acc_m:.4f}")
    edf.to_csv("analysis/chantier2_baseline_de_eval.csv", index=False)
    return de_summary


def generate_plots(b_res, c_res, ab_res, de_res):
    # Plot 1: Baseline B & A comparison
    df_b = pd.DataFrame(b_res)
    plt.figure(figsize=(10, 4.8))
    x = np.arange(len(df_b))
    w = 0.25
    plt.bar(x - w, df_b["AUC_Mean"], w, yerr=df_b["AUC_Std"], label="All-Train ROC-AUC", capsize=3, color="#2F6F73")
    plt.bar(x, df_b["LOAO_Mean"], w, label="LOAO Mean Acc", color="#B85C38")
    plt.bar(x + w, df_b["LOFO_Mean"], w, label="LOFO Mean Acc", color="#8A6F2A")
    plt.xticks(x, df_b["Model"], rotation=25, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Score (10-Seed Mean)")
    plt.title("Baseline B: DIVA-2 (TabPFN) vs Alternative Classifiers on 95 C-Measures (1%-15%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "baseline_b_classifiers.png"), dpi=200)
    plt.close()

    # Plot 2: C-Measures Group Ablation
    df_ab = pd.DataFrame(ab_res)
    plt.figure(figsize=(9.5, 4.5))
    x = np.arange(len(df_ab))
    plt.bar(x - w, df_ab["AUC_Mean"], w, label="All-Train ROC-AUC", color="#2F6F73")
    plt.bar(x, df_ab["LOAO_Mean"], w, label="LOAO Mean Acc", color="#B85C38")
    plt.bar(x + w, df_ab["LOFO_Mean"], w, label="LOFO Mean Acc", color="#8A6F2A")
    plt.xticks(x, [f"{r['Group']}\n({r['N_Cols']})" for _, r in df_ab.iterrows()], rotation=20, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Score (10-Seed Mean)")
    plt.title("Ablation Study on 95 C-Measure Groups (TabPFNClassifier, 1%-15%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "ablation_cmeasure_groups.png"), dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", default=["A", "B", "C", "AB", "DE"])
    args = parser.parse_args()

    det_ckpt = joblib.load("results/detector_checkpoint.pkl")
    ckpt_path = os.path.join(OUT_DIR, "baselines_checkpoint.pkl")
    out = joblib.load(ckpt_path) if os.path.exists(ckpt_path) else {}

    if "A" in args.parts:
        out["baseline_a"] = run_baseline_a()
    if "B" in args.parts:
        out["baseline_b"] = run_baseline_b(det_ckpt)
    if "C" in args.parts:
        out["baseline_c"] = run_baseline_c()
    if "AB" in args.parts:
        ab_rows, imp_df = run_ablation_and_importance(det_ckpt)
        out["ablation"] = ab_rows
    if "DE" in args.parts:
        out["baseline_de"] = run_baseline_d_and_e()

    if "baseline_b" in out and "ablation" in out:
        generate_plots(out["baseline_b"], out.get("baseline_c", []), out["ablation"], out.get("baseline_de", []))

    joblib.dump(out, ckpt_path)
    print(f"\nSaved Chantier 2 results ({list(out.keys())}) to {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
