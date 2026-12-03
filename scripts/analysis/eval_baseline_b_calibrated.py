"""Calibrated-threshold comparison for Baseline B on the 95-feature 1%-15% MetaDB (zero test leakage)."""

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.benchmark_utils import SEEDS, TARGET_CLEAN_RETENTION, prepare_benchmark_data


def _calibrate_gkf_thr(fn, tr: pd.DataFrame, fcols: list, seed: int) -> float:
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(tr))
    X = tr[fcols].values
    y = tr["Is_Poisoned"].values
    for f_tr, f_val in gkf.split(X, y, tr["BaseGroup"]):
        c = fn(seed).fit(X[f_tr], y[f_tr])
        oof[f_val] = c.predict_proba(X[f_val])[:, 1]
    return float(np.quantile(oof[y == 0], TARGET_CLEAN_RETENTION))


def main():
    det_ckpt = joblib.load("results/detector_checkpoint.pkl")
    all_preds = det_ckpt["all_test_preds"]
    none_runs = [df[df["Holdout"] == "None"] for df in all_preds if (df["Holdout"] == "None").any()]

    auc_t = [roc_auc_score(d["Is_Poisoned"], d["Prediction_Prob"]) for d in none_runs]
    acc_cal_t = [accuracy_score(d["Is_Poisoned"], d["Prediction"]) for d in none_runs]
    cln_cal_t = [
        accuracy_score(d[d["Method"] == "clean"]["Is_Poisoned"], d[d["Method"] == "clean"]["Prediction"])
        for d in none_runs
    ]
    loao_cal_t = [
        float(np.mean(det_ckpt["loao_results"][m][m]))
        for m in det_ckpt["loao_results"]
        if m != "None" and m in det_ckpt["loao_results"][m]
    ]
    cal_thrs = det_ckpt.get("calibrated_thresholds", {})
    mean_tau = float(np.mean(list(cal_thrs.values()))) if cal_thrs else 0.65

    acc50_t = [accuracy_score(d["Is_Poisoned"], (d["Prediction_Prob"] >= 0.50).astype(int)) for d in none_runs]
    cln50_t = [
        accuracy_score(d[d["Method"] == "clean"]["Is_Poisoned"], (d[d["Method"] == "clean"]["Prediction_Prob"] >= 0.50).astype(int))
        for d in none_runs
    ]
    loao50 = []
    for m in [k for k in det_ckpt["loao_results"] if k != "None"]:
        m_runs = [
            df[(df["Holdout"] == m) & (df["Method"] == m)]
            for df in all_preds
            if ((df["Holdout"] == m) & (df["Method"] == m)).any()
        ]
        if m_runs:
            loao50.append(np.mean([accuracy_score(d["Is_Poisoned"], (d["Prediction_Prob"] >= 0.50).astype(int)) for d in m_runs]))

    print("=== BASELINE B CALIBRATED THRESHOLD COMPARISON (10 SEEDS, 95 FEATURES, 1%-15%) ===")
    print(f"  [TabPFN @ cal ({mean_tau:.3f})   ] AUC={np.mean(auc_t):.4f} | Acc={np.mean(acc_cal_t):.4f} | Clean={np.mean(cln_cal_t):.4f} | LOAO={np.mean(loao_cal_t):.4f}")
    print(f"  [TabPFN @ 0.50           ] AUC={np.mean(auc_t):.4f} | Acc={np.mean(acc50_t):.4f} | Clean={np.mean(cln50_t):.4f} | LOAO={np.mean(loao50):.4f}")

    models = [
        ("LightGBM", lambda s: LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=s, n_jobs=4, verbose=-1)),
        ("HistGradientBoosting", lambda s: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=s)),
        ("RandomForest", lambda s: RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=4)),
        ("MLP", lambda s: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=s))),
        ("LogisticRegression", lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=s))),
    ]

    fair_rows = [{
        "Model": "TabPFN (DIVA-2)",
        "AUC": float(np.mean(auc_t)),
        "Thr_80Clean": mean_tau,
        "Acc_80Clean": float(np.mean(acc_cal_t)),
        "Clean_Ret": float(np.mean(cln_cal_t)),
        "LOAO_80Clean": float(np.mean(loao_cal_t)),
    }]
    for name, fn in models:
        aucs, accs_m, clns_m, loao_m, thrs = [], [], [], [], []
        for seed in SEEDS:
            tr, te, fcols, poisoners, _ = prepare_benchmark_data("meta_db_universal.csv", seed)
            thr = _calibrate_gkf_thr(fn, tr, fcols, seed)
            thrs.append(thr)
            Xtr, ytr = tr[fcols].values, tr["Is_Poisoned"].values
            Xte, yte = te[fcols].values, te["Is_Poisoned"].values
            clf = fn(seed).fit(Xtr, ytr)
            probs = clf.predict_proba(Xte)[:, 1]
            cm = te["Method"].values == "clean"
            preds = (probs >= thr).astype(int)
            aucs.append(roc_auc_score(yte, probs))
            accs_m.append(accuracy_score(yte, preds))
            clns_m.append(accuracy_score(yte[cm], preds[cm]))

            seed_loao = []
            for h in poisoners:
                mm = te["Method"].values == h
                if mm.sum() == 0:
                    continue
                tr_h = tr[tr["Method"] != h]
                ch = fn(seed).fit(tr_h[fcols].values, tr_h["Is_Poisoned"].values)
                ph = (ch.predict_proba(Xte[mm])[:, 1] >= thr).astype(int)
                seed_loao.append(accuracy_score(yte[mm], ph))
            loao_m.append(np.mean(seed_loao))

        row = {
            "Model": name,
            "AUC": float(np.mean(aucs)),
            "Thr_80Clean": float(np.mean(thrs)),
            "Acc_80Clean": float(np.mean(accs_m)),
            "Clean_Ret": float(np.mean(clns_m)),
            "LOAO_80Clean": float(np.mean(loao_m)),
        }
        fair_rows.append(row)
        print(
            f"  [{name:24s}] AUC={row['AUC']:.4f} | Thr={row['Thr_80Clean']:.3f} | "
            f"Acc@80Cln={row['Acc_80Clean']:.4f} | Clean={row['Clean_Ret']:.4f} | LOAO@80Cln={row['LOAO_80Clean']:.4f}",
            flush=True,
        )

    pd.DataFrame(fair_rows).to_csv("analysis/chantier2_baseline_b_calibrated.csv", index=False)


if __name__ == "__main__":
    main()
