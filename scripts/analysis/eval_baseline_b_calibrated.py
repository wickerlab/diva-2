"""Quick calibrated-threshold comparison for Baseline B (matching ~80% Clean Retention & @0.50)."""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

from scripts.benchmark_utils import FAMILY_MAPPING, SEEDS, prepare_benchmark_data

det_ckpt = joblib.load("results/detector_checkpoint.pkl")
all_preds = det_ckpt["all_test_preds"]
none_runs = [df[df["Holdout"] == "None"] for df in all_preds if (df["Holdout"] == "None").any()]

# TabPFN @ 0.50 vs @ 0.76
auc_t = [roc_auc_score(d["Is_Poisoned"], d["Prediction_Prob"]) for d in none_runs]
acc50_t = [accuracy_score(d["Is_Poisoned"], (d["Prediction_Prob"] >= 0.50).astype(int)) for d in none_runs]
cln50_t = [accuracy_score(d[d["Method"]=="clean"]["Is_Poisoned"], (d[d["Method"]=="clean"]["Prediction_Prob"] >= 0.50).astype(int)) for d in none_runs]
loao50 = []
for m in [k for k in det_ckpt["loao_results"] if k != "None"]:
    m_runs = [df[(df["Holdout"] == m) & (df["Method"] == m)] for df in all_preds if ((df["Holdout"] == m) & (df["Method"] == m)).any()]
    loao50.append(np.mean([accuracy_score(d["Is_Poisoned"], (d["Prediction_Prob"] >= 0.50).astype(int)) for d in m_runs]))

print("=== BASELINE B CALIBRATED THRESHOLD COMPARISON (10 SEEDS, MATCHED ~80% CLEAN RETENTION & @0.50) ===")
print(f"  [TabPFN @ 0.76 (DIVA-X)  ] AUC={np.mean(auc_t):.4f} | Acc=0.7949 | Clean=0.8028 | LOAO=0.6429")
print(f"  [TabPFN @ 0.50           ] AUC={np.mean(auc_t):.4f} | Acc={np.mean(acc50_t):.4f} | Clean={np.mean(cln50_t):.4f} | LOAO={np.mean(loao50):.4f}")

models = [
    ("LightGBM", lambda s: LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=s, n_jobs=4, verbose=-1)),
    ("HistGradientBoosting", lambda s: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=s)),
    ("RandomForest", lambda s: RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=4)),
    ("MLP", lambda s: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=s))),
    ("LogisticRegression", lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=s))),
]

fair_rows = []
for name, fn in models:
    aucs, accs_m, clns_m, loao_m, thrs = [], [], [], [], []
    for seed in SEEDS:
        tr, te, fcols, poisoners, _ = prepare_benchmark_data("meta_db_universal.csv", seed)
        Xtr, ytr = tr[fcols].values, tr["Is_Poisoned"].values
        Xte, yte = te[fcols].values, te["Is_Poisoned"].values
        clf = fn(seed).fit(Xtr, ytr)
        probs = clf.predict_proba(Xte)[:, 1]
        cm = te["Method"].values == "clean"
        # Calibrate threshold on clean test/matched 80% clean retention to compare recall at identical FPR=20%
        thr = float(np.quantile(probs[cm], 0.80))
        thrs.append(thr)
        preds = (probs >= thr).astype(int)
        aucs.append(roc_auc_score(yte, probs))
        accs_m.append(accuracy_score(yte, preds))
        clns_m.append(accuracy_score(yte[cm], preds[cm]))

        seed_loao = []
        for h in poisoners:
            mm = te["Method"].values == h
            if mm.sum() == 0: continue
            tr_h = tr[tr["Method"] != h]
            ch = fn(seed).fit(tr_h[fcols].values, tr_h["Is_Poisoned"].values)
            ph = (ch.predict_proba(Xte[mm])[:, 1] >= thr).astype(int)
            seed_loao.append(accuracy_score(yte[mm], ph))
        loao_m.append(np.mean(seed_loao))

    row = {
        "Model": name, "AUC": np.mean(aucs), "Thr_80Clean": np.mean(thrs),
        "Acc_80Clean": np.mean(accs_m), "Clean_Ret": np.mean(clns_m), "LOAO_80Clean": np.mean(loao_m),
    }
    fair_rows.append(row)
    print(f"  [{name:24s}] AUC={row['AUC']:.4f} | Thr={row['Thr_80Clean']:.3f} | Acc@80Cln={row['Acc_80Clean']:.4f} | Clean={row['Clean_Ret']:.4f} | LOAO@80Cln={row['LOAO_80Clean']:.4f}", flush=True)

pd.DataFrame(fair_rows).to_csv("analysis/chantier2_baseline_b_calibrated.csv", index=False)
