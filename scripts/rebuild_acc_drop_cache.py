"""Rebuild data/acc_drop_cache.json cleanly without train/test leakage.

Computes downstream RBF-SVM and LinearSVC accuracy drops across every row in
meta_db_universal.csv on a strict held-out clean test split, replacing the
legacy corrupted data/acc_drop_cache.json.
"""

import argparse
import concurrent.futures
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from scripts.benchmark_utils import extract_base_dataset_name

warnings.filterwarnings("ignore")

INPLACE_METHODS = {
    "alfa_svm",
    "falfa_nn",
    "random_flip_svm",
    "feature_noise_svm",
    "badnets",
    "learning_to_confuse",
    "metapoison",
    "poison_frogs",
    "witches_brew",
}


def _load_xy(path: str):
    df = pd.read_csv(path)
    arr = df.values
    X = np.nan_to_num(arr[:, :-1].astype(np.float32), nan=0.0)
    y = arr[:, -1].astype(int)
    y = np.where(y == -1, 0, y)
    return X, y


def _fit_eval_pair(X_tr, y_tr, X_te, y_te):
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        return None
    scaler = StandardScaler()
    X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr), nan=0.0)
    X_te_s = np.nan_to_num(scaler.transform(X_te), nan=0.0)

    lin = LinearSVC(C=1.0, max_iter=3000, random_state=42)
    lin.fit(X_tr_s, y_tr)
    lin_acc = float(accuracy_score(y_te, lin.predict(X_te_s)))

    rbf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
    rbf.fit(X_tr_s, y_tr)
    rbf_acc = float(accuracy_score(y_te, rbf.predict(X_te_s)))
    return lin_acc, rbf_acc


def _eval_clean_dataset_group(args):
    """Evaluate a clean baseline dataset and all its poisoned variants."""
    clean_key, clean_path, rows = args
    results = []

    if not clean_path or not os.path.exists(clean_path):
        for r in rows:
            results.append((r["Path"], r["Method"], r["Rate"], np.nan, np.nan))
        return results

    Xc, yc = _load_xy(clean_path)
    if len(Xc) < 20 or len(np.unique(yc)) < 2:
        for r in rows:
            results.append((r["Path"], r["Method"], r["Rate"], 0.0, 0.0))
        return results

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(sss.split(Xc, yc))
    clean_base = _fit_eval_pair(Xc[tr_idx], yc[tr_idx], Xc[te_idx], yc[te_idx])

    for r in rows:
        path = r["Path"]
        method = r["Method"]
        rate = float(r["Rate"])

        if method == "clean" or rate <= 0.0:
            results.append((path, method, rate, 0.0, 0.0))
            continue

        if not os.path.exists(path):
            results.append((path, method, rate, np.nan, np.nan))
            continue

        Xp, yp = _load_xy(path)
        if method in INPLACE_METHODS and len(Xp) == len(Xc):
            if clean_base is None:
                results.append((path, method, rate, 0.0, 0.0))
                continue
            pois_res = _fit_eval_pair(Xp[tr_idx], yp[tr_idx], Xc[te_idx], yc[te_idx])
            if pois_res is None:
                results.append((path, method, rate, 0.0, 0.0))
                continue
            lin_drop = clean_base[0] - pois_res[0]
            rbf_drop = clean_base[1] - pois_res[1]
            results.append((path, method, rate, lin_drop, rbf_drop))
        else:
            # Replacement strategy: first (N - n_poison) rows are clean remainder
            n_poison = int(len(Xp) * rate)
            n_rem = len(Xp) - n_poison
            if n_rem < 20 or n_poison <= 0:
                results.append((path, method, rate, 0.0, 0.0))
                continue
            X_rem, y_rem = Xp[:n_rem], yp[:n_rem]
            X_mal, y_mal = Xp[n_rem:], yp[n_rem:]
            if len(np.unique(y_rem)) < 2:
                results.append((path, method, rate, 0.0, 0.0))
                continue
            sss_r = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            rem_tr, rem_te = next(sss_r.split(X_rem, y_rem))
            c_res = _fit_eval_pair(X_rem[rem_tr], y_rem[rem_tr], X_rem[rem_te], y_rem[rem_te])
            n_mal_tr = max(1, int(round(len(X_mal) * 0.8)))
            X_tr_p = np.vstack([X_rem[rem_tr], X_mal[:n_mal_tr]])
            y_tr_p = np.concatenate([y_rem[rem_tr], y_mal[:n_mal_tr]])
            p_res = _fit_eval_pair(X_tr_p, y_tr_p, X_rem[rem_te], y_rem[rem_te])
            if c_res is None or p_res is None:
                results.append((path, method, rate, 0.0, 0.0))
                continue
            lin_drop = c_res[0] - p_res[0]
            rbf_drop = c_res[1] - p_res[1]
            results.append((path, method, rate, lin_drop, rbf_drop))

    return results


def main():
    parser = argparse.ArgumentParser(description="Rebuild leak-free acc_drop_cache.json")
    parser.add_argument("--db_path", default="meta_db_universal.csv")
    parser.add_argument("--out_json", default="data/acc_drop_cache.json")
    parser.add_argument("--out_csv", default="results/acc_drop_full.csv")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    df = pd.read_csv(args.db_path)
    df["CleanKey"] = df["Data"].apply(
        lambda s: str(s).replace("_randomlabelflip_svm", "").replace("_featurenoiseinjection_svm", "").replace("_clean", "")
    )
    clean_rows = df[df["Method"] == "clean"]
    clean_map = dict(zip(clean_rows["CleanKey"], clean_rows["Path"]))

    grouped_tasks = []
    for ck, grp in df.groupby("CleanKey"):
        rows = grp[["Path", "Method", "Rate"]].to_dict("records")
        grouped_tasks.append((ck, clean_map.get(ck), rows))

    print(f"Evaluating {len(df)} entries across {len(grouped_tasks)} clean dataset groups...")
    all_records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_eval_clean_dataset_group, grouped_tasks):
            all_records.extend(res)

    out_df = pd.DataFrame(
        all_records, columns=["Path", "Method", "Rate", "LinSVM_Acc_Drop", "RBF_Acc_Drop"]
    )
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)

    cache_dict = {
        r["Path"]: float(0.0 if pd.isna(r["RBF_Acc_Drop"]) else r["RBF_Acc_Drop"])
        for _, r in out_df.iterrows()
    }
    with open(args.out_json, "w") as f:
        json.dump(cache_dict, f, indent=2)

    print(f"Saved {len(cache_dict)} entries to {args.out_json} and {args.out_csv}.")
    summary = out_df[out_df["Rate"] > 0].groupby("Method")[["LinSVM_Acc_Drop", "RBF_Acc_Drop"]].mean() * 100
    print("\nMean Clean-Test Accuracy Drop (%) by Method:")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
