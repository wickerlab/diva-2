"""Evaluate new non-SVM & targeted-flip tabular attacks (BoundaryFlip, TabDoor, SubpopPoison).

Generates poisoned datasets across 1%-15% rates on OpenML + Synthetic tabular datasets,
verifies downstream attack impact on non-SVM models (LightGBM, MLP), and evaluates
DIVA-2 both Zero-Shot (unseen by Stage 1) and Integrated (LOAO / In-Distribution).
"""

import argparse
import concurrent.futures
import os
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier

from pymfe.mfe import MFE
from scripts.analysis.local_cmeasures import LOCAL_FEATURE_COLS, extract_local_from_arrays
from scripts.benchmark_utils import SEEDS, calibrate_binary_threshold, extract_base_dataset_name, prepare_benchmark_data
from scripts.poisoner.boundary_flip.boundary_flip_generate_metadb import BoundaryFlipPoisoner
from scripts.poisoner.subpop_poison.subpop_poison_generate_metadb import SubpopPoisoner
from scripts.poisoner.tabdoor.tabdoor_generate_metadb import TabDoorPoisoner

warnings.filterwarnings("ignore")

RATES = [0.01, 0.05, 0.10, 0.15]
OUT_CSV = "analysis/new_tabular_attacks_summary.csv"
OUT_DB = "results/new_tabular_attacks_cmeasures.csv"


def _process_one_clean(args):
    clean_path, data_name, fcols = args
    if not clean_path or not os.path.exists(clean_path):
        return []
    # Skip very high-dimensional / large OpenML datasets where PyMFE complexity takes minutes
    if os.path.getsize(clean_path) > 3_000_000:
        return []
    df_chk = pd.read_csv(clean_path, nrows=5)
    if df_chk.shape[1] > 300:
        return []

    poisoners = [
        BoundaryFlipPoisoner(base_folder="data"),
        TabDoorPoisoner(base_folder="data"),
        SubpopPoisoner(base_folder="data"),
    ]
    rows = []
    for p in poisoners:
        metas = []
        for rate in RATES:
            out_path = os.path.join(p.poisoned_dir, f"{data_name}_{p.name}_{rate:.2f}.csv")
            if os.path.exists(out_path):
                metas.append({"Path": out_path, "Data": data_name, "Method": p.name, "Rate": float(rate), "Is_Poisoned": int(rate > 0)})
        if len(metas) < len(RATES):
            metas = p.apply_poisoning(clean_path, RATES)
        for m in metas:
            df_p = pd.read_csv(m["Path"])
            arr = df_p.values
            X = np.nan_to_num(arr[:, :-1].astype(np.float32), nan=0.0)
            y = np.where(arr[:, -1].astype(int) == -1, 0, arr[:, -1].astype(int))
            if len(np.unique(y)) < 2:
                continue
            mfe = MFE(groups=["complexity", "model-based", "landmarking"], random_state=42)
            mfe.fit(X, y)
            mf_f, mf_v = mfe.extract()
            pymfe_d = dict(zip(mf_f, mf_v))
            local_d = extract_local_from_arrays(X, y) or {}
            merged = {**pymfe_d, **local_d}
            row = {
                "Data": data_name,
                "Path": m["Path"],
                "Method": m["Method"],
                "Rate": m["Rate"],
                "Is_Poisoned": m["Is_Poisoned"],
                "BaseGroup": extract_base_dataset_name(data_name),
            }
            for c in fcols:
                row[c] = float(merged.get(c, 0.0))
            rows.append(row)
    return rows


def measure_nonsvm_impact(clean_paths: list, new_df: pd.DataFrame):
    """Verify downstream attack effectiveness on LightGBM and MLP."""
    impact_rows = []
    clean_map = {d: p for d, p in clean_paths}
    sub10 = new_df[new_df["Rate"] == 0.10]
    for method in ["boundary_flip", "tabdoor", "subpop_poison"]:
        drops_lgbm, drops_mlp = [], []
        for _, r in sub10[sub10["Method"] == method].head(20).iterrows():
            cpath = clean_map.get(r["Data"])
            if not cpath or not os.path.exists(cpath) or not os.path.exists(r["Path"]):
                continue
            dc = pd.read_csv(cpath).values
            dp = pd.read_csv(r["Path"]).values
            Xc, yc = np.nan_to_num(dc[:, :-1]), np.where(dc[:, -1].astype(int) == -1, 0, dc[:, -1].astype(int))
            Xp, yp = np.nan_to_num(dp[:, :-1]), np.where(dp[:, -1].astype(int) == -1, 0, dp[:, -1].astype(int))
            if len(Xc) != len(Xp) or len(np.unique(yc)) < 2:
                continue
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            tr_i, te_i = next(sss.split(Xc, yc))
            sc = StandardScaler()
            Xtr_c, Xte_c = sc.fit_transform(Xc[tr_i]), sc.transform(Xc[te_i])
            Xtr_p = sc.transform(Xp[tr_i])

            lgb_c = LGBMClassifier(n_estimators=50, random_state=42, verbose=-1).fit(Xtr_c, yc[tr_i])
            lgb_p = LGBMClassifier(n_estimators=50, random_state=42, verbose=-1).fit(Xtr_p, yp[tr_i])
            drops_lgbm.append(accuracy_score(yc[te_i], lgb_c.predict(Xte_c)) - accuracy_score(yc[te_i], lgb_p.predict(Xte_c)))

            mlp_c = MLPClassifier(hidden_layer_sizes=(64,), max_iter=150, random_state=42).fit(Xtr_c, yc[tr_i])
            mlp_p = MLPClassifier(hidden_layer_sizes=(64,), max_iter=150, random_state=42).fit(Xtr_p, yp[tr_i])
            drops_mlp.append(accuracy_score(yc[te_i], mlp_c.predict(Xte_c)) - accuracy_score(yc[te_i], mlp_p.predict(Xte_c)))

        impact_rows.append({
            "Method": method,
            "LGBM_AccDrop_10pct": float(np.mean(drops_lgbm)) if drops_lgbm else 0.0,
            "MLP_AccDrop_10pct": float(np.mean(drops_mlp)) if drops_mlp else 0.0,
        })
    return impact_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", default="meta_db_universal.csv")
    parser.add_argument("--n_clean", type=int, default=40)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    os.makedirs("analysis", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    df = pd.read_csv(args.db_path)
    _, _, fcols, _, _ = prepare_benchmark_data(args.db_path, seed=42)

    cln_tab = df[(df["Method"] == "clean") & (~df["Data"].str.contains("_vs_", na=False))].drop_duplicates(subset=["Data"])
    openml_cln = cln_tab[cln_tab["Data"].str.startswith("openml_")].head(args.n_clean // 2)
    synth_cln = cln_tab[~cln_tab["Data"].str.startswith("openml_")].head(args.n_clean - len(openml_cln))
    sel_cln = pd.concat([openml_cln, synth_cln], ignore_index=True)

    if os.path.exists(OUT_DB):
        new_df = pd.read_csv(OUT_DB)
        print(f"Loaded cached new tabular attacks C-Measures: {OUT_DB} ({len(new_df)} rows)")
    else:
        tasks = [(r["Path"], r["Data"], fcols) for _, r in sel_cln.iterrows()]
        print(f"Generating & extracting 95 C-Measures for {len(tasks)} clean datasets x 3 attacks x {len(RATES)} rates...")
        all_rows = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_process_one_clean, tasks, chunksize=2):
                all_rows.extend(res)
        new_df = pd.DataFrame(all_rows)
        new_df[fcols] = new_df[fcols].fillna(0)
        new_df.to_csv(OUT_DB, index=False)
        print(f"Saved {OUT_DB} ({len(new_df)} rows).")

    clean_pairs = list(zip(sel_cln["Data"], sel_cln["Path"]))
    impacts = measure_nonsvm_impact(clean_pairs, new_df)
    print("\n=== NON-SVM VICTIM IMPACT (10% RATE) ===")
    for imp in impacts:
        print(f"  [{imp['Method']:16s}] LGBM Drop={imp['LGBM_AccDrop_10pct']:+.4f} | MLP Drop={imp['MLP_AccDrop_10pct']:+.4f}")

    # Evaluate Zero-Shot & Integrated detection across 5 seeds
    seeds = SEEDS[:5]
    eval_rows = []
    new_groups = set(new_df["BaseGroup"].unique())
    for method in ["boundary_flip", "tabdoor", "subpop_poison"]:
        zs_aucs, zs_recs, inc_aucs, inc_recs = [], [], [], []
        m_sub = new_df[new_df["Method"] == method]
        for seed in seeds:
            tr_df, te_df, _, _, _ = prepare_benchmark_data(args.db_path, seed)
            # Zero-shot: train strictly on existing MetaDB (excluding any BaseGroup in te_df or m_sub test)
            tr_zs = tr_df[~tr_df["BaseGroup"].isin(new_groups & set(te_df["BaseGroup"]))]
            thr_zs = calibrate_binary_threshold(tr_zs, fcols, seed, n_estimators=8)
            clf_zs = TabPFNClassifier(n_estimators=16, device="auto", random_state=seed)
            clf_zs.fit(tr_zs[fcols].values, tr_zs["Is_Poisoned"].values)

            te_cln = te_df[te_df["Method"] == "clean"]
            te_m = m_sub[m_sub["BaseGroup"].isin(set(te_df["BaseGroup"]))]
            if len(te_m) == 0:
                te_m = m_sub
            y_eval = np.concatenate([te_cln["Is_Poisoned"].values, te_m["Is_Poisoned"].values])
            X_eval = np.vstack([te_cln[fcols].values, te_m[fcols].values])
            probs_zs = clf_zs.predict_proba(X_eval)[:, 1]
            zs_aucs.append(roc_auc_score(y_eval, probs_zs))
            zs_recs.append(float(np.mean(probs_zs[len(te_cln):] >= thr_zs)))

            # Integrated: add train-group rows of new attacks to tr_df
            tr_m = m_sub[m_sub["BaseGroup"].isin(set(tr_df["BaseGroup"]))]
            tr_inc = pd.concat([tr_df, tr_m], ignore_index=True)
            thr_inc = calibrate_binary_threshold(tr_inc, fcols, seed, n_estimators=8)
            clf_inc = TabPFNClassifier(n_estimators=16, device="auto", random_state=seed)
            clf_inc.fit(tr_inc[fcols].values, tr_inc["Is_Poisoned"].values)
            probs_inc = clf_inc.predict_proba(X_eval)[:, 1]
            inc_aucs.append(roc_auc_score(y_eval, probs_inc))
            inc_recs.append(float(np.mean(probs_inc[len(te_cln):] >= thr_inc)))

        imp_d = next((x for x in impacts if x["Method"] == method), {})
        row = {
            "Method": method,
            "LGBM_Drop_10pct": imp_d.get("LGBM_AccDrop_10pct", 0.0),
            "MLP_Drop_10pct": imp_d.get("MLP_AccDrop_10pct", 0.0),
            "ZeroShot_AUC": float(np.mean(zs_aucs)),
            "ZeroShot_Recall": float(np.mean(zs_recs)),
            "Integrated_AUC": float(np.mean(inc_aucs)),
            "Integrated_Recall": float(np.mean(inc_recs)),
        }
        eval_rows.append(row)
        print(
            f"  [{method:16s}] ZeroShot AUC={row['ZeroShot_AUC']:.4f} (Rec={row['ZeroShot_Recall']:.3f}) | "
            f"Integrated AUC={row['Integrated_AUC']:.4f} (Rec={row['Integrated_Recall']:.3f})"
        )

    pd.DataFrame(eval_rows).to_csv(OUT_CSV, index=False)
    print(f"\nSaved new tabular attack benchmark to {OUT_CSV}.")


if __name__ == "__main__":
    main()
