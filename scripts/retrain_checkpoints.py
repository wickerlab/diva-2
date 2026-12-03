"""Resumable 10-seed training runner for Stage 1 (detector) and Stage 2 (multiclass).

Produces the exact same checkpoint schemas as detector.ipynb and multiclass.ipynb,
saving progress after every completed seed so training can be paused and resumed.
"""

import argparse
import collections
import logging
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from tabpfn import TabPFNClassifier

from scripts.benchmark_utils import (
    FAMILY_MAPPING,
    SEEDS,
    calibrate_binary_threshold,
    calibrate_ood_threshold,
    prepare_benchmark_data,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ResumableRetrain")

TARGET_CLEAN_RETENTION = 0.80
TARGET_KNOWN_RETENTION = 0.85


def train_stage1_resumable(db_path: str, save_path: str, model_path: str) -> dict:
    partial_path = save_path + ".partial"
    if os.path.exists(partial_path):
        state = joblib.load(partial_path)
        logger.info(f"Resuming Stage 1 from {partial_path} (completed seeds: {state['completed_seeds']})")
    else:
        state = {
            "completed_seeds": [],
            "loao_results": collections.defaultdict(lambda: collections.defaultdict(list)),
            "loao_global_results": collections.defaultdict(list),
            "lofo_results": collections.defaultdict(list),
            "all_test_preds": [],
            "calibrated_thresholds": {},
        }

    # Ensure defaultdicts after joblib load
    agg_loao = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, v in state["loao_results"].items():
        for m, lst in v.items():
            agg_loao[k][m] = list(lst)
    agg_loao_global = collections.defaultdict(list, {k: list(v) for k, v in state["loao_global_results"].items()})
    agg_lofo = collections.defaultdict(list, {k: list(v) for k, v in state["lofo_results"].items()})
    all_test_preds = list(state["all_test_preds"])
    calibrated_thresholds = dict(state["calibrated_thresholds"])
    completed_seeds = list(state["completed_seeds"])

    families_to_hold_out = sorted({f for f in FAMILY_MAPPING.values() if f != "clean"})

    for run_idx, current_seed in enumerate(SEEDS):
        if current_seed in completed_seeds:
            logger.info(f"[Stage 1] Seed {current_seed} already completed. Skipping.")
            continue

        logger.info(f"=== [Stage 1] RUN {run_idx + 1}/{len(SEEDS)} (Seed: {current_seed}) ===")
        train_df_full, test_df, feature_cols, current_poisoners, current_all_methods = prepare_benchmark_data(
            db_path, current_seed, split_target="Is_Poisoned"
        )

        optimal_threshold = calibrate_binary_threshold(
            train_df_full, feature_cols, current_seed, target_clean_retention=TARGET_CLEAN_RETENTION
        )
        calibrated_thresholds[current_seed] = optimal_threshold
        logger.info(f"  Calibrated tau_bin: {optimal_threshold:.4f}")

        for holdout in ["None"] + current_poisoners:
            logger.info(f"  LOAO: Training [BLIND TO {holdout.upper()}]")
            train_df = train_df_full[train_df_full["Method"] != holdout]
            clf = TabPFNClassifier(n_estimators=32, device="auto", random_state=current_seed)
            clf.fit(train_df[feature_cols], train_df["Is_Poisoned"])

            if holdout == "None" and run_idx == 0:
                os.makedirs(os.path.dirname(model_path), exist_ok=True)
                joblib.dump(clf, model_path)
                logger.info(f"  Saved {model_path}")

            test_df_copy = test_df.copy()
            test_df_copy["Prediction_Prob"] = clf.predict_proba(test_df[feature_cols])[:, 1]
            test_df_copy["Calibrated_Threshold"] = optimal_threshold
            test_df_copy["Prediction"] = (test_df_copy["Prediction_Prob"] >= optimal_threshold).astype(int)
            test_df_copy["Holdout"] = holdout
            test_df_copy["Run_Seed"] = current_seed
            all_test_preds.append(test_df_copy)

            agg_loao_global[holdout].append(accuracy_score(test_df_copy["Is_Poisoned"], test_df_copy["Prediction"]))
            for method in current_all_methods:
                mask = test_df_copy["Method"] == method
                acc = (
                    accuracy_score(test_df_copy.loc[mask, "Is_Poisoned"], test_df_copy.loc[mask, "Prediction"])
                    if mask.sum() > 0
                    else 0.0
                )
                agg_loao[holdout][method].append(acc)

        for holdout_family in families_to_hold_out:
            logger.info(f"  LOFO: Training [BLIND TO FAMILY {holdout_family.upper()}]")
            methods_in_family = [m for m, f in FAMILY_MAPPING.items() if f == holdout_family]
            train_df = train_df_full[~train_df_full["Method"].isin(methods_in_family)]
            clf = TabPFNClassifier(n_estimators=32, device="auto", random_state=current_seed)
            clf.fit(train_df[feature_cols], train_df["Is_Poisoned"])

            probs = clf.predict_proba(test_df[feature_cols])[:, 1]
            preds = (probs >= optimal_threshold).astype(int)
            for method in methods_in_family:
                mask = (test_df["Method"] == method).values
                acc = accuracy_score(test_df.loc[mask, "Is_Poisoned"], preds[mask]) if mask.sum() > 0 else 0.0
                agg_lofo[method].append(acc)

        completed_seeds.append(current_seed)
        os.makedirs(os.path.dirname(partial_path), exist_ok=True)
        joblib.dump(
            {
                "completed_seeds": completed_seeds,
                "loao_results": {k: dict(v) for k, v in agg_loao.items()},
                "loao_global_results": dict(agg_loao_global),
                "lofo_results": dict(agg_lofo),
                "all_test_preds": all_test_preds,
                "calibrated_thresholds": calibrated_thresholds,
            },
            partial_path,
        )
        logger.info(f"  Saved Stage 1 partial checkpoint ({len(completed_seeds)}/{len(SEEDS)} seeds).")

    results = {
        "loao_results": {k: dict(v) for k, v in agg_loao.items()},
        "loao_global_results": dict(agg_loao_global),
        "all_test_preds": all_test_preds,
        "lofo_results": dict(agg_lofo),
        "calibrated_thresholds": calibrated_thresholds,
    }
    joblib.dump(results, save_path, compress=3)
    if os.path.exists(partial_path):
        os.remove(partial_path)
    logger.info(f"Saved final Stage 1 checkpoint to {save_path}")
    return results


def _get_stage1_probs(det_lookup, train_df_s, test_df_s, fcols, current_seed, holdout):
    key = (current_seed, holdout)
    if key in det_lookup:
        ref_df = det_lookup[key]
        if len(ref_df) == len(test_df_s) and (ref_df["Path"].values == test_df_s["Path"].values).all():
            return ref_df["Prediction_Prob"].values
    tr_bin = train_df_s if holdout == "None" else train_df_s[train_df_s["Method"] != holdout]
    clf_bin = TabPFNClassifier(n_estimators=32, device="auto", random_state=current_seed)
    clf_bin.fit(tr_bin[fcols], tr_bin["Is_Poisoned"])
    return clf_bin.predict_proba(test_df_s[fcols])[:, 1]


def train_stage2_resumable(db_path: str, det_ckpt_path: str, save_path: str) -> dict:
    det_ckpt = joblib.load(det_ckpt_path)
    det_cal_thresholds = det_ckpt.get("calibrated_thresholds", {})
    det_lookup = {}
    for df_p in det_ckpt["all_test_preds"]:
        det_lookup[(int(df_p["Run_Seed"].iloc[0]), str(df_p["Holdout"].iloc[0]))] = df_p

    partial_path = save_path + ".partial"
    if os.path.exists(partial_path):
        state = joblib.load(partial_path)
        logger.info(f"Resuming Stage 2 from {partial_path} (completed seeds: {state['completed_seeds']})")
    else:
        state = {
            "completed_seeds": [],
            "all_data_runs": [],
            "multi_probs_runs": [],
            "calibrated_bin_thresholds": {},
            "calibrated_ood_thresholds": {},
            "ood_results_10seeds": [],
            "all_holdout_test_preds": [],
        }

    completed_seeds = list(state["completed_seeds"])
    all_data_runs = list(state["all_data_runs"])
    multi_probs_runs = list(state["multi_probs_runs"])
    calibrated_bin_thresholds = dict(state["calibrated_bin_thresholds"])
    calibrated_ood_thresholds = dict(state["calibrated_ood_thresholds"])
    ood_results_10seeds = list(state["ood_results_10seeds"])
    all_holdout_test_preds = list(state["all_holdout_test_preds"])

    all_poisoners_ref = None

    for run_idx, current_seed in enumerate(SEEDS):
        if current_seed in completed_seeds:
            logger.info(f"[Stage 2] Seed {current_seed} already completed. Skipping.")
            continue

        logger.info(f"=== [Stage 2] RUN {run_idx + 1}/{len(SEEDS)} (Seed: {current_seed}) ===")
        tr_s, te_s, fcols_s, current_poisoners, _ = prepare_benchmark_data(db_path, current_seed, split_target="Is_Poisoned")
        all_poisoners_ref = current_poisoners
        tr_s["Family"] = tr_s["Method"].map(FAMILY_MAPPING)
        te_s["Family"] = te_s["Method"].map(FAMILY_MAPPING)
        tr_poison_s = tr_s[tr_s["Family"] != "clean"].copy()

        tau_bin = (
            float(det_cal_thresholds[current_seed])
            if current_seed in det_cal_thresholds
            else calibrate_binary_threshold(tr_s, fcols_s, current_seed, target_clean_retention=TARGET_CLEAN_RETENTION)
        )
        tau_ood = calibrate_ood_threshold(tr_poison_s, fcols_s, current_seed, target_known_retention=TARGET_KNOWN_RETENTION)
        calibrated_bin_thresholds[current_seed] = tau_bin
        calibrated_ood_thresholds[current_seed] = tau_ood
        logger.info(f"  Calibrated thresholds -> tau_bin={tau_bin:.4f}, tau_ood={tau_ood:.4f}")

        # All-Data Cascade
        bin_probs_s = _get_stage1_probs(det_lookup, tr_s, te_s, fcols_s, current_seed, "None")
        bin_preds_s = (bin_probs_s >= tau_bin).astype(int)

        le_all = LabelEncoder()
        y_train_all = le_all.fit_transform(tr_poison_s["Family"])
        clf_multi_all = TabPFNClassifier(n_estimators=32, device="auto", random_state=current_seed)
        clf_multi_all.fit(tr_poison_s[fcols_s], y_train_all)

        multi_probs_s = clf_multi_all.predict_proba(te_s[fcols_s])
        multi_preds_s = le_all.inverse_transform(np.argmax(multi_probs_s, axis=1))
        is_ood_s = np.max(multi_probs_s, axis=1) < tau_ood

        te_run = te_s[["Data", "Path", "Method", "Rate", "Is_Poisoned", "BaseGroup", "Family"]].copy()
        te_run["Run_Seed"] = current_seed
        te_run["Bin_Prob"] = bin_probs_s
        te_run["Bin_Pred"] = bin_preds_s
        te_run["Multi_Pred"] = multi_preds_s
        te_run["Multi_Max_Prob"] = np.max(multi_probs_s, axis=1)
        te_run["Tau_Bin"] = tau_bin
        te_run["Tau_OOD"] = tau_ood
        te_run["Pipeline_Prediction"] = np.where(
            bin_preds_s == 0,
            "clean",
            np.where(is_ood_s, "Out_of_Distribution", multi_preds_s),
        )
        all_data_runs.append(te_run)
        multi_probs_runs.append(multi_probs_s)

        # Zero-Day Holdout Loop
        for holdout in current_poisoners:
            logger.info(f"  Cascade Holdout [Seed {current_seed} | Blind to {holdout.upper()}]")
            bin_probs = _get_stage1_probs(det_lookup, tr_s, te_s, fcols_s, current_seed, holdout)
            bin_preds = (bin_probs >= tau_bin).astype(int)

            train_df_h = tr_s[(tr_s["Method"] != holdout) & (tr_s["Family"] != "clean")].copy()
            le = LabelEncoder()
            y_train_encoded = le.fit_transform(train_df_h["Family"])
            clf_multi = TabPFNClassifier(n_estimators=32, device="auto", random_state=current_seed)
            clf_multi.fit(train_df_h[fcols_s], y_train_encoded)

            multi_probs = clf_multi.predict_proba(te_s[fcols_s])
            multi_preds = le.inverse_transform(np.argmax(multi_probs, axis=1))
            is_ood = np.max(multi_probs, axis=1) < tau_ood

            te_copy = te_s[["Data", "Path", "Method", "Rate", "Is_Poisoned", "BaseGroup", "Family"]].copy()
            te_copy["Run_Seed"] = current_seed
            te_copy["Holdout"] = holdout
            te_copy["Is_Zero_Day"] = (te_copy["Method"] == holdout).astype(int)
            te_copy["Bin_Prob"] = bin_probs
            te_copy["Multi_Max_Prob"] = np.max(multi_probs, axis=1)
            te_copy["Pipeline_Prediction"] = np.where(
                bin_preds == 0,
                "clean",
                np.where(is_ood, "Out_of_Distribution", multi_preds),
            )
            all_holdout_test_preds.append(te_copy)

            zero_day_df = te_copy[te_copy["Is_Zero_Day"] == 1]
            known_poison_mask = (te_copy["Is_Zero_Day"] == 0) & (te_copy["Family"] != "clean")
            known_acc = (
                accuracy_score(te_copy.loc[known_poison_mask, "Family"], te_copy.loc[known_poison_mask, "Pipeline_Prediction"])
                if known_poison_mask.sum() > 0
                else np.nan
            )
            zero_day_family_acc = (
                (zero_day_df["Pipeline_Prediction"] == zero_day_df["Family"]).mean() if not zero_day_df.empty else np.nan
            )
            zero_day_ood_rate = (
                (zero_day_df["Pipeline_Prediction"] == "Out_of_Distribution").mean() if not zero_day_df.empty else np.nan
            )
            clean_mask = te_copy["Family"] == "clean"
            clean_acc = (
                accuracy_score(te_copy.loc[clean_mask, "Family"], te_copy.loc[clean_mask, "Pipeline_Prediction"])
                if clean_mask.sum() > 0
                else np.nan
            )

            ood_results_10seeds.append(
                {
                    "Run_Seed": current_seed,
                    "Holdout_Poisoner": holdout,
                    "True_Macro_Family": FAMILY_MAPPING.get(holdout, "Unknown"),
                    "Known_Poison_Family_Acc": float(known_acc),
                    "Zero_Day_Intra_Family_Acc": float(zero_day_family_acc),
                    "Zero_Day_OOD_Rate": float(zero_day_ood_rate),
                    "Clean_Retention_Acc": float(clean_acc),
                    "Tau_Bin": tau_bin,
                    "Tau_OOD": tau_ood,
                }
            )

        completed_seeds.append(current_seed)
        joblib.dump(
            {
                "completed_seeds": completed_seeds,
                "all_data_runs": all_data_runs,
                "multi_probs_runs": multi_probs_runs,
                "calibrated_bin_thresholds": calibrated_bin_thresholds,
                "calibrated_ood_thresholds": calibrated_ood_thresholds,
                "ood_results_10seeds": ood_results_10seeds,
                "all_holdout_test_preds": all_holdout_test_preds,
            },
            partial_path,
        )
        logger.info(f"  Saved Stage 2 partial checkpoint ({len(completed_seeds)}/{len(SEEDS)} seeds).")

    if all_poisoners_ref is None:
        _, _, _, all_poisoners_ref, _ = prepare_benchmark_data(db_path, SEEDS[0], split_target="Is_Poisoned")

    ood_raw_df = pd.DataFrame(ood_results_10seeds)
    ood_results = []
    for holdout in all_poisoners_ref:
        sub = ood_raw_df[ood_raw_df["Holdout_Poisoner"] == holdout]
        ood_results.append(
            {
                "Holdout_Poisoner": holdout,
                "True_Macro_Family": FAMILY_MAPPING.get(holdout, "Unknown"),
                "Known_Poison_Family_Acc": float(sub["Known_Poison_Family_Acc"].mean()),
                "Known_Poison_Family_Acc_Std": float(sub["Known_Poison_Family_Acc"].std(ddof=0)),
                "Zero_Day_Intra_Family_Acc": float(sub["Zero_Day_Intra_Family_Acc"].mean()),
                "Zero_Day_Intra_Family_Acc_Std": float(sub["Zero_Day_Intra_Family_Acc"].std(ddof=0)),
                "Zero_Day_OOD_Rate": float(sub["Zero_Day_OOD_Rate"].mean()),
                "Zero_Day_OOD_Rate_Std": float(sub["Zero_Day_OOD_Rate"].std(ddof=0)),
                "Clean_Retention_Acc": float(sub["Clean_Retention_Acc"].mean()),
                "Clean_Retention_Acc_Std": float(sub["Clean_Retention_Acc"].std(ddof=0)),
            }
        )

    mc_payload = {
        "all_data_runs": all_data_runs,
        "multi_probs_runs": multi_probs_runs,
        "calibrated_bin_thresholds": calibrated_bin_thresholds,
        "calibrated_ood_thresholds": calibrated_ood_thresholds,
        "multi_probs_all": multi_probs_runs[0],
        "multi_preds_all": all_data_runs[0]["Multi_Pred"].values,
        "bin_preds_all": all_data_runs[0]["Bin_Pred"].values,
        "bin_probs_all": all_data_runs[0]["Bin_Prob"].values,
        "ood_results": ood_results,
        "ood_results_10seeds": ood_results_10seeds,
        "all_holdout_test_preds": all_holdout_test_preds,
    }
    joblib.dump(mc_payload, save_path, compress=3)
    if os.path.exists(partial_path):
        os.remove(partial_path)
    logger.info(f"Saved final Stage 2 checkpoint to {save_path}")
    return mc_payload


def main():
    parser = argparse.ArgumentParser(description="Resumable 10-seed Stage 1 & Stage 2 retraining.")
    parser.add_argument("--db-path", default="meta_db_universal.csv")
    parser.add_argument("--det-ckpt", default="results/detector_checkpoint.pkl")
    parser.add_argument("--mc-ckpt", default="results/multiclass_checkpoint.pkl")
    parser.add_argument("--model-path", default="data/binary_detector.joblib")
    parser.add_argument("--stage", choices=["all", "1", "2"], default="all")
    args = parser.parse_args()

    if args.stage in ("all", "1"):
        train_stage1_resumable(args.db_path, args.det_ckpt, args.model_path)
    if args.stage in ("all", "2"):
        train_stage2_resumable(args.db_path, args.det_ckpt, args.mc_ckpt)


if __name__ == "__main__":
    main()
