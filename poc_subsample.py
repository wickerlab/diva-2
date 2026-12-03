import os
import json
import argparse
import concurrent.futures
import numpy as np
import pandas as pd
import openml
import joblib
import logging
import warnings
import random
import csv

from pymfe.mfe import MFE
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier

from scripts.analysis.local_cmeasures import extract_local_from_arrays
from scripts.benchmark_utils import BINARY_THRESHOLD

# PyMFE 0.4.3 references np.asfarray, which was removed in NumPy 2.0.
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

# --- Tabular Poisoner Imports ---
from scripts.poisoner.svm_art.svm_art_generate_metadb import ArtSvmPoisoner
from scripts.poisoner.svm_falfa.svm_falfa_generate_metadb import FalfaNNPoisoner
from scripts.poisoner.svm_poissvm.svm_poissvm_generate_metadb import PoisSVMPoisoner
from scripts.poisoner.svm_featurenoiseinjection.svm_featurenoiseinjection_generate_metadb import FeatureNoisePoisoner
from scripts.poisoner.svm_randomlabelflip.svm_randomlabelflip_generate_metadb import RandomFlipPoisoner
from scripts.poisoner.svm_alfa.svm_alfa_generate_metadb import AlfaPoisoner
from scripts.poisoner.svm_feature_collision.svm_featurecollision import FeatureCollisionPoisoner

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("Top20SubsampleDetector")

# ==============================================================================
# Configuration
# ==============================================================================
MODEL_PATH = "data/binary_detector.joblib"
DETECTOR_CKPT_PATH = "results/detector_checkpoint.pkl"


def resolve_default_threshold(ckpt_path: str = DETECTOR_CKPT_PATH, fallback: float = BINARY_THRESHOLD) -> float:
    """Resolve the 10-seed GroupKFold calibrated binary threshold when available."""
    if os.path.exists(ckpt_path):
        try:
            ckpt = joblib.load(ckpt_path)
            cal = ckpt.get("calibrated_thresholds", {})
            if cal:
                return float(np.mean(list(cal.values())))
        except Exception:
            pass
    return float(fallback)


OPTIMAL_THRESHOLD = resolve_default_threshold()
MFE_GROUPS = ["complexity", "model-based", "landmarking"]
BASE_FOLDER = "data/temp"
CLEAN_DATA_DIR = os.path.join(BASE_FOLDER, "clean_data")
CHUNK_SIZE = 1500
DEFAULT_RATE = 0.15
RESULTS_CSV = "results/poc_subsample_results.csv"
SUMMARY_JSON = "results/poc_subsample_summary.json"

# Map string identifiers to their respective poisoner classes
POISONER_MAP = {
    "alfa_svm": AlfaPoisoner,
    "art_svm": ArtSvmPoisoner,
    "falfa_nn": FalfaNNPoisoner,
    "feature_noise_svm": FeatureNoisePoisoner,
    "random_flip_svm": RandomFlipPoisoner,
    "feature_collision": FeatureCollisionPoisoner,
    "poissvm_svm": PoisSVMPoisoner,
}
# Benign control perturbations (must always carry true_label = 0, aligned with MetaDB SLN mapping)
BENIGN_METHODS = {"clean", "feature_noise_svm", "random_flip_svm"}
# Default adversarial attacks evaluated at 15% rate (within 1%-15% MetaDB regime; fast on >20k rows)
DEFAULT_ATTACK_METHODS = ["poissvm_svm", "falfa_nn"]
VALID_METHODS = [m for m in POISONER_MAP.keys() if m not in BENIGN_METHODS]

# ==============================================================================
# Pipeline Functions
# ==============================================================================
def get_top_20_large_datasets(limit=20):
    """Returns cached large OpenML dataset IDs when available, else queries OpenML (20k < N < 50k)."""
    if os.path.isdir(CLEAN_DATA_DIR):
        cached_dids = []
        for fname in sorted(os.listdir(CLEAN_DATA_DIR)):
            if fname.startswith("openml_did_") and fname.endswith("_clean.csv"):
                try:
                    cached_dids.append(int(fname[len("openml_did_"):-len("_clean.csv")]))
                except ValueError:
                    continue
        if len(cached_dids) >= limit:
            logger.info(f"Using {len(cached_dids)} cached large datasets from {CLEAN_DATA_DIR}.")
            return cached_dids

    logger.info("Querying OpenML for datasets with 20,000 < instances < 50,000...")
    try:
        datasets_df = openml.datasets.list_datasets(output_format="dataframe")
        large_datasets = datasets_df[(datasets_df["NumberOfInstances"] > 20000) & 
                                     (datasets_df["NumberOfNumericFeatures"] < 100) & 
                                     (datasets_df["NumberOfInstances"] < 50000) & 
                                     (datasets_df["NumberOfNumericFeatures"] > 5) &
                                     (datasets_df["NumberOfClasses"] == 2)]
        candidates = large_datasets.head(limit * 3)
        logger.info(f"Identified {len(candidates)} candidate datasets (target: {limit}).")
        return candidates["did"].tolist()
    except Exception as e:
        logger.warning(f"OpenML listing failed ({e}); falling back to cached CSVs in {CLEAN_DATA_DIR}.")
        if not os.path.isdir(CLEAN_DATA_DIR):
            return []
        dids = []
        for fname in sorted(os.listdir(CLEAN_DATA_DIR)):
            if fname.startswith("openml_did_") and fname.endswith("_clean.csv"):
                try:
                    dids.append(int(fname[len("openml_did_"):-len("_clean.csv")]))
                except ValueError:
                    continue
        return dids

def fetch_and_save_clean_dataset(did):
    """Fetches a specific OpenML dataset by ID, standardizes features, and saves it."""
    os.makedirs(CLEAN_DATA_DIR, exist_ok=True)
    clean_path = os.path.join(CLEAN_DATA_DIR, f"openml_did_{did}_clean.csv")
    if os.path.exists(clean_path):
        try:
            df_existing = pd.read_csv(clean_path)
            X_ex = df_existing.iloc[:, :-1].to_numpy(dtype=np.float32)
            col_stds = np.std(X_ex, axis=0)
            if np.max(col_stds) > 5.0 or np.max(np.abs(np.mean(X_ex, axis=0))) > 1.0:
                X_scaled = np.nan_to_num(StandardScaler().fit_transform(X_ex), 0.0).astype(np.float32)
                df_norm = pd.DataFrame(X_scaled, columns=df_existing.columns[:-1], dtype=np.float32)
                df_norm["y"] = df_existing.iloc[:, -1].to_numpy()
                df_norm.to_csv(clean_path, index=False)
                logger.info(f"Normalized unscaled cached dataset {clean_path} via StandardScaler.")
        except Exception as exc:
            logger.warning(f"Could not inspect scaling of {clean_path}: {exc}")
        return clean_path
    
    try:
        dataset = openml.datasets.get_dataset(did, download_data=True)
        target = dataset.default_target_attribute
        
        X, y, _, _ = dataset.get_data(target=target)
        
        X_num = X.select_dtypes(include=[np.number]).fillna(0)
        X_num = X_num.loc[:, X_num.std() > 0]
        if X_num.shape[1] == 0:
            logger.warning(f"Dataset {did} has no numeric features. Skipping.")
            return None
            
        y_binary = pd.factorize(y)[0]
        y_binary = np.where(y_binary == 0, 0, 1)
        counts = np.bincount(y_binary)
        if len(counts) < 2 or (counts.min() / len(y_binary)) < 0.02:
            logger.warning(f"Dataset {did} has degenerate class balance ({counts.tolist()}). Skipping.")
            return None
        
        X_scaled = np.nan_to_num(StandardScaler().fit_transform(X_num.to_numpy()), 0.0).astype(np.float32)
        df = pd.DataFrame(X_scaled, columns=[f"feature_{i}" for i in range(X_scaled.shape[1])], dtype=np.float32)
        df["y"] = y_binary
        
        df.to_csv(clean_path, index=False)
        return clean_path
        
    except Exception as e:
        logger.error(f"Failed to process dataset {did}: {e}")
        return None

def apply_attack(clean_path, method, rate):
    """Applies a specific poisoner at a specific rate to the dataset and returns the resulting file path."""
    poisoner_cls = POISONER_MAP[method]
    poisoner = poisoner_cls(base_folder=BASE_FOLDER)
    
    metadata = poisoner.apply_poisoning(clean_path, [rate])
    return metadata[0]["Path"]

def extract_meta_features(X_chunk, y_chunk):
    """Extracts all 95 C-Measures (72 PyMFE + 23 local kDN/quantile/centroid features) for a single chunk."""
    y_bin = np.where(y_chunk == -1, 0, y_chunk).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mfe = MFE(groups=MFE_GROUPS, random_state=42)
        mfe.fit(X_chunk, y_bin)
        features, values = mfe.extract()
    record = dict(zip(features, values))
    local_feats = extract_local_from_arrays(X_chunk, y_bin)
    if local_feats:
        record.update(local_feats)
    return record

def chunk_dataset_df(df, chunk_size=CHUNK_SIZE):
    """Subsamples a DataFrame into evenly sized chunks."""
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    n_chunks = len(df_shuffled) // chunk_size
    
    chunks = []
    for i in range(n_chunks):
        chunk = df_shuffled.iloc[i * chunk_size : (i + 1) * chunk_size]
        X_chunk = chunk.iloc[:, :-1].to_numpy()
        y_chunk = chunk.iloc[:, -1].to_numpy()
        chunks.append((X_chunk, y_chunk))
    return chunks

# ==============================================================================
# Execution and Accuracy Calculation
# ==============================================================================
def _extract_chunk_features(chunk):
    return extract_meta_features(chunk[0], chunk[1])

def evaluate_strategy(chunks, clf, agg="mean_prob", threshold=OPTIMAL_THRESHOLD):
    """Runs chunk extraction and aggregates predictions via mean probability and majority vote."""
    if not chunks:
        return None
        
    if len(chunks) > 1:
        max_workers = min(len(chunks), max(1, (os.cpu_count() or 4) // 2), 8)
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            meta_records = list(executor.map(_extract_chunk_features, chunks))
    else:
        meta_records = [_extract_chunk_features(chunks[0])]
    df_meta = pd.DataFrame(meta_records)

    if hasattr(clf, "feature_names_in_"):
        df_meta = df_meta.reindex(columns=clf.feature_names_in_, fill_value=0)

    df_meta = df_meta.fillna(0)
    df_meta = df_meta.replace([np.inf, -np.inf], 0)
    df_meta = df_meta.astype(np.float64)
    
    # Meta-Detection
    prob_poisoned = clf.predict_proba(df_meta)[:, 1]
    chunk_predictions = (prob_poisoned >= threshold).astype(int).tolist()
    
    mean_prob = float(np.mean(prob_poisoned))
    vote_ratio = float(np.mean(chunk_predictions))
    pred_mean_prob = int(mean_prob >= threshold)
    pred_majority_vote = int(vote_ratio > 0.50)
    predicted_label = pred_mean_prob if agg == "mean_prob" else pred_majority_vote
    
    return {
        "chunk_probs": [round(float(p), 4) for p in prob_poisoned],
        "chunk_predictions": chunk_predictions,
        "mean_prob": mean_prob,
        "vote_ratio": vote_ratio,
        "pred_mean_prob": pred_mean_prob,
        "pred_majority_vote": pred_majority_vote,
        "predicted_label": predicted_label,
    }

def log_result_to_csv(filepath, rate, attack_type, num_points, eval_res, true_label, results_csv):
    """Appends a single evaluation result directly to the CSV."""
    is_correct = int(eval_res["predicted_label"] == true_label)
    is_correct_mean = int(eval_res["pred_mean_prob"] == true_label)
    is_correct_vote = int(eval_res["pred_majority_vote"] == true_label)
    row = [
        filepath,
        rate,
        attack_type,
        num_points,
        str(eval_res["chunk_probs"]),
        str(eval_res["chunk_predictions"]),
        round(eval_res["mean_prob"], 6),
        round(eval_res["vote_ratio"], 6),
        eval_res["pred_mean_prob"],
        eval_res["pred_majority_vote"],
        eval_res["predicted_label"],
        true_label,
        is_correct,
        is_correct_mean,
        is_correct_vote,
    ]
    with open(results_csv, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row)
    return is_correct, is_correct_mean, is_correct_vote

def main():
    parser = argparse.ArgumentParser(description="Subsampling PoC Detector for Large Datasets (>20k rows)")
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE, help="Poisoning rate to evaluate (default: 0.15)")
    parser.add_argument("--methods", nargs="+", default=DEFAULT_ATTACK_METHODS, choices=list(POISONER_MAP.keys()),
                        help="Perturbation methods to evaluate (default: poissvm_svm art_svm falfa_nn alfa_svm)")
    parser.add_argument("--include_feature_noise", action="store_true",
                        help="Also evaluate feature_noise_svm as a benign control (true_label=0)")
    parser.add_argument("--include_sln", action="store_true",
                        help="Also evaluate random_flip_svm (uniform SLN) as a benign control (true_label=0)")
    parser.add_argument("--chunk_size", type=int, default=CHUNK_SIZE, help=f"Rows per subsample chunk (default: {CHUNK_SIZE})")
    parser.add_argument("--agg", choices=["mean_prob", "majority_vote"], default="mean_prob",
                        help="Primary aggregation method (default: mean_prob, aligned with Section VI-A)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Binary decision threshold (default: calibrated 10-seed threshold from detector_checkpoint.pkl)")
    parser.add_argument("--max_datasets", type=int, default=20, help="Target number of datasets (default: 20)")
    parser.add_argument("--results_csv", type=str, default=RESULTS_CSV, help="Output CSV path")
    parser.add_argument("--summary_json", type=str, default=SUMMARY_JSON, help="Output summary JSON path")
    args = parser.parse_args()
    if args.threshold is None:
        args.threshold = resolve_default_threshold()

    if not os.path.exists(MODEL_PATH):
        logger.error(f"Model missing at {MODEL_PATH}.")
        return

    methods_to_run = list(args.methods)
    if args.include_feature_noise and "feature_noise_svm" not in methods_to_run:
        methods_to_run.append("feature_noise_svm")
    if args.include_sln and "random_flip_svm" not in methods_to_run:
        methods_to_run.append("random_flip_svm")

    os.makedirs(os.path.dirname(os.path.abspath(args.results_csv)), exist_ok=True)
    with open(args.results_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "path", "rate", "attack_type", "num_points",
            "chunk_probs", "chunk_predictions", "mean_prob", "vote_ratio",
            "pred_mean_prob", "pred_majority_vote", "prediction_result",
            "true_label", "is_correct", "is_correct_mean_prob", "is_correct_majority_vote"
        ])

    clf = joblib.load(MODEL_PATH)
    candidate_dids = get_top_20_large_datasets(limit=args.max_datasets)
    
    correct_primary = 0
    correct_mean = 0
    correct_vote = 0
    total_evaluations = 0
    processed_datasets = 0
    per_method_stats = {}

    np.random.seed(42)
    random.seed(42)

    for did in candidate_dids:
        if processed_datasets >= args.max_datasets:
            break

        # 1. Fetch Clean Data
        clean_file_path = fetch_and_save_clean_dataset(did)
        if not clean_file_path:
            continue
            
        df_clean = pd.read_csv(clean_file_path)
        num_points = len(df_clean)
        clean_chunks = chunk_dataset_df(df_clean, chunk_size=args.chunk_size)
        if not clean_chunks:
            logger.warning(f"Dataset {did} has fewer than {args.chunk_size} rows ({num_points}). Skipping.")
            continue

        processed_datasets += 1
        logger.info(f"\n--- Processing Dataset {processed_datasets}/{args.max_datasets} (DID: {did}, N={num_points}) ---")
        
        # 2. Evaluate Clean Set (True Label = 0)
        logger.info(f"Evaluating Clean Dataset (DID {did})...")
        eval_res = evaluate_strategy(clean_chunks, clf, agg=args.agg, threshold=args.threshold)
        if eval_res is not None:
            c_pri, c_m, c_v = log_result_to_csv(clean_file_path, 0.0, "clean", num_points, eval_res, 0, args.results_csv)
            correct_primary += c_pri
            correct_mean += c_m
            correct_vote += c_v
            total_evaluations += 1
            st = per_method_stats.setdefault("clean", [0, 0, 0])
            st[0] += c_m; st[1] += c_v; st[2] += 1

        # 3. Apply Selected Methods at Configured Rate
        for method in methods_to_run:
            true_label = 0 if method in BENIGN_METHODS else 1
            try:
                poisoned_file_path = apply_attack(clean_file_path, method, args.rate)
            except Exception as e:
                logger.error(f"Perturbation failed for DID {did} ({method} @ {args.rate}): {e}")
                continue

            if not poisoned_file_path or not os.path.exists(poisoned_file_path):
                logger.warning(f"Missing output file for DID {did} ({method} @ {args.rate}). Skipping.")
                continue
            
            logger.info(f"Evaluating {method} @ {args.rate:.2f} (true_label={true_label}, DID {did})...")
            df_poisoned = pd.read_csv(poisoned_file_path)
            poisoned_chunks = chunk_dataset_df(df_poisoned, chunk_size=args.chunk_size)
            eval_res = evaluate_strategy(poisoned_chunks, clf, agg=args.agg, threshold=args.threshold)
            
            if eval_res is not None:
                c_pri, c_m, c_v = log_result_to_csv(
                    poisoned_file_path, args.rate, method, len(df_poisoned), eval_res, true_label, args.results_csv
                )
                correct_primary += c_pri
                correct_mean += c_m
                correct_vote += c_v
                total_evaluations += 1
                st = per_method_stats.setdefault(method, [0, 0, 0])
                st[0] += c_m; st[1] += c_v; st[2] += 1

    # Print Final Accuracy & Ablation Comparison
    if total_evaluations > 0:
        summary_payload = {
            "model_path": MODEL_PATH,
            "rate": args.rate,
            "chunk_size": args.chunk_size,
            "threshold": args.threshold,
            "primary_agg": args.agg,
            "methods": ["clean"] + methods_to_run,
            "datasets_processed": processed_datasets,
            "total_evaluations": total_evaluations,
            "primary_accuracy": correct_primary / total_evaluations,
            "mean_prob_accuracy": correct_mean / total_evaluations,
            "majority_vote_accuracy": correct_vote / total_evaluations,
            "per_method": {
                m: {
                    "count": tot,
                    "mean_prob_correct": cm,
                    "mean_prob_accuracy": cm / tot,
                    "majority_vote_correct": cv,
                    "majority_vote_accuracy": cv / tot,
                }
                for m, (cm, cv, tot) in sorted(per_method_stats.items())
            },
            "results_csv": args.results_csv,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
        with open(args.summary_json, "w") as f:
            json.dump(summary_payload, f, indent=2)

        logger.info("\n========================================")
        logger.info("EVALUATION COMPLETE")
        logger.info(f"Results saved to                 : {args.results_csv}")
        logger.info(f"Summary saved to                 : {args.summary_json}")
        logger.info(f"Datasets Processed               : {processed_datasets}")
        logger.info(f"Total Evaluations                : {total_evaluations}")
        logger.info(f"Primary Accuracy ({args.agg})     : {correct_primary / total_evaluations:.2%} ({correct_primary}/{total_evaluations})")
        logger.info(f"Mean-Prob Accuracy               : {correct_mean / total_evaluations:.2%} ({correct_mean}/{total_evaluations})")
        logger.info(f"Majority-Vote Accuracy           : {correct_vote / total_evaluations:.2%} ({correct_vote}/{total_evaluations})")
        logger.info("--- Per-Method Breakdown (Mean-Prob vs Majority-Vote) ---")
        for m, (cm, cv, tot) in sorted(per_method_stats.items()):
            logger.info(f"  {m:20s}: mean_prob={cm/tot:.2%} ({cm}/{tot}) | majority_vote={cv/tot:.2%} ({cv}/{tot})")
        logger.info("========================================")
    else:
        logger.error("No evaluations were completed successfully.")

if __name__ == "__main__":
    main()