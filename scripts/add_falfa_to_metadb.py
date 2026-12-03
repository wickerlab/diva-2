"""Generate FALFA NN datasets across 1%-15% rates and append 95 C-Measures to meta_db_universal.csv."""

import argparse
import concurrent.futures
import hashlib
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from scripts.analysis.local_cmeasures import LOCAL_FEATURE_COLS, compute_local_cmeasures
from scripts.cmeasures import compute_cmeasures
from scripts.meta_db import append_to_db
from scripts.poisoner.svm_falfa.svm_falfa_generate_metadb import FalfaNNPoisoner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("AddFalfaToMetaDB")

TARGET_RATES = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15]


def _build_falfa_manifest(db_path: str, per_rate_counts: dict, seed: int = 42) -> pd.DataFrame:
    df = pd.read_csv(db_path, usecols=["Data", "Path", "Method", "Rate", "Is_Poisoned"])
    clean_df = df[df["Method"] == "clean"].drop_duplicates("Path").copy()
    clean_df = clean_df[clean_df["Path"].apply(os.path.exists)].copy()

    def _modality(name: str) -> str:
        s = str(name)
        if s.startswith("hf_"):
            return "Vision"
        if s.startswith("openml_"):
            return "OpenML"
        return "Synthetic"

    clean_df["Modality"] = clean_df["Data"].apply(_modality)
    pools = {
        mod: sorted(sub["Path"].tolist())
        for mod, sub in clean_df.groupby("Modality")
    }
    data_lookup = dict(zip(clean_df["Path"], clean_df["Data"]))

    rows = []
    for rate in TARGET_RATES:
        for mod, n_pick in per_rate_counts.items():
            pool = pools.get(mod, [])
            if not pool:
                continue
            seed_hex = hashlib.md5(f"{seed}_falfa_nn_{mod}_{rate:.2f}".encode("utf-8")).hexdigest()
            rng = np.random.default_rng(int(seed_hex[:8], 16))
            chosen = rng.choice(pool, size=min(n_pick, len(pool)), replace=False)
            for clean_path in chosen:
                stem = Path(clean_path).stem
                out_path = os.path.normpath(
                    os.path.join("data", "poisoned_data", "falfa_nn", f"{stem}_falfa_nn_{rate:.2f}.csv")
                )
                rows.append(
                    {
                        "Data": data_lookup[clean_path],
                        "CleanPath": os.path.normpath(clean_path),
                        "Path": out_path,
                        "Method": "falfa_nn",
                        "Rate": float(rate),
                        "Is_Poisoned": 1,
                    }
                )
    return pd.DataFrame(rows)


def _worker_falfa(args):
    clean_path, rates, base_folder = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        poisoner = FalfaNNPoisoner(base_folder=base_folder)
        poisoner.apply_poisoning(clean_path, sorted(rates))
        return None
    except Exception as exc:
        return f"Failed falfa_nn on {clean_path} ({rates}): {exc}"


def main():
    parser = argparse.ArgumentParser(description="Add FALFA NN (1%-15%) with 95 C-Measures to MetaDB.")
    parser.add_argument("--db-path", default="meta_db_universal.csv")
    parser.add_argument("--base-folder", default="data")
    parser.add_argument("--gen-workers", type=int, default=16)
    parser.add_argument("--feat-workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Balanced per-rate counts (~80/rate -> ~560 total, matching alfa_svm's 574)
    per_rate_counts = {"OpenML": 24, "Synthetic": 24, "Vision": 32}
    manifest = _build_falfa_manifest(args.db_path, per_rate_counts, seed=args.seed)

    todo_gen = manifest[~manifest["Path"].apply(os.path.exists)]
    logger.info(f"FALFA NN generation: {len(manifest) - len(todo_gen)} existing, {len(todo_gen)} to generate.")
    if not todo_gen.empty:
        tasks = [
            (cp, rates, args.base_folder)
            for cp, rates in todo_gen.groupby("CleanPath")["Rate"].apply(list).items()
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.gen_workers, len(tasks))) as ex:
            for err in tqdm(ex.map(_worker_falfa, tasks), total=len(tasks), desc="Generating falfa_nn"):
                if err:
                    logger.error(err)

    existing_db = pd.read_csv(args.db_path)
    target_cols = list(existing_db.columns)
    existing_paths = set(os.path.normpath(p) for p in existing_db["Path"].dropna().tolist())

    on_disk = manifest[manifest["Path"].apply(os.path.exists)].copy()
    on_disk["NormPath"] = on_disk["Path"].apply(os.path.normpath)
    todo_feat = on_disk[~on_disk["NormPath"].isin(existing_paths)].copy()
    logger.info(f"FALFA NN features: {len(todo_feat)} rows to extract and append.")

    if not todo_feat.empty:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        batch_size = 64
        for start in range(0, len(todo_feat), batch_size):
            batch = todo_feat.iloc[start : start + batch_size]
            paths = batch["NormPath"].tolist()
            logger.info(f"Extracting batch {start // batch_size + 1}/{(len(todo_feat) + batch_size - 1) // batch_size} ({len(paths)} files)...")
            pymfe_df = compute_cmeasures(paths, workers=args.feat_workers)
            local_df = compute_local_cmeasures(paths, workers=args.feat_workers, cache_path="results/local_cmeasures_cache.csv")
            if pymfe_df is None or pymfe_df.empty or local_df is None or local_df.empty:
                continue
            pymfe_df["Path"] = pymfe_df["Path"].apply(os.path.normpath)
            local_df["Path"] = local_df["Path"].apply(os.path.normpath)
            merged_feats = pd.merge(pymfe_df, local_df[["Path"] + LOCAL_FEATURE_COLS], on="Path", how="inner")

            meta_list = (
                batch[["Data", "NormPath", "Method", "Rate", "Is_Poisoned"]]
                .rename(columns={"NormPath": "Path"})
                .to_dict(orient="records")
            )
            append_to_db(args.db_path, meta_list, merged_feats)

        # Ensure exact original column order is preserved
        updated = pd.read_csv(args.db_path)
        updated = updated[target_cols]
        updated.to_csv(args.db_path, index=False)

    final_df = pd.read_csv(args.db_path)
    logger.info(f"Updated {args.db_path}: {final_df.shape}")
    logger.info(f"\n{final_df[final_df['Method'].isin(['alfa_svm', 'falfa_nn', 'badnets'])].groupby(['Method', 'Rate']).size().unstack(fill_value=0)}")


if __name__ == "__main__":
    main()
