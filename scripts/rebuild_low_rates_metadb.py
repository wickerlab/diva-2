"""Resumable MetaDB builder for target poisoning rates {1%, 2%, 3%, 5%, 7%, 10%, 15%}.

1. Initializes `meta_db_universal.csv` by copying reusable rows (Rate in {0.0, 0.05, 0.10, 0.15})
   from the archived MetaDB.
2. Creates a deterministic manifest (`results/low_rates_metadb_manifest.csv`) for the missing
   rates {0.01, 0.02, 0.03, 0.07} with uniform per-method counts matching the {0.05, 0.10, 0.15} average.
3. Generates missing poisoned CSVs (skipping existing files on disk for pause/resume).
4. Extracts 72 PyMFE C-Measures in batches and appends incrementally to `meta_db_universal.csv`.
"""

import argparse
import concurrent.futures
import hashlib
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from scripts.cmeasures import compute_cmeasures
from scripts.meta_db import append_to_db
from scripts.poisoner.badnets.badnet_generate_metadb import BadNetsPoisoner
from scripts.poisoner.learning_to_confuse.learning_to_confude_generate_metadb import AutoEncoderPoisoner
from scripts.poisoner.metapoison.metapoison_generate_metadb import MetaPoisonPoisoner
from scripts.poisoner.poison_frogs.poison_frogs_generate_metadb import PoisonFrogsPoisoner
from scripts.poisoner.svm_alfa.svm_alfa_generate_metadb import AlfaPoisoner
from scripts.poisoner.svm_art.svm_art_generate_metadb import ArtSvmPoisoner
from scripts.poisoner.svm_falfa.svm_falfa_generate_metadb import FalfaNNPoisoner
from scripts.poisoner.svm_feature_collision.svm_featurecollision import FeatureCollisionPoisoner
from scripts.poisoner.svm_featurenoiseinjection.svm_featurenoiseinjection_generate_metadb import FeatureNoisePoisoner
from scripts.poisoner.svm_poissvm.svm_poissvm_generate_metadb import PoisSVMPoisoner
from scripts.poisoner.svm_randomlabelflip.svm_randomlabelflip_generate_metadb import RandomFlipPoisoner
from scripts.witches_brew.witches_brew_generate_metadb import WitchesBrewPoisoner

POISONER_MAP = {
    "alfa_svm": AlfaPoisoner,
    "art_svm": ArtSvmPoisoner,
    "badnets": BadNetsPoisoner,
    "falfa_nn": FalfaNNPoisoner,
    "feature_collision": FeatureCollisionPoisoner,
    "feature_noise_svm": FeatureNoisePoisoner,
    "learning_to_confuse": AutoEncoderPoisoner,
    "metapoison": MetaPoisonPoisoner,
    "poison_frogs": PoisonFrogsPoisoner,
    "poissvm_svm": PoisSVMPoisoner,
    "random_flip_svm": RandomFlipPoisoner,
    "witches_brew": WitchesBrewPoisoner,
}

TABULAR_POISONERS = {"alfa_svm", "falfa_nn", "feature_noise_svm", "random_flip_svm", "feature_collision", "art_svm", "poissvm_svm"}
VISION_POISONERS = {"badnets", "learning_to_confuse", "metapoison", "witches_brew", "poison_frogs", "random_flip_svm", "alfa_svm", "falfa_nn", "feature_noise_svm"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("RebuildLowRatesMetaDB")

TARGET_RATES = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15]
REUSABLE_RATES = {0.0, 0.05, 0.10, 0.15}
NEW_RATES = [0.01, 0.02, 0.03, 0.07]

FILENAME_SUFFIX = {
    "alfa_svm": "alfa_svm",
    "art_svm": "art_svm",
    "badnets": "badnets",
    "falfa_nn": "falfa_nn",
    "feature_collision": "feature_collision",
    "feature_noise_svm": "featurenoiseinjection_svm",
    "learning_to_confuse": "learningtoconfuse",
    "metapoison": "metapoison",
    "poison_frogs": "poison_frogs",
    "poissvm_svm": "poissvm_svm",
    "random_flip_svm": "randomlabelflip_svm",
    "witches_brew": "witches_brew",
}


def expected_poisoned_path(clean_path: str, method: str, rate: float, base_folder: str = "data") -> str:
    stem = Path(clean_path).stem
    suffix = FILENAME_SUFFIX[method]
    return os.path.normpath(os.path.join(base_folder, "poisoned_data", method, f"{stem}_{suffix}_{rate:.2f}.csv"))


def init_target_metadb(archive_db: str, db_path: str) -> pd.DataFrame:
    """Initialize db_path with reusable rows from archive_db if not already initialized."""
    if os.path.exists(db_path):
        cur = pd.read_csv(db_path)
        max_rate = float(cur["Rate"].max()) if not cur.empty else 0.0
        if max_rate <= 0.15 + 1e-6:
            logger.info(f"Resuming existing target MetaDB at {db_path} ({len(cur)} rows).")
            return cur
        logger.info(f"{db_path} still contains old rates (max={max_rate:.2f}); re-initializing from {archive_db}.")

    arch = pd.read_csv(archive_db)
    reusable = arch[arch["Rate"].round(2).isin(REUSABLE_RATES)].copy()
    reusable.to_csv(db_path, index=False)
    logger.info(
        f"Initialized {db_path} with {len(reusable)} reusable rows from {archive_db} "
        f"(Rates={sorted(reusable['Rate'].unique().tolist())})."
    )
    return reusable


def build_or_load_manifest(archive_db: str, manifest_path: str, base_folder: str = "data", seed: int = 42) -> pd.DataFrame:
    """Create or load deterministic manifest for NEW_RATES matching {0.05, 0.10, 0.15} per-method counts."""
    if os.path.exists(manifest_path):
        m_df = pd.read_csv(manifest_path)
        logger.info(f"Loaded existing manifest from {manifest_path} ({len(m_df)} tasks).")
        return m_df

    arch = pd.read_csv(archive_db)
    clean_df = arch[arch["Method"] == "clean"].copy()
    clean_tab = sorted(clean_df[~clean_df["Path"].str.contains("hf_")]["Path"].tolist())
    clean_vis = sorted(clean_df[clean_df["Path"].str.contains("hf_")]["Path"].tolist())
    clean_data_lookup = dict(zip(clean_df["Path"], clean_df["Data"]))

    tab_methods = TABULAR_POISONERS
    vis_methods = VISION_POISONERS

    rows = []
    for method in sorted(FILENAME_SUFFIX.keys()):
        m_sub = arch[arch["Method"] == method]
        counts_5_10_15 = [int((m_sub["Rate"].round(2) == r).sum()) for r in (0.05, 0.10, 0.15)]
        target_per_rate = int(round(np.mean(counts_5_10_15)))

        pool = []
        if method in tab_methods:
            pool.extend(clean_tab)
        if method in vis_methods:
            pool.extend(clean_vis)
        pool = sorted(set(pool))

        for rate in NEW_RATES:
            seed_hex = hashlib.md5(f"{seed}_{method}_{rate:.2f}".encode("utf-8")).hexdigest()
            rng = np.random.default_rng(int(seed_hex[:8], 16))
            n_pick = min(target_per_rate, len(pool))
            chosen = rng.choice(pool, size=n_pick, replace=False)
            for clean_path in chosen:
                exp_path = expected_poisoned_path(clean_path, method, rate, base_folder=base_folder)
                rows.append(
                    {
                        "Data": clean_data_lookup[clean_path],
                        "CleanPath": os.path.normpath(clean_path),
                        "Path": exp_path,
                        "Method": method,
                        "Rate": float(rate),
                        "Is_Poisoned": 1,
                    }
                )

    m_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    m_df.to_csv(manifest_path, index=False)
    logger.info(f"Saved new manifest to {manifest_path} ({len(m_df)} tasks across {NEW_RATES}).")
    return m_df


def _run_poison_task(args):
    method, clean_path, rates, base_folder = args
    try:
        poisoner = POISONER_MAP[method](base_folder=base_folder)
        poisoner.apply_poisoning(clean_path, sorted(rates))
        return None
    except Exception as exc:
        return f"Failed {method} on {clean_path} ({rates}): {exc}"


def generate_missing_csvs(manifest_df: pd.DataFrame, base_folder: str = "data", gen_workers: int = 20) -> None:
    """Generate poisoned CSVs listed in manifest_df, skipping any that already exist on disk."""
    todo = manifest_df[~manifest_df["Path"].apply(os.path.exists)].copy()
    logger.info(f"Poison CSV generation: {len(manifest_df) - len(todo)} already on disk, {len(todo)} remaining.")
    if todo.empty:
        return

    # Single-process CPU methods benefit from full dataset-level multiprocessing;
    # art_svm / poissvm_svm already spawn internal pools; GPU vision methods run sequentially on VRAM.
    cpu_parallel_methods = {"alfa_svm", "feature_collision", "feature_noise_svm", "random_flip_svm"}
    cpu_nested_pool_methods = {"art_svm", "poissvm_svm"}

    for method, group in todo.groupby("Method", sort=True):
        by_clean = list(group.groupby("CleanPath")["Rate"].apply(list).items())
        if method in cpu_parallel_methods and gen_workers > 1:
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
            tasks = [(method, cp, rates, base_folder) for cp, rates in by_clean]
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(gen_workers, len(tasks))) as ex:
                for err in tqdm(ex.map(_run_poison_task, tasks), total=len(tasks), desc=f"Generating {method} ({gen_workers}w)"):
                    if err:
                        logger.error(err)
        elif method in cpu_nested_pool_methods and gen_workers > 1:
            nested_w = max(1, min(4, gen_workers // 4))
            tasks = [(method, cp, rates, base_folder) for cp, rates in by_clean]
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(nested_w, len(tasks))) as ex:
                for err in tqdm(ex.map(_run_poison_task, tasks), total=len(tasks), desc=f"Generating {method} ({nested_w}w)"):
                    if err:
                        logger.error(err)
        else:
            poisoner = POISONER_MAP[method](base_folder=base_folder)
            for clean_path, rates in tqdm(by_clean, desc=f"Generating {method} (GPU/seq)"):
                try:
                    poisoner.apply_poisoning(clean_path, sorted(rates))
                except Exception as exc:
                    logger.error(f"Failed {method} on {clean_path} ({rates}): {exc}")


def extract_missing_cmeasures(manifest_df: pd.DataFrame, db_path: str, workers: int = 8, batch_size: int = 48) -> None:
    """Extract 72 PyMFE C-Measures for manifest CSVs not yet in db_path, flushing every batch."""
    cur_db = pd.read_csv(db_path, usecols=["Path"])
    existing_paths = set(os.path.normpath(p) for p in cur_db["Path"].dropna().tolist())

    on_disk = manifest_df[manifest_df["Path"].apply(os.path.exists)].copy()
    on_disk["NormPath"] = on_disk["Path"].apply(os.path.normpath)
    todo = on_disk[~on_disk["NormPath"].isin(existing_paths)].copy()

    logger.info(
        f"PyMFE extraction: {len(on_disk) - len(todo)} already in {db_path}, "
        f"{len(todo)} remaining ({len(manifest_df) - len(on_disk)} missing on disk)."
    )
    if todo.empty:
        return

    for start in range(0, len(todo), batch_size):
        batch = todo.iloc[start : start + batch_size]
        paths = batch["NormPath"].tolist()
        cm_df = compute_cmeasures(paths, workers=workers)
        if cm_df is None or cm_df.empty:
            continue
        cm_df["Path"] = cm_df["Path"].apply(os.path.normpath)
        meta_list = batch[["Data", "NormPath", "Method", "Rate", "Is_Poisoned"]].rename(
            columns={"NormPath": "Path"}
        ).to_dict(orient="records")
        append_to_db(db_path, meta_list, cm_df)


def main():
    parser = argparse.ArgumentParser(description="Resumable MetaDB builder for rates 1%..15%.")
    parser.add_argument("--archive-db", default="archives/rates_5_30/meta_db_universal.csv")
    parser.add_argument("--db-path", default="meta_db_universal.csv")
    parser.add_argument("--manifest-path", default="results/low_rates_metadb_manifest.csv")
    parser.add_argument("--base-folder", default="data")
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--gen-workers", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    init_target_metadb(args.archive_db, args.db_path)
    manifest_df = build_or_load_manifest(args.archive_db, args.manifest_path, base_folder=args.base_folder, seed=args.seed)

    if not args.skip_generate:
        generate_missing_csvs(manifest_df, base_folder=args.base_folder, gen_workers=args.gen_workers)
    if not args.skip_extract:
        extract_missing_cmeasures(manifest_df, args.db_path, workers=args.workers, batch_size=args.batch_size)

    final_df = pd.read_csv(args.db_path)
    logger.info(f"Final {args.db_path}: {len(final_df)} rows.")
    logger.info(f"\n{pd.crosstab(final_df['Method'], final_df['Rate'].round(2), margins=True)}")


if __name__ == "__main__":
    main()
