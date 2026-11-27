"""Extract simple dataset summary statistics (Baseline A) for all datasets in meta_db_universal.csv."""

import os
import warnings
import concurrent.futures
import numpy as np
import pandas as pd
import pyarrow.csv as pv
from scipy.stats import skew, kurtosis

warnings.filterwarnings("ignore")

CACHE_PATH = "results/simple_stats_cache.csv"


def _extract_one(path: str):
    try:
        table = pv.read_csv(
            path,
            read_options=pv.ReadOptions(use_threads=False),
            parse_options=pv.ParseOptions(delimiter=","),
        )
        cols = [col.to_numpy(zero_copy_only=False) for col in table.columns]
        data = np.column_stack(cols)
        if data.shape[0] == 0:
            return None

        X = data[:, :-1].astype(np.float64, copy=False)
        y = data[:, -1]
        y = np.where(y == -1, 0, y)

        n_inst, n_feat = X.shape
        pos_ratio = float(np.mean(y == 1))
        class_balance = float(min(pos_ratio, 1.0 - pos_ratio))

        col_means = np.nanmean(X, axis=0)
        col_stds = np.nanstd(X, axis=0)
        col_vars = np.nanvar(X, axis=0)
        col_skew = np.nan_to_num(skew(X, axis=0, bias=False, nan_policy="omit"), 0.0)
        col_kurt = np.nan_to_num(kurtosis(X, axis=0, bias=False, nan_policy="omit"), 0.0)

        # Correlation and covariance norms (cap features at 512 — max in MetaDB is ~983)
        X_c = np.nan_to_num(X - col_means, 0.0)
        cov = np.cov(X_c, rowvar=False) if n_inst > 1 else np.zeros((n_feat, n_feat))
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov_frob = float(np.linalg.norm(cov, ord="fro") / max(1, n_feat))
        cov_diag_mean = float(np.mean(np.diag(cov)))

        nonzero = col_stds > 1e-12
        if nonzero.sum() >= 2:
            X_norm = X_c[:, nonzero] / col_stds[nonzero]
            corr = (X_norm.T @ X_norm) / max(1, n_inst)
            off_diag = corr[~np.eye(corr.shape[0], dtype=bool)]
            corr_abs_mean = float(np.mean(np.abs(off_diag)))
            corr_mean = float(np.mean(off_diag))
            corr_frob = float(np.linalg.norm(corr, ord="fro") / corr.shape[0])
        else:
            corr_abs_mean = 0.0
            corr_mean = 0.0
            corr_frob = 1.0

        return {
            "Path": path,
            "n_instances": float(n_inst),
            "n_features": float(n_feat),
            "dim_ratio": float(n_feat / max(1, n_inst)),
            "pos_ratio": pos_ratio,
            "class_balance": class_balance,
            "feat_mean_mean": float(np.mean(col_means)),
            "feat_mean_sd": float(np.std(col_means)),
            "feat_mean_min": float(np.min(col_means)),
            "feat_mean_max": float(np.max(col_means)),
            "feat_std_mean": float(np.mean(col_stds)),
            "feat_std_sd": float(np.std(col_stds)),
            "feat_var_mean": float(np.mean(col_vars)),
            "feat_var_max": float(np.max(col_vars)),
            "frac_zero_var": float(np.mean(~nonzero)),
            "skew_mean": float(np.mean(col_skew)),
            "skew_sd": float(np.std(col_skew)),
            "skew_abs_mean": float(np.mean(np.abs(col_skew))),
            "kurt_mean": float(np.mean(col_kurt)),
            "kurt_sd": float(np.std(col_kurt)),
            "kurt_abs_mean": float(np.mean(np.abs(col_kurt))),
            "cov_frob_norm": cov_frob,
            "cov_diag_mean": cov_diag_mean,
            "corr_abs_mean": corr_abs_mean,
            "corr_mean": corr_mean,
            "corr_frob_norm": corr_frob,
        }
    except Exception as e:
        return {"Path": path, "error": str(e)}


def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv("meta_db_universal.csv", usecols=["Path"])
    paths = df["Path"].tolist()
    print(f"Extracting simple stats for {len(paths)} datasets...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        rows = [r for r in ex.map(_extract_one, paths, chunksize=32) if r is not None]
    out_df = pd.DataFrame(rows)
    if "error" in out_df.columns:
        errs = out_df["error"].notna().sum()
        print(f"Errors: {errs}")
        out_df = out_df.drop(columns=["error"])
    out_df.to_csv(CACHE_PATH, index=False)
    print(f"Saved {len(out_df)} rows x {out_df.shape[1]-1} features to {CACHE_PATH}")


if __name__ == "__main__":
    main()
