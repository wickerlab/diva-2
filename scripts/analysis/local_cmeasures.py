"""Fast vectorized local outlier & tail-quantile complexity measures for low-rate poisoning (Chantier 4.2)."""

import concurrent.futures
import os
import warnings

import numpy as np
import pandas as pd
import pyarrow.csv as pv
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore")

LOCAL_FEATURE_COLS = [
    "kdn5.mean", "kdn5.sd", "kdn5.p90", "kdn5.p95", "kdn5.max", "kdn5.frac_gt05", "kdn5.frac_eq1",
    "kdn10.mean", "kdn10.sd", "kdn10.p90", "kdn10.p95", "kdn10.max", "kdn10.frac_gt05",
    "n2_local.p90", "n2_local.p95", "n2_local.max", "n2_local.frac_gt05",
    "lce10.mean", "lce10.p95", "lce10.max",
    "centroid_err_rate", "centroid_margin.p05", "centroid_margin.min",
]


def extract_local_from_arrays(X: np.ndarray, y: np.ndarray) -> dict | None:
    """Compute the 23 vectorized local kDN/quantile/centroid features from (X, y) arrays."""
    if len(X) < 15:
        return None
    X_clean = np.nan_to_num(X.astype(np.float32, copy=False), 0.0)
    y_bin = np.where(y == -1, 0, y).astype(np.int32)
    if len(np.unique(y_bin)) < 2 or X_clean.shape[0] >= 20000 or X_clean.shape[1] >= 10000:
        return None

    Xs = np.nan_to_num(StandardScaler().fit_transform(X_clean), 0.0).astype(np.float64)
    n = len(Xs)
    norms = np.sum(Xs * Xs, axis=1, keepdims=True)
    D2 = np.maximum(0.0, norms + norms.T - 2.0 * (Xs @ Xs.T))
    np.fill_diagonal(D2, np.inf)

    # k-Disagreeing Neighbors (kDN) for k=5 and k=10
    k10 = min(10, n - 1)
    idx10 = np.argpartition(D2, kth=k10 - 1, axis=1)[:, :k10]
    # Order the top 10 by distance so idx10[:, :5] are exact 5-NN
    d_top10 = np.take_along_axis(D2, idx10, axis=1)
    order10 = np.argsort(d_top10, axis=1)
    nn10_idx = np.take_along_axis(idx10, order10, axis=1)

    k5 = min(5, k10)
    kdn5 = (y_bin[nn10_idx[:, :k5]] != y_bin[:, None]).mean(axis=1)
    kdn10 = (y_bin[nn10_idx] != y_bin[:, None]).mean(axis=1)

    # Local N2 ratio per point: d_intra / (d_intra + d_inter)
    same_mask = y_bin[:, None] == y_bin[None, :]
    np.fill_diagonal(same_mask, False)
    diff_mask = y_bin[:, None] != y_bin[None, :]

    d2_intra = np.where(same_mask, D2, np.inf)
    d2_inter = np.where(diff_mask, D2, np.inf)
    d_intra = np.sqrt(np.min(d2_intra, axis=1))
    d_inter = np.sqrt(np.min(d2_inter, axis=1))
    d_intra = np.where(np.isfinite(d_intra), d_intra, 0.0)
    d_inter = np.where(np.isfinite(d_inter), d_inter, 0.0)
    n2_loc = d_intra / (d_intra + d_inter + 1e-8)

    # Local Class Entropy (k=10)
    p1 = (y_bin[nn10_idx] == 1).mean(axis=1)
    p0 = 1.0 - p1
    lce10 = -(
        np.where(p1 > 0, p1 * np.log2(p1 + 1e-12), 0.0)
        + np.where(p0 > 0, p0 * np.log2(p0 + 1e-12), 0.0)
    )

    # Fisher centroid margin tail
    m0 = Xs[y_bin == 0].mean(axis=0)
    m1 = Xs[y_bin == 1].mean(axis=0)
    v0 = Xs[y_bin == 0].var(axis=0)
    v1 = Xs[y_bin == 1].var(axis=0)
    w = (m1 - m0) / (v0 + v1 + 1e-3)
    wn = np.linalg.norm(w)
    if wn > 1e-12:
        w = w / wn
    mid = 0.5 * (m0 + m1)
    signed_margin = (2.0 * y_bin - 1.0) * ((Xs - mid) @ w)

    return {
        "kdn5.mean": float(np.mean(kdn5)),
        "kdn5.sd": float(np.std(kdn5)),
        "kdn5.p90": float(np.percentile(kdn5, 90)),
        "kdn5.p95": float(np.percentile(kdn5, 95)),
        "kdn5.max": float(np.max(kdn5)),
        "kdn5.frac_gt05": float(np.mean(kdn5 > 0.5)),
        "kdn5.frac_eq1": float(np.mean(kdn5 >= 0.999)),
        "kdn10.mean": float(np.mean(kdn10)),
        "kdn10.sd": float(np.std(kdn10)),
        "kdn10.p90": float(np.percentile(kdn10, 90)),
        "kdn10.p95": float(np.percentile(kdn10, 95)),
        "kdn10.max": float(np.max(kdn10)),
        "kdn10.frac_gt05": float(np.mean(kdn10 > 0.5)),
        "n2_local.p90": float(np.percentile(n2_loc, 90)),
        "n2_local.p95": float(np.percentile(n2_loc, 95)),
        "n2_local.max": float(np.max(n2_loc)),
        "n2_local.frac_gt05": float(np.mean(n2_loc > 0.5)),
        "lce10.mean": float(np.mean(lce10)),
        "lce10.p95": float(np.percentile(lce10, 95)),
        "lce10.max": float(np.max(lce10)),
        "centroid_err_rate": float(np.mean(signed_margin < 0.0)),
        "centroid_margin.p05": float(np.percentile(signed_margin, 5)),
        "centroid_margin.min": float(np.min(signed_margin)),
    }


def _extract_local_single(file_path: str):
    try:
        table = pv.read_csv(
            file_path,
            read_options=pv.ReadOptions(use_threads=False),
            parse_options=pv.ParseOptions(delimiter=","),
        )
        cols = [col.to_numpy(zero_copy_only=False) for col in table.columns]
        data = np.column_stack(cols)
        res = extract_local_from_arrays(data[:, :-1], data[:, -1])
        if res is None:
            return None
        return {"Path": file_path, **res}
    except Exception:
        return None


def compute_local_cmeasures(file_paths: list, workers: int = 12, cache_path: str = None) -> pd.DataFrame:
    """Compute local outlier & quantile C-measures in parallel with optional CSV cache."""
    existing_df = pd.DataFrame()
    existing_paths = set()
    if cache_path and os.path.exists(cache_path):
        existing_df = pd.read_csv(cache_path)
        existing_paths = set(existing_df["Path"].values)

    todo = [p for p in file_paths if p not in existing_paths]
    if todo:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        rows = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for res in tqdm(ex.map(_extract_local_single, todo, chunksize=16), total=len(todo), desc="Local C-Measures"):
                if res is not None:
                    rows.append(res)
        new_df = pd.DataFrame(rows)
        out_df = pd.concat([existing_df, new_df], ignore_index=True) if not existing_df.empty else new_df
        if cache_path and not out_df.empty:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            out_df.to_csv(cache_path, index=False)
    else:
        out_df = existing_df

    return out_df[out_df["Path"].isin(set(file_paths))].drop_duplicates("Path")
