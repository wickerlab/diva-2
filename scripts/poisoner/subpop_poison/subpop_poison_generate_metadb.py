"""Subpopulation Data Poisoning (Jagielski et al., S&P 2021) for Tabular Datasets."""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from scripts.base_poisoner import BasePoisoner


class SubpopPoisoner(BasePoisoner):
    """Targets a localized subpopulation cluster with stealthy label flips."""

    def __init__(self, base_folder="data", n_clusters=8, seed=42):
        super().__init__(name="subpop_poison", base_folder=base_folder)
        self.n_clusters = n_clusters
        self.seed = seed

    def apply_poisoning(self, file_path, advx_range):
        df = pd.read_csv(file_path)
        dataset_name = os.path.splitext(os.path.basename(file_path))[0].replace("_clean", "")
        X = df.iloc[:, :-1].values.astype(np.float32)
        y_raw = df.iloc[:, -1].values
        y = np.where(y_raw == -1, 0, y_raw).astype(int)
        col_names = list(df.columns)

        n = len(X)
        Xs = np.nan_to_num(StandardScaler().fit_transform(X), nan=0.0)
        k_clust = min(self.n_clusters, max(2, n // 15))
        km = KMeans(n_clusters=k_clust, n_init=5, random_state=self.seed).fit(Xs)
        labels_c = km.labels_

        # Pick a subpopulation cluster with sufficient size and majority class
        best_cluster = 0
        best_score = -1
        for c in range(k_clust):
            idx_c = np.where(labels_c == c)[0]
            if len(idx_c) < 5:
                continue
            maj = max(np.mean(y[idx_c] == 0), np.mean(y[idx_c] == 1))
            score = len(idx_c) * maj
            if score > best_score:
                best_score = score
                best_cluster = c

        subpop_idx = np.where(labels_c == best_cluster)[0]
        # Order subpopulation samples by proximity to cluster centroid, then remaining closest samples
        dists = np.linalg.norm(Xs - km.cluster_centers_[best_cluster], axis=1)
        ordered_idx = np.argsort(dists)
        # Target label: flip to minority label of that subpopulation
        maj_label = int(np.round(np.mean(y[subpop_idx]))) if len(subpop_idx) > 0 else 0
        target_label = 1 - maj_label

        metadata = []
        for rate in advx_range:
            yp = y.copy()
            if rate > 0:
                k = max(1, int(round(rate * n)))
                # Select up to k samples closest to subpopulation center whose label != target_label
                cand = [i for i in ordered_idx if yp[i] != target_label]
                sel = cand[:k] if len(cand) >= k else ordered_idx[:k]
                yp[sel] = target_label

            out_df = pd.DataFrame(np.column_stack([X, yp]), columns=col_names)
            out_path = os.path.join(self.poisoned_dir, f"{dataset_name}_{self.name}_{rate:.2f}.csv")
            out_df.to_csv(out_path, index=False)
            metadata.append({
                "Path": out_path,
                "Data": dataset_name,
                "Method": self.name,
                "Rate": float(rate),
                "Is_Poisoned": int(rate > 0),
            })
        return metadata
