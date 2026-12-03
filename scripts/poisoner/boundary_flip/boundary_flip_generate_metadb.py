"""Targeted Gradient/Margin Boundary Label-Flip Poisoner (non-SVM)."""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.base_poisoner import BasePoisoner


class BoundaryFlipPoisoner(BasePoisoner):
    """Gradient-influence / boundary-aligned label flip using a logistic surrogate."""

    def __init__(self, base_folder="data", seed=42):
        super().__init__(name="boundary_flip", base_folder=base_folder)
        self.seed = seed

    def apply_poisoning(self, file_path, advx_range):
        df = pd.read_csv(file_path)
        dataset_name = os.path.splitext(os.path.basename(file_path))[0].replace("_clean", "")
        X = df.iloc[:, :-1].values.astype(np.float32)
        y_raw = df.iloc[:, -1].values
        y = np.where(y_raw == -1, 0, y_raw).astype(int)
        col_names = list(df.columns)

        scaler = StandardScaler()
        Xs = np.nan_to_num(scaler.fit_transform(X), nan=0.0)

        # Fit logistic surrogate to compute gradient/margin influence per sample
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=self.seed)
        clf.fit(Xs, y)
        probs = clf.predict_proba(Xs)[:, 1]
        # Samples near decision boundary with high leverage (||x|| * p*(1-p))
        # Flipping them maximally perturbs the logistic KKT conditions
        leverage = np.linalg.norm(Xs, axis=1) * (probs * (1.0 - probs) + 1e-4)
        ranked_idx = np.argsort(-leverage)

        metadata = []
        n = len(y)
        for rate in advx_range:
            y_p = y.copy()
            if rate > 0:
                k = max(1, int(round(rate * n)))
                flip_idx = ranked_idx[:k]
                y_p[flip_idx] = 1 - y_p[flip_idx]

            out_df = pd.DataFrame(np.column_stack([X, y_p]), columns=col_names)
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
