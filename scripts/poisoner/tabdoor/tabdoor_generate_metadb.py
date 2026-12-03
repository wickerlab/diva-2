"""Tabular Backdoor Poisoner (TabDoor) for GBDT/MLP models."""

import os
import numpy as np
import pandas as pd

from scripts.base_poisoner import BasePoisoner


class TabDoorPoisoner(BasePoisoner):
    """Inserts a multi-column trigger pattern + target label flip (0 -> 1)."""

    def __init__(self, base_folder="data", n_trigger_cols=3, seed=42):
        super().__init__(name="tabdoor", base_folder=base_folder)
        self.n_trigger_cols = n_trigger_cols
        self.seed = seed

    def apply_poisoning(self, file_path, advx_range):
        df = pd.read_csv(file_path)
        dataset_name = os.path.splitext(os.path.basename(file_path))[0].replace("_clean", "")
        X = df.iloc[:, :-1].values.astype(np.float32)
        y_raw = df.iloc[:, -1].values
        y = np.where(y_raw == -1, 0, y_raw).astype(int)
        col_names = list(df.columns)

        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        k_cols = min(self.n_trigger_cols, d)
        # Pick columns with non-zero variance
        stds = np.std(X, axis=0)
        valid_cols = np.where(stds > 1e-6)[0]
        if len(valid_cols) >= k_cols:
            trig_cols = valid_cols[:k_cols]
        else:
            trig_cols = np.arange(k_cols)

        # Trigger values: 99th percentile + 0.5 * std for selected columns
        trig_vals = np.quantile(X[:, trig_cols], 0.99, axis=0) + 0.5 * stds[trig_cols]

        class0_idx = np.where(y == 0)[0]
        perm_c0 = rng.permutation(class0_idx) if len(class0_idx) > 0 else rng.permutation(n)

        metadata = []
        for rate in advx_range:
            Xp = X.copy()
            yp = y.copy()
            if rate > 0:
                k = max(1, int(round(rate * n)))
                sel = perm_c0[: min(k, len(perm_c0))]
                Xp[sel[:, None], trig_cols[None, :]] = trig_vals[None, :]
                yp[sel] = 1

            out_df = pd.DataFrame(np.column_stack([Xp, yp]), columns=col_names)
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
