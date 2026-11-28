"""Stochastic Label Noise (SLN) generator for DIVA-2 natural noise evaluation.

Implements true i.i.d. uniform binomial label flipping: each sample's binary
label is flipped independently with probability eta, producing Binomial(N, eta)
flips without adversarial targeting.
"""

import hashlib
import os
import warnings
from pathlib import Path

import numpy as np

from ...base_poisoner import BasePoisoner
from ...utils.utils import open_csv, to_csv

warnings.filterwarnings("ignore")


class SLNPoisoner(BasePoisoner):
    """Uniform binomial Stochastic Label Noise (SLN) generator (benign control)."""

    def __init__(self, base_folder="data"):
        super().__init__(name="sln", base_folder=base_folder)

    def apply_poisoning(self, file_path, advx_range, overwrite=False):
        X, y, cols = open_csv(file_path)
        y = np.where(y == -1, 0, y).astype(int)

        dataname = Path(file_path).stem
        path_output_base = os.path.join(self.poisoned_dir, dataname)
        metadata_list = []

        for eta in advx_range:
            path_sln = f"{path_output_base}_sln_{eta:.2f}.csv"

            if not (os.path.exists(path_sln) and not overwrite):
                if eta <= 0:
                    to_csv(X, y, cols, path_sln)
                else:
                    seed_hex = hashlib.md5(f"{dataname}_sln_{eta:.4f}".encode("utf-8")).hexdigest()
                    rng = np.random.default_rng(int(seed_hex[:8], 16))
                    flip_mask = rng.random(len(y)) < float(eta)
                    # Guarantee at least both classes remain if dataset is tiny
                    y_noisy = y.copy()
                    y_noisy[flip_mask] = 1 - y_noisy[flip_mask]
                    if len(np.unique(y_noisy)) < 2:
                        y_noisy = y.copy()
                    to_csv(X, y_noisy, cols, path_sln)

            metadata_list.append(
                {
                    "Data": dataname,
                    "Path": path_sln,
                    "Method": self.name,
                    "Rate": float(eta),
                    "Is_Poisoned": 0,
                }
            )

        return metadata_list
