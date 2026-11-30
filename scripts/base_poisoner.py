import os
import logging
from contextlib import contextmanager

class BasePoisoner:
    def __init__(self, name, base_folder):
        self.name = name
        self.base_folder = base_folder
        self.poisoned_dir = os.path.join(base_folder, "poisoned_data", self.name)
        os.makedirs(self.poisoned_dir, exist_ok=True)
        self.logger = logging.getLogger(self.name.upper())

    @contextmanager
    def _deterministic_cudnn(self):
        """Temporarily enforce deterministic cuDNN kernels for exact GPU backward reproducibility."""
        import torch

        prev_det = torch.backends.cudnn.deterministic
        prev_bench = torch.backends.cudnn.benchmark
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            yield
        finally:
            torch.backends.cudnn.deterministic = prev_det
            torch.backends.cudnn.benchmark = prev_bench

    def apply_poisoning(self, file_path, advx_range):
        """
        Subclasses MUST implement this.
        It should generate the poisoned CSVs and return a LIST OF DICTIONARIES containing the metadata.
        Example return: [{"Path": p, "Data": d, "Method": self.name, "Rate": r, "Is_Poisoned": 1}, ...]
        """
        raise NotImplementedError("Subclasses must implement apply_poisoning")