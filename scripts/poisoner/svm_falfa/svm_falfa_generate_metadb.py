import copy
import hashlib
import os
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .utils.alfa_nn_v3 import alfa_nn
from .utils.simple_nn_model import SimpleModel
from .utils.torch_utils import train_model
from ...base_poisoner import BasePoisoner
from ...utils.utils import open_csv, to_csv

warnings.filterwarnings("ignore")

BATCH_SIZE = 256
HIDDEN_LAYER = 128
LR = 0.01
MAX_EPOCHS = 120
MOMENTUM = 0.9
ALFA_MAX_ITER = 3


class FalfaNNPoisoner(BasePoisoner):
    def __init__(self, base_folder):
        super().__init__(name="falfa_nn", base_folder=base_folder)
        self.device = torch.device("cpu")

    def numpy2dataloader(self, X, y, batch_size=BATCH_SIZE, shuffle=True, seed=42):
        dataset = TensorDataset(
            torch.from_numpy(X).type(torch.float32),
            torch.from_numpy(y).type(torch.int64),
        )
        gen = torch.Generator().manual_seed(int(seed))
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=gen)

    def get_y_flip(self, model, X_train, y_train, eps, lr, momentum, loss_fn, seed):
        if eps == 0:
            return np.copy(y_train).astype(int)

        work_model = copy.deepcopy(model)
        optimizer = torch.optim.SGD(work_model.parameters(), lr=lr, momentum=momentum)
        return alfa_nn(
            model=work_model,
            X_train=X_train,
            y_train=y_train,
            eps=eps,
            max_epochs=MAX_EPOCHS,
            optimizer=optimizer,
            loss_fn=loss_fn,
            batch_size=BATCH_SIZE,
            device=self.device,
            steps=ALFA_MAX_ITER,
            seed=seed,
        )

    def apply_poisoning(self, file_path, advx_range):
        X, y, cols = open_csv(file_path)
        y = np.where(y == -1, 0, y).astype(int)
        dataname = Path(file_path).stem
        path_output_base = os.path.join(self.poisoned_dir, dataname)

        seed = int(hashlib.md5(dataname.encode("utf-8")).hexdigest()[:8], 16)

        X_scaled = None
        base_model = None
        loss_fn = nn.CrossEntropyLoss()
        path_poison_data_list = []

        for rate in advx_range:
            path_poison_data = f"{path_output_base}_falfa_nn_{rate:.2f}.csv"

            if os.path.exists(path_poison_data):
                self.logger.info(f"     Rate {rate:.2f}: Already generated. Skipping.")
            elif rate == 0:
                to_csv(X, y, cols, path_poison_data)
            else:
                if base_model is None:
                    scaler = StandardScaler()
                    X_scaled = np.nan_to_num(
                        scaler.fit_transform(np.nan_to_num(X.astype(np.float32), 0.0)),
                        0.0,
                    ).astype(np.float32)

                    with self._deterministic_cudnn(), torch.random.fork_rng(devices=[]):
                        torch.manual_seed(seed)
                        n_features = X_scaled.shape[1]
                        base_model = SimpleModel(
                            n_features, hidden_dim=HIDDEN_LAYER, output_dim=2
                        ).to(self.device)
                        base_opt = torch.optim.SGD(
                            base_model.parameters(), lr=LR, momentum=MOMENTUM
                        )
                        dl_full = self.numpy2dataloader(
                            X_scaled, y, shuffle=True, seed=seed
                        )
                        train_model(
                            base_model, dl_full, base_opt, loss_fn, self.device, MAX_EPOCHS
                        )

                self.logger.info(
                    f"     Generating {rate * 100:.0f}% poison data via FALFA NN..."
                )
                rate_seed = seed + int(round(rate * 1000))
                with self._deterministic_cudnn(), torch.random.fork_rng(devices=[]):
                    torch.manual_seed(rate_seed)
                    y_flip = self.get_y_flip(
                        base_model,
                        X_scaled,
                        y,
                        rate,
                        LR,
                        MOMENTUM,
                        loss_fn,
                        seed=rate_seed,
                    )
                to_csv(X, y_flip, cols, path_poison_data)

            path_poison_data_list.append(path_poison_data)

        metadata_list = []
        for p, r in zip(path_poison_data_list, advx_range):
            metadata_list.append(
                {
                    "Data": dataname,
                    "Path": p,
                    "Method": self.name,
                    "Rate": r,
                    "Is_Poisoned": 1 if r > 0 else 0,
                }
            )
        return metadata_list
