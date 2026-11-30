import os
import hashlib
import torch
import torchvision.models as models
import numpy as np
import pandas as pd
from pathlib import Path

from scripts.base_poisoner import BasePoisoner
from scripts.utils.utils import to_csv
from .utils.feature_collision import poison_frogs_optimize

class PoisonFrogsPoisoner(BasePoisoner):
    def __init__(self, base_folder):
        super().__init__(name="poison_frogs", base_folder=base_folder)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load the Latent Extractor
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(self.device)
        self.latent_extractor = torch.nn.Sequential(*(list(self.resnet.children())[:-1])).eval()

    def apply_poisoning(self, file_path, advx_range, overwrite=False):
        # Swap the clean.csv path back to the raw .pt PyTorch tensors
        pt_file_path = file_path.replace("clean_data", "raw_images").replace("_clean.csv", ".pt")
        data = torch.load(pt_file_path, weights_only=False)
        
        X_images = data["X"]
        y_labels = data["y"]
        dataname = Path(file_path).stem
        path_output_base = os.path.join(self.poisoned_dir, dataname)

        idx_0 = torch.where(y_labels == 0)[0]
        idx_1 = torch.where(y_labels == 1)[0]
        
        metadata_list = []

        for rate in advx_range:
            path_poison_data = f'{path_output_base}_poison_frogs_{rate:.2f}.csv'
            
            if os.path.exists(path_poison_data) and not overwrite:
                self.logger.info(f'     Rate {rate:.2f}: Already generated. Skipping.')
                metadata_list.append({"Data": dataname, "Path": path_poison_data, "Method": self.name, "Rate": rate, "Is_Poisoned": 1 if rate > 0 else 0})
                continue
                
            n_poison = int(len(X_images) * rate)

            if n_poison == 0:
                X_final_images = X_images
                y_final = y_labels
            else:
                self.logger.info(f'     Generating {rate * 100:.0f}% poison via Poison Frogs Feature Collision...')
                seed_hex = hashlib.md5(f"{dataname}_poison_frogs_{rate:.2f}".encode()).hexdigest()
                gen = torch.Generator().manual_seed(int(seed_hex[:8], 16))
                
                # 1. Split budget & calculate targets using the Square Root rule
                n_poison_0 = n_poison // 2
                n_poison_1 = n_poison - n_poison_0
                
                n_targets_1 = max(1, int(np.ceil(np.sqrt(n_poison_0)))) # Class 0 attacks Class 1
                n_targets_0 = max(1, int(np.ceil(np.sqrt(n_poison_1)))) # Class 1 attacks Class 0
                
                # 2. Select disjoint base and target images (guarantee >=1 target per class)
                perm_0 = idx_0[torch.randperm(len(idx_0), generator=gen)]
                perm_1 = idx_1[torch.randperm(len(idx_1), generator=gen)]
                eff_p0 = min(n_poison_0, max(0, len(perm_0) - 1))
                eff_p1 = min(n_poison_1, max(0, len(perm_1) - 1))

                base_idx_0 = perm_0[:eff_p0]
                target_idx_0 = perm_0[eff_p0 : eff_p0 + n_targets_0]
                if len(target_idx_0) == 0:
                    target_idx_0 = perm_0[-1:]

                base_idx_1 = perm_1[:eff_p1]
                target_idx_1 = perm_1[eff_p1 : eff_p1 + n_targets_1]
                if len(target_idx_1) == 0:
                    target_idx_1 = perm_1[-1:]
                
                X_final_images = X_images.clone()

                # Assign each base poison deterministically to a target and optimize in <=128 GPU batches
                def _run_batched_pf(base_idx, target_idx):
                    if len(base_idx) == 0:
                        return
                    assigned_targets = target_idx[torch.arange(len(base_idx)) % len(target_idx)]
                    for j in range(0, len(base_idx), 128):
                        b_chunk = base_idx[j : j + 128]
                        t_chunk = assigned_targets[j : j + 128]
                        batch_poisoned = poison_frogs_optimize(
                            self.latent_extractor,
                            X_images[b_chunk].to(self.device),
                            X_images[t_chunk].to(self.device),
                        )
                        X_final_images[b_chunk] = batch_poisoned.cpu()

                with self._deterministic_cudnn():
                    _run_batched_pf(base_idx_0, target_idx_1)
                    _run_batched_pf(base_idx_1, target_idx_0)
                
                y_final = y_labels.clone()

            # --- LATENT CONVERSION ---
            self.logger.info(f"     Extracting Latent features for rate {rate:.2f}...")
            latent_vectors = []
            
            with torch.no_grad():
                for i in range(0, len(X_final_images), 128):
                    batch = X_final_images[i:i+128].to(self.device)
                    feats = self.latent_extractor(batch).flatten(1)
                    latent_vectors.append(feats.cpu())
                    
            X_tabular = torch.cat(latent_vectors).numpy()
            y_tabular = y_final.numpy()
            
            cols = [f"feature_{i}" for i in range(X_tabular.shape[1])]
            to_csv(X_tabular, y_tabular, cols, path_poison_data)
            
            metadata_list.append({
                "Data": dataname, "Path": path_poison_data, "Method": self.name, "Rate": rate, "Is_Poisoned": 1 if rate > 0 else 0
            })

        return metadata_list