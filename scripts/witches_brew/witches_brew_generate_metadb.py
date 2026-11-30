import os
import hashlib
import torch
import torchvision.models as models
import numpy as np
import pandas as pd
from pathlib import Path
import torch.nn as nn
import torch.optim as optim

from scripts.base_poisoner import BasePoisoner
from scripts.utils.utils import to_csv
from .utils.gradient_matching import witches_brew_optimize

class WitchesBrewPoisoner(BasePoisoner):
    def __init__(self, base_folder):
        super().__init__(name="witches_brew", base_folder=base_folder)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load the ResNet18 Latent Extractor
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(self.device)
        self.resnet.eval()
        self.latent_extractor = torch.nn.Sequential(*(list(self.resnet.children())[:-1]))

    def apply_poisoning(self, file_path, advx_range, overwrite=False):
        pt_file_path = file_path.replace("clean_data", "raw_images").replace("_clean.csv", ".pt")
        data = torch.load(pt_file_path, weights_only=False)
        X_images = data["X"]
        y_labels = data["y"]
        
        dataname = Path(file_path).stem
        path_output_base = os.path.join(self.poisoned_dir, dataname)

        idx_0 = torch.where(y_labels == 0)[0]
        idx_1 = torch.where(y_labels == 1)[0]
        
        metadata_list = []

        # =========================================================
        # SURROGATE MODEL PRE-TRAINING (Non-linear 2-Layer MLP)
        # =========================================================
        self.logger.info(f"     Pre-training 2-Layer MLP Surrogate Head for {dataname}...")
        
        # 1. Extract latents for the clean dataset quickly
        clean_latents = []
        with torch.no_grad():
            for i in range(0, len(X_images), 128):
                batch = X_images[i:i+128].to(self.device)
                clean_latents.append(self.latent_extractor(batch).flatten(1))
        clean_latents = torch.cat(clean_latents)
        
        # 2. Train a 2-layer MLP surrogate with deterministic initialization
        head_seed = int(hashlib.md5(f"{dataname}_witches_brew_head".encode("utf-8")).hexdigest()[:8], 16)
        fork_devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(head_seed)
            mlp_head = nn.Sequential(
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Linear(128, 2),
            ).to(self.device)
        optimizer = optim.Adam(mlp_head.parameters(), lr=5e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        mlp_head.train()
        y_dev = y_labels.to(self.device)
        for _ in range(150):
            optimizer.zero_grad()
            outputs = mlp_head(clean_latents)
            loss = criterion(outputs, y_dev)
            loss.backward()
            optimizer.step()
            
        mlp_head.eval()
        
        # 3. Assemble the Victim Surrogate Model
        victim_model = nn.Sequential(
            self.latent_extractor,
            nn.Flatten(),
            mlp_head
        ).eval()
        # =========================================================

        for rate in advx_range:
            path_poison_data = f'{path_output_base}_witches_brew_{rate:.2f}.csv'
            
            if os.path.exists(path_poison_data) and not overwrite:
                self.logger.info(f'     Rate {rate:.2f}: Already generated. Skipping.')
                metadata_list.append({"Data": dataname, "Path": path_poison_data, "Method": self.name, "Rate": rate, "Is_Poisoned": 1 if rate > 0 else 0})
                continue
                
            n_poison = int(len(X_images) * rate)

            if n_poison == 0:
                X_final_images = X_images
                y_final = y_labels
            else:
                self.logger.info(f'     Generating {rate * 100:.0f}% poison via Witches Brew...')
                seed_hex = hashlib.md5(f"{dataname}_witches_brew_{rate:.2f}".encode("utf-8")).hexdigest()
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

                # 4. Group targets into <= 3 clusters to run batched PGD efficiently
                k_groups_0 = min(3, max(1, len(target_idx_1)))
                k_groups_1 = min(3, max(1, len(target_idx_0)))
                chunks_0 = torch.tensor_split(base_idx_0, k_groups_0)
                t_chunks_1 = torch.tensor_split(target_idx_1, k_groups_0)
                chunks_1 = torch.tensor_split(base_idx_1, k_groups_1)
                t_chunks_0 = torch.tensor_split(target_idx_0, k_groups_1)
                
                X_final_images = X_images.clone()

                with self._deterministic_cudnn():
                    # --- EXECUTE: Class 0 attacking Class 1 ---
                    for i, chunk in enumerate(chunks_0):
                        if len(chunk) == 0 or len(t_chunks_1[i]) == 0:
                            continue
                        b_images = X_images[chunk]
                        b_labels = y_labels[chunk]
                        t_images = X_images[t_chunks_1[i]]
                        t_label = torch.tensor(0)

                        p_images = witches_brew_optimize(
                            victim_model,
                            b_images,
                            b_labels,
                            t_images,
                            t_label,
                            epsilon=0.28,
                            steps=90,
                            lr=0.04,
                            head_module=mlp_head,
                        )
                        X_final_images[chunk] = p_images.cpu()

                    # --- EXECUTE: Class 1 attacking Class 0 ---
                    for i, chunk in enumerate(chunks_1):
                        if len(chunk) == 0 or len(t_chunks_0[i]) == 0:
                            continue
                        b_images = X_images[chunk]
                        b_labels = y_labels[chunk]
                        t_images = X_images[t_chunks_0[i]]
                        t_label = torch.tensor(1)

                        p_images = witches_brew_optimize(
                            victim_model,
                            b_images,
                            b_labels,
                            t_images,
                            t_label,
                            epsilon=0.28,
                            steps=90,
                            lr=0.04,
                            head_module=mlp_head,
                        )
                        X_final_images[chunk] = p_images.cpu()
                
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