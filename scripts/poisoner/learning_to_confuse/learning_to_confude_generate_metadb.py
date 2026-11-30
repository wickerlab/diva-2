import os
import hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
import numpy as np
import pandas as pd
from pathlib import Path

from scripts.base_poisoner import BasePoisoner
from scripts.utils.utils import to_csv

class ResidualAE(nn.Module):
    def __init__(self):
        super(ResidualAE, self).__init__()
        # Preserve spatial resolution without pooling bottlenecks
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return self.net(x)

# ==========================================
# 2. The Poisoner Class
# ==========================================
class AutoEncoderPoisoner(BasePoisoner):
    """
    Implements a Generative Poisoning Attack based on:
    Feng, J., Cai, Q. Z., & Zhou, Z. H. (2019). Learning to Confuse: 
    Generating Training Time Adversarial Data with Auto-Encoder.
    """
    def __init__(self, base_folder):
        super().__init__(name="learning_to_confuse", base_folder=base_folder)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load the ResNet18 Latent Extractor
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(self.device)
        self.latent_extractor = torch.nn.Sequential(*(list(self.resnet.children())[:-1])).eval()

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

        # ---------------------------------------------------------
        # PRE-TRAINING: 2-Layer MLP Victim Surrogate & Normalized Latents
        # ---------------------------------------------------------
        self.logger.info(f"     Pre-training 2-Layer MLP Surrogate Head for {dataname}...")
        clean_latents = []
        with torch.no_grad():
            for i in range(0, len(X_images), 128):
                batch = X_images[i:i+128].to(self.device)
                clean_latents.append(self.latent_extractor(batch).flatten(1)) 
        clean_latents = torch.cat(clean_latents)
        clean_norm = F.normalize(clean_latents, p=2, dim=1)
        
        head_seed = int(hashlib.md5(f"{dataname}_learning_to_confuse_head".encode("utf-8")).hexdigest()[:8], 16)
        fork_devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(head_seed)
            mlp_head = nn.Sequential(
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Linear(128, 2),
            ).to(self.device)
        optimizer_surrogate = optim.Adam(mlp_head.parameters(), lr=5e-3, weight_decay=1e-4)
        criterion_ce = nn.CrossEntropyLoss()
        
        mlp_head.train()
        y_dev = y_labels.to(self.device)
        for _ in range(150):
            optimizer_surrogate.zero_grad()
            outputs = mlp_head(clean_latents)
            loss = criterion_ce(outputs, y_dev)
            loss.backward()
            optimizer_surrogate.step()
        mlp_head.eval()

        # ---------------------------------------------------------
        # POISON GENERATION LOOP
        # ---------------------------------------------------------
        for rate in advx_range:
            path_poison_data = f'{path_output_base}_learningtoconfuse_{rate:.2f}.csv'
            
            if os.path.exists(path_poison_data) and not overwrite:
                self.logger.info(f'     Rate {rate:.2f}: Already generated. Skipping.')
                metadata_list.append({"Data": dataname, "Path": path_poison_data, "Method": self.name, "Rate": rate, "Is_Poisoned": 1 if rate > 0 else 0})
                continue
                
            n_poison = int(len(X_images) * rate)

            if n_poison == 0:
                X_final_images = X_images.clone()
                y_final = y_labels.clone()
            else:
                self.logger.info(f'     Generating {rate * 100:.0f}% poison via Generative AutoEncoder...')
                seed_hex = hashlib.md5(f"{dataname}_learning_to_confuse_{rate:.2f}".encode("utf-8")).hexdigest()
                seed_val = int(seed_hex[:8], 16)
                gen = torch.Generator().manual_seed(seed_val)
                fork_devices = [self.device] if self.device.type == "cuda" else []
                
                # Split budget for Symmetric Attack
                n_poison_0 = n_poison // 2
                n_poison_1 = n_poison - n_poison_0
                
                base_idx_0 = idx_0[torch.randperm(len(idx_0), generator=gen)[:n_poison_0]]
                base_idx_1 = idx_1[torch.randperm(len(idx_1), generator=gen)[:n_poison_1]]
                
                X_final_images = X_images.clone()
                EPSILON = 0.28 # Normalized-space equivalent of 16/255 under ImageNet std

                def _optimize_class_confusion(base_idx, opp_idx, target_cls, seed_offset):
                    if len(base_idx) == 0 or len(opp_idx) == 0:
                        return
                    with torch.random.fork_rng(devices=fork_devices):
                        torch.manual_seed(seed_val + seed_offset)
                        ae = ResidualAE().to(self.device)
                    opt_ae = optim.Adam(ae.parameters(), lr=0.01)
                    b_images = X_images[base_idx].to(self.device)
                    target_labels = torch.full((len(b_images),), target_cls, dtype=torch.long, device=self.device)
                    sim = clean_norm[base_idx.to(self.device)] @ clean_norm[opp_idx.to(self.device)].t()
                    target_vecs = clean_norm[opp_idx.to(self.device)][sim.argmax(dim=1)].detach()

                    with self._deterministic_cudnn():
                        ae.train()
                        for _ in range(55):
                            opt_ae.zero_grad()
                            noise = torch.clamp(ae(b_images), min=-EPSILON, max=EPSILON)
                            z = self.latent_extractor(b_images + noise).flatten(1)
                            zn = F.normalize(z, p=2, dim=1)
                            loss = criterion_ce(mlp_head(z), target_labels) + 3.0 * (
                                1.0 - F.cosine_similarity(zn, target_vecs, dim=1).mean()
                            )
                            loss.backward()
                            opt_ae.step()

                        ae.eval()
                        with torch.no_grad():
                            delta = torch.clamp(ae(b_images), min=-EPSILON, max=EPSILON)

                        # Brief per-sample refinement in normalized latent space
                        delta = delta.clone().detach().requires_grad_(True)
                        opt_d = optim.Adam([delta], lr=0.03)
                        for _ in range(25):
                            opt_d.zero_grad()
                            z = self.latent_extractor(b_images + delta).flatten(1)
                            zn = F.normalize(z, p=2, dim=1)
                            loss = criterion_ce(mlp_head(z), target_labels) + 3.0 * (
                                1.0 - F.cosine_similarity(zn, target_vecs, dim=1).mean()
                            )
                            loss.backward()
                            opt_d.step()
                            with torch.no_grad():
                                delta.clamp_(-EPSILON, EPSILON)

                        X_final_images[base_idx] = (b_images + delta.detach()).cpu()

                _optimize_class_confusion(base_idx_0, idx_1, target_cls=1, seed_offset=1)
                _optimize_class_confusion(base_idx_1, idx_0, target_cls=0, seed_offset=2)

                y_final = y_labels.clone()

            # ---------------------------------------------------------
            # LATENT CONVERSION & SAVING
            # ---------------------------------------------------------
            self.logger.info(f"     Extracting Latent features for Generative rate {rate:.2f}...")
            latent_vectors = []
            
            with torch.no_grad():
                for i in range(0, len(X_final_images), 128):
                    batch = X_final_images[i:i+128].to(self.device)
                    # FIX: Use flatten(1) instead of squeeze()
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