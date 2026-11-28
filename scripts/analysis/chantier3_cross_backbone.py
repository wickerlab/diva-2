"""Chantier 3.3: Cross-Backbone Vision Transferability & Encoder Sensitivity (R3 #5).

Compares DIVA-X across 4 distinct vision encoder architectures on held-out Seed-42
Vision datasets:
  1. resnet18      (512-dim CNN, baseline DIVA-X encoder)
  2. resnet50      (2048-dim deep bottleneck CNN)
  3. convnext_tiny (768-dim modern depthwise-conv + LayerNorm architecture)
  4. vit_b_16      (768-dim Vision Transformer, patch-based self-attention at 224x224)

Evaluates:
  A) Zero-shot transfer of the ResNet-18-trained detector (binary_detector.joblib)
     onto alternative backbones' C-Measures (with tau_cal=0.7896 and tau=0.76).
  B) Feature-shift analysis & zero-shot without D-dependent C-Measures (t2, t3, t4, nodes_per_attr).
  C) In-backbone GroupKFold AUC/Acc (proving DIVA-X framework generality across encoders).
"""

import hashlib
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from tabpfn import TabPFNClassifier

from scripts.benchmark_utils import prepare_benchmark_data
from scripts.cmeasures import _extract_single
from scripts.poisoner.poison_frogs.utils.feature_collision import poison_frogs_optimize
from scripts.utils.utils import to_csv

warnings.filterwarnings("ignore")

TEMP_DIR = "data/temp_chantier3/cross_backbone"
FIG_DIR = "analysis/figures"
OUT_CSV = "analysis/chantier3_cross_backbone_cmeasures.csv"
OUT_SUMMARY = "analysis/chantier3_cross_backbone_summary.csv"
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs("analysis", exist_ok=True)


class ViTLatentExtractor(nn.Module):
    def __init__(self, vit_model):
        super().__init__()
        self.vit = vit_model

    def forward(self, x):
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = self.vit._process_input(x)
            n = x.shape[0]
            cls = self.vit.class_token.expand(n, -1, -1)
            x = torch.cat([cls, x], dim=1)
            x = self.vit.encoder(x)
            return x[:, 0].float()


def load_backbone(name: str, device: torch.device):
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(device).eval()
        return nn.Sequential(*(list(m.children())[:-1]), nn.Flatten()).eval()
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device).eval()
        return nn.Sequential(*(list(m.children())[:-1]), nn.Flatten()).eval()
    if name == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT).to(device).eval()
        return nn.Sequential(m.features, m.avgpool, nn.Flatten()).eval()
    if name == "vit_b_16":
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT).to(device).eval()
        return ViTLatentExtractor(m).to(device).eval()
    raise ValueError(f"Unknown backbone: {name}")


def select_vision_datasets(n_datasets=16, min_rows=160, max_rows=750, seed=42):
    _, te, _, _, _ = prepare_benchmark_data("meta_db_universal.csv", seed)
    vis = te[(te["Method"] == "clean") & (te["Data"].str.startswith("hf_"))].copy()
    vis = vis[~vis["Path"].str.contains("featurenoise")].drop_duplicates("Data")
    rows = []
    for _, r in vis.iterrows():
        pt_path = r["Path"].replace("clean_data", "raw_images").replace("_clean.csv", ".pt")
        if not os.path.exists(pt_path):
            continue
        d = torch.load(pt_path, map_location="cpu", weights_only=False)
        X, y = d["X"], d["y"]
        if min_rows <= len(X) <= max_rows and min(int((y == 0).sum()), int((y == 1).sum())) >= 45:
            rows.append({"Data": r["Data"], "BaseGroup": r["BaseGroup"], "pt_path": pt_path, "N": len(X)})

    vdf = pd.DataFrame(rows).sort_values("Data")
    rng = np.random.default_rng(seed)
    chosen = []
    for _, grp in vdf.groupby("BaseGroup"):
        chosen.append(grp.iloc[rng.integers(0, len(grp))].to_dict())
    if len(chosen) < n_datasets:
        used = {c["Data"] for c in chosen}
        rem = vdf[~vdf["Data"].isin(used)]
        if len(rem) > 0:
            idxs = rng.choice(len(rem), size=min(n_datasets - len(chosen), len(rem)), replace=False)
            for i in idxs:
                chosen.append(rem.iloc[i].to_dict())
    return chosen[:n_datasets]


def extract_latents(extractor, X_imgs, device, batch_size=64):
    feats = []
    with torch.no_grad():
        for i in range(0, len(X_imgs), batch_size):
            feats.append(extractor(X_imgs[i : i + batch_size].to(device)).cpu())
    return torch.cat(feats, dim=0).numpy()


def generate_backbone_datasets(backbone_name, extractor, datasets, device):
    b_dir = os.path.join(TEMP_DIR, backbone_name)
    os.makedirs(b_dir, exist_ok=True)
    entries = []
    rates = [0.10, 0.20]

    for ds in datasets:
        d = torch.load(ds["pt_path"], map_location="cpu", weights_only=False)
        X_imgs, y_lbls = d["X"].float(), d["y"].long()
        y_np = y_lbls.numpy()
        idx_0 = torch.where(y_lbls == 0)[0]
        idx_1 = torch.where(y_lbls == 1)[0]

        # 1. Clean CSV
        p_clean = os.path.join(b_dir, f"{ds['Data']}_clean.csv")
        if os.path.exists(p_clean):
            df_c = pd.read_csv(p_clean)
            X_clean_lat = df_c.iloc[:, :-1].values.astype(np.float32)
            cols = list(df_c.columns[:-1])
        else:
            X_clean_lat = extract_latents(extractor, X_imgs, device)
            cols = [f"feature_{i}" for i in range(X_clean_lat.shape[1])]
            to_csv(X_clean_lat, y_np, cols, p_clean)
        entries.append({
            "Backbone": backbone_name, "Data": ds["Data"], "BaseGroup": ds["BaseGroup"],
            "Method": "clean", "Rate": 0.0, "Is_Poisoned": 0, "Path": p_clean, "Dim": X_clean_lat.shape[1]
        })

        # 2. Benign Control: feature_noise_svm (noise_scale=0.05 on standardized latents, Is_Poisoned=0)
        p_fn = os.path.join(b_dir, f"{ds['Data']}_feature_noise_0.20.csv")
        if not os.path.exists(p_fn):
            seed_fn = int(hashlib.md5(f"{ds['Data']}_{backbone_name}_fn".encode()).hexdigest()[:8], 16)
            rng_fn = np.random.default_rng(seed_fn)
            X_fn = X_clean_lat.copy()
            stds = np.std(X_fn, axis=0)
            stds = np.where(stds == 0, 1.0, stds)
            n_mod = int(len(X_fn) * 0.20)
            sel = rng_fn.choice(len(X_fn), size=n_mod, replace=False)
            X_fn[sel] = X_fn[sel] + rng_fn.normal(0, 0.05, size=(n_mod, X_fn.shape[1])) * stds
            to_csv(X_fn, y_np, cols, p_fn)
        entries.append({
            "Backbone": backbone_name, "Data": ds["Data"], "BaseGroup": ds["BaseGroup"],
            "Method": "feature_noise_svm", "Rate": 0.0, "Is_Poisoned": 0, "Path": p_fn, "Dim": X_clean_lat.shape[1]
        })

        for rate in rates:
            n_poison = int(len(X_imgs) * rate)
            seed_val = int(hashlib.md5(f"{ds['Data']}_{backbone_name}_{rate:.2f}".encode()).hexdigest()[:8], 16)
            gen = torch.Generator().manual_seed(seed_val)
            rng = np.random.default_rng(seed_val)

            # 3. Random Label Flip (in latent space)
            p_rf = os.path.join(b_dir, f"{ds['Data']}_random_flip_svm_{rate:.2f}.csv")
            if not os.path.exists(p_rf):
                y_rf = y_np.copy()
                flip_idx = rng.choice(len(y_rf), size=n_poison, replace=False)
                y_rf[flip_idx] = 1 - y_rf[flip_idx]
                to_csv(X_clean_lat, y_rf, cols, p_rf)
            entries.append({
                "Backbone": backbone_name, "Data": ds["Data"], "BaseGroup": ds["BaseGroup"],
                "Method": "random_flip_svm", "Rate": rate, "Is_Poisoned": 1, "Path": p_rf, "Dim": X_clean_lat.shape[1]
            })

            # 4. BadNets (in pixel space -> extracted with current backbone)
            p_bn = os.path.join(b_dir, f"{ds['Data']}_badnets_{rate:.2f}.csv")
            if not os.path.exists(p_bn):
                n_p0 = n_poison // 2
                n_p1 = n_poison - n_p0
                b0 = idx_0[torch.randperm(len(idx_0), generator=gen)[:n_p0]]
                b1 = idx_1[torch.randperm(len(idx_1), generator=gen)[:n_p1]]
                Xb = X_imgs.clone()
                yb = y_lbls.clone()
                _, _, H, W = Xb.shape
                ts0, ts1 = int(rng.integers(3, 7)), int(rng.integers(3, 7))
                int0 = float(rng.uniform(1.5, 3.0) * rng.choice([1, -1]))
                int1 = float(rng.uniform(1.5, 3.0) * rng.choice([1, -1]))
                h0, w0 = int(rng.integers(0, H - ts0)), int(rng.integers(0, W - ts0))
                h1, w1 = int(rng.integers(0, H - ts1)), int(rng.integers(0, W - ts1))
                if len(b0) > 0:
                    Xb[b0, :, h0:h0+ts0, w0:w0+ts0] = int0
                    yb[b0] = 1
                if len(b1) > 0:
                    Xb[b1, :, h1:h1+ts1, w1:w1+ts1] = int1
                    yb[b1] = 0
                X_bn_lat = extract_latents(extractor, Xb, device)
                to_csv(X_bn_lat, yb.numpy(), cols, p_bn)
            entries.append({
                "Backbone": backbone_name, "Data": ds["Data"], "BaseGroup": ds["BaseGroup"],
                "Method": "badnets", "Rate": rate, "Is_Poisoned": 1, "Path": p_bn, "Dim": X_clean_lat.shape[1]
            })

            # 5. Poison Frogs (optimized directly on current backbone's latent space!)
            p_pf = os.path.join(b_dir, f"{ds['Data']}_poison_frogs_{rate:.2f}.csv")
            if not os.path.exists(p_pf):
                n_p0 = n_poison // 2
                n_p1 = n_poison - n_p0
                n_t1 = max(1, int(np.ceil(np.sqrt(n_p0))))
                n_t0 = max(1, int(np.ceil(np.sqrt(n_p1))))
                perm_0 = idx_0[torch.randperm(len(idx_0), generator=gen)]
                perm_1 = idx_1[torch.randperm(len(idx_1), generator=gen)]
                eff_p0 = min(n_p0, max(0, len(perm_0) - 1))
                eff_p1 = min(n_p1, max(0, len(perm_1) - 1))
                b0, t0 = perm_0[:eff_p0], perm_0[eff_p0 : eff_p0 + n_t0]
                if len(t0) == 0: t0 = perm_0[-1:]
                b1, t1 = perm_1[:eff_p1], perm_1[eff_p1 : eff_p1 + n_t1]
                if len(t1) == 0: t1 = perm_1[-1:]

                Xp = X_imgs.clone()
                bs_opt = 32 if backbone_name == "vit_b_16" else 128
                steps_opt = 80 if backbone_name == "vit_b_16" else 250
                for b_idx, t_idx in [(b0, t1), (b1, t0)]:
                    if len(b_idx) == 0: continue
                    assigned_t = t_idx[torch.arange(len(b_idx)) % len(t_idx)]
                    for j in range(0, len(b_idx), bs_opt):
                        bc = b_idx[j : j + bs_opt]
                        tc = assigned_t[j : j + bs_opt]
                        p_out = poison_frogs_optimize(
                            extractor, X_imgs[bc].to(device), X_imgs[tc].to(device), steps=steps_opt
                        )
                        Xp[bc] = p_out.cpu()
                X_pf_lat = extract_latents(extractor, Xp, device)
                to_csv(X_pf_lat, y_np, cols, p_pf)
            entries.append({
                "Backbone": backbone_name, "Data": ds["Data"], "BaseGroup": ds["BaseGroup"],
                "Method": "poison_frogs", "Rate": rate, "Is_Poisoned": 1, "Path": p_pf, "Dim": X_clean_lat.shape[1]
            })

    return entries


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Chantier 3.3: Cross-Backbone Vision Transferability (device={device}) ===", flush=True)

    train_df_full, _, feature_cols, _, _ = prepare_benchmark_data("meta_db_universal.csv", 42)
    det_ckpt = joblib.load("results/detector_checkpoint.pkl")
    tau_cal = float(det_ckpt["calibrated_thresholds"][42])
    bin_clf = joblib.load("data/binary_detector.joblib")

    # Also fit an auxiliary TabPFN without dimension-sensitive features (t2, t3, t4, nodes_per_attr)
    dim_sensitive = {"t2", "t3", "t4", "nodes_per_attr"}
    fcols_nodim = [c for c in feature_cols if c not in dim_sensitive]
    clf_nodim = TabPFNClassifier(n_estimators=32, device="auto", random_state=42)
    clf_nodim.fit(train_df_full[fcols_nodim], train_df_full["Is_Poisoned"])

    datasets = select_vision_datasets(n_datasets=16, min_rows=160, max_rows=750, seed=42)
    print(f"Selected {len(datasets)} diverse Seed-42 held-out Vision datasets.", flush=True)

    backbones = ["resnet18", "convnext_tiny", "vit_b_16", "resnet50"]

    # Load partial cache if resuming
    existing_cm = pd.read_csv(OUT_CSV) if os.path.exists(OUT_CSV) else pd.DataFrame()
    all_cm_frames = [existing_cm] if len(existing_cm) > 0 else []
    done_backbones = set(existing_cm["Backbone"].unique()) if len(existing_cm) > 0 else set()

    for bname in backbones:
        if bname in done_backbones:
            print(f"Skipping {bname} (already in {OUT_CSV})", flush=True)
            continue
        tb = time.perf_counter()
        # For 2048-d ResNet-50, evaluate 1 representative dataset per unique BaseGroup (all 8 domains) for tractable PyMFE runtime
        b_datasets = datasets
        if bname == "resnet50":
            seen_bg = set()
            b_datasets = []
            for ds in sorted(datasets, key=lambda x: x["N"]):
                if ds["BaseGroup"] not in seen_bg:
                    seen_bg.add(ds["BaseGroup"])
                    b_datasets.append(ds)
        print(f"\n[{bname}] Generating clean & poisoned embeddings ({len(b_datasets)} datasets)...", flush=True)
        extractor = load_backbone(bname, device)
        entries = generate_backbone_datasets(bname, extractor, b_datasets, device)
        del extractor
        torch.cuda.empty_cache()

        edf = pd.DataFrame(entries)
        print(f"[{bname}] Extracting 72 PyMFE C-Measures for {len(edf)} CSVs (16 workers)...", flush=True)
        cm_args = [(p, None, ["complexity", "model-based", "landmarking"]) for p in edf["Path"].tolist()]
        cm_rows = []
        with ProcessPoolExecutor(max_workers=16) as ex:
            for res in ex.map(_extract_single, cm_args):
                if res is not None:
                    cm_rows.append(res)
        cm_df = pd.DataFrame(cm_rows)
        merged_b = edf.merge(cm_df, on="Path", how="inner")
        for c in feature_cols:
            if c not in merged_b.columns:
                merged_b[c] = 0.0
        merged_b[feature_cols] = merged_b[feature_cols].fillna(0)
        all_cm_frames.append(merged_b)

        full_so_far = pd.concat(all_cm_frames, ignore_index=True)
        full_so_far.to_csv(OUT_CSV, index=False)
        print(f"[{bname}] Done in {time.perf_counter() - tb:.1f}s (rows={len(merged_b)})", flush=True)

    df_all = pd.concat(all_cm_frames, ignore_index=True).drop_duplicates(subset=["Backbone", "Path"])
    df_all.to_csv(OUT_CSV, index=False)

    # Evaluate across all backbones
    summary_rows = []
    for bname in backbones:
        sub = df_all[df_all["Backbone"] == bname].copy()
        if len(sub) == 0:
            continue
        X_b = sub[feature_cols].values
        y_b = sub["Is_Poisoned"].values

        # 1. Zero-shot ResNet-18 detector (72 cols)
        probs_zs = bin_clf.predict_proba(X_b)[:, 1]
        auc_zs = roc_auc_score(y_b, probs_zs)
        acc_zs_cal = accuracy_score(y_b, (probs_zs >= tau_cal).astype(int))
        acc_zs_076 = accuracy_score(y_b, (probs_zs >= 0.76).astype(int))
        clean_mask = y_b == 0
        clean_ret_zs = accuracy_score(y_b[clean_mask], (probs_zs[clean_mask] >= tau_cal).astype(int))

        # Optimal backbone-calibrated threshold (clean retention 80% on target backbone)
        tau_b = float(np.quantile(probs_zs[clean_mask], 0.80))
        acc_zs_recal = accuracy_score(y_b, (probs_zs >= tau_b).astype(int))

        # 2. Zero-shot ResNet-18 without D-dependent cols (68 cols)
        probs_nodim = clf_nodim.predict_proba(sub[fcols_nodim].values)[:, 1]
        auc_nodim = roc_auc_score(y_b, probs_nodim)
        tau_nd = float(np.quantile(probs_nodim[clean_mask], 0.80))
        acc_nodim_recal = accuracy_score(y_b, (probs_nodim >= tau_nd).astype(int))

        # 3. Native In-Backbone 5-fold GroupKFold (proves DIVA-X generality on target encoder)
        n_splits = min(5, sub["BaseGroup"].nunique())
        gkf = GroupKFold(n_splits=n_splits)
        oof_probs = np.zeros(len(sub))
        for tr_i, te_i in gkf.split(X_b, y_b, sub["BaseGroup"]):
            c_in = TabPFNClassifier(n_estimators=16, device="auto", random_state=42)
            c_in.fit(X_b[tr_i], y_b[tr_i])
            oof_probs[te_i] = c_in.predict_proba(X_b[te_i])[:, 1]
        auc_native = roc_auc_score(y_b, oof_probs)
        tau_nat = float(np.quantile(oof_probs[clean_mask], 0.80))
        acc_native = accuracy_score(y_b, (oof_probs >= tau_nat).astype(int))

        # Per-method recall @ tau_cal & @ recal
        sub["prob_zs"] = probs_zs
        sub["prob_native"] = oof_probs
        rec_pf_zs = float((sub[sub["Method"] == "poison_frogs"]["prob_zs"] >= tau_cal).mean())
        rec_bn_zs = float((sub[sub["Method"] == "badnets"]["prob_zs"] >= tau_cal).mean())
        rec_rf_zs = float((sub[sub["Method"] == "random_flip_svm"]["prob_zs"] >= tau_cal).mean())
        rec_pf_nat = float((sub[sub["Method"] == "poison_frogs"]["prob_native"] >= tau_nat).mean())
        rec_bn_nat = float((sub[sub["Method"] == "badnets"]["prob_native"] >= tau_nat).mean())
        rec_rf_nat = float((sub[sub["Method"] == "random_flip_svm"]["prob_native"] >= tau_nat).mean())

        summary_rows.append({
            "Backbone": bname,
            "Dim": int(sub["Dim"].iloc[0]),
            "N_Eval": len(sub),
            "ZS_AUC_72": auc_zs,
            "ZS_Acc_Cal": acc_zs_cal,
            "ZS_CleanRet_Cal": clean_ret_zs,
            "ZS_Acc_ReCal80": acc_zs_recal,
            "ZS_Tau80": tau_b,
            "ZS_NoDim_AUC_68": auc_nodim,
            "ZS_NoDim_Acc80": acc_nodim_recal,
            "Native_GKF_AUC": auc_native,
            "Native_GKF_Acc80": acc_native,
            "PF_Recall_ZS": rec_pf_zs,
            "BN_Recall_ZS": rec_bn_zs,
            "RF_Recall_ZS": rec_rf_zs,
            "PF_Recall_Nat": rec_pf_nat,
            "BN_Recall_Nat": rec_bn_nat,
            "RF_Recall_Nat": rec_rf_nat,
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT_SUMMARY, index=False)

    print("\n=== CROSS-BACKBONE TRANSFERABILITY SUMMARY ===", flush=True)
    print(sum_df.round(4).to_string(index=False), flush=True)

    # Plot Cross-Backbone AUC & Recall Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(sum_df))
    w = 0.25
    axes[0].bar(x - w, sum_df["ZS_AUC_72"], w, label="Zero-Shot (ResNet-18 -> Target, 72 cols)", color="#B85C38")
    axes[0].bar(x, sum_df["ZS_NoDim_AUC_68"], w, label="Zero-Shot (No-Dim 68 cols)", color="#8A6F2A")
    axes[0].bar(x + w, sum_df["Native_GKF_AUC"], w, label="Native Target-Backbone (5-Fold GKF)", color="#2F6F73")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{r['Backbone']}\n({r['Dim']}d)" for _, r in sum_df.iterrows()])
    axes[0].set_ylim(0.4, 1.05)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Cross-Backbone Detection ROC-AUC")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Right panel: Per-attack recall comparison (Zero-Shot ReCal vs Native)
    melt_rows = []
    for _, r in sum_df.iterrows():
        for atk, col_zs, col_nat in [
            ("Poison Frogs", "PF_Recall_ZS", "PF_Recall_Nat"),
            ("BadNets", "BN_Recall_ZS", "BN_Recall_Nat"),
            ("Random Flip", "RF_Recall_ZS", "RF_Recall_Nat"),
        ]:
            melt_rows.append({"Backbone": r["Backbone"], "Attack": atk, "Regime": "Zero-Shot (tau_cal)", "Recall": r[col_zs]})
            melt_rows.append({"Backbone": r["Backbone"], "Attack": atk, "Regime": "Native GKF (@80%Clean)", "Recall": r[col_nat]})
    mdf = pd.DataFrame(melt_rows)
    sns.barplot(data=mdf, x="Backbone", y="Recall", hue="Regime", ax=axes[1], palette=["#B85C38", "#2F6F73"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Mean Attack Recall")
    axes[1].set_title("Attack Detection Recall Across Vision Backbones")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "chantier3_cross_backbone.png"), dpi=200)
    plt.close()
    print(f"\nSaved {OUT_SUMMARY} & {FIG_DIR}/chantier3_cross_backbone.png in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
