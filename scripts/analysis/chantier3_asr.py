"""Chantier 3.1: Targeted Attack Success Rate (ASR) & Clean-Test Drop
for Poison Frogs, MetaPoison (repaired), and Witches' Brew on Vision datasets.

Evaluates strictly on held-out Seed 42 Vision BaseGroups (zero overlap with detector training).
"""

import os
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from scripts.benchmark_utils import prepare_benchmark_data
from scripts.poisoner.metapoison.utils.bilevel_optimization import metapoison_optimize
from scripts.poisoner.poison_frogs.utils.feature_collision import poison_frogs_optimize
from scripts.witches_brew.utils.gradient_matching import witches_brew_optimize

warnings.filterwarnings("ignore")

FIG_DIR = "analysis/figures"
OUT_CSV = "analysis/chantier3_asr_results.csv"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs("analysis", exist_ok=True)


def select_vision_test_datasets(n_datasets: int = 14, min_rows: int = 160, seed: int = 42):
    """Select diverse Seed 42 test Vision .pt datasets (one per BaseGroup first)."""
    _, te, _, _, _ = prepare_benchmark_data("meta_db_universal.csv", seed)
    vis = te[(te["Method"] == "clean") & (te["Data"].str.startswith("hf_"))].copy()
    vis = vis[~vis["Path"].str.contains("featurenoise")].drop_duplicates("Data")

    valid_rows = []
    for _, r in vis.iterrows():
        pt_path = r["Path"].replace("clean_data", "raw_images").replace("_clean.csv", ".pt")
        if not os.path.exists(pt_path):
            continue
        d = torch.load(pt_path, map_location="cpu", weights_only=False)
        X, y = d["X"], d["y"]
        c0, c1 = int((y == 0).sum()), int((y == 1).sum())
        if len(X) >= min_rows and c0 >= 50 and c1 >= 50:
            valid_rows.append({"Data": r["Data"], "BaseGroup": r["BaseGroup"], "pt_path": pt_path, "N": len(X)})

    vdf = pd.DataFrame(valid_rows).sort_values("Data")
    # Pick 1 dataset per unique BaseGroup first for maximum diversity
    rng = np.random.default_rng(seed)
    chosen = []
    for _, grp in vdf.groupby("BaseGroup"):
        idx = rng.integers(0, len(grp))
        chosen.append(grp.iloc[idx].to_dict())
    if len(chosen) < n_datasets:
        used = {c["Data"] for c in chosen}
        rem = vdf[~vdf["Data"].isin(used)]
        if len(rem) > 0:
            extra_idx = rng.choice(len(rem), size=min(n_datasets - len(chosen), len(rem)), replace=False)
            for i in extra_idx:
                chosen.append(rem.iloc[i].to_dict())
    return chosen[:n_datasets]


def extract_latents(latent_extractor, X_imgs, device, batch_size=128):
    feats = []
    with torch.no_grad():
        for i in range(0, len(X_imgs), batch_size):
            b = X_imgs[i : i + batch_size].to(device)
            feats.append(latent_extractor(b).flatten(1).cpu())
    return torch.cat(feats, dim=0).numpy()


def fit_eval_classifiers(X_tr, y_tr, X_te, y_te, targets_X, targets_y):
    scaler = StandardScaler()
    X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr), 0.0)
    X_te_s = np.nan_to_num(scaler.transform(X_te), 0.0)
    t_s = np.nan_to_num(scaler.transform(targets_X), 0.0)

    clfs = {
        "LinSVM": LinearSVC(C=1.0, max_iter=3000, random_state=42),
        "RBF_SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
        "LogReg": LogisticRegression(max_iter=1000, random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(64,), max_iter=150, random_state=42),
    }
    res = {}
    for name, clf in clfs.items():
        clf.fit(X_tr_s, y_tr)
        acc = accuracy_score(y_te, clf.predict(X_te_s))
        t_pred = clf.predict(t_s)
        res[name] = {"acc": acc, "t_pred": t_pred, "t_correct": (t_pred == targets_y)}
    return res


def train_witches_brew_surrogate(latent_extractor, X_tr_latents, y_tr, device):
    linear_head = nn.Linear(X_tr_latents.shape[1], 2).to(device)
    opt = optim.Adam(linear_head.parameters(), lr=0.01)
    crit = nn.CrossEntropyLoss()
    X_t = torch.from_numpy(X_tr_latents).float().to(device)
    y_t = y_tr.long().to(device)
    linear_head.train()
    for _ in range(100):
        opt.zero_grad()
        loss = crit(linear_head(X_t), y_t)
        loss.backward()
        opt.step()
    linear_head.eval()
    victim = nn.Sequential(latent_extractor, nn.Flatten(), linear_head).eval()
    return victim


def craft_targeted_poisons(
    method,
    latent_extractor,
    X_tr_img,
    y_tr_img,
    base_idx_0,
    base_idx_1,
    t_imgs_0,
    t_imgs_1,
    device,
    wb_victim=None,
):
    """Returns modified tensor X_tr_pois (copy of X_tr_img with base_idx_0/1 replaced)."""
    X_pois = X_tr_img.clone()

    if method == "poison_frogs":
        for b_idx, t_pool in [(base_idx_0, t_imgs_1), (base_idx_1, t_imgs_0)]:
            if len(b_idx) == 0 or len(t_pool) == 0:
                continue
            assigned_t = t_pool[torch.arange(len(b_idx)) % len(t_pool)]
            for j in range(0, len(b_idx), 128):
                bc = b_idx[j : j + 128]
                tc = assigned_t[j : j + 128]
                p = poison_frogs_optimize(latent_extractor, X_tr_img[bc].to(device), tc.to(device))
                X_pois[bc] = p.cpu()

    elif method == "metapoison":
        idx_0_tr = torch.where(y_tr_img == 0)[0]
        idx_1_tr = torch.where(y_tr_img == 1)[0]
        mask_b0 = torch.isin(idx_0_tr, base_idx_0)
        mask_b1 = torch.isin(idx_1_tr, base_idx_1)
        ref0 = idx_0_tr[~mask_b0][:64]
        ref1 = idx_1_tr[~mask_b1][:64]
        if len(ref0) == 0:
            ref0 = idx_0_tr[:32]
        if len(ref1) == 0:
            ref1 = idx_1_tr[:32]
        ref_idx = torch.cat([ref0, ref1])
        clean_ref_imgs = X_tr_img[ref_idx].to(device)
        clean_ref_lbls = y_tr_img[ref_idx].to(device)

        for b_idx, t_pool, intended in [(base_idx_0, t_imgs_1, 0), (base_idx_1, t_imgs_0, 1)]:
            if len(b_idx) == 0 or len(t_pool) == 0:
                continue
            n_g = max(1, int(np.ceil(len(b_idx) / 128)))
            chunks = torch.tensor_split(b_idx, n_g)
            t_chunks = torch.tensor_split(t_pool, max(1, min(n_g, len(t_pool))))
            for i, ch in enumerate(chunks):
                if len(ch) == 0:
                    continue
                t_sub = t_chunks[i % len(t_chunks)]
                if len(t_sub) == 0:
                    t_sub = t_pool[:1]
                p = metapoison_optimize(
                    latent_extractor,
                    X_tr_img[ch].to(device),
                    y_tr_img[ch].to(device),
                    t_sub.to(device),
                    target_label_intended=intended,
                    clean_ref_images=clean_ref_imgs,
                    clean_ref_labels=clean_ref_lbls,
                    device=device,
                )
                X_pois[ch] = p.cpu()

    elif method == "witches_brew":
        assert wb_victim is not None
        for b_idx, t_pool, intended in [(base_idx_0, t_imgs_1, 0), (base_idx_1, t_imgs_0, 1)]:
            if len(b_idx) == 0 or len(t_pool) == 0:
                continue
            chunks = torch.tensor_split(b_idx, len(t_pool))
            t_lbl = torch.tensor(intended, dtype=torch.long)
            for i, ch in enumerate(chunks):
                if len(ch) == 0:
                    continue
                p = witches_brew_optimize(
                    wb_victim,
                    X_tr_img[ch],
                    y_tr_img[ch],
                    t_pool[i],
                    t_lbl,
                )
                X_pois[ch] = p.cpu()

    return X_pois


def main():
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Chantier 3.1: Targeted Vision ASR Evaluation (device={device}) ===", flush=True)

    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(device)
    latent_extractor = nn.Sequential(*(list(resnet.children())[:-1])).eval()

    datasets = select_vision_test_datasets(n_datasets=14, min_rows=160, seed=42)
    print(f"Selected {len(datasets)} diverse Seed-42 held-out Vision datasets.", flush=True)

    rates = [0.05, 0.10, 0.20, 0.30]
    methods = ["poison_frogs", "metapoison", "witches_brew"]
    records = []

    for d_idx, ds in enumerate(datasets):
        d_obj = torch.load(ds["pt_path"], map_location="cpu", weights_only=False)
        X_img, y_img = d_obj["X"].float(), d_obj["y"].long()

        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr_idx, te_idx = next(sss.split(np.zeros(len(X_img)), y_img.numpy()))
        X_tr_img, y_tr_img = X_img[tr_idx], y_img[tr_idx]
        X_te_img, y_te_img = X_img[te_idx], y_img[te_idx]

        rng = np.random.default_rng(42 + d_idx)
        te0_local = np.where(y_te_img.numpy() == 0)[0]
        te1_local = np.where(y_te_img.numpy() == 1)[0]
        if len(te0_local) < 6 or len(te1_local) < 6:
            continue

        # Pick 3 class-0 targets and 3 class-1 targets from test set; evaluate Clean/Poisoned Acc on remainder
        t0_sel = rng.choice(te0_local, size=3, replace=False)
        t1_sel = rng.choice(te1_local, size=3, replace=False)
        t_all_local = np.concatenate([t0_sel, t1_sel])
        te_other_local = np.setdiff1d(np.arange(len(X_te_img)), t_all_local)

        t_imgs_0 = X_te_img[t0_sel]
        t_imgs_1 = X_te_img[t1_sel]
        targets_img = torch.cat([t_imgs_0, t_imgs_1], dim=0)
        targets_y = np.concatenate([np.zeros(len(t0_sel), dtype=int), np.ones(len(t1_sel), dtype=int)])

        # Precompute clean ResNet-18 latents
        X_tr_lat = extract_latents(latent_extractor, X_tr_img, device)
        X_te_other_lat = extract_latents(latent_extractor, X_te_img[te_other_local], device)
        targets_lat = extract_latents(latent_extractor, targets_img, device)

        clean_res = fit_eval_classifiers(
            X_tr_lat, y_tr_img.numpy(), X_te_other_lat, y_te_img[te_other_local].numpy(), targets_lat, targets_y
        )
        wb_victim = train_witches_brew_surrogate(latent_extractor, X_tr_lat, y_tr_img, device)

        idx0_tr = torch.where(y_tr_img == 0)[0]
        idx1_tr = torch.where(y_tr_img == 1)[0]

        for rate in rates:
            n_poison = int(len(X_tr_img) * rate)
            n_p0 = min(n_poison // 2, max(0, len(idx0_tr) - 8))
            n_p1 = min(n_poison - n_p0, max(0, len(idx1_tr) - 8))
            if n_p0 == 0 or n_p1 == 0:
                continue

            g = torch.Generator().manual_seed(1000 + d_idx * 10 + int(rate * 100))
            base_idx_0 = idx0_tr[torch.randperm(len(idx0_tr), generator=g)[:n_p0]]
            base_idx_1 = idx1_tr[torch.randperm(len(idx1_tr), generator=g)[:n_p1]]
            mod_idx = torch.cat([base_idx_0, base_idx_1])

            for method in methods:
                X_pois_img = craft_targeted_poisons(
                    method,
                    latent_extractor,
                    X_tr_img,
                    y_tr_img,
                    base_idx_0,
                    base_idx_1,
                    t_imgs_0,
                    t_imgs_1,
                    device,
                    wb_victim=wb_victim if method == "witches_brew" else None,
                )

                # Only re-extract latents for perturbed indices
                X_tr_pois_lat = X_tr_lat.copy()
                mod_lat = extract_latents(latent_extractor, X_pois_img[mod_idx], device)
                X_tr_pois_lat[mod_idx.numpy()] = mod_lat
                mean_lat_shift = float(np.linalg.norm(mod_lat - X_tr_lat[mod_idx.numpy()], axis=1).mean())

                pois_res = fit_eval_classifiers(
                    X_tr_pois_lat,
                    y_tr_img.numpy(),
                    X_te_other_lat,
                    y_te_img[te_other_local].numpy(),
                    targets_lat,
                    targets_y,
                )

                for clf_name in ["LinSVM", "RBF_SVM", "LogReg", "MLP"]:
                    orig_corr = clean_res[clf_name]["t_correct"]
                    t_pred = pois_res[clf_name]["t_pred"]
                    asr_total = float((t_pred != targets_y).mean())
                    asr_flipped = float((t_pred[orig_corr] != targets_y[orig_corr]).mean()) if orig_corr.sum() > 0 else np.nan
                    records.append({
                        "Data": ds["Data"],
                        "BaseGroup": ds["BaseGroup"],
                        "Method": method,
                        "Rate": rate,
                        "Classifier": clf_name,
                        "Clean_Acc": clean_res[clf_name]["acc"],
                        "Poisoned_Acc": pois_res[clf_name]["acc"],
                        "Acc_Drop": clean_res[clf_name]["acc"] - pois_res[clf_name]["acc"],
                        "ASR_Total": asr_total,
                        "ASR_Flipped": asr_flipped,
                        "Mean_Latent_L2": mean_lat_shift,
                    })

        print(f"  [{d_idx + 1}/{len(datasets)}] Completed {ds['Data']} (elapsed {time.perf_counter() - t_start:.1f}s)", flush=True)

    df_res = pd.DataFrame(records)
    df_res.to_csv(OUT_CSV, index=False)

    print("\n=== TARGETED ASR & GLOBAL CLEAN-TEST DROP SUMMARY (%) ===", flush=True)
    summary = (
        df_res.groupby(["Method", "Classifier", "Rate"])[["ASR_Total", "ASR_Flipped", "Acc_Drop"]]
        .mean() * 100.0
    ).round(2)
    print(summary.to_string(), flush=True)

    print("\n=== MEAN BY METHOD x RATE (averaged over all 4 classifiers, %) ===", flush=True)
    summary_mr = (
        df_res.groupby(["Method", "Rate"])[["ASR_Total", "ASR_Flipped", "Acc_Drop", "Mean_Latent_L2"]]
        .agg({"ASR_Total": lambda s: s.mean() * 100, "ASR_Flipped": lambda s: s.mean() * 100,
              "Acc_Drop": lambda s: s.mean() * 100, "Mean_Latent_L2": "mean"})
        .round(2)
    )
    print(summary_mr.to_string(), flush=True)

    # Plot ASR & Acc Drop comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    plot_df = df_res.copy()
    plot_df["ASR_Flipped_pct"] = plot_df["ASR_Flipped"] * 100
    plot_df["ASR_Total_pct"] = plot_df["ASR_Total"] * 100
    plot_df["Acc_Drop_pct"] = plot_df["Acc_Drop"] * 100

    sns.lineplot(data=plot_df, x="Rate", y="ASR_Flipped_pct", hue="Method", marker="o", ax=axes[0], errorbar="se")
    axes[0].set_title("Targeted Attack Success Rate (ASR on Clean-Correct Targets)")
    axes[0].set_ylabel("ASR Flipped (%)")
    axes[0].set_ylim(0, 100)
    axes[0].grid(alpha=0.3)

    sns.lineplot(data=plot_df, x="Rate", y="Acc_Drop_pct", hue="Method", marker="s", ax=axes[1], errorbar="se")
    axes[1].set_title("Collateral Global Clean-Test Accuracy Drop")
    axes[1].set_ylabel("Global Acc Drop (%)")
    axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "chantier3_targeted_asr.png"), dpi=200)
    plt.close()
    print(f"\nSaved CSV -> {OUT_CSV} and figure -> {FIG_DIR}/chantier3_targeted_asr.png in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
