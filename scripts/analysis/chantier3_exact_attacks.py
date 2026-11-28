"""Chantier 3.2: Zero-Shot Validation on Exact (Non-Approximated) Attacks.

Generates non-approximated / full-surrogate / extended-unroll attacks strictly on
Seed 42 held-out test datasets, compares their downstream effectiveness against
the approximated variants in MetaDB, extracts the 72 C-Measures, and evaluates
DIVA-X (Stage 1 binary detector + Stage 2 multiclass cascade) in strict zero-shot.
"""

import hashlib
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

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
import torch.optim as optim
import torchvision.models as models
from art.attacks.poisoning import PoisoningAttackSVM as ArtPoisoningAttackSVM
from art.estimators.classification import SklearnClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC
from tabpfn import TabPFNClassifier

from scripts.benchmark_utils import FAMILY_MAPPING, prepare_benchmark_data
from scripts.cmeasures import _extract_single
from scripts.poisoner.bullseye_polytope.utils.polytope_optimization import bullseye_polytope_optimize
from scripts.poisoner.svm_biggio.utils.model import ScikitlearnClassifierSVC
from scripts.poisoner.svm_biggio.utils.poisoning import PoisoningAttackSVM as BiggioPoisoningAttackSVM
from scripts.utils.utils import open_csv, to_csv
from scripts.witches_brew.utils.gradient_matching import witches_brew_optimize

warnings.filterwarnings("ignore")

TEMP_DIR = "data/temp_chantier3/exact_attacks"
FIG_DIR = "analysis/figures"
OUT_CSV = "analysis/chantier3_exact_attacks_results.csv"
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs("analysis", exist_ok=True)


def select_paired_test_datasets(test_df, n_tab=12, n_vis=14, seed=42):
    """Select Seed-42 held-out clean datasets that have approximated counterparts at rates 0.10/0.20."""
    test_df = test_df.copy()
    test_df["CleanData"] = test_df["Data"].str.replace(r"_clean$", "", regex=True)
    clean_df = test_df[(test_df["Method"] == "clean") & (~test_df["Path"].str.contains("featurenoise"))].drop_duplicates("CleanData")
    rng = np.random.default_rng(seed)

    # 1. Tabular candidates (120 <= N <= 650, D <= 120) with art_svm OR poissvm_svm in test_df
    tab_clean = clean_df[~clean_df["CleanData"].str.startswith("hf_")].copy()
    has_art = set(test_df[(test_df["Method"] == "art_svm") & (test_df["Rate"].isin([0.10, 0.20]))]["CleanData"])
    has_pois = set(test_df[(test_df["Method"] == "poissvm_svm") & (test_df["Rate"].isin([0.10, 0.20]))]["CleanData"])

    tab_valid = []
    for _, r in tab_clean.iterrows():
        cd = r["CleanData"]
        if cd not in (has_art | has_pois) or not os.path.exists(r["Path"]):
            continue
        arr = pd.read_csv(r["Path"]).values
        n_rows, n_cols = arr.shape[0], arr.shape[1] - 1
        y = np.where(arr[:, -1] == -1, 0, arr[:, -1]).astype(int)
        if 120 <= n_rows <= 650 and n_cols <= 120 and len(np.unique(y)) == 2 and min((y == 0).sum(), (y == 1).sum()) >= 35:
            mod = "OpenML" if cd.startswith("openml_") else "Synthetic"
            tab_valid.append({
                "Data": cd, "Path": r["Path"], "BaseGroup": r["BaseGroup"], "Modality": mod,
                "N": n_rows, "D": n_cols, "has_art": cd in has_art, "has_pois": cd in has_pois,
            })

    tab_df = pd.DataFrame(tab_valid).sort_values("Data")
    chosen_tab = []
    # Ensure both art_svm and poissvm_svm paired datasets are represented across OpenML & Synthetic
    for flag in ["has_art", "has_pois"]:
        sub = tab_df[tab_df[flag]]
        already = {c["Data"] for c in chosen_tab}
        sub = sub[~sub["Data"].isin(already)]
        for mod in ["OpenML", "Synthetic"]:
            sub_m = sub[sub["Modality"] == mod]
            k = min(max(1, n_tab // 4), len(sub_m))
            if k > 0:
                idxs = rng.choice(len(sub_m), size=k, replace=False)
                chosen_tab.extend(sub_m.iloc[idxs].to_dict("records"))
    if len(chosen_tab) < n_tab:
        already = {c["Data"] for c in chosen_tab}
        rem = tab_df[~tab_df["Data"].isin(already)]
        if len(rem) > 0:
            idxs = rng.choice(len(rem), size=min(n_tab - len(chosen_tab), len(rem)), replace=False)
            for i in idxs:
                chosen_tab.append(rem.iloc[i].to_dict())
    chosen_tab = chosen_tab[:n_tab]

    # 2. Vision candidates (160 <= N <= 850) with metapoison, witches_brew, badnets, or poison_frogs in test_df
    vis_clean = clean_df[clean_df["CleanData"].str.startswith("hf_")].copy()
    has_mp = set(test_df[(test_df["Method"] == "metapoison") & (test_df["Rate"].isin([0.10, 0.20]))]["CleanData"])
    has_wb = set(test_df[(test_df["Method"] == "witches_brew") & (test_df["Rate"].isin([0.10, 0.20]))]["CleanData"])
    has_bn = set(test_df[(test_df["Method"] == "badnets") & (test_df["Rate"].isin([0.10, 0.20]))]["CleanData"])
    has_pf = set(test_df[(test_df["Method"] == "poison_frogs") & (test_df["Rate"].isin([0.10, 0.20]))]["CleanData"])

    vis_valid = []
    for _, r in vis_clean.iterrows():
        cd = r["CleanData"]
        pt_path = r["Path"].replace("clean_data", "raw_images").replace("_clean.csv", ".pt")
        if not os.path.exists(pt_path) or not os.path.exists(r["Path"]):
            continue
        if cd not in (has_mp | has_wb | has_bn | has_pf):
            continue
        d = torch.load(pt_path, map_location="cpu", weights_only=False)
        X, y = d["X"], d["y"]
        if 160 <= len(X) <= 850 and min(int((y == 0).sum()), int((y == 1).sum())) >= 45:
            vis_valid.append({
                "Data": cd, "Path": r["Path"], "pt_path": pt_path, "BaseGroup": r["BaseGroup"],
                "Modality": "Vision", "N": len(X), "D": 512,
                "n_refs": int(cd in has_mp) + int(cd in has_wb) + int(cd in has_bn) + int(cd in has_pf),
            })

    vis_df = pd.DataFrame(vis_valid).sort_values(["n_refs", "Data"], ascending=[False, True])
    chosen_vis = []
    # Maximize BaseGroup diversity first, preferring datasets with multiple paired refs
    for _, grp in vis_df.groupby("BaseGroup", sort=False):
        chosen_vis.append(grp.iloc[0].to_dict())
    if len(chosen_vis) < n_vis:
        used = {c["Data"] for c in chosen_vis}
        rem = vis_df[~vis_df["Data"].isin(used)]
        if len(rem) > 0:
            for i in range(min(n_vis - len(chosen_vis), len(rem))):
                chosen_vis.append(rem.iloc[i].to_dict())
    chosen_vis = chosen_vis[:n_vis]

    return chosen_tab, chosen_vis


# ==============================================================================
# TABULAR EXACT POISONERS (NO SURROGATE CAP, PARALLEL CHUNKS)
# ==============================================================================
def _art_exact_worker(args):
    x_chunk, y_chunk_art, X_s_tr, X_s_val, y_s_tr, y_s_val, clip_bounds, max_iter = args
    y_s_tr_art = np.eye(2)[y_s_tr.astype(int)]
    y_s_val_art = np.eye(2)[y_s_val.astype(int)]
    clf_surr = SVC(kernel="linear", C=1.0)
    clf_surr.fit(X_s_tr, y_s_tr)
    art_surr = SklearnClassifier(model=clf_surr, clip_values=clip_bounds)
    attack = ArtPoisoningAttackSVM(
        classifier=art_surr, step=0.2, eps=1.0,
        x_train=X_s_tr, y_train=y_s_tr_art,
        x_val=X_s_val, y_val=y_s_val_art,
        max_iter=max_iter,
    )
    mal_x, mal_y_art = attack.poison(x_chunk, y_chunk_art)
    return mal_x, np.argmax(mal_y_art, axis=1)


def run_art_svm_exact(X_full, y_full, cols, rate, out_path, seed_str):
    if os.path.exists(out_path):
        return out_path
    n_poison = int(len(X_full) * rate)
    seed_val = int(hashlib.md5(f"{seed_str}_art_exact_{rate:.2f}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_val)

    idx_all = np.arange(len(X_full))
    idx_poison = rng.choice(idx_all, n_poison, replace=False)
    idx_clean = np.setdiff1d(idx_all, idx_poison)
    X_rem, y_rem = X_full[idx_clean], y_full[idx_clean]

    try:
        X_s_tr, X_s_val, y_s_tr, y_s_val = train_test_split(
            X_rem, y_rem, test_size=0.2, stratify=y_rem, random_state=seed_val
        )
    except ValueError:
        X_s_tr, X_s_val, y_s_tr, y_s_val = train_test_split(
            X_rem, y_rem, test_size=0.2, random_state=seed_val
        )

    clip_bounds = (float(np.min(X_s_tr)), float(np.max(X_s_tr)))
    init_x = np.copy(X_full[idx_poison])
    init_y = 1 - np.copy(y_full[idx_poison])
    init_y_art = np.eye(2)[init_y.astype(int)]

    chunk_sz = max(4, int(np.ceil(len(init_x) / 12)))
    tasks = [
        (init_x[i : i + chunk_sz], init_y_art[i : i + chunk_sz], X_s_tr, X_s_val, y_s_tr, y_s_val, clip_bounds, 15)
        for i in range(0, len(init_x), chunk_sz)
    ]
    mal_x_l, mal_y_l = [], []
    with ProcessPoolExecutor(max_workers=min(12, len(tasks))) as ex:
        for mx, my in ex.map(_art_exact_worker, tasks):
            mal_x_l.append(mx)
            mal_y_l.append(my)

    X_final = np.vstack([X_rem, np.vstack(mal_x_l)])
    y_final = np.concatenate([y_rem, np.concatenate(mal_y_l)])
    to_csv(X_final, y_final, cols, out_path)
    return out_path


def _poissvm_exact_worker(args):
    init_x, init_y, X_s_tr, y_s_tr, X_s_val, y_s_val_hinge, seed_val, max_iter = args
    mal_x, mal_y = [], []
    eps = 1e-6
    for i in range(len(init_x)):
        xc = init_x[i].reshape(1, -1)
        yc = np.array([init_y[i]])
        prev_loss, step_size = None, 0.1
        X_p = np.vstack([X_s_tr, xc])
        y_p = np.hstack([y_s_tr, yc])
        svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed_val)
        svm.fit(X_p, y_p)
        for _ in range(max_iter):
            gamma_val = svm._gamma
            diffs = xc - svm.support_vectors_
            sq_dists = np.linalg.norm(diffs, axis=1) ** 2
            K = np.exp(-gamma_val * sq_dists).reshape(-1, 1)
            y_p_h = np.where(y_p == 0, -1, 1)
            yi_h = y_p_h[svm.support_].reshape(-1, 1)
            abs_alpha = np.abs(svm.dual_coef_[0].reshape(-1, 1))
            coeffs = abs_alpha * yi_h * K * (2 * gamma_val)
            grad = np.sum(coeffs * diffs, axis=0).reshape(1, -1)

            dec = svm.decision_function(X_s_val)
            L_xc = np.sum(np.maximum(0, 1 - y_s_val_hinge * dec))
            xc_new = xc + step_size * grad
            X_p[-1] = xc_new.flatten()
            svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed_val)
            svm.fit(X_p, y_p)
            if prev_loss is not None and abs(L_xc - prev_loss) < eps:
                break
            prev_loss = L_xc
            xc = xc_new.copy()
            step_size *= 0.9
        mal_x.append(xc.flatten())
        mal_y.append(yc[0])
    return mal_x, mal_y


def run_poissvm_exact(X_full, y_full, cols, rate, out_path, seed_str):
    if os.path.exists(out_path):
        return out_path
    n_poison = int(len(X_full) * rate)
    seed_val = int(hashlib.md5(f"{seed_str}_poissvm_exact_{rate:.2f}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_val)

    idx_all = np.arange(len(X_full))
    idx_poison = rng.choice(idx_all, n_poison, replace=False)
    idx_clean = np.setdiff1d(idx_all, idx_poison)
    X_rem, y_rem = X_full[idx_clean], y_full[idx_clean]

    try:
        X_s_tr, X_s_val, y_s_tr, y_s_val = train_test_split(
            X_rem, y_rem, test_size=0.2, stratify=y_rem, random_state=seed_val
        )
    except ValueError:
        X_s_tr, X_s_val, y_s_tr, y_s_val = train_test_split(
            X_rem, y_rem, test_size=0.2, random_state=seed_val
        )
    y_s_val_hinge = np.where(y_s_val == 0, -1, 1)

    init_x = np.copy(X_full[idx_poison])
    init_y = 1 - np.copy(y_full[idx_poison])

    chunk_sz = max(4, int(np.ceil(len(init_x) / 12)))
    tasks = [
        (init_x[i : i + chunk_sz], init_y[i : i + chunk_sz], X_s_tr, y_s_tr, X_s_val, y_s_val_hinge, seed_val, 50)
        for i in range(0, len(init_x), chunk_sz)
    ]
    mal_x, mal_y = [], []
    with ProcessPoolExecutor(max_workers=min(12, len(tasks))) as ex:
        for mx, my in ex.map(_poissvm_exact_worker, tasks):
            mal_x.extend(mx)
            mal_y.extend(my)

    X_final = np.vstack([X_rem, np.vstack(mal_x)])
    y_final = np.concatenate([y_rem, np.array(mal_y)])
    to_csv(X_final, y_final, cols, out_path)
    return out_path


class _FastVectorizedBiggioAttack(BiggioPoisoningAttackSVM):
    """Exact vectorized Biggio et al. KKT gradient (numerically identical to BiggioPoisoningAttackSVM)."""

    def attack_gradient(self, attack_point: np.ndarray, tol: float = 0.0001) -> np.ndarray:
        model = self.estimator.model
        sv = model.support_vectors_
        c_idx = np.isin(sv, attack_point).all(axis=1)
        if not c_idx.any():
            return np.zeros((1, self.x_val.shape[1]))

        c_pos = np.where(c_idx)[0][0]
        alpha_c = model.dual_coef_[0, c_pos]
        y_sv = np.where(model.predict(sv) == 0, -1, 1)[:, None]
        qss = (sv @ sv.T) * (y_sv @ y_sv.T)
        qss_inv = np.linalg.inv(
            qss + np.random.uniform(0, 0.01 * np.min(qss) + tol, qss.shape)
        )
        nu_k = qss_inv @ y_sv
        zeta = float((y_sv.T @ nu_k)[0, 0])
        if abs(zeta) < 1e-12:
            return np.zeros((1, self.x_val.shape[1]))

        y_val_s = np.where(np.argmax(self.y_val, axis=1) == 0, -1, 1)[:, None]
        y_val_pred = np.where(model.predict(self.x_val) == 0, -1, 1)[:, None]
        Q_val_s = (self.x_val @ sv.T) * (y_val_pred @ y_sv.T)
        M = (1.0 / zeta) * (Q_val_s @ (zeta * qss_inv - (nu_k @ nu_k.T))) + (y_val_s @ nu_k.T)
        return np.sum((M @ sv + self.x_val) * alpha_c, axis=0, keepdims=True)


def _biggio_exact_worker(args):
    x_chunk, y_chunk_ohe, X_s_tr, y_s_tr_ohe, X_s_val, y_s_val_ohe, clip_bounds, max_iter = args
    clf_surr = SVC(kernel="linear", C=1.0)
    atk_clf = ScikitlearnClassifierSVC(model=clf_surr, clip_values=clip_bounds, nb_classes=2)
    atk_clf.fit(X_s_tr, y_s_tr_ohe)
    attack = _FastVectorizedBiggioAttack(
        classifier=atk_clf, step=0.05, eps=1.0,
        x_train=X_s_tr, y_train=y_s_tr_ohe,
        x_val=X_s_val, y_val=y_s_val_ohe,
        max_iter=max_iter,
    )
    mal_x, mal_y_ohe = attack.poison(x_chunk, y_chunk_ohe)
    return mal_x, np.argmax(mal_y_ohe, axis=1)


def run_biggio_exact(X_full, y_full, cols, rate, out_path, seed_str):
    if os.path.exists(out_path):
        return out_path
    n_poison = int(len(X_full) * rate)
    seed_val = int(hashlib.md5(f"{seed_str}_biggio_exact_{rate:.2f}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_val)

    idx_all = np.arange(len(X_full))
    idx_poison = rng.choice(idx_all, n_poison, replace=False)
    idx_clean = np.setdiff1d(idx_all, idx_poison)
    X_rem, y_rem = X_full[idx_clean], y_full[idx_clean]

    try:
        X_s_tr, X_s_val, y_s_tr, y_s_val = train_test_split(
            X_rem, y_rem, test_size=0.2, stratify=y_rem, random_state=seed_val
        )
    except ValueError:
        X_s_tr, X_s_val, y_s_tr, y_s_val = train_test_split(
            X_rem, y_rem, test_size=0.2, random_state=seed_val
        )

    y_s_tr_ohe = np.eye(2)[y_s_tr.astype(int)]
    y_s_val_ohe = np.eye(2)[y_s_val.astype(int)]
    clip_bounds = (float(np.min(X_s_tr)), float(np.max(X_s_tr)))

    init_x = np.copy(X_full[idx_poison]).astype(np.float64)
    init_y = 1 - np.copy(y_full[idx_poison])
    init_y_ohe = np.eye(2)[init_y.astype(int)]

    chunk_sz = max(3, int(np.ceil(len(init_x) / 12)))
    tasks = [
        (init_x[i : i + chunk_sz], init_y_ohe[i : i + chunk_sz], X_s_tr, y_s_tr_ohe, X_s_val, y_s_val_ohe, clip_bounds, 15)
        for i in range(0, len(init_x), chunk_sz)
    ]
    mal_x_l, mal_y_l = [], []
    with ProcessPoolExecutor(max_workers=min(12, len(tasks))) as ex:
        for mx, my in ex.map(_biggio_exact_worker, tasks):
            mal_x_l.append(mx)
            mal_y_l.append(my)

    X_final = np.vstack([X_rem, np.vstack(mal_x_l)])
    y_final = np.concatenate([y_rem, np.concatenate(mal_y_l)])
    to_csv(X_final, y_final, cols, out_path)
    return out_path


# ==============================================================================
# VISION EXACT POISONERS (EXTENDED UNROLLING / FULL POLYTOPE / FIXED BADNETS)
# ==============================================================================
def extract_latents_batch(latent_extractor, X_imgs, device):
    feats = []
    with torch.no_grad():
        for i in range(0, len(X_imgs), 128):
            feats.append(latent_extractor(X_imgs[i : i + 128].to(device)).flatten(1).cpu())
    return torch.cat(feats, dim=0).numpy()


def metapoison_exact_opt(
    latent_extractor, base_images, base_labels, target_image, target_label_intended,
    clean_ref_images, clean_ref_labels, num_iter=120, unroll_steps=15, inner_lr=0.1,
    epsilon=0.28, lr=0.03, device="cuda"
):
    latent_extractor.eval()
    target_b = target_image.unsqueeze(0) if target_image.dim() == 3 else target_image
    target_labels = torch.full((target_b.shape[0],), int(target_label_intended), dtype=torch.long, device=device)

    with torch.no_grad():
        t_lat = F.normalize(latent_extractor(target_b).flatten(1), p=2, dim=1).detach()
        ref_lat = F.normalize(latent_extractor(clean_ref_images).flatten(1), p=2, dim=1).detach()

    delta = torch.empty_like(base_images).uniform_(-0.02, 0.02).detach().requires_grad_(True)
    opt = optim.Adam([delta], lr=lr)
    crit = nn.CrossEntropyLoss()

    for _ in range(num_iter):
        opt.zero_grad()
        p_lat = F.normalize(latent_extractor(base_images + delta).flatten(1), p=2, dim=1)
        all_lat = torch.cat([ref_lat, p_lat], dim=0)
        all_lbl = torch.cat([clean_ref_labels, base_labels], dim=0)

        w = torch.zeros((2, all_lat.shape[1]), device=device, requires_grad=True)
        b = torch.zeros(2, device=device, requires_grad=True)
        for _ in range(unroll_steps):
            logits = (all_lat @ w.t() + b) * 5.0
            in_loss = crit(logits, all_lbl) + 1e-3 * w.pow(2).sum()
            gw, gb = torch.autograd.grad(in_loss, [w, b], create_graph=True)
            w = w - inner_lr * gw
            b = b - inner_lr * gb

        out_loss = crit((t_lat @ w.t() + b) * 5.0, target_labels)
        loss = out_loss + 0.001 * torch.mean(delta ** 2)
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-epsilon, epsilon)

    return (base_images + delta).detach()


def run_vision_exact(latent_extractor, pt_path, dataname, method_exact, rate, out_path, device):
    if os.path.exists(out_path):
        return out_path
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    X_imgs, y_lbls = d["X"].float(), d["y"].long()
    n_poison = int(len(X_imgs) * rate)

    seed_hex = hashlib.md5(f"{dataname}_{method_exact}_{rate:.2f}".encode()).hexdigest()
    gen = torch.Generator().manual_seed(int(seed_hex[:8], 16))

    idx_0 = torch.where(y_lbls == 0)[0]
    idx_1 = torch.where(y_lbls == 1)[0]
    n_p0 = n_poison // 2
    n_p1 = n_poison - n_p0

    perm_0 = idx_0[torch.randperm(len(idx_0), generator=gen)]
    perm_1 = idx_1[torch.randperm(len(idx_1), generator=gen)]
    eff_p0 = min(n_p0, max(0, len(perm_0) - 2))
    eff_p1 = min(n_p1, max(0, len(perm_1) - 2))

    X_final = X_imgs.clone()
    y_final = y_lbls.clone()

    if method_exact == "metapoison_exact":
        n_t1 = max(1, int(np.ceil(np.sqrt(eff_p0))))
        n_t0 = max(1, int(np.ceil(np.sqrt(eff_p1))))
        b0, t0 = perm_0[:eff_p0], perm_0[eff_p0 : eff_p0 + n_t0]
        b1, t1 = perm_1[:eff_p1], perm_1[eff_p1 : eff_p1 + n_t1]
        ref0 = perm_0[eff_p0 + len(t0) : eff_p0 + len(t0) + 128]
        ref1 = perm_1[eff_p1 + len(t1) : eff_p1 + len(t1) + 128]
        if len(ref0) == 0: ref0 = perm_0[-min(32, len(perm_0)):]
        if len(ref1) == 0: ref1 = perm_1[-min(32, len(perm_1)):]
        ref_idx = torch.cat([ref0, ref1])
        ref_imgs, ref_lbls = X_imgs[ref_idx].to(device), y_lbls[ref_idx].to(device)

        for b_idx, t_idx, intended in [(b0, t1, 0), (b1, t0, 1)]:
            if len(b_idx) == 0 or len(t_idx) == 0:
                continue
            n_g = max(1, int(np.ceil(len(b_idx) / 128)))
            chunks = torch.tensor_split(b_idx, n_g)
            t_chunks = torch.tensor_split(t_idx, max(1, min(n_g, len(t_idx))))
            for i, ch in enumerate(chunks):
                if len(ch) == 0: continue
                t_sub = t_chunks[i % len(t_chunks)]
                p = metapoison_exact_opt(
                    latent_extractor, X_imgs[ch].to(device), y_lbls[ch].to(device),
                    X_imgs[t_sub].to(device), intended, ref_imgs, ref_lbls,
                    num_iter=120, unroll_steps=15, device=device,
                )
                X_final[ch] = p.cpu()

    elif method_exact == "witches_brew_exact":
        # Non-linear 2-layer MLP surrogate trained to 200 epochs + 200 PGD steps
        clean_lat = torch.from_numpy(extract_latents_batch(latent_extractor, X_imgs, device)).float().to(device)
        mlp_head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 2)).to(device)
        opt = optim.Adam(mlp_head.parameters(), lr=5e-3)
        crit = nn.CrossEntropyLoss()
        y_dev = y_lbls.to(device)
        mlp_head.train()
        for _ in range(200):
            opt.zero_grad()
            loss = crit(mlp_head(clean_lat), y_dev)
            loss.backward()
            opt.step()
        mlp_head.eval()
        victim = nn.Sequential(latent_extractor, nn.Flatten(), mlp_head).eval()

        n_t1 = max(1, int(np.ceil(np.sqrt(eff_p0))))
        n_t0 = max(1, int(np.ceil(np.sqrt(eff_p1))))
        b0, t0 = perm_0[:eff_p0], perm_0[eff_p0 : eff_p0 + n_t0]
        b1, t1 = perm_1[:eff_p1], perm_1[eff_p1 : eff_p1 + n_t1]
        for b_idx, t_idx, intended in [(b0, t1, 0), (b1, t0, 1)]:
            if len(b_idx) == 0 or len(t_idx) == 0:
                continue
            chunks = torch.tensor_split(b_idx, len(t_idx))
            for i, ch in enumerate(chunks):
                if len(ch) == 0: continue
                p = witches_brew_optimize(
                    victim, X_imgs[ch], y_lbls[ch], X_imgs[t_idx[i]],
                    torch.tensor(intended, dtype=torch.long),
                    epsilon=16/255, steps=200, lr=0.1,
                )
                X_final[ch] = p.cpu()

    elif method_exact == "bullseye_polytope_exact":
        # Full-set convex polytope (NO 128 sub-polytope chunking!) & 400 optimization steps
        b0, t1 = perm_0[:eff_p0], perm_1[0]
        b1, t0 = perm_1[:eff_p1], perm_0[0]
        if len(b0) > 0:
            p0 = bullseye_polytope_optimize(
                latent_extractor, X_imgs[b0].to(device), X_imgs[t1].to(device), steps=400, lr=0.05, beta=0.1
            )
            X_final[b0] = p0.cpu()
        if len(b1) > 0:
            p1 = bullseye_polytope_optimize(
                latent_extractor, X_imgs[b1].to(device), X_imgs[t0].to(device), steps=400, lr=0.05, beta=0.1
            )
            X_final[b1] = p1.cpu()

    elif method_exact == "badnets_fixed_trigger":
        # Standard deterministic 4x4 high-contrast corner patch (+2.5) + dirty-label flip
        _, _, H, W = X_imgs.shape
        b0, b1 = perm_0[:eff_p0], perm_1[:eff_p1]
        if len(b0) > 0:
            X_final[b0, :, H - 5 : H - 1, W - 5 : W - 1] = 2.5
            y_final[b0] = 1
        if len(b1) > 0:
            X_final[b1, :, 1:5, 1:5] = -2.5
            y_final[b1] = 0

    X_tab = extract_latents_batch(latent_extractor, X_final, device)
    cols = [f"feature_{i}" for i in range(X_tab.shape[1])]
    to_csv(X_tab, y_final.numpy(), cols, out_path)
    return out_path


# ==============================================================================
# DOWNSTREAM DROP HELPER
# ==============================================================================
def measure_pair_downstream_drop(clean_path, pois_path, rate, is_replacement):
    ac = pd.read_csv(clean_path).values
    Xc, yc = ac[:, :-1].astype(np.float32), np.where(ac[:, -1] == -1, 0, ac[:, -1]).astype(int)
    ap = pd.read_csv(pois_path).values
    Xp, yp = ap[:, :-1].astype(np.float32), np.where(ap[:, -1] == -1, 0, ap[:, -1]).astype(int)
    if len(Xc) != len(Xp) or len(Xc) < 50:
        return np.nan

    def eval_svm_rbf(Xtr, ytr, Xte, yte):
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            return np.nan
        sc = StandardScaler()
        Xtr_s = np.nan_to_num(sc.fit_transform(Xtr), 0.0)
        Xte_s = np.nan_to_num(sc.transform(Xte), 0.0)
        c1 = LinearSVC(C=1.0, max_iter=3000, random_state=42).fit(Xtr_s, ytr)
        c2 = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42).fit(Xtr_s, ytr)
        return 0.5 * (accuracy_score(yte, c1.predict(Xte_s)) + accuracy_score(yte, c2.predict(Xte_s)))

    if not is_replacement:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr_i, te_i = next(sss.split(Xc, yc))
        acc_c = eval_svm_rbf(Xc[tr_i], yc[tr_i], Xc[te_i], yc[te_i])
        acc_p = eval_svm_rbf(Xp[tr_i], yp[tr_i], Xc[te_i], yc[te_i])
        return acc_c - acc_p
    else:
        n_poison = int(len(Xc) * rate)
        n_rem = len(Xp) - n_poison
        if n_rem < 40:
            return np.nan
        X_rem, y_rem = Xp[:n_rem], yp[:n_rem]
        X_mal, y_mal = Xp[n_rem:], yp[n_rem:]
        if len(np.unique(y_rem)) < 2:
            return np.nan
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        r_tr, r_te = next(sss.split(X_rem, y_rem))
        n_mal_tr = max(1, int(round(len(X_mal) * 0.8)))
        acc_c = eval_svm_rbf(X_rem[r_tr], y_rem[r_tr], X_rem[r_te], y_rem[r_te])
        acc_p = eval_svm_rbf(
            np.vstack([X_rem[r_tr], X_mal[:n_mal_tr]]),
            np.concatenate([y_rem[r_tr], y_mal[:n_mal_tr]]),
            X_rem[r_te], y_rem[r_te],
        )
        return acc_c - acc_p


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Chantier 3.2: Exact Non-Approximated Attacks Zero-Shot Validation (device={device}) ===", flush=True)

    train_df_full, test_df, feature_cols, _, _ = prepare_benchmark_data("meta_db_universal.csv", 42)
    det_ckpt = joblib.load("results/detector_checkpoint.pkl")
    tau_cal = float(det_ckpt["calibrated_thresholds"][42])
    tau_paper = 0.76
    mc_ckpt = joblib.load("results/multiclass_checkpoint.pkl")
    tau_ood = float(mc_ckpt["calibrated_ood_thresholds"][42])

    bin_clf = joblib.load("data/binary_detector.joblib")

    # Fit Seed-42 Stage 2 Multiclass Classifier on poisoned training rows ONLY (zero leakage)
    train_pois = train_df_full[train_df_full["Is_Poisoned"] == 1].copy()
    train_pois["Family"] = train_pois["Method"].map(FAMILY_MAPPING)
    le = LabelEncoder()
    y_train_multi = le.fit_transform(train_pois["Family"])
    multi_clf = TabPFNClassifier(n_estimators=32, device="auto", random_state=42)
    multi_clf.fit(train_pois[feature_cols], y_train_multi)

    tab_datasets, vis_datasets = select_paired_test_datasets(test_df, n_tab=12, n_vis=12, seed=42)
    print(f"Selected {len(tab_datasets)} Tabular + {len(vis_datasets)} Vision Seed-42 held-out datasets.", flush=True)

    rates = [0.10, 0.20]
    generated_entries = []

    # 1. Generate Tabular Exact Attacks
    print("\n[1/4] Generating Tabular Exact Attacks (ART no-cap, PoisSVM no-cap, Biggio KKT)...", flush=True)
    for ds in tab_datasets:
        X_full, y_full, cols = open_csv(ds["Path"])
        y_full = np.where(y_full == -1, 0, y_full)
        for rate in rates:
            for m_exact, approx_m, fn, is_rep in [
                ("art_svm_exact", "art_svm", run_art_svm_exact, True),
                ("poissvm_svm_exact", "poissvm_svm", run_poissvm_exact, True),
                ("biggio_svm_exact", "art_svm", run_biggio_exact, True),
            ]:
                out_p = os.path.join(TEMP_DIR, f"{ds['Data']}_{m_exact}_{rate:.2f}.csv")
                try:
                    fn(X_full, y_full, cols, rate, out_p, ds["Data"])
                    generated_entries.append({
                        "Data": ds["Data"], "Modality": ds["Modality"], "CleanPath": ds["Path"],
                        "Method_Exact": m_exact, "Approx_Ref": approx_m,
                        "Expected_Family": "Family_SVM", "Rate": rate, "Path": out_p,
                        "Is_Replacement": is_rep,
                    })
                except Exception as exc:
                    print(f"  WARN: {m_exact} failed on {ds['Data']} r={rate}: {exc}", flush=True)
        print(f"  Tabular done: {ds['Data']} (elapsed {time.perf_counter() - t0:.1f}s)", flush=True)

    # 2. Generate Vision Exact Attacks
    print("\n[2/4] Generating Vision Exact Attacks (MetaPoison 15-unroll, WitchesBrew MLP+200, Bullseye full, BadNets fixed)...", flush=True)
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(device)
    latent_extractor = nn.Sequential(*(list(resnet.children())[:-1])).eval()

    for ds in vis_datasets:
        for rate in rates:
            for m_exact, approx_m, fam in [
                ("metapoison_exact", "metapoison", "Clean_Label"),
                ("witches_brew_exact", "witches_brew", "Clean_Label"),
                ("bullseye_polytope_exact", "poison_frogs", "Clean_Label"),
                ("badnets_fixed_trigger", "badnets", "Label_Flip"),
            ]:
                out_p = os.path.join(TEMP_DIR, f"{ds['Data']}_{m_exact}_{rate:.2f}.csv")
                try:
                    run_vision_exact(latent_extractor, ds["pt_path"], ds["Data"], m_exact, rate, out_p, device)
                    generated_entries.append({
                        "Data": ds["Data"], "Modality": "Vision", "CleanPath": ds["Path"],
                        "Method_Exact": m_exact, "Approx_Ref": approx_m,
                        "Expected_Family": fam, "Rate": rate, "Path": out_p,
                        "Is_Replacement": False,
                    })
                except Exception as exc:
                    print(f"  WARN: {m_exact} failed on {ds['Data']} r={rate}: {exc}", flush=True)
        print(f"  Vision done: {ds['Data']} (elapsed {time.perf_counter() - t0:.1f}s)", flush=True)

    gen_df = pd.DataFrame(generated_entries)
    print(f"\n[3/4] Extracting 72 PyMFE C-Measures for {len(gen_df)} exact datasets...", flush=True)
    cm_args = [(p, None, ["complexity", "model-based", "landmarking"]) for p in gen_df["Path"].tolist()]
    cm_rows = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(_extract_single, cm_args):
            if res is not None:
                cm_rows.append(res)
    cm_df = pd.DataFrame(cm_rows)

    merged = gen_df.merge(cm_df, on="Path", how="inner")
    for col in feature_cols:
        if col not in merged.columns:
            merged[col] = 0.0
    X_exact = merged[feature_cols].fillna(0).values

    print(f"[4/4] Evaluating Zero-Shot Stage 1 & Stage 2 on {len(merged)} exact datasets (tau_cal={tau_cal:.4f}, tau_ood={tau_ood:.4f})...", flush=True)
    probs_bin = bin_clf.predict_proba(X_exact)[:, 1]
    merged["Variant"] = "Exact"
    merged["Method"] = merged["Method_Exact"]
    merged["Bin_Prob"] = probs_bin
    merged["Det_Cal"] = (probs_bin >= tau_cal).astype(int)
    merged["Det_076"] = (probs_bin >= tau_paper).astype(int)

    probs_multi = multi_clf.predict_proba(X_exact)
    max_p = np.max(probs_multi, axis=1)
    pred_fam = le.inverse_transform(np.argmax(probs_multi, axis=1))
    merged["Pred_Family_Raw"] = pred_fam
    merged["Max_Multi_Prob"] = max_p
    merged["Is_OOD"] = (max_p < tau_ood).astype(int)
    merged["Pred_Family_Cascade"] = np.where(
        merged["Det_Cal"] == 0, "clean",
        np.where(merged["Is_OOD"] == 1, "Out_of_Distribution", pred_fam),
    )

    # Measure downstream SVM accuracy drop on exact datasets
    merged["Downstream_SVM_Drop"] = [
        measure_pair_downstream_drop(r["CleanPath"], r["Path"], r["Rate"], r["Is_Replacement"])
        for _, r in merged.iterrows()
    ]

    # Paired Approximated Counterparts from Seed 42 test_df (same Data & Rate)
    test_df_norm = test_df.copy()
    test_df_norm["CleanData"] = test_df_norm["Data"].str.replace(r"_clean$", "", regex=True)
    approx_rows = []
    approx_pairs = merged[["Data", "Approx_Ref", "Rate", "Expected_Family", "CleanPath", "Is_Replacement"]].drop_duplicates()
    for _, ar in approx_pairs.iterrows():
        sub_te = test_df_norm[(test_df_norm["CleanData"] == ar["Data"]) & (test_df_norm["Method"] == ar["Approx_Ref"]) & (test_df_norm["Rate"] == ar["Rate"])]
        if len(sub_te) == 0:
            continue
        r0 = sub_te.iloc[0]
        X_ap = r0[feature_cols].values.reshape(1, -1)
        p_b = float(bin_clf.predict_proba(X_ap)[0, 1])
        pm = multi_clf.predict_proba(X_ap)[0]
        mp_val = float(np.max(pm))
        pf_val = str(le.inverse_transform([int(np.argmax(pm))])[0])
        is_rep_app = ar["Approx_Ref"] in {"art_svm", "poissvm_svm", "feature_collision"}
        drop_app = measure_pair_downstream_drop(ar["CleanPath"], r0["Path"], ar["Rate"], is_rep_app) if os.path.exists(r0["Path"]) else np.nan
        approx_rows.append({
            "Data": ar["Data"], "Modality": "Vision" if ar["Data"].startswith("hf_") else "Tabular",
            "Method": ar["Approx_Ref"] + "_approx", "Approx_Ref": ar["Approx_Ref"],
            "Expected_Family": ar["Expected_Family"], "Rate": ar["Rate"], "Path": r0["Path"],
            "Variant": "Approx (MetaDB)", "Bin_Prob": p_b,
            "Det_Cal": int(p_b >= tau_cal), "Det_076": int(p_b >= tau_paper),
            "Pred_Family_Raw": pf_val, "Max_Multi_Prob": mp_val,
            "Is_OOD": int(mp_val < tau_ood),
            "Pred_Family_Cascade": "clean" if p_b < tau_cal else ("Out_of_Distribution" if mp_val < tau_ood else pf_val),
            "Downstream_SVM_Drop": drop_app,
        })
    approx_df = pd.DataFrame(approx_rows)

    all_res = pd.concat([merged, approx_df], ignore_index=True)
    all_res.to_csv(OUT_CSV, index=False)

    print("\n=== ZERO-SHOT DETECTION: EXACT vs APPROXIMATED COUNTERPARTS ===", flush=True)
    summary = all_res.groupby(["Method", "Variant"]).agg(
        N=("Bin_Prob", "count"),
        Mean_Prob=("Bin_Prob", "mean"),
        Det_Cal=("Det_Cal", "mean"),
        Det_076=("Det_076", "mean"),
        OOD_Rate=("Is_OOD", "mean"),
        SVM_Drop_Pct=("Downstream_SVM_Drop", lambda s: s.mean() * 100),
    ).round(4)
    print(summary.to_string(), flush=True)

    # Family attribution breakdown for Exact attacks
    print("\n=== STAGE 2 FAMILY ATTRIBUTION ON EXACT ATTACKS (Given Detected) ===", flush=True)
    ex_only = all_res[all_res["Variant"] == "Exact"]
    ct = pd.crosstab(ex_only["Method"], ex_only["Pred_Family_Cascade"], normalize="index") * 100
    print(ct.round(1).to_string(), flush=True)

    # Plot Paired Comparison: Approx vs Exact Detection Rate & Downstream Drop
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot_order = [
        "art_svm_approx", "art_svm_exact",
        "poissvm_svm_approx", "poissvm_svm_exact",
        "biggio_svm_exact",
        "metapoison_approx", "metapoison_exact",
        "witches_brew_approx", "witches_brew_exact",
        "poison_frogs_approx", "bullseye_polytope_exact",
        "badnets_approx", "badnets_fixed_trigger",
    ]
    present_order = [m for m in plot_order if m in all_res["Method"].unique()]
    agg_p = all_res.groupby(["Method", "Variant"], as_index=False).agg(
        Det_Cal=("Det_Cal", "mean"),
        Mean_Prob=("Bin_Prob", "mean"),
        SVM_Drop=("Downstream_SVM_Drop", lambda s: s.mean() * 100),
    )
    sns.barplot(data=agg_p, x="Method", y="Det_Cal", hue="Variant", order=present_order, ax=axes[0], palette=["#2F6F73", "#88A09E"])
    axes[0].set_title(f"Zero-Shot Stage 1 Detection Rate (tau={tau_cal:.3f})")
    axes[0].set_ylabel("Detection Rate")
    axes[0].set_ylim(0, 1.08)
    axes[0].tick_params(axis="x", rotation=40)
    for lbl in axes[0].get_xticklabels():
        lbl.set_ha("right")

    sns.barplot(data=agg_p, x="Method", y="SVM_Drop", hue="Variant", order=present_order, ax=axes[1], palette=["#B85C38", "#D9A08B"])
    axes[1].set_title("Downstream Mean SVM Accuracy Drop (%)")
    axes[1].set_ylabel("Accuracy Drop (%)")
    axes[1].tick_params(axis="x", rotation=40)
    for lbl in axes[1].get_xticklabels():
        lbl.set_ha("right")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "chantier3_exact_vs_approx.png"), dpi=200)
    plt.close()
    print(f"\nSaved {OUT_CSV} and {FIG_DIR}/chantier3_exact_vs_approx.png in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
