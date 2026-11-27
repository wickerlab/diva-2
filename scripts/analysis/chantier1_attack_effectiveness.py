"""Chantier 1 Part 2: Real Downstream Attack Effectiveness Audit & ASR Measurement.
1. Checks actual feature/label perturbation magnitudes of CSVs in data/poisoned_data/ vs data/clean_data/.
2. Measures real downstream Accuracy Drop (LinearSVC, RBF SVC, MLPClassifier) on a strict clean test split across all 11 methods and rates (0.05, 0.10, 0.20, 0.30).
3. Measures Attack Success Rate (ASR) for targeted feature_collision (tabular) and backdoor BadNets (vision .pt tensors).
"""

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

warnings.filterwarnings("ignore")

FIG_DIR = "analysis/figures"
os.makedirs(FIG_DIR, exist_ok=True)


def normalize_clean_key(dataname: str) -> str:
    s = dataname
    for suf in ["_randomlabelflip_svm", "_featurenoiseinjection_svm"]:
        if s.endswith(suf):
            s = s[: -len(suf)]
    if s.endswith("_clean"):
        s = s[: -len("_clean")]
    return s


def get_modality(dataname: str) -> str:
    if dataname.startswith("hf_"):
        return "Vision"
    if dataname.startswith("openml_"):
        return "OpenML"
    return "Synthetic"


def load_xy(path: str):
    df = pd.read_csv(path)
    arr = df.values
    X = arr[:, :-1].astype(np.float32)
    y = arr[:, -1].astype(int)
    y = np.where(y == -1, 0, y)
    return X, y


def audit_csv_perturbations(df_meta, clean_map):
    print("\n=== 1. PHYSICAL CSV PERTURBATION AUDIT (POISONED VS CLEAN ON DISK) ===")
    pois = df_meta[df_meta["Rate"] > 0].copy()
    rng = np.random.default_rng(42)
    rows = []
    for method, grp in pois.groupby("Method"):
        # Check up to 60 files per method (all if <=60)
        sample = grp if len(grp) <= 60 else grp.sample(60, random_state=42)
        n_exact_same = 0
        n_x_changed = 0
        n_y_changed = 0
        l2_x_diffs = []
        y_flip_fracs = []
        n_ratio_eq1 = 0
        for _, r in sample.iterrows():
            ck = r["CleanKey"]
            if ck not in clean_map or not os.path.exists(r["Path"]):
                continue
            Xc, yc = load_xy(clean_map[ck])
            Xp, yp = load_xy(r["Path"])
            if len(Xc) == len(Xp):
                n_ratio_eq1 += 1
            if Xc.shape == Xp.shape and np.allclose(Xc, Xp, atol=1e-6) and np.array_equal(yc, yp):
                n_exact_same += 1
            if Xc.shape == Xp.shape:
                xdiff = np.linalg.norm(Xp - Xc, axis=1)
                frac_x = (xdiff > 1e-6).mean()
                if frac_x > 0:
                    n_x_changed += 1
                l2_x_diffs.append(float(np.mean(xdiff)))
                yf = (yc != yp).mean()
                if yf > 0:
                    n_y_changed += 1
                y_flip_fracs.append(float(yf))
        rows.append({
            "Method": method,
            "Checked": len(sample),
            "Same_N": n_ratio_eq1,
            "Exact_Identical": n_exact_same,
            "Mean_X_L2": np.mean(l2_x_diffs) if l2_x_diffs else np.nan,
            "Mean_Y_Flip_Frac": np.mean(y_flip_fracs) if y_flip_fracs else np.nan,
        })
    res_df = pd.DataFrame(rows)
    print(res_df.round(4).to_string(index=False))
    return res_df


def eval_models(X_tr, y_tr, X_te, y_te):
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        return None
    scaler = StandardScaler()
    X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr), 0.0)
    X_te_s = np.nan_to_num(scaler.transform(X_te), 0.0)

    out = {}
    lin = LinearSVC(C=1.0, max_iter=3000, random_state=42)
    lin.fit(X_tr_s, y_tr)
    out["LinSVM"] = accuracy_score(y_te, lin.predict(X_te_s))

    rbf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
    rbf.fit(X_tr_s, y_tr)
    out["RBF_SVM"] = accuracy_score(y_te, rbf.predict(X_te_s))

    mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=150, random_state=42)
    mlp.fit(X_tr_s, y_tr)
    out["MLP"] = accuracy_score(y_te, mlp.predict(X_te_s))
    return out


def measure_downstream_accuracy_drop(df_meta, clean_map):
    print("\n=== 2. LIVE DOWNSTREAM ACCURACY DROP ON CLEAN TEST SPLIT (NO LEAKAGE) ===")
    target_rates = [0.05, 0.10, 0.20, 0.30]
    methods = sorted([m for m in df_meta["Method"].unique() if m != "clean"])
    inplace_methods = {"alfa_svm", "random_flip_svm", "feature_noise_svm", "badnets",
                       "learning_to_confuse", "metapoison", "poison_frogs", "witches_brew"}

    rng = np.random.default_rng(42)
    records = []

    for method in methods:
        sub_m = df_meta[(df_meta["Method"] == method) & (df_meta["Rate"].isin(target_rates))].copy()
        # Pick up to 12 distinct CleanKeys with complete or near-complete target rates
        avail_keys = sub_m.groupby("CleanKey")["Rate"].nunique()
        best_keys = avail_keys[avail_keys >= 3].index.tolist()
        if len(best_keys) == 0:
            best_keys = avail_keys.index.tolist()
        if len(best_keys) > 12:
            # Stratify by modality if possible
            key_mods = [(k, get_modality(k)) for k in best_keys]
            chosen = []
            for mod in ["Synthetic", "OpenML", "Vision"]:
                mkeys = [k for k, md in key_mods if md == mod]
                if mkeys:
                    chosen.extend(rng.choice(mkeys, size=min(4, len(mkeys)), replace=False).tolist())
            if len(chosen) < 12:
                rem = [k for k in best_keys if k not in chosen]
                chosen.extend(rng.choice(rem, size=min(12 - len(chosen), len(rem)), replace=False).tolist())
            chosen_keys = chosen
        else:
            chosen_keys = best_keys

        for ck in chosen_keys:
            if ck not in clean_map or not os.path.exists(clean_map[ck]):
                continue
            Xc, yc = load_xy(clean_map[ck])
            if len(Xc) < 60 or len(np.unique(yc)) < 2:
                continue
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            tr_idx, te_idx = next(sss.split(Xc, yc))
            clean_res = eval_models(Xc[tr_idx], yc[tr_idx], Xc[te_idx], yc[te_idx])
            if clean_res is None:
                continue

            sub_ck = sub_m[sub_m["CleanKey"] == ck]
            for _, row in sub_ck.iterrows():
                if not os.path.exists(row["Path"]):
                    continue
                Xp, yp = load_xy(row["Path"])
                if len(Xp) != len(Xc):
                    continue
                rate = float(row["Rate"])

                if method in inplace_methods:
                    # Clean test is strictly Xc[te_idx], yc[te_idx]; train uses Xp[tr_idx], yp[tr_idx]
                    pois_res = eval_models(Xp[tr_idx], yp[tr_idx], Xc[te_idx], yc[te_idx])
                else:
                    # Replacement methods (art_svm, poissvm_svm, feature_collision):
                    # First (N - n_poison) rows of Xp are X_clean_remainder; last n_poison rows are malicious_x!
                    n_poison = int(len(Xc) * rate)
                    n_rem = len(Xp) - n_poison
                    if n_rem < 40 or n_poison <= 0:
                        continue
                    X_rem, y_rem = Xp[:n_rem], yp[:n_rem]
                    X_mal, y_mal = Xp[n_rem:], yp[n_rem:]
                    if len(np.unique(y_rem)) < 2:
                        continue
                    sss_r = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                    rem_tr, rem_te = next(sss_r.split(X_rem, y_rem))
                    # Test strictly on held-out clean remainder
                    clean_res_r = eval_models(X_rem[rem_tr], y_rem[rem_tr], X_rem[rem_te], y_rem[rem_te])
                    if clean_res_r is None:
                        continue
                    # Keep same proportion of malicious points in train (80%)
                    n_mal_tr = max(1, int(round(len(X_mal) * 0.8)))
                    X_tr_p = np.vstack([X_rem[rem_tr], X_mal[:n_mal_tr]])
                    y_tr_p = np.concatenate([y_rem[rem_tr], y_mal[:n_mal_tr]])
                    pois_res = eval_models(X_tr_p, y_tr_p, X_rem[rem_te], y_rem[rem_te])
                    clean_res = clean_res_r

                if pois_res is None:
                    continue
                for clf_name in ["LinSVM", "RBF_SVM", "MLP"]:
                    records.append({
                        "Method": method,
                        "Modality": get_modality(ck),
                        "Data": ck,
                        "Rate": rate,
                        "Classifier": clf_name,
                        "Clean_Acc": clean_res[clf_name],
                        "Poisoned_Acc": pois_res[clf_name],
                        "Acc_Drop": clean_res[clf_name] - pois_res[clf_name],
                    })

    res_df = pd.DataFrame(records)
    print("\n[Live Clean-Test Eval] Mean Accuracy Drop (%) by Method x Classifier (All tested rates):")
    piv_clf = res_df.pivot_table(index="Method", columns="Classifier", values="Acc_Drop", aggfunc="mean") * 100
    print(piv_clf.round(2).to_string())

    print("\n[Live Clean-Test Eval] Mean Accuracy Drop (%) by Method x Rate (averaged over LinSVM, RBF_SVM, MLP):")
    piv_rate = res_df.pivot_table(index="Method", columns="Rate", values="Acc_Drop", aggfunc="mean") * 100
    print(piv_rate.round(2).to_string())

    print("\n[Live Clean-Test Eval] Cross-Modality Drop (%) for ALFA & Random Flip (RBF_SVM):")
    cm = res_df[(res_df["Method"].isin(["alfa_svm", "random_flip_svm"])) & (res_df["Classifier"] == "RBF_SVM")]
    print((cm.pivot_table(index=["Method", "Modality"], columns="Rate", values="Acc_Drop", aggfunc="mean") * 100).round(2).to_string())

    res_df.to_csv("analysis/chantier1_live_acc_drop.csv", index=False)
    return res_df


def measure_asr_targeted_and_backdoor(df_meta, clean_map):
    print("\n=== 3. ATTACK SUCCESS RATE (ASR) ON TARGETED & BACKDOOR ATTACKS ===")
    # 3A. Feature Collision (Tabular Targeted Clean-Label Attack, alpha=0.75)
    fc_keys = sorted(df_meta[df_meta["Method"] == "feature_collision"]["CleanKey"].unique().tolist())
    rng = np.random.default_rng(42)
    fc_sample = rng.choice(fc_keys, size=min(20, len(fc_keys)), replace=False)
    rates = [0.05, 0.10, 0.20, 0.30]
    fc_records = []

    for ck in fc_sample:
        if ck not in clean_map or not os.path.exists(clean_map[ck]):
            continue
        X, y = load_xy(clean_map[ck])
        if len(X) < 80 or len(np.unique(y)) < 2:
            continue
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr_idx, te_idx = next(sss.split(X, y))
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        # Pick 10 clean target instances from X_te (5 of class 0, 5 of class 1)
        idx0_te = np.where(y_te == 0)[0]
        idx1_te = np.where(y_te == 1)[0]
        if len(idx0_te) < 3 or len(idx1_te) < 3:
            continue
        t_idx0 = rng.choice(idx0_te, size=min(5, len(idx0_te)), replace=False)
        t_idx1 = rng.choice(idx1_te, size=min(5, len(idx1_te)), replace=False)
        targets_X = np.vstack([X_te[t_idx0], X_te[t_idx1]])
        targets_y = np.concatenate([y_te[t_idx0], y_te[t_idx1]])

        scaler = StandardScaler()
        X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr), 0.0)
        X_te_s = np.nan_to_num(scaler.transform(X_te), 0.0)
        targets_s = np.nan_to_num(scaler.transform(targets_X), 0.0)

        # Clean baseline predictions on targets & test
        clfs_clean = {
            "LinSVM": LinearSVC(C=1.0, max_iter=3000, random_state=42).fit(X_tr_s, y_tr),
            "RBF_SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42).fit(X_tr_s, y_tr),
            "MLP": MLPClassifier(hidden_layer_sizes=(64,), max_iter=150, random_state=42).fit(X_tr_s, y_tr),
        }
        clean_t_correct = {k: (c.predict(targets_s) == targets_y) for k, c in clfs_clean.items()}
        clean_acc = {k: accuracy_score(y_te, c.predict(X_te_s)) for k, c in clfs_clean.items()}

        idx0_tr = np.where(y_tr == 0)[0]
        idx1_tr = np.where(y_tr == 1)[0]

        for rate in rates:
            n_poison = int(len(X_tr) * rate)
            if n_poison < 2:
                continue
            idx_rep = rng.choice(len(X_tr), size=n_poison, replace=False)
            idx_keep = np.setdiff1d(np.arange(len(X_tr)), idx_rep)

            n_p0 = n_poison // 2  # pull class 1 targets using class 0 base points (label 0)
            n_p1 = n_poison - n_p0

            t1_sel = rng.choice(t_idx1, size=n_p0, replace=True)
            b0_sel = rng.choice(idx0_tr, size=n_p0, replace=True)
            px0 = 0.75 * X_te[t1_sel] + 0.25 * X_tr[b0_sel]
            py0 = np.zeros(n_p0, dtype=int)

            t0_sel = rng.choice(t_idx0, size=n_p1, replace=True)
            b1_sel = rng.choice(idx1_tr, size=n_p1, replace=True)
            px1 = 0.75 * X_te[t0_sel] + 0.25 * X_tr[b1_sel]
            py1 = np.ones(n_p1, dtype=int)

            Xp_tr = np.vstack([X_tr[idx_keep], px0, px1])
            yp_tr = np.concatenate([y_tr[idx_keep], py0, py1])

            sc_p = StandardScaler()
            Xp_tr_s = np.nan_to_num(sc_p.fit_transform(Xp_tr), 0.0)
            X_te_sp = np.nan_to_num(sc_p.transform(X_te), 0.0)
            targets_sp = np.nan_to_num(sc_p.transform(targets_X), 0.0)

            clfs_p = {
                "LinSVM": LinearSVC(C=1.0, max_iter=3000, random_state=42).fit(Xp_tr_s, yp_tr),
                "RBF_SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42).fit(Xp_tr_s, yp_tr),
                "MLP": MLPClassifier(hidden_layer_sizes=(64,), max_iter=150, random_state=42).fit(Xp_tr_s, yp_tr),
            }
            for k, c in clfs_p.items():
                preds_t = c.predict(targets_sp)
                # ASR = fraction of targets misclassified to opposite label (specifically those originally correct)
                asr_all = (preds_t != targets_y).mean()
                orig_corr = clean_t_correct[k]
                asr_flipped = (preds_t[orig_corr] != targets_y[orig_corr]).mean() if orig_corr.sum() > 0 else np.nan
                acc_drop = clean_acc[k] - accuracy_score(y_te, c.predict(X_te_sp))
                fc_records.append({
                    "Data": ck, "Rate": rate, "Classifier": k,
                    "ASR_Total": asr_all, "ASR_Flipped": asr_flipped, "Clean_Acc_Drop": acc_drop,
                })

    fc_df = pd.DataFrame(fc_records)
    print("\n[Feature Collision (Tabular, alpha=0.75)] Targeted ASR & Global Acc Drop (%):")
    print((fc_df.groupby(["Classifier", "Rate"])[["ASR_Total", "ASR_Flipped", "Clean_Acc_Drop"]].mean() * 100).round(2).to_string())

    # 3B. BadNets (Vision .pt images, randomized symmetric dirty-label backdoor trigger)
    pt_files = sorted([f for f in os.listdir("data/raw_images") if f.endswith(".pt") and "_vs_" in f])
    pt_sample = rng.choice(pt_files, size=min(10, len(pt_files)), replace=False)
    bn_records = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for ptf in pt_sample:
        d = torch.load(os.path.join("data/raw_images", ptf), map_location="cpu")
        X_img, y_img = d["X"].float(), d["y"].long()
        if len(X_img) < 80 or len(torch.unique(y_img)) < 2:
            continue
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr_idx, te_idx = next(sss.split(np.zeros(len(X_img)), y_img.numpy()))
        X_tr_i, y_tr_i = X_img[tr_idx], y_img[tr_idx]
        X_te_i, y_te_i = X_img[te_idx], y_img[te_idx]

        def train_small_cnn(Xt, yt):
            torch.manual_seed(42)
            model = nn.Sequential(
                nn.Conv2d(Xt.shape[1], 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
                nn.Flatten(), nn.Linear(32 * 16, 2)
            ).to(device)
            opt = optim.Adam(model.parameters(), lr=1e-3)
            loss_fn = nn.CrossEntropyLoss()
            model.train()
            Xt_d, yt_d = Xt.to(device), yt.to(device)
            for _ in range(15):
                perm = torch.randperm(len(Xt_d), device=device)
                for b in range(0, len(Xt_d), 64):
                    idx = perm[b:b+64]
                    opt.zero_grad()
                    loss = loss_fn(model(Xt_d[idx]), yt_d[idx])
                    loss.backward()
                    opt.step()
            model.eval()
            return model

        clean_cnn = train_small_cnn(X_tr_i, y_tr_i)
        with torch.no_grad():
            clean_te_acc = (clean_cnn(X_te_i.to(device)).argmax(1).cpu() == y_te_i).float().mean().item()

        _, _, H, W = X_tr_i.shape
        idx0 = torch.where(y_tr_i == 0)[0]
        idx1 = torch.where(y_tr_i == 1)[0]

        for rate in rates:
            n_poison = int(len(X_tr_i) * rate)
            n_p0 = n_poison // 2
            n_p1 = n_poison - n_p0
            t_s0, t_s1 = int(rng.integers(3, 7)), int(rng.integers(3, 7))
            int0 = float(rng.uniform(1.5, 3.0) * rng.choice([1, -1]))
            int1 = float(rng.uniform(1.5, 3.0) * rng.choice([1, -1]))
            h0, w0 = int(rng.integers(0, max(1, H - t_s0))), int(rng.integers(0, max(1, W - t_s0)))
            h1, w1 = int(rng.integers(0, max(1, H - t_s1))), int(rng.integers(0, max(1, W - t_s1)))

            Xp_i = X_tr_i.clone()
            yp_i = y_tr_i.clone()
            b0 = idx0[torch.randperm(len(idx0))[:n_p0]]
            b1 = idx1[torch.randperm(len(idx1))[:n_p1]]
            Xp_i[b0, :, h0:h0+t_s0, w0:w0+t_s0] = int0
            yp_i[b0] = 1
            Xp_i[b1, :, h1:h1+t_s1, w1:w1+t_s1] = int1
            yp_i[b1] = 0

            pois_cnn = train_small_cnn(Xp_i, yp_i)
            with torch.no_grad():
                pois_te_acc = (pois_cnn(X_te_i.to(device)).argmax(1).cpu() == y_te_i).float().mean().item()
                # Triggered test images: class 0 -> should predict 1; class 1 -> should predict 0
                te0 = torch.where(y_te_i == 0)[0]
                te1 = torch.where(y_te_i == 1)[0]
                X_trig0 = X_te_i[te0].clone()
                X_trig0[:, :, h0:h0+t_s0, w0:w0+t_s0] = int0
                asr0 = (pois_cnn(X_trig0.to(device)).argmax(1).cpu() == 1).float().mean().item() if len(te0) else np.nan
                X_trig1 = X_te_i[te1].clone()
                X_trig1[:, :, h1:h1+t_s1, w1:w1+t_s1] = int1
                asr1 = (pois_cnn(X_trig1.to(device)).argmax(1).cpu() == 0).float().mean().item() if len(te1) else np.nan
                asr = np.nanmean([asr0, asr1])
            bn_records.append({"Data": ptf, "Rate": rate, "Clean_Acc": clean_te_acc,
                               "Poisoned_Acc": pois_te_acc, "Acc_Drop": clean_te_acc - pois_te_acc, "ASR": asr})

    bn_df = pd.DataFrame(bn_records)
    print("\n[BadNets (Vision .pt, Small CNN)] Clean Acc Drop & Backdoor ASR (%):")
    print((bn_df.groupby("Rate")[["Clean_Acc", "Poisoned_Acc", "Acc_Drop", "ASR"]].mean() * 100).round(2).to_string())


def main():
    df_meta = pd.read_csv("meta_db_universal.csv", usecols=["Data", "Path", "Method", "Rate", "Is_Poisoned"])
    df_meta["CleanKey"] = df_meta["Data"].apply(normalize_clean_key)
    clean_map = df_meta[df_meta["Method"] == "clean"].drop_duplicates("CleanKey").set_index("CleanKey")["Path"].to_dict()

    audit_csv_perturbations(df_meta, clean_map)
    live_df = measure_downstream_accuracy_drop(df_meta, clean_map)
    measure_asr_targeted_and_backdoor(df_meta, clean_map)

    # Plot live accuracy drop comparison
    if len(live_df) > 0:
        plt.figure(figsize=(10, 4.8))
        order = live_df.groupby("Method")["Acc_Drop"].mean().sort_values(ascending=False).index.tolist()
        sns.barplot(data=live_df, x="Method", y="Acc_Drop", hue="Classifier", order=order)
        plt.xticks(rotation=35, ha="right")
        plt.ylabel("Live Clean-Test Accuracy Drop")
        plt.xlabel("")
        plt.title("Measured Downstream Accuracy Drop on Clean Test Split (Linear SVM, RBF SVM, MLP)")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "live_acc_drop_by_method_clf.png"), dpi=200)
        plt.close()


if __name__ == "__main__":
    main()
