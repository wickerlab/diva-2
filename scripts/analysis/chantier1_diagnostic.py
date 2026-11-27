"""Chantier 1 Diagnostic Script:
1. Breakdown of 5% rate drop across methods, families, and modalities (10 seeds).
2. Zero-Day / OOD failure analysis (binary LOAO/LOFO + multiclass cascade).
3. Paired C-Measures delta profiling & 2D PCA / t-SNE visualizations.
4. Full audit of data/acc_drop_cache.json by method, rate, and modality.
"""

import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

FIG_DIR = "analysis/figures"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs("analysis", exist_ok=True)

FAMILY_MAPPING = {
    "art_svm": "Family_SVM",
    "poissvm_svm": "Family_SVM",
    "badnets": "Clean_Label",
    "learning_to_confuse": "Clean_Label",
    "metapoison": "Clean_Label",
    "poison_frogs": "Clean_Label",
    "witches_brew": "Clean_Label",
    "feature_collision": "Clean_Label",
    "alfa_svm": "Label_Flip",
    "random_flip_svm": "Label_Flip",
    "clean": "clean",
    "feature_noise_svm": "clean",
}

DISPLAY_NAMES = {
    "alfa_svm": "ALFA SVM",
    "art_svm": "ART SVM",
    "badnets": "BadNets",
    "clean": "Clean",
    "feature_collision": "Feature Collision",
    "feature_noise_svm": "Feature Noise",
    "learning_to_confuse": "Learning to Confuse",
    "metapoison": "MetaPoison",
    "poison_frogs": "Poison Frogs",
    "poissvm_svm": "PoisSVM",
    "random_flip_svm": "Random Flip SVM",
    "witches_brew": "Witches' Brew",
}


def extract_base_dataset_name(dataname: str) -> str:
    s = str(dataname)
    for suf in ("_randomlabelflip_svm", "_featurenoiseinjection_svm", "_clean"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    if "_vs_" in s:
        return s.split("_vs_")[0].rsplit("_", 1)[0]
    return s


def get_modality(dataname: str) -> str:
    if dataname.startswith("hf_"):
        return "Vision"
    if dataname.startswith("openml_"):
        return "OpenML"
    return "Synthetic"


def analyze_rate_breakdown(det_ckpt):
    print("\n=== 1. BREAKDOWN BY RATE (10 SEEDS) ===")
    all_preds = det_ckpt["all_test_preds"]
    none_runs = [df[df["Holdout"] == "None"].copy() for df in all_preds if (df["Holdout"] == "None").any()]
    for df in none_runs:
        df["Family"] = df["Method"].map(FAMILY_MAPPING)
        df["Modality"] = df["Data"].apply(get_modality)

    rates = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    # Overall poisoned accuracy per rate (10 seeds)
    print("\n[All-Train Model] Poisoned Detection Accuracy by Rate (mean +/- std over 10 seeds):")
    for r in rates:
        accs = []
        for df in none_runs:
            sub = df[df["Rate"] == r]
            accs.append(accuracy_score(sub["Is_Poisoned"], sub["Prediction"]))
        print(f"  Rate {r:.2f}: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")

    # Clean retention (Rate == 0.00)
    clean_accs = []
    for df in none_runs:
        sub = df[df["Method"] == "clean"]
        clean_accs.append(accuracy_score(sub["Is_Poisoned"], sub["Prediction"]))
    print(f"  Clean (incl. feature_noise_svm): {np.mean(clean_accs):.4f} +/- {np.std(clean_accs):.4f}")

    # Method x Rate table (All-Train)
    methods = sorted([m for m in none_runs[0]["Method"].unique() if m != "clean"])
    rows = []
    for m in methods:
        row = {"Method": m, "Family": FAMILY_MAPPING[m]}
        for r in rates:
            accs = []
            for df in none_runs:
                sub = df[(df["Method"] == m) & (df["Rate"] == r)]
                if len(sub) > 0:
                    accs.append(accuracy_score(sub["Is_Poisoned"], sub["Prediction"]))
            row[f"{int(r*100)}%"] = f"{np.mean(accs):.3f}±{np.std(accs):.3f}" if accs else "N/A"
            row[f"num_{int(r*100)}"] = float(np.mean(accs)) if accs else np.nan
        rows.append(row)
    df_m_rate = pd.DataFrame(rows).sort_values("num_5")
    print("\n[All-Train Model] Method x Rate Accuracy (sorted by 5% accuracy):")
    print(df_m_rate[["Method", "Family", "5%", "10%", "15%", "20%", "25%", "30%"]].to_string(index=False))

    # Family x Rate table (All-Train)
    print("\n[All-Train Model] Family x Rate Accuracy:")
    for fam in ["Label_Flip", "Family_SVM", "Clean_Label"]:
        vals = []
        for r in rates:
            accs = [
                accuracy_score(df[(df["Family"] == fam) & (df["Rate"] == r)]["Is_Poisoned"],
                               df[(df["Family"] == fam) & (df["Rate"] == r)]["Prediction"])
                for df in none_runs
            ]
            vals.append(f"{int(r*100)}%: {np.mean(accs):.3f}±{np.std(accs):.3f}")
        print(f"  {fam:12s} | " + " | ".join(vals))

    # Modality x Rate for ALFA & Random Flip (the cross-modality attacks)
    print("\n[All-Train Model] Cross-Modality Attacks at 5% vs 30%:")
    for m in ["alfa_svm", "random_flip_svm"]:
        for mod in ["Synthetic", "OpenML", "Vision"]:
            accs_5, accs_30 = [], []
            for df in none_runs:
                s5 = df[(df["Method"] == m) & (df["Modality"] == mod) & (df["Rate"] == 0.05)]
                s30 = df[(df["Method"] == m) & (df["Modality"] == mod) & (df["Rate"] == 0.30)]
                if len(s5): accs_5.append(accuracy_score(s5["Is_Poisoned"], s5["Prediction"]))
                if len(s30): accs_30.append(accuracy_score(s30["Is_Poisoned"], s30["Prediction"]))
            print(f"  {m:16s} | {mod:9s} | 5%: {np.mean(accs_5):.3f}±{np.std(accs_5):.3f} | 30%: {np.mean(accs_30):.3f}±{np.std(accs_30):.3f}")

    # LOAO (when Method itself is held out!) by Rate
    print("\n[LOAO Target-Centric] Unseen Attack Detection Accuracy by Rate (10 seeds):")
    loao_rows = []
    for m in methods:
        m_runs = [df[df["Holdout"] == m].copy() for df in all_preds if (df["Holdout"] == m).any()]
        row = {"Method": m}
        for r in rates:
            accs = []
            for df in m_runs:
                sub = df[(df["Method"] == m) & (df["Rate"] == r)]
                if len(sub) > 0:
                    accs.append(accuracy_score(sub["Is_Poisoned"], sub["Prediction"]))
            row[f"{int(r*100)}%"] = f"{np.mean(accs):.3f}±{np.std(accs):.3f}" if accs else "N/A"
            row[f"num_{int(r*100)}"] = float(np.mean(accs)) if accs else np.nan
        all_accs = [accuracy_score(df[df["Method"] == m]["Is_Poisoned"], df[df["Method"] == m]["Prediction"]) for df in m_runs]
        row["Overall"] = f"{np.mean(all_accs):.3f}±{np.std(all_accs):.3f}"
        loao_rows.append(row)
    df_loao_rate = pd.DataFrame(loao_rows).sort_values("num_5")
    print(df_loao_rate[["Method", "Overall", "5%", "10%", "15%", "20%", "25%", "30%"]].to_string(index=False))

    # Plot 5% vs 20% vs 30% comparison
    fig, ax = plt.subplots(figsize=(9, 4.5))
    plot_df = df_m_rate.melt(id_vars=["Method", "Family"], value_vars=["num_5", "num_10", "num_20", "num_30"],
                             var_name="Rate", value_name="Accuracy")
    plot_df["Rate"] = plot_df["Rate"].str.replace("num_", "") + "%"
    plot_df["Method_Disp"] = plot_df["Method"].map(DISPLAY_NAMES)
    sns.barplot(data=plot_df, x="Method_Disp", y="Accuracy", hue="Rate", ax=ax, palette="viridis")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Binary Detection Accuracy (10-Seed Mean)")
    ax.set_xlabel("")
    ax.set_title("All-Train Binary Detection Accuracy across Poisoning Rates (5% to 30%)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "rate_breakdown_by_method.png"), dpi=200)
    plt.close()

    return df_m_rate, df_loao_rate


def analyze_zeroday_and_lofo(det_ckpt, multi_ckpt):
    print("\n=== 2. ZERO-DAY & LOFO FAILURE ANALYSIS ===")
    # 2A. Binary LOFO results
    print("\n[Binary LOFO] Holdout Entire Macro-Family (10-Seed Mean +/- Std):")
    lofo = det_ckpt["lofo_results"]
    for m, vals in sorted(lofo.items(), key=lambda kv: np.mean(kv[1])):
        print(f"  {m:22s} ({FAMILY_MAPPING[m]:12s}): {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    # 2B. Binary LOAO global vs target
    print("\n[Binary LOAO] Target-Centric & Clean Retention (10-Seed Mean +/- Std):")
    for m in sorted(det_ckpt["loao_results"].keys()):
        if m == "None":
            continue
        tgt = det_ckpt["loao_results"][m][m]
        cln = det_ckpt["loao_results"][m]["clean"]
        print(f"  Holdout {m:20s} -> Target Acc: {np.mean(tgt):.4f}±{np.std(tgt):.4f} | Clean Acc: {np.mean(cln):.4f}±{np.std(cln):.4f}")

    # 2C. Multiclass Cascade All-Data breakdown (Seed 42 test set)
    df = pd.read_csv("meta_db_universal.csv")
    df["BaseGroup"] = df["Data"].apply(extract_base_dataset_name)
    df.loc[df["Method"] == "feature_noise_svm", "Is_Poisoned"] = 0
    df.loc[df["Method"] == "feature_noise_svm", "Method"] = "clean"
    drop_cols = ["Data", "Path", "Method", "Rate", "Is_Poisoned", "error", "BaseGroup"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    df[feature_cols] = df[feature_cols].fillna(0)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df[feature_cols], df["Is_Poisoned"], df["BaseGroup"]))
    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()
    test_df["Family"] = test_df["Method"].map(FAMILY_MAPPING)
    test_df["Modality"] = test_df["Data"].apply(get_modality)

    bin_probs = multi_ckpt["bin_probs_all"]
    bin_preds = multi_ckpt["bin_preds_all"]
    multi_probs = multi_ckpt["multi_probs_all"]
    multi_preds = multi_ckpt["multi_preds_all"]
    max_probs = np.max(multi_probs, axis=1)

    tau_bin = 0.76
    tau_ood = 0.60
    pipe_preds = []
    for bp, mp, mprob in zip(bin_probs >= tau_bin, multi_preds, max_probs):
        if not bp:
            pipe_preds.append("clean")
        elif mprob < tau_ood:
            pipe_preds.append("Out_of_Distribution")
        else:
            pipe_preds.append(mp)
    test_df["Pipe_Pred"] = pipe_preds
    test_df["Bin_Prob"] = bin_probs
    test_df["Multi_Max_Prob"] = max_probs
    test_df["Stage2_Argmax"] = multi_preds

    print("\n[Multiclass Cascade All-Data (Seed 42)] Prediction Breakdown per True Method:")
    ct = pd.crosstab(test_df["Method"], test_df["Pipe_Pred"], normalize="index")
    print((ct * 100).round(1).to_string())

    print("\n[Multiclass Cascade All-Data] Stage 1 Mean Prob & Stage 2 Argmax (Ignoring Stage 1 Gate) per Method:")
    for m, grp in test_df.groupby("Method"):
        s1_pass = (grp["Bin_Prob"] >= tau_bin).mean()
        s2_argmax_ct = grp["Stage2_Argmax"].value_counts(normalize=True).to_dict()
        s2_str = ", ".join(f"{k}:{v*100:.1f}%" for k, v in s2_argmax_ct.items())
        print(f"  {m:22s} (n={len(grp):3d}) | S1>=0.76: {s1_pass*100:5.1f}% (mean p={grp['Bin_Prob'].mean():.3f}) | S2 argmax: {s2_str}")

    print("\n[Multiclass Zero-Day Holdout (from multiclass_checkpoint.pkl)]:")
    ood_df = pd.DataFrame(multi_ckpt["ood_results"])
    print(ood_df.to_string(index=False))

    # Re-evaluate Stage 2 Zero-Day destination for alfa_svm and feature_collision directly using TabPFN?
    # First check raw MetaDB modality/feature overlap to explain why feature_collision gets 0.00% intra-family!
    print("\n[Modality composition of Clean_Label family]:")
    cl_train = train_df[train_df["Method"].map(FAMILY_MAPPING) == "Clean_Label"].copy()
    cl_train["Modality"] = cl_train["Data"].apply(get_modality)
    print(pd.crosstab(cl_train["Method"], cl_train["Modality"]))

    return df, feature_cols


def normalize_clean_key(dataname: str) -> str:
    s = dataname
    for suf in ["_randomlabelflip_svm", "_featurenoiseinjection_svm"]:
        if s.endswith(suf):
            s = s[: -len(suf)]
    if s.endswith("_clean"):
        s = s[: -len("_clean")]
    return s


def analyze_cmeasures_and_visualize(df, feature_cols):
    print("\n=== 3. C-MEASURES DIFFERENTIAL PROFILING & 2D VISUALIZATION ===")
    df_raw = pd.read_csv("meta_db_universal.csv")
    df_raw[feature_cols] = df_raw[feature_cols].fillna(0)
    df_raw["CleanKey"] = df_raw["Data"].apply(normalize_clean_key)
    clean_orig = df_raw[df_raw["Method"] == "clean"].drop_duplicates("CleanKey").set_index("CleanKey")[feature_cols]

    # Paired standardized deltas: (X_poisoned - X_clean) / std(X_clean)
    clean_stds = clean_orig.std().replace(0, 1.0)
    delta_rows = []
    for method, grp in df_raw[df_raw["Method"] != "clean"].groupby("Method"):
        common = grp[grp["CleanKey"].isin(clean_orig.index)]
        if len(common) == 0:
            continue
        diffs = (common[feature_cols].values - clean_orig.loc[common["CleanKey"]].values) / clean_stds.values
        diffs = np.nan_to_num(diffs, 0.0)
        mean_abs_shift = np.abs(diffs).mean(axis=0)
        mean_signed_shift = diffs.mean(axis=0)
        overall_l2 = np.linalg.norm(diffs, axis=1).mean()
        overall_l2_5 = np.linalg.norm(diffs[common["Rate"].values == 0.05], axis=1).mean() if (common["Rate"] == 0.05).any() else np.nan
        overall_l2_30 = np.linalg.norm(diffs[common["Rate"].values == 0.30], axis=1).mean() if (common["Rate"] == 0.30).any() else np.nan

        top_idx = np.argsort(mean_abs_shift)[::-1][:5]
        top_feats = ", ".join(f"{feature_cols[i]}({mean_signed_shift[i]:+.2f})" for i in top_idx)
        print(f"  {method:20s} | n={len(common):3d} | Mean L2 shift: {overall_l2:5.2f} (5%: {overall_l2_5:5.2f}, 30%: {overall_l2_30:5.2f}) | Top shifts: {top_feats}")
        delta_rows.append(pd.Series(mean_signed_shift, index=feature_cols, name=DISPLAY_NAMES.get(method, method)))

    delta_df = pd.DataFrame(delta_rows)
    # Select top 22 most variable features across attacks for heatmap
    top20_cols = delta_df.abs().max(axis=0).sort_values(ascending=False).head(22).index.tolist()
    plt.figure(figsize=(13, 6))
    sns.heatmap(delta_df[top20_cols], cmap="coolwarm", center=0, vmin=-1.5, vmax=1.5, annot=False, linewidths=0.4)
    plt.title("Standardized C-Measure Shifts (Poisoned - Clean) / SD(Clean): Top 22 Features across All Methods")
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "cmeasures_delta_heatmap.png"), dpi=200)
    plt.close()

    # PCA & t-SNE on standardized 72 C-Measures
    X_scaled = StandardScaler().fit_transform(df_raw[feature_cols].values)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(f"\nPCA explained variance ratio (2D): {pca.explained_variance_ratio_.sum():.4f} ({pca.explained_variance_ratio_})")

    tsne = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto")
    X_tsne = tsne.fit_transform(X_scaled)

    vis_df = df_raw[["Data", "Method", "Rate", "Is_Poisoned"]].copy()
    vis_df["Modality"] = vis_df["Data"].apply(get_modality)
    vis_df["Family"] = vis_df["Method"].map(FAMILY_MAPPING)
    vis_df["Method_Disp"] = vis_df["Method"].map(DISPLAY_NAMES)
    vis_df["PCA1"], vis_df["PCA2"] = X_pca[:, 0], X_pca[:, 1]
    vis_df["tSNE1"], vis_df["tSNE2"] = X_tsne[:, 0], X_tsne[:, 1]

    # Plot 1: Modality & Family side-by-side (t-SNE)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.scatterplot(data=vis_df, x="tSNE1", y="tSNE2", hue="Modality", s=10, alpha=0.55, ax=axes[0])
    axes[0].set_title("t-SNE of 72 C-Measures colored by Modality")
    sns.scatterplot(data=vis_df, x="tSNE1", y="tSNE2", hue="Family", s=10, alpha=0.55, ax=axes[1])
    axes[1].set_title("t-SNE of 72 C-Measures colored by Macro-Family")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "tsne_modality_and_family.png"), dpi=200)
    plt.close()

    # Plot 2: PCA of 72 C-Measures by Modality & Family
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.scatterplot(data=vis_df, x="PCA1", y="PCA2", hue="Modality", s=10, alpha=0.55, ax=axes[0])
    axes[0].set_title("PCA of 72 C-Measures colored by Modality")
    sns.scatterplot(data=vis_df, x="PCA1", y="PCA2", hue="Family", s=10, alpha=0.55, ax=axes[1])
    axes[1].set_title("PCA of 72 C-Measures colored by Macro-Family")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "pca_modality_and_family.png"), dpi=200)
    plt.close()

    # Plot 3: PCA of Paired Delta Vectors (Poisoned - Clean)
    delta_vecs = []
    delta_meta = []
    for _, r in df_raw[df_raw["Method"] != "clean"].iterrows():
        ck = r["CleanKey"]
        if ck in clean_orig.index:
            d = (r[feature_cols].values.astype(float) - clean_orig.loc[ck].values.astype(float)) / clean_stds.values
            delta_vecs.append(d)
            delta_meta.append({"Method": DISPLAY_NAMES.get(r["Method"], r["Method"]),
                               "Family": FAMILY_MAPPING[r["Method"]],
                               "Modality": get_modality(r["Data"]),
                               "Rate": r["Rate"]})
    delta_vecs = np.nan_to_num(np.vstack(delta_vecs), 0.0)
    pca_d = PCA(n_components=2, random_state=42)
    X_delta_pca = pca_d.fit_transform(delta_vecs)
    dmeta_df = pd.DataFrame(delta_meta)
    dmeta_df["dPCA1"], dmeta_df["dPCA2"] = X_delta_pca[:, 0], X_delta_pca[:, 1]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.scatterplot(data=dmeta_df, x="dPCA1", y="dPCA2", hue="Family", s=12, alpha=0.55, ax=axes[0])
    axes[0].set_title("PCA of Paired Shift Vectors (Poisoned - Clean) by Family")
    axes[0].set_xlim(-15, 25); axes[0].set_ylim(-15, 20)
    sns.scatterplot(data=dmeta_df, x="dPCA1", y="dPCA2", hue="Method", s=12, alpha=0.55, ax=axes[1])
    axes[1].set_title("PCA of Paired Shift Vectors (Poisoned - Clean) by Method")
    axes[1].set_xlim(-15, 25); axes[1].set_ylim(-15, 20)
    axes[1].legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "pca_paired_deltas.png"), dpi=200)
    plt.close()


def audit_acc_drop_cache():
    print("\n=== 4. AUDIT OF data/acc_drop_cache.json ===")
    with open("data/acc_drop_cache.json") as f:
        acc = json.load(f)
    df = pd.read_csv("meta_db_universal.csv", usecols=["Data", "Path", "Method", "Rate", "Is_Poisoned"])
    df["acc_drop"] = df["Path"].map(acc)
    df["Modality"] = df["Data"].apply(get_modality)

    print("\n[acc_drop_cache.json] Summary by Method (Rate > 0):")
    pois = df[df["Rate"] > 0].copy()
    stats = pois.groupby("Method")["acc_drop"].agg(
        n="count",
        mean="mean",
        median="median",
        q25=lambda s: np.quantile(s, 0.25),
        q75=lambda s: np.quantile(s, 0.75),
        pct_zero=lambda s: (s == 0).mean() * 100,
        pct_lt_1pct=lambda s: (s < 0.01).mean() * 100,
    ).sort_values("mean", ascending=False)
    print(stats.round(4).to_string())

    print("\n[acc_drop_cache.json] Mean Accuracy Drop by Method x Rate:")
    piv = pois.pivot_table(index="Method", columns="Rate", values="acc_drop", aggfunc="mean")
    print((piv * 100).round(2).to_string())

    print("\n[acc_drop_cache.json] Cross-Modality Mean Drop (alfa_svm, random_flip_svm):")
    cm = pois[pois["Method"].isin(["alfa_svm", "random_flip_svm"])].pivot_table(
        index=["Method", "Modality"], columns="Rate", values="acc_drop", aggfunc="mean"
    )
    print((cm * 100).round(2).to_string())

    # Plot acc_drop_cache distributions
    plt.figure(figsize=(10, 4.5))
    pois["Method_Disp"] = pois["Method"].map(DISPLAY_NAMES)
    order = pois.groupby("Method_Disp")["acc_drop"].mean().sort_values(ascending=False).index
    sns.boxplot(data=pois, x="Method_Disp", y="acc_drop", order=order, showfliers=False, color="#4C86A8")
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Cached Accuracy Drop (acc_drop_cache.json)")
    plt.xlabel("")
    plt.title("Downstream Accuracy Drop Distribution per Attack (from acc_drop_cache.json)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "acc_drop_cache_boxplot.png"), dpi=200)
    plt.close()


def main():
    det_ckpt = joblib.load("results/detector_checkpoint.pkl")
    multi_ckpt = joblib.load("results/multiclass_checkpoint.pkl")

    analyze_rate_breakdown(det_ckpt)
    df, feature_cols = analyze_zeroday_and_lofo(det_ckpt, multi_ckpt)
    analyze_cmeasures_and_visualize(df, feature_cols)
    audit_acc_drop_cache()


if __name__ == "__main__":
    main()
