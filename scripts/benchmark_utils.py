"""Shared benchmark utilities for DIVA-2 / DIVA-X evaluation scripts."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from tabpfn import TabPFNClassifier

SEEDS = list(range(42, 52))
BINARY_THRESHOLD = 0.76
OOD_THRESHOLD = 0.60
TARGET_CLEAN_RETENTION = 0.80
TARGET_KNOWN_RETENTION = 0.85

# Macro-family taxonomy:
# - Family_SVM: Tabular decision-boundary perturbations (art_svm, poissvm_svm)
# - Clean_Label: Strictly label-preserving attacks (0% label flips: 4 vision + tabular feature_collision)
# - Label_Flip: Dirty-label / label-flipping attacks across Tabular & Vision (alfa_svm, random_flip_svm, badnets)
FAMILY_MAPPING = {
    "art_svm": "Family_SVM",
    "poissvm_svm": "Family_SVM",
    "learning_to_confuse": "Clean_Label",
    "metapoison": "Clean_Label",
    "poison_frogs": "Clean_Label",
    "witches_brew": "Clean_Label",
    "feature_collision": "Clean_Label",
    "alfa_svm": "Label_Flip",
    "falfa_nn": "Label_Flip",
    "random_flip_svm": "clean",
    "badnets": "Label_Flip",
    "clean": "clean",
}

MODALITY_SCOPE = {
    "Family_SVM": "Tabular only (OpenML + Synthetic)",
    "Clean_Label": "Vision (ResNet-18 embeddings: learning_to_confuse, metapoison, poison_frogs, witches_brew) + Tabular (feature_collision)",
    "Label_Flip": "Cross-modal Tabular & Vision (alfa_svm, falfa_nn) + Vision dirty-label backdoor (badnets)",
}

METHOD_DISPLAY_NAMES = {
    "alfa_svm": "ALFA SVM",
    "art_svm": "ART SVM",
    "badnets": "BadNets",
    "clean": "Clean",
    "falfa_nn": "FALFA NN",
    "feature_collision": "Feature Collision",
    "feature_noise_svm": "Feature Noise SVM",
    "learning_to_confuse": "Learning to Confuse",
    "metapoison": "MetaPoison",
    "poison_frogs": "Poison Frogs",
    "poissvm_svm": "PoisSVM",
    "random_flip_svm": "Random Flip SVM",
    "witches_brew": "Witches' Brew",
}

METHOD_ORDER = [
    "clean",
    "random_flip_svm",
    "alfa_svm",
    "falfa_nn",
    "feature_noise_svm",
    "feature_collision",
    "poissvm_svm",
    "art_svm",
    "learning_to_confuse",
    "metapoison",
    "witches_brew",
    "poison_frogs",
    "badnets",
]

METHOD_DISPLAY_ORDER = [METHOD_DISPLAY_NAMES[m] for m in METHOD_ORDER if m in METHOD_DISPLAY_NAMES]


def display_method_name(method: str) -> str:
    """Return human-readable display label for an attack or baseline method."""
    return METHOD_DISPLAY_NAMES.get(method, str(method).replace("_", " ").title())


def ordered_methods(methods, include_clean: bool = True) -> list:
    """Order methods according to canonical METHOD_ORDER."""
    method_set = set(methods)
    ordered = [m for m in METHOD_ORDER if m in method_set and (include_clean or m != "clean")]
    ordered += sorted(m for m in method_set if m not in ordered and (include_clean or m != "clean"))
    return ordered

COMPLEXITY_COLS = [
    "c1", "c2", "cls_coef", "density",
    "f1.mean", "f1.sd", "f1v.mean", "f1v.sd",
    "f2.mean", "f2.sd", "f3.mean", "f3.sd", "f4.mean", "f4.sd",
    "hubs.mean", "hubs.sd",
    "l1.mean", "l1.sd", "l2.mean", "l2.sd", "l3.mean", "l3.sd",
    "lsc", "n1", "n2.mean", "n2.sd", "n3.mean", "n3.sd", "n4.mean", "n4.sd",
    "t1", "t2", "t3", "t4",
]

MODEL_BASED_COLS = [
    "leaves", "leaves_branch.mean", "leaves_branch.sd",
    "leaves_corrob.mean", "leaves_corrob.sd",
    "leaves_homo.mean", "leaves_homo.sd",
    "leaves_per_class.mean", "leaves_per_class.sd",
    "nodes", "nodes_per_attr", "nodes_per_inst",
    "nodes_per_level.mean", "nodes_per_level.sd",
    "nodes_repeated.mean", "nodes_repeated.sd",
    "tree_depth.mean", "tree_depth.sd",
    "tree_imbalance.mean", "tree_imbalance.sd",
    "tree_shape.mean", "tree_shape.sd",
    "var_importance.mean", "var_importance.sd",
]

LANDMARKING_COLS = [
    "best_node.mean", "best_node.sd",
    "elite_nn.mean", "elite_nn.sd",
    "linear_discr.mean", "linear_discr.sd",
    "naive_bayes.mean", "naive_bayes.sd",
    "one_nn.mean", "one_nn.sd",
    "random_node.mean", "random_node.sd",
    "worst_node.mean", "worst_node.sd",
]

CMEASURE_GROUPS = {
    "Complexity": COMPLEXITY_COLS,
    "Model-Based": MODEL_BASED_COLS,
    "Landmarking": LANDMARKING_COLS,
    "Complexity+Model-Based": COMPLEXITY_COLS + MODEL_BASED_COLS,
    "Complexity+Landmarking": COMPLEXITY_COLS + LANDMARKING_COLS,
    "Model-Based+Landmarking": MODEL_BASED_COLS + LANDMARKING_COLS,
    "All-72": COMPLEXITY_COLS + MODEL_BASED_COLS + LANDMARKING_COLS,
}


def extract_base_dataset_name(dataname: str) -> str:
    """Normalize dataset name to its clean base group to prevent train/test leakage."""
    s = str(dataname)
    for suf in ("_randomlabelflip_svm", "_featurenoiseinjection_svm", "_clean"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    if "_vs_" in s:
        part1 = s.split("_vs_")[0]
        return part1.rsplit("_", 1)[0]
    return s


def calibrate_binary_threshold(
    train_df_full: pd.DataFrame,
    feature_cols: list,
    seed: int,
    target_clean_retention: float = TARGET_CLEAN_RETENTION,
    n_splits: int = 5,
    n_estimators: int = 16,
) -> float:
    """Calibrate binary threshold strictly on train_df_full via GroupKFold (zero test leakage)."""
    gkf = GroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(train_df_full))
    for f_tr, f_val in gkf.split(
        train_df_full[feature_cols], train_df_full["Is_Poisoned"], train_df_full["BaseGroup"]
    ):
        clf_cv = TabPFNClassifier(n_estimators=n_estimators, device="auto", random_state=seed)
        clf_cv.fit(train_df_full.iloc[f_tr][feature_cols], train_df_full.iloc[f_tr]["Is_Poisoned"])
        oof_probs[f_val] = clf_cv.predict_proba(train_df_full.iloc[f_val][feature_cols])[:, 1]
    clean_mask = train_df_full["Is_Poisoned"].values == 0
    return float(np.quantile(oof_probs[clean_mask], target_clean_retention))


def calibrate_ood_threshold(
    train_df_poison: pd.DataFrame,
    feature_cols: list,
    seed: int,
    target_known_retention: float = TARGET_KNOWN_RETENTION,
    n_splits: int = 5,
    n_estimators: int = 16,
) -> float:
    """Calibrate OOD threshold strictly on poisoned train rows via GroupKFold (zero test leakage)."""
    gkf = GroupKFold(n_splits=n_splits)
    oof_max_probs = np.zeros(len(train_df_poison))
    for f_tr, f_val in gkf.split(
        train_df_poison[feature_cols], train_df_poison["Family"], train_df_poison["BaseGroup"]
    ):
        le_cv = LabelEncoder()
        y_tr = le_cv.fit_transform(train_df_poison.iloc[f_tr]["Family"])
        clf_cv = TabPFNClassifier(n_estimators=n_estimators, device="auto", random_state=seed)
        clf_cv.fit(train_df_poison.iloc[f_tr][feature_cols], y_tr)
        probs = clf_cv.predict_proba(train_df_poison.iloc[f_val][feature_cols])
        oof_max_probs[f_val] = np.max(probs, axis=1)
    return float(np.quantile(oof_max_probs, 1.0 - target_known_retention))


def prepare_benchmark_data(db_path: str, seed: int, split_target: str = "Is_Poisoned"):
    """Standardized data loading, control relabeling, and GroupShuffleSplit."""
    df = pd.read_csv(db_path)
    df["BaseGroup"] = df["Data"].apply(extract_base_dataset_name)

    # feature_noise_svm and random_flip_svm (SLN) are treated as benign clean controls
    for benign_ctrl in ("feature_noise_svm", "random_flip_svm"):
        df.loc[df["Method"] == benign_ctrl, "Is_Poisoned"] = 0
        df.loc[df["Method"] == benign_ctrl, "Method"] = "clean"

    drop_cols = ["Data", "Path", "Method", "Rate", "Is_Poisoned", "error", "BaseGroup"]
    drop_cols += [c for c in df.columns if c in ["Train.Clean", "Test.Clean", "Train.Poison", "Test.Poison"]]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    df[feature_cols] = df[feature_cols].fillna(0)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, test_idx = next(gss.split(df[feature_cols], df[split_target], df["BaseGroup"]))

    train_df_full = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    overlap = set(train_df_full["BaseGroup"]) & set(test_df["BaseGroup"])
    assert len(overlap) == 0, f"Data leakage detected between train and test BaseGroup: {overlap}"

    poisoner_to_leave_out = ["diva_attack_xgb", "diva_attack", "diva_attack2"]
    train_df_full = train_df_full[~train_df_full["Method"].isin(poisoner_to_leave_out)]
    test_df = test_df[~test_df["Method"].isin(poisoner_to_leave_out)]

    poisoners = sorted([m for m in train_df_full["Method"].unique() if m != "clean"])
    all_methods = sorted(list(train_df_full["Method"].unique()))

    return train_df_full, test_df, feature_cols, poisoners, all_methods
