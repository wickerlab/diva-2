"""Non-regression tests for MetaDB schema, anti-leakage splits, and PyMFE extraction (Chantier 8.2)."""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import pymfe
from sklearn.datasets import make_classification

from scripts.analysis.local_cmeasures import LOCAL_FEATURE_COLS, extract_local_from_arrays
from scripts.benchmark_utils import (
    CMEASURE_GROUPS,
    COMPLEXITY_COLS,
    LANDMARKING_COLS,
    MODEL_BASED_COLS,
    SEEDS,
    extract_base_dataset_name,
    prepare_benchmark_data,
)
from scripts.cmeasures import _extract_single, compute_cmeasures
from scripts.meta_db import append_to_db

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METADB_PATH = os.path.join(REPO_ROOT, "meta_db_universal.csv")
META_COLS = ["Data", "Path", "Method", "Rate", "Is_Poisoned"]


class TestMetaDBIntegrityAndAntiLeakage(unittest.TestCase):
    """Validate meta_db_universal.csv schema, NaN handling, and zero BaseGroup train/test leakage."""

    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(METADB_PATH)

    def test_cmeasure_group_definitions_partition_72_features(self):
        all_72 = CMEASURE_GROUPS["All-72"]
        self.assertEqual(len(COMPLEXITY_COLS), 34)
        self.assertEqual(len(MODEL_BASED_COLS), 24)
        self.assertEqual(len(LANDMARKING_COLS), 14)
        self.assertEqual(len(all_72), 72)
        self.assertEqual(len(set(all_72)), 72)
        self.assertEqual(
            set(COMPLEXITY_COLS) | set(MODEL_BASED_COLS) | set(LANDMARKING_COLS),
            set(all_72),
        )

    def test_metadb_exact_schema_and_metadata_integrity(self):
        expected_features = set(CMEASURE_GROUPS["All-72"]) | set(LOCAL_FEATURE_COLS)
        self.assertEqual(self.df.shape[1], 100)
        for col in META_COLS:
            self.assertIn(col, self.df.columns)
            self.assertFalse(self.df[col].isna().any(), f"Metadata column {col} contains NaN")

        feature_cols = [c for c in self.df.columns if c not in META_COLS]
        self.assertEqual(len(feature_cols), 95)
        self.assertEqual(set(feature_cols), expected_features)

        self.assertEqual(self.df["Path"].nunique(), len(self.df))
        self.assertEqual(set(self.df["Is_Poisoned"].unique()), {0, 1})
        self.assertTrue((self.df.loc[self.df["Method"] == "clean", "Is_Poisoned"] == 0).all())

    def test_extract_base_dataset_name_normalization(self):
        cases = {
            "openml_123": "openml_123",
            "openml_123_randomlabelflip_svm": "openml_123",
            "openml_123_featurenoiseinjection_svm": "openml_123",
            "f0020_i014_r002_n0500_sep1.5_1_clean": "f0020_i014_r002_n0500_sep1.5_1",
            "hf_ai-lab-makerere_beans_0_vs_1_clean": "hf_ai-lab-makerere_beans",
            "hf_ai-lab-makerere_beans_1_vs_2": "hf_ai-lab-makerere_beans",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(extract_base_dataset_name(raw), expected)

    def test_every_method_basegroups_covered_by_clean(self):
        bgs = self.df["Data"].apply(extract_base_dataset_name)
        clean_bgs = set(bgs[self.df["Method"] == "clean"])
        self.assertGreater(len(clean_bgs), 0)

        for method, sub in self.df.groupby("Method"):
            method_bgs = set(bgs.loc[sub.index])
            overlap_with_clean = len(method_bgs & clean_bgs)
            self.assertEqual(
                overlap_with_clean,
                len(method_bgs),
                f"Method {method} has BaseGroups missing from clean: {method_bgs - clean_bgs}",
            )

    def test_prepare_benchmark_data_zero_leakage_and_no_nans_across_10_seeds(self):
        self.assertEqual(SEEDS, list(range(42, 52)))

        for seed in SEEDS:
            with self.subTest(seed=seed):
                train_df, test_df, feature_cols, poisoners, all_methods = prepare_benchmark_data(
                    METADB_PATH, seed=seed
                )

                expected_features = set(CMEASURE_GROUPS["All-72"]) | set(LOCAL_FEATURE_COLS)
                self.assertEqual(len(feature_cols), 95)
                self.assertEqual(set(feature_cols), expected_features)

                # Zero NaNs or infinities after preparation
                self.assertFalse(train_df[feature_cols].isna().any().any())
                self.assertFalse(test_df[feature_cols].isna().any().any())
                self.assertTrue(np.isfinite(train_df[feature_cols].to_numpy()).all())
                self.assertTrue(np.isfinite(test_df[feature_cols].to_numpy()).all())

                # Zero BaseGroup leakage between train and test
                train_bg = set(train_df["BaseGroup"])
                test_bg = set(test_df["BaseGroup"])
                self.assertEqual(len(train_bg & test_bg), 0)

                # Total row count preserved and benign controls relabeled to clean (Is_Poisoned=0)
                self.assertEqual(len(train_df) + len(test_df), len(self.df))
                for ctrl in ("feature_noise_svm", "random_flip_svm"):
                    self.assertNotIn(ctrl, all_methods)
                    self.assertNotIn(ctrl, poisoners)
                self.assertNotIn("clean", poisoners)

    def test_append_to_db_rejects_identical_poisoned_record(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            clean_csv = os.path.join(tmpdir, "toy_clean.csv")
            pois_csv = os.path.join(tmpdir, "toy_alfa_svm_0.01.csv")
            db_path = os.path.join(tmpdir, "meta_db.csv")

            df_toy = pd.DataFrame({"f0": [0.1, 0.2, 0.3], "f1": [1.0, 2.0, 3.0], "y": [0, 1, 0]})
            df_toy.to_csv(clean_csv, index=False)
            df_toy.to_csv(pois_csv, index=False)

            meta_list = [
                {"Data": "toy", "Path": clean_csv, "Method": "clean", "Rate": 0.0, "Is_Poisoned": 0},
                {"Data": "toy", "Path": pois_csv, "Method": "alfa_svm", "Rate": 0.01, "Is_Poisoned": 1},
            ]
            cm_df = pd.DataFrame([{"Path": clean_csv, "f1.mean": 0.5}, {"Path": pois_csv, "f1.mean": 0.5}])
            append_to_db(db_path, meta_list, cm_df)

            saved = pd.read_csv(db_path)
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved.iloc[0]["Method"], "clean")


class TestPyMFEExtractionDeterminism(unittest.TestCase):
    """Verify pymfe==0.4.3 schema, label normalization, pruning, and determinism in scripts/cmeasures.py."""

    def test_pymfe_version(self):
        self.assertEqual(pymfe.__version__, "0.4.3")

    def test_extract_single_schema_label_normalization_and_determinism(self):
        X, y = make_classification(
            n_samples=60,
            n_features=6,
            n_informative=4,
            weights=[0.5, 0.5],
            random_state=42,
        )
        cols = [f"f{i}" for i in range(6)]
        groups = ["complexity", "model-based", "landmarking"]

        with tempfile.TemporaryDirectory() as td:
            p_01 = os.path.join(td, "toy_01.csv")
            p_neg1 = os.path.join(td, "toy_neg1.csv")

            df_01 = pd.DataFrame(X, columns=cols, dtype=np.float32)
            df_01["y"] = y
            df_01.to_csv(p_01, index=False)

            df_neg1 = df_01.copy()
            df_neg1["y"] = np.where(y == 0, -1, 1)
            df_neg1.to_csv(p_neg1, index=False)

            res1 = _extract_single((p_01, None, groups))
            res2 = _extract_single((p_01, None, groups))
            res_neg1 = _extract_single((p_neg1, None, groups))

            self.assertIsNotNone(res1)
            self.assertIsNotNone(res2)
            self.assertIsNotNone(res_neg1)

            feat_keys1 = sorted(k for k in res1 if k != "Path")
            self.assertEqual(len(feat_keys1), 72)
            self.assertEqual(feat_keys1, sorted(CMEASURE_GROUPS["All-72"]))

            # Determinism across consecutive extractions & label normalization {-1, 1} == {0, 1}
            for k in feat_keys1:
                v1 = float(res1[k])
                v2 = float(res2[k])
                vn = float(res_neg1[k])
                self.assertEqual(np.isnan(v1), np.isnan(v2), f"NaN mismatch on {k}")
                self.assertEqual(np.isnan(v1), np.isnan(vn), f"NaN mismatch on {k} for -1/1 labels")
                if not np.isnan(v1):
                    self.assertTrue(np.isclose(v1, v2, rtol=1e-12, atol=1e-12), f"Drift on {k}: {v1} vs {v2}")
                    self.assertTrue(np.isclose(v1, vn, rtol=1e-12, atol=1e-12), f"Label norm mismatch on {k}")

            # Parallel compute_cmeasures determinism + db_path skip behavior
            df_cm_a = compute_cmeasures([p_01, p_neg1], workers=2)
            df_cm_b = compute_cmeasures([p_01, p_neg1], workers=2)
            self.assertEqual(len(df_cm_a), 2)
            self.assertEqual(set(df_cm_a.columns) - {"Path"}, set(CMEASURE_GROUPS["All-72"]))

            df_cm_a = df_cm_a.sort_values("Path").reset_index(drop=True)
            df_cm_b = df_cm_b.sort_values("Path").reset_index(drop=True)
            for col in sorted(CMEASURE_GROUPS["All-72"]):
                np.testing.assert_allclose(
                    df_cm_a[col].to_numpy(dtype=float),
                    df_cm_b[col].to_numpy(dtype=float),
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                )

            db_path = os.path.join(td, "mini_db.csv")
            df_cm_a.iloc[:1].to_csv(db_path, index=False)
            df_remaining = compute_cmeasures([p_01, p_neg1], workers=1, db_path=db_path)
            self.assertEqual(len(df_remaining), 1)
            self.assertEqual(df_remaining["Path"].iloc[0], df_cm_a["Path"].iloc[1])

    def test_pruning_large_dataset(self):
        with tempfile.TemporaryDirectory() as td:
            p_large = os.path.join(td, "large_pruned.csv")
            arr = np.zeros((20000, 3), dtype=np.float32)
            arr[:10000, -1] = 0
            arr[10000:, -1] = 1
            pd.DataFrame(arr, columns=["f0", "f1", "y"]).to_csv(p_large, index=False)

            res = _extract_single((p_large, None, ["complexity", "model-based", "landmarking"]))
            self.assertIsNone(res)

    def test_poc_subsample_extracts_all_95_features_and_benign_controls(self):
        import poc_subsample

        self.assertEqual(
            poc_subsample.BENIGN_METHODS,
            {"clean", "feature_noise_svm", "random_flip_svm"},
        )
        X, y = make_classification(
            n_samples=60,
            n_features=6,
            n_informative=4,
            weights=[0.5, 0.5],
            random_state=42,
        )
        rec = poc_subsample.extract_meta_features(X.astype(np.float32), y)
        local_only = extract_local_from_arrays(X.astype(np.float32), y)
        self.assertIsNotNone(local_only)
        self.assertEqual(set(local_only.keys()), set(LOCAL_FEATURE_COLS))
        expected_95 = set(CMEASURE_GROUPS["All-72"]) | set(LOCAL_FEATURE_COLS)
        self.assertTrue(expected_95.issubset(set(rec.keys())))


if __name__ == "__main__":
    unittest.main()
