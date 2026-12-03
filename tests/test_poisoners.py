"""Non-regression and invariant tests for all DIVA-2 poisoning generators (Chantier 8.1)."""

import ast
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import make_classification

from scripts.benchmark_utils import FAMILY_MAPPING
from scripts.poisoner.badnets.badnet_generate_metadb import BadNetsPoisoner
from scripts.poisoner.boundary_flip.boundary_flip_generate_metadb import (
    BoundaryFlipPoisoner,
)
from scripts.poisoner.bullseye_polytope.bullseye_polytope_generate_metadb import (
    BullseyePolytopePoisoner,
)
from scripts.poisoner.learning_to_confuse.learning_to_confude_generate_metadb import (
    AutoEncoderPoisoner,
)
from scripts.poisoner.metapoison.metapoison_generate_metadb import MetaPoisonPoisoner
from scripts.poisoner.poison_frogs.poison_frogs_generate_metadb import (
    PoisonFrogsPoisoner,
)
from scripts.poisoner.subpop_poison.subpop_poison_generate_metadb import SubpopPoisoner
from scripts.poisoner.tabdoor.tabdoor_generate_metadb import TabDoorPoisoner
from scripts.poisoner.svm_alfa.svm_alfa_generate_metadb import AlfaPoisoner
from scripts.poisoner.svm_art.svm_art_generate_metadb import ArtSvmPoisoner
from scripts.poisoner.svm_biggio.svm_biggio_generate_metadb import BiggioSvmPoisoner
from scripts.poisoner.svm_falfa.svm_falfa_generate_metadb import FalfaNNPoisoner
from scripts.poisoner.svm_feature_collision.svm_featurecollision import (
    FeatureCollisionPoisoner,
)
from scripts.poisoner.svm_featurenoiseinjection.svm_featurenoiseinjection_generate_metadb import (
    FeatureNoisePoisoner,
)
from scripts.poisoner.svm_poissvm.svm_poissvm_generate_metadb import PoisSVMPoisoner
from scripts.poisoner.svm_randomlabelflip.svm_randomlabelflip_generate_metadb import (
    RandomFlipPoisoner,
)
from scripts.poisoner.svm_sln.svm_sln_generate_metadb import SLNPoisoner
from scripts.witches_brew.witches_brew_generate_metadb import WitchesBrewPoisoner


TABULAR_POISONERS = [
    ("alfa_svm", AlfaPoisoner, "Label_Flip"),
    ("falfa_nn", FalfaNNPoisoner, "Label_Flip"),
    ("art_svm", ArtSvmPoisoner, "Family_SVM"),
    ("biggio_svm", BiggioSvmPoisoner, "Family_SVM"),
    ("poissvm_svm", PoisSVMPoisoner, "Family_SVM"),
    ("feature_collision", FeatureCollisionPoisoner, "Clean_Label"),
    ("feature_noise_svm", FeatureNoisePoisoner, "clean"),
    ("random_flip_svm", RandomFlipPoisoner, "clean"),
    ("sln", SLNPoisoner, "clean"),
    ("boundary_flip", BoundaryFlipPoisoner, "Label_Flip"),
    ("tabdoor", TabDoorPoisoner, "Label_Flip"),
    ("subpop_poison", SubpopPoisoner, "Label_Flip"),
]

VISION_POISONERS = [
    ("badnets", BadNetsPoisoner, "Label_Flip"),
    ("bullseye_polytope", BullseyePolytopePoisoner, "Clean_Label"),
    ("learning_to_confuse", AutoEncoderPoisoner, "Clean_Label"),
    ("metapoison", MetaPoisonPoisoner, "Clean_Label"),
    ("poison_frogs", PoisonFrogsPoisoner, "Clean_Label"),
    ("witches_brew", WitchesBrewPoisoner, "Clean_Label"),
]


class TestPoisonerRegistry(unittest.TestCase):
    """Ensure MODALITY_CONFIG, POISONER_MAP, HELD_OUT_POISONERS, and FAMILY_MAPPING stay aligned."""

    def test_modality_config_and_held_out_registered(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        gen_path = os.path.join(repo_root, "generate_data_folder.py")
        with open(gen_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=gen_path)

        assignments = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                assignments[node.targets[0].id] = node.value

        poisoner_map_keys = {k.value for k in assignments["POISONER_MAP"].keys if isinstance(k, ast.Constant)}
        held_out_keys = set(ast.literal_eval(assignments["HELD_OUT_POISONERS"]).keys())

        all_valid = set()
        for cfg_node in assignments["MODALITY_CONFIG"].values:
            for k_node, v_node in zip(cfg_node.keys, cfg_node.values):
                if isinstance(k_node, ast.Constant) and k_node.value == "valid_poisoners":
                    for elt in v_node.elts:
                        method = elt.value
                        all_valid.add(method)
                        self.assertIn(method, poisoner_map_keys)
                        if method != "feature_noise_svm":
                            self.assertIn(method, FAMILY_MAPPING)

        for held_out in held_out_keys:
            self.assertIn(held_out, poisoner_map_keys)
            self.assertNotIn(held_out, all_valid)


class TestTabularPoisonerInvariants(unittest.TestCase):
    """Verify strict replacement, rate=0 behavior, label invariants, and determinism for tabular poisoners."""

    @classmethod
    def setUpClass(cls):
        X, y = make_classification(
            n_samples=60,
            n_features=6,
            n_informative=4,
            n_redundant=1,
            weights=[0.5, 0.5],
            random_state=42,
        )
        cls.X_clean = X.astype(np.float32)
        cls.y_clean = y.astype(int)
        cls.cols = [f"feature_{i}" for i in range(6)]
        cls.n_samples = len(cls.X_clean)

    def _write_clean_csv(self, base_dir: str) -> str:
        clean_dir = os.path.join(base_dir, "clean_data")
        os.makedirs(clean_dir, exist_ok=True)
        csv_path = os.path.join(clean_dir, "toy_tabular_dataset.csv")
        df = pd.DataFrame(self.X_clean, columns=self.cols, dtype=np.float32)
        df["y"] = self.y_clean
        df.to_csv(csv_path, index=False)
        return csv_path

    def test_all_tabular_poisoner_invariants(self):
        rate = 0.2
        expected_n_poison = int(self.n_samples * rate)

        for name, poisoner_cls, family in TABULAR_POISONERS:
            with self.subTest(poisoner=name):
                with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
                    csv_path = self._write_clean_csv(td1)

                    # Run 1 with global RNG seed A
                    np.random.seed(111)
                    state_before = np.random.get_state()[1][:5].copy()
                    p1 = poisoner_cls(base_folder=td1)
                    meta1 = p1.apply_poisoning(csv_path, [0.0, rate])
                    state_after = np.random.get_state()[1][:5].copy()

                    # Run 2 in separate directory with global RNG seed B
                    np.random.seed(999)
                    p2 = poisoner_cls(base_folder=td2)
                    meta2 = p2.apply_poisoning(csv_path, [0.0, rate])

                    self.assertEqual(len(meta1), 2)
                    self.assertEqual(len(meta2), 2)

                    # 1. Rate == 0 nominal behavior
                    m0 = meta1[0]
                    self.assertEqual(m0["Method"], name)
                    self.assertAlmostEqual(m0["Rate"], 0.0)
                    self.assertEqual(m0["Is_Poisoned"], 0)
                    df0 = pd.read_csv(m0["Path"])
                    self.assertEqual(len(df0), self.n_samples)
                    self.assertEqual(list(df0.columns), self.cols + ["y"])
                    self.assertFalse(df0.isna().any().any())
                    np.testing.assert_array_equal(df0["y"].to_numpy(), self.y_clean)
                    np.testing.assert_allclose(
                        df0[self.cols].to_numpy(), self.X_clean, rtol=1e-5, atol=1e-6
                    )

                    # 2. Strict replacement invariant at rate > 0 (N_poisoned == N_clean)
                    m2 = meta1[1]
                    self.assertEqual(m2["Method"], name)
                    self.assertAlmostEqual(m2["Rate"], rate)
                    expected_is_poisoned = 0 if name == "sln" else 1
                    self.assertEqual(m2["Is_Poisoned"], expected_is_poisoned)

                    df2 = pd.read_csv(m2["Path"])
                    self.assertEqual(len(df2), self.n_samples)
                    self.assertEqual(list(df2.columns), self.cols + ["y"])
                    self.assertFalse(df2.isna().any().any())
                    y2 = df2["y"].to_numpy()
                    X2 = df2[self.cols].to_numpy()
                    self.assertTrue(set(np.unique(y2)).issubset({0, 1}))

                    # 3. Family / label-preservation invariants
                    if name == "feature_noise_svm":
                        np.testing.assert_array_equal(y2, self.y_clean)
                        self.assertFalse(np.allclose(X2, self.X_clean))
                    elif name == "feature_collision":
                        # Clean remainder rows (N - n_poison) keep exact clean (X, y) pairs;
                        # remaining n_poison synthetic points carry clean base labels and perturbed X.
                        kept = 0
                        for i in range(self.n_samples):
                            matches_x = np.all(
                                np.isclose(self.X_clean, X2[i], rtol=1e-5, atol=1e-5), axis=1
                            )
                            if np.any(matches_x & (self.y_clean == y2[i])):
                                kept += 1
                        self.assertEqual(kept, self.n_samples - expected_n_poison)
                        self.assertEqual(
                            int(np.sum(y2[self.n_samples - expected_n_poison :] == 0)),
                            expected_n_poison // 2,
                        )
                    elif name == "random_flip_svm":
                        np.testing.assert_allclose(X2, self.X_clean, rtol=1e-5, atol=1e-6)
                        self.assertEqual(int(np.sum(y2 != self.y_clean)), expected_n_poison)
                    elif name in ("alfa_svm", "falfa_nn", "boundary_flip", "subpop_poison"):
                        np.testing.assert_allclose(X2, self.X_clean, rtol=1e-5, atol=1e-6)
                        n_flips = int(np.sum(y2 != self.y_clean))
                        self.assertGreater(n_flips, 0)
                        self.assertLessEqual(n_flips, expected_n_poison)
                    elif name == "tabdoor":
                        self.assertFalse(np.allclose(X2, self.X_clean))
                        self.assertGreater(int(np.sum(y2 != self.y_clean)), 0)
                    elif name == "sln":
                        np.testing.assert_allclose(X2, self.X_clean, rtol=1e-5, atol=1e-6)
                        self.assertGreater(int(np.sum(y2 != self.y_clean)), 0)
                    elif family == "Family_SVM":
                        self.assertFalse(np.allclose(X2, self.X_clean))

                    # 4. Strict byte-for-byte determinism across independent runs
                    with open(meta1[0]["Path"], "rb") as f1, open(meta2[0]["Path"], "rb") as f2:
                        self.assertEqual(f1.read(), f2.read())
                    with open(meta1[1]["Path"], "rb") as f1, open(meta2[1]["Path"], "rb") as f2:
                        self.assertEqual(f1.read(), f2.read())

                    # 5. Global numpy RNG state is preserved
                    np.testing.assert_array_equal(state_before, state_after)


class TestVisionPoisonerInvariants(unittest.TestCase):
    """Verify strict replacement, rate=0 behavior, clean-label preservation, and determinism for vision poisoners."""

    @classmethod
    def setUpClass(cls):
        gen = torch.Generator().manual_seed(42)
        cls.n_samples = 30
        cls.X_images = torch.randn((cls.n_samples, 3, 32, 32), generator=gen)
        cls.y_labels = torch.cat(
            [torch.zeros(15, dtype=torch.long), torch.ones(15, dtype=torch.long)]
        )
        cls.y_clean_np = cls.y_labels.numpy()

    def _write_clean_vision_inputs(self, base_dir: str) -> str:
        clean_dir = os.path.join(base_dir, "clean_data")
        raw_dir = os.path.join(base_dir, "raw_images")
        os.makedirs(clean_dir, exist_ok=True)
        os.makedirs(raw_dir, exist_ok=True)

        pt_path = os.path.join(raw_dir, "toy_vision_0_vs_1.pt")
        csv_path = os.path.join(clean_dir, "toy_vision_0_vs_1_clean.csv")
        torch.save({"X": self.X_images, "y": self.y_labels}, pt_path)
        pd.DataFrame(
            {"feature_0": np.zeros(self.n_samples, dtype=np.float32), "y": self.y_clean_np}
        ).to_csv(csv_path, index=False)
        return csv_path

    def test_all_vision_poisoner_invariants(self):
        rate = 0.2
        expected_n_poison = int(self.n_samples * rate)
        expected_cols = [f"feature_{i}" for i in range(512)] + ["y"]

        for name, poisoner_cls, family in VISION_POISONERS:
            with self.subTest(poisoner=name):
                with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
                    csv_path = self._write_clean_vision_inputs(td1)

                    prev_det = torch.backends.cudnn.deterministic
                    prev_bench = torch.backends.cudnn.benchmark

                    # Run 1 with global seeds A
                    np.random.seed(123)
                    torch.manual_seed(123)
                    p1 = poisoner_cls(base_folder=td1)
                    meta1 = p1.apply_poisoning(csv_path, [0.0, rate])

                    # cuDNN flags must be restored after apply_poisoning
                    self.assertEqual(torch.backends.cudnn.deterministic, prev_det)
                    self.assertEqual(torch.backends.cudnn.benchmark, prev_bench)

                    # Run 2 with global seeds B in separate folder
                    np.random.seed(456)
                    torch.manual_seed(456)
                    p2 = poisoner_cls(base_folder=td2)
                    meta2 = p2.apply_poisoning(csv_path, [0.0, rate])

                    self.assertEqual(len(meta1), 2)
                    self.assertEqual(len(meta2), 2)

                    # 1. Rate == 0 nominal behavior
                    m0 = meta1[0]
                    self.assertEqual(m0["Method"], name)
                    self.assertAlmostEqual(m0["Rate"], 0.0)
                    self.assertEqual(m0["Is_Poisoned"], 0)
                    df0 = pd.read_csv(m0["Path"])
                    self.assertEqual(len(df0), self.n_samples)
                    self.assertEqual(list(df0.columns), expected_cols)
                    self.assertFalse(df0.isna().any().any())
                    np.testing.assert_array_equal(df0["y"].to_numpy(), self.y_clean_np)

                    # 2. Strict replacement invariant at rate > 0 (N_poisoned == N_clean)
                    m2 = meta1[1]
                    self.assertEqual(m2["Method"], name)
                    self.assertAlmostEqual(m2["Rate"], rate)
                    self.assertEqual(m2["Is_Poisoned"], 1)
                    df2 = pd.read_csv(m2["Path"])
                    self.assertEqual(len(df2), self.n_samples)
                    self.assertEqual(list(df2.columns), expected_cols)
                    self.assertFalse(df2.isna().any().any())

                    X0 = df0.drop(columns=["y"]).to_numpy()
                    X2 = df2.drop(columns=["y"]).to_numpy()
                    y2 = df2["y"].to_numpy()

                    # Attack must actually perturb latent features (catches degenerate no-op attacks)
                    self.assertFalse(np.allclose(X2, X0))

                    # 3. Clean_Label vs Dirty-Label invariant
                    if family == "Clean_Label":
                        np.testing.assert_array_equal(y2, self.y_clean_np)
                    elif name == "badnets":
                        self.assertEqual(int(np.sum(y2 != self.y_clean_np)), expected_n_poison)

                    # 4. Strict byte-for-byte determinism across independent runs
                    with open(meta1[0]["Path"], "rb") as f1, open(meta2[0]["Path"], "rb") as f2:
                        self.assertEqual(f1.read(), f2.read())
                    with open(meta1[1]["Path"], "rb") as f1, open(meta2[1]["Path"], "rb") as f2:
                        self.assertEqual(f1.read(), f2.read())


if __name__ == "__main__":
    unittest.main()
