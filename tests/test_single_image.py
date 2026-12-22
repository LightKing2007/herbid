"""Unit tests for single-image dual-view DINOv2 + k-NN cosine retrieval fusion engine."""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression

from herbid.vision.bundle_io import discover_safe_bundles, load_bundle, save_safe_bundle
from herbid.vision.color import RandomKelvinColorTemp, apply_shades_of_gray, kelvin_to_rgb_gains
from herbid.vision.single_image import ResidualMLPCosineHead, SingleImageHerbIdentifier, _knn_class_probs, _make_dual_views


class TestSingleImageEngine(unittest.TestCase):
    def test_dual_view_crop_dimensions(self) -> None:
        im = Image.new("RGB", (400, 200), color=(120, 90, 60))
        full_im, zoom_im = _make_dual_views(im)
        self.assertEqual(full_im.size, (400, 200))
        self.assertEqual(zoom_im.size, (260, 130))

    def test_subcenter_residual_cosine_head(self) -> None:
        # 2 classes x 3 sub-centers each in 4-D space
        dim, n_cls, k_sub = 4, 2, 3
        w = np.zeros((n_cls * k_sub, dim), dtype=np.float32)
        w[0] = [1, 0, 0, 0]
        w[1] = [0, 1, 0, 0]
        w[2] = [0.7, 0.7, 0, 0]
        w[3] = [0, 0, 1, 0]
        w[4] = [0, 0, 0, 1]
        w[5] = [0, 0, 0.7, 0.7]
        head = ResidualMLPCosineHead(
            w1=np.zeros((8, dim), dtype=np.float32),
            b1=np.zeros((8,), dtype=np.float32),
            w2=np.zeros((dim, 8), dtype=np.float32),
            b2=np.zeros((dim,), dtype=np.float32),
            ln_weight=np.ones((dim,), dtype=np.float32),
            ln_bias=np.zeros((dim,), dtype=np.float32),
            cls_weight=w,
            scale=10.0,
            res_alpha=0.5,
            num_sub_centers=k_sub,
        )
        q = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        logits = head.decision_function(q)
        self.assertEqual(logits.shape, (2, 2))
        self.assertEqual(logits.argmax(axis=1).tolist(), [0, 1])
        self.assertAlmostEqual(float(logits[0, 0]), 10.0, places=4)

    def test_knn_retrieval_probs_and_distances(self) -> None:
        train_emb = np.array(
            [[1.0, 0.0], [0.98, 0.2], [0.0, 1.0], [0.1, 0.99]],
            dtype=np.float32,
        )
        train_emb /= np.linalg.norm(train_emb, axis=1, keepdims=True)
        train_y = np.array([0, 0, 1, 1], dtype=np.int64)
        q = np.array([[0.99, 0.14]], dtype=np.float32)

        probs, min_dists, idxs = _knn_class_probs(q, train_emb, train_y, num_classes=2, k=3)
        self.assertEqual(int(np.argmax(probs[0])), 0)
        self.assertGreater(float(probs[0, 0]), 0.9)
        self.assertLess(float(min_dists[0]), 0.05)
        self.assertEqual(int(idxs[0, 0]), 1)

    def test_saved_bundle_load_and_predict_with_mock_encoder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            img_path = td_path / "sample.jpg"
            # Textured image so L0 QC passes
            arr = np.random.default_rng(7).integers(30, 220, size=(240, 240, 3), dtype=np.uint8)
            Image.fromarray(arr).save(img_path)

            train_emb = np.array([[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [0.1, 0.99]], dtype=np.float32)
            train_emb /= np.linalg.norm(train_emb, axis=1, keepdims=True)
            train_y = np.array([0, 0, 1, 1], dtype=np.int64)
            clf = LogisticRegression(max_iter=200).fit(train_emb, train_y)

            bundle_path = td_path / "bundle.pkl"
            with bundle_path.open("wb") as f:
                pickle.dump(
                    {
                        "schema_version": "1.0",
                        "dataset": "mock",
                        "dataset_root_rel": "data/nbtcm",
                        "backbone_name": "vit_small_patch14_dinov2.lvd142m",
                        "img_size": 224,
                        "labels": ["枸杞子", "连翘"],
                        "train_embeds_norm": train_emb,
                        "train_y": train_y,
                        "train_paths": ["a1.jpg", "a2.jpg", "b1.jpg", "b2.jpg"],
                        "clf": clf,
                        "temperature": 1.0,
                        "alpha_retrieval": 0.55,
                        "thresholds": {
                            "l4_high_conf_min": 0.70,
                            "l4_mid_conf_min": 0.45,
                            "l4_margin_min": 0.20,
                            "l4_ood_distance_max": 0.25,
                        },
                    },
                    f,
                )

            ident = SingleImageHerbIdentifier(bundle_path, device="cpu")
            ident._encode_dual_view = lambda _: np.array([[1.0, 0.0]], dtype=np.float32)  # type: ignore[method-assign]
            pred = ident.predict(img_path)
            self.assertEqual(pred.decision_state, "AUTO_SUGGEST")
            self.assertEqual(pred.candidates[0]["name"], "枸杞子")
            self.assertEqual(len(pred.nearest_references), 3)
            # Also verify in-memory PIL.Image prediction works with zero disk temp file
            with Image.open(img_path) as im:
                pred_mem = ident.predict(im.copy())
            self.assertEqual(pred_mem.candidates[0]["name"], "枸杞子")

    def test_safe_safetensors_bundle_roundtrip_and_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dim, n_cls, k_sub = 4, 2, 3
            w = np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.8, 0.6, 0.0, 0.0],
                    [0.9, 0.4359, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.8, 0.6],
                    [0.0, 0.0, 0.6, 0.8],
                ],
                dtype=np.float32,
            )
            head = ResidualMLPCosineHead(
                w1=np.eye(8, dim, dtype=np.float32) * 0.1,
                b1=np.zeros((8,), dtype=np.float32),
                w2=np.eye(dim, 8, dtype=np.float32) * 0.1,
                b2=np.zeros((dim,), dtype=np.float32),
                ln_weight=np.ones((dim,), dtype=np.float32),
                ln_bias=np.zeros((dim,), dtype=np.float32),
                cls_weight=w,
                scale=16.5,
                res_alpha=0.5,
                num_sub_centers=k_sub,
            )
            train_emb = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
            train_y = np.array([0, 1], dtype=np.int64)
            bundle_dir = td_path / "herbid_v5.2_mock_320_2cls"
            save_safe_bundle(
                bundle_dir,
                {
                    "dataset": "herbid_v5.2_mock_320_2cls",
                    "dataset_root_rel": ".",
                    "backbone_name": "vit_base_patch16_dinov3.lvd1689m",
                    "img_size": 320,
                    "labels": ["枸杞子", "连翘"],
                    "train_embeds_norm": train_emb,
                    "train_y": train_y,
                    "train_paths": ["a.jpg", "b.jpg"],
                    "clf": head,
                    "temperature": 0.76,
                    "alpha_retrieval": 0.25,
                    "post_fusion_temp": 0.97,
                    "knn_k": 7,
                    "knn_tau": 0.04,
                    "use_color_constancy": True,
                    "thresholds": {
                        "l4_high_conf_min": 0.95,
                        "l4_mid_conf_min": 0.57,
                        "l4_margin_min": 0.60,
                        "l4_ood_distance_max": 0.30,
                    },
                },
            )
            self.assertTrue((bundle_dir / "weights.safetensors").is_file())
            self.assertTrue((bundle_dir / "manifest.json").is_file())

            discovered = discover_safe_bundles(td_path)
            self.assertEqual(len(discovered), 1)
            self.assertEqual(discovered[0]["format"], "safetensors")
            self.assertEqual(discovered[0]["dataset"], "herbid_v5.2_mock_320_2cls")

            loaded = load_bundle(bundle_dir)
            self.assertTrue(loaded["use_color_constancy"])
            self.assertEqual(loaded["clf"].num_sub_centers, 3)
            q = np.array([[0.95, 0.31, 0.0, 0.0], [0.0, 0.0, 0.9, 0.43]], dtype=np.float32)
            diff = float(np.max(np.abs(head.decision_function(q) - loaded["clf"].decision_function(q))))
            self.assertLess(diff, 1e-5)

    def test_color_constancy_and_kelvin_temp_jitter(self) -> None:
        # Warm yellow-cast image should shift closer to balanced neutral after Shades-of-Gray
        warm = Image.new("RGB", (64, 64), color=(220, 180, 110))
        bal = apply_shades_of_gray(warm, power=6, blend=0.70, max_gain=1.65)
        self.assertEqual(bal.size, (64, 64))
        w_arr = np.asarray(warm, dtype=np.float32)
        b_arr = np.asarray(bal, dtype=np.float32)
        # Red/Blue channel gap shrinks while preserving non-collapsed channels
        self.assertLess(float(b_arr[:, :, 0].mean() - b_arr[:, :, 2].mean()), float(w_arr[:, :, 0].mean() - w_arr[:, :, 2].mean()))

        # 6500K neutral daylight gains equal (1, 1, 1); 3000K boosts red over blue
        g6500 = kelvin_to_rgb_gains(6500.0)
        for v in g6500:
            self.assertAlmostEqual(v, 1.0, places=3)
        g3000 = kelvin_to_rgb_gains(3000.0)
        self.assertGreater(g3000[0], g3000[2])

        tf = RandomKelvinColorTemp(min_kelvin=2800.0, max_kelvin=3500.0, p=1.0, strength=0.85)
        gray = Image.new("RGB", (32, 32), color=(150, 150, 150))
        shifted = np.asarray(tf(gray), dtype=np.float32)
        self.assertGreater(float(shifted[:, :, 0].mean()), float(shifted[:, :, 2].mean()))


if __name__ == "__main__":
    unittest.main()
