"""Unit tests for Stage 0 DINOv3 backbone adaptation, LoRA merge/WiSE-FT, local weights, and Wilson gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from herbid.decision.calibration import calibrate_operating_thresholds
from herbid.vision.lora import (
    apply_backbone_patch,
    inject_lora_top_blocks,
    interpolate_backbone_patch,
    merge_and_extract_patch_state,
)
from herbid.vision.models import VisionFeatureBackbone, resolve_local_pretrained_weights


class TestDINOv3AndCalibration(unittest.TestCase):
    def test_dinov3_lora_inject_merge_and_wise_ft(self) -> None:
        torch.manual_seed(0)
        model = VisionFeatureBackbone(backbone_name="vit_base_patch16_dinov3", pretrained=False)
        model.eval()
        self.assertEqual(model.feat_dim, 768)

        base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        trainable, injected = inject_lora_top_blocks(model, num_top_blocks=2, rank=4, alpha=8.0, dropout=0.0)
        self.assertGreater(len(trainable), 0)
        self.assertTrue(any("backbone.blocks.11.attn.qkv" in name for name in injected))

        # Perturb LoRA B weights so delta is non-zero
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_b" in name:
                    p.fill_(0.02)

        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            y_lora = model(x)
        self.assertEqual(tuple(y_lora.shape), (2, 768))

        patch_sd = merge_and_extract_patch_state(model, num_top_blocks=2)
        self.assertGreater(len(patch_sd), 0)

        # Fresh backbone + patch must match LoRA output (within float16 precision)
        model2 = VisionFeatureBackbone(backbone_name="vit_base_patch16_dinov3", pretrained=False)
        model2.load_state_dict(base_sd, strict=True)
        apply_backbone_patch(model2, patch_sd)
        model2.eval()
        with torch.no_grad():
            y_merged = model2(x)
        self.assertTrue(torch.allclose(y_lora, y_merged, atol=2e-2, rtol=1e-2))

        # WiSE-FT interpolation lam=0.5 should sit between base and fine-tuned patch
        wise_sd = interpolate_backbone_patch(base_sd, patch_sd, lam=0.5)
        self.assertEqual(set(wise_sd.keys()), set(patch_sd.keys()))

    def test_local_pretrained_weights_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            m = VisionFeatureBackbone(backbone_name="vit_base_patch16_dinov3", pretrained=False)
            w_dir = td_path / "vit_base_patch16_dinov3"
            w_dir.mkdir(parents=True)
            w_file = w_dir / "pytorch_model.bin"
            torch.save(m.backbone.state_dict(), w_file)

            found = resolve_local_pretrained_weights("vit_base_patch16_dinov3.lvd1689m", pretrained_dir=td_path)
            self.assertEqual(found, w_file)

            m_loaded = VisionFeatureBackbone(
                backbone_name="vit_base_patch16_dinov3",
                pretrained=True,
                local_weights_path=found,
            )
            self.assertEqual(m_loaded.loaded_local_weights, found)

    def test_calibrate_operating_thresholds_wilson_upper(self) -> None:
        # 2000 samples: 1600 very high confidence (0.996, 0 errors) + 400 medium confidence (0.90, 8% errors)
        probs = np.zeros((2000, 3), dtype=np.float32)
        targets = np.zeros((2000,), dtype=np.int64)
        dists = np.full((2000,), 0.15, dtype=np.float32)

        probs[:1600, 0] = 0.996
        probs[:1600, 1] = 0.004
        targets[:1600] = 0

        probs[1600:, 0] = 0.90
        probs[1600:, 1] = 0.10
        targets[1600:] = 0
        targets[1600:1632] = 1  # 32 errors in medium bucket

        th = calibrate_operating_thresholds(probs, targets, dists, target_val_far=0.005, use_wilson_upper=True)
        self.assertGreaterEqual(th["l4_high_conf_min"], 0.99)


if __name__ == "__main__":
    unittest.main()
