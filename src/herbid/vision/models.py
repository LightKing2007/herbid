"""L1/E fast dual-head classifier and L2/C fine-grained feature extractor (DINOv2 & DINOv3 via timm)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn

from herbid.config import PROJECT_ROOT

PRETRAINED_CACHE_DIR = PROJECT_ROOT / "models" / "pretrained"


def select_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_local_pretrained_weights(
    backbone_name: str,
    pretrained_dir: Path = PRETRAINED_CACHE_DIR,
) -> Optional[Path]:
    """Locate self-contained local pretrained weights under `models/pretrained/` if present."""
    if not pretrained_dir.is_dir():
        return None
    base_key = backbone_name.split(".")[0]
    candidates = [
        pretrained_dir / backbone_name / "model.safetensors",
        pretrained_dir / backbone_name / "pytorch_model.bin",
        pretrained_dir / base_key / "model.safetensors",
        pretrained_dir / base_key / "pytorch_model.bin",
        pretrained_dir / f"{backbone_name}.safetensors",
        pretrained_dir / f"{backbone_name}.pth",
        pretrained_dir / f"{backbone_name}.pt",
        pretrained_dir / f"{base_key}.safetensors",
        pretrained_dir / f"{base_key}.pth",
        pretrained_dir / f"{base_key}.pt",
    ]
    for p in candidates:
        if p.is_file():
            return p
    # Also check any single .safetensors/.pth inside a matching subdirectory
    for sub_name in (backbone_name, base_key):
        sub = pretrained_dir / sub_name
        if sub.is_dir():
            for ext in ("*.safetensors", "*.pth", "*.pt", "*.bin"):
                hits = sorted(sub.glob(ext))
                if hits:
                    return hits[0]
    return None


def _load_state_dict_file(weight_path: Path) -> dict:
    if weight_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(weight_path), device="cpu")
    obj = torch.load(weight_path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        for key in ("model", "state_dict", "teacher"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    return obj


class DualHeadEdgeNet(nn.Module):
    """L1/E MobileNetV3-Large / RepViT with fine herb head + optional coarse part head (ADR-01)."""

    def __init__(
        self,
        num_classes: int,
        num_parts: int = 0,
        backbone_name: str = "mobilenetv3_large_100",
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        import timm

        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        feat_dim = getattr(self.backbone, "head_hidden_size", None) or self.backbone.num_features
        self.drop = nn.Dropout(dropout)
        self.fine_head = nn.Linear(feat_dim, num_classes)
        self.part_head = nn.Linear(feat_dim, num_parts) if num_parts > 0 else None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        feats = self.backbone(x)
        dropped = self.drop(feats)
        fine_logits = self.fine_head(dropped)
        part_logits = self.part_head(dropped) if self.part_head is not None else None
        return fine_logits, part_logits, feats


class DINOv2FeatureBackbone(nn.Module):
    """L2/C universal ViT feature backbone (supports DINOv2 & DINOv3 + local self-contained weights)."""

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_dinov2.lvd142m",
        pretrained: bool = True,
        local_weights_path: Optional[Path] = None,
    ) -> None:
        super().__init__()
        import timm

        self.backbone_name = backbone_name
        local_path = Path(local_weights_path) if local_weights_path is not None else (
            resolve_local_pretrained_weights(backbone_name) if pretrained else None
        )
        self.loaded_local_weights: Optional[Path] = local_path

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=(pretrained and local_path is None),
            num_classes=0,
            dynamic_img_size=True,
        )
        if local_path is not None:
            sd = _load_state_dict_file(local_path)
            self.backbone.load_state_dict(sd, strict=False)

        self.feat_dim = getattr(self.backbone, "head_hidden_size", None) or self.backbone.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# Clean alias for V5 DINOv3/DINOv2 unified training and inference code
VisionFeatureBackbone = DINOv2FeatureBackbone
