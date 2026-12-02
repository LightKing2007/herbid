"""L1/E fast dual-head classifier and L2/C fine-grained feature extractor (timm + PyTorch)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


def select_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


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
    """L2/C frozen or fine-tuned DINOv2 backbone returning L2-normalizable embeddings."""

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_dinov2.lvd142m",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=True,
        )
        self.feat_dim = getattr(self.backbone, "head_hidden_size", None) or self.backbone.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
