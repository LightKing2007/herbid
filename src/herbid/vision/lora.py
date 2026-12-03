"""Pure-PyTorch LoRA injection, weight merging & WiSE-FT interpolation for DINOv2 / DINOv3 ViT backbones.

Zero external dependency (no `peft` required). After fine-tuning the top-N blocks,
`merge_and_extract_patch_state()` merges LoRA deltas directly back into the standard
Linear weights and exports a compact float16 partial state_dict (zero inference overhead).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.rank)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.lora_a = nn.Parameter(torch.empty((self.rank, base.in_features), dtype=base.weight.dtype, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.rank), dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.drop(x) @ self.lora_a.T) @ self.lora_b.T
        return out + self.scaling * delta

    def merged_linear(self) -> nn.Linear:
        """Return a standard nn.Linear with LoRA delta folded into weight (0ms inference overhead)."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta_w = (self.lora_b @ self.lora_a) * self.scaling
            merged.weight.copy_(self.base.weight + delta_w)
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def inject_lora_top_blocks(
    dinov2_wrapper: nn.Module,
    num_top_blocks: int = 4,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_submodules: Iterable[str] = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"),
) -> Tuple[List[nn.Parameter], List[str]]:
    """Freeze entire backbone, inject LoRA into top-N Transformer blocks, and unfreeze final norm."""
    for p in dinov2_wrapper.parameters():
        p.requires_grad = False

    vit = dinov2_wrapper.backbone
    blocks = getattr(vit, "blocks", None)
    if blocks is None:
        raise ValueError("Backbone does not expose `.blocks` Transformer layers.")

    total_blocks = len(blocks)
    start_idx = max(0, total_blocks - int(num_top_blocks))
    target_set = tuple(target_submodules)
    injected_names: List[str] = []

    for blk_idx in range(start_idx, total_blocks):
        blk = blocks[blk_idx]
        for sub_path in target_set:
            parts = sub_path.split(".")
            parent = blk
            for attr in parts[:-1]:
                parent = getattr(parent, attr)
            leaf_name = parts[-1]
            orig = getattr(parent, leaf_name)
            if isinstance(orig, nn.Linear):
                setattr(parent, leaf_name, LoRALinear(orig, rank=rank, alpha=alpha, dropout=dropout))
                injected_names.append(f"backbone.blocks.{blk_idx}.{sub_path}")

    # Also unfreeze final LayerNorm so output embedding scale adapts smoothly
    if hasattr(vit, "norm") and vit.norm is not None:
        for p in vit.norm.parameters():
            p.requires_grad = True
        injected_names.append("backbone.norm")

    trainable_params = [p for p in dinov2_wrapper.parameters() if p.requires_grad]
    return trainable_params, injected_names


def merge_and_extract_patch_state(
    dinov2_wrapper: nn.Module,
    num_top_blocks: int = 4,
) -> Dict[str, torch.Tensor]:
    """Fold all LoRA adapters back into standard nn.Linear and return float16 patch state_dict."""
    vit = dinov2_wrapper.backbone
    blocks = vit.blocks
    total_blocks = len(blocks)
    start_idx = max(0, total_blocks - int(num_top_blocks))

    patch_prefixes: List[str] = [f"backbone.blocks.{i}." for i in range(start_idx, total_blocks)]
    patch_prefixes.append("backbone.norm.")

    for blk_idx in range(start_idx, total_blocks):
        blk = blocks[blk_idx]
        for parent_name, leaf_name in (("attn", "qkv"), ("attn", "proj"), ("mlp", "fc1"), ("mlp", "fc2")):
            parent = getattr(blk, parent_name, None)
            if parent is None:
                continue
            mod = getattr(parent, leaf_name, None)
            if isinstance(mod, LoRALinear):
                setattr(parent, leaf_name, mod.merged_linear())

    full_sd = dinov2_wrapper.state_dict()
    patch_sd: Dict[str, torch.Tensor] = {}
    for k, v in full_sd.items():
        if any(k.startswith(pref) for pref in patch_prefixes):
            patch_sd[k] = v.detach().cpu().to(torch.float16)
    return patch_sd


def apply_backbone_patch(dinov2_wrapper: nn.Module, patch_sd: Dict[str, torch.Tensor]) -> None:
    """Apply saved float16 fine-tuned top-block weights onto a pretrained DINOv2/DINOv3 backbone."""
    casted = {k: v.float() for k, v in patch_sd.items()}
    dinov2_wrapper.load_state_dict(casted, strict=False)


def interpolate_backbone_patch(
    base_state_dict: Dict[str, torch.Tensor],
    patch_sd: Dict[str, torch.Tensor],
    lam: float = 0.65,
) -> Dict[str, torch.Tensor]:
    """WiSE-FT weight-space interpolation: W(lam) = (1 - lam) * W_base + lam * W_finetuned."""
    alpha = float(max(0.0, min(1.0, lam)))
    out: Dict[str, torch.Tensor] = {}
    for k, v in patch_sd.items():
        if k in base_state_dict:
            merged = (1.0 - alpha) * base_state_dict[k].detach().cpu().float() + alpha * v.detach().cpu().float()
            out[k] = merged.to(torch.float16)
        else:
            out[k] = v.detach().cpu().to(torch.float16)
    return out
