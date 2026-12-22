"""Safe, pickle-free model bundle I/O (`weights.safetensors` + `manifest.json`).

Directory layout for a safe HerbID model bundle (`models/<model_id>/`):
  - `weights.safetensors`: pure numeric tensors (merged LoRA/WiSE-FT backbone patch,
    classifier head weights, train-only k-NN normalized embeddings and integer labels).
  - `manifest.json`: human-readable UTF-8 metadata (labels, train_paths, calibration
    parameters, thresholds, backbone name, head hyperparameters).

Eliminates pickle deserialization code-execution risk while keeping optional read-only
fallback for legacy `.pkl` files during migration or offline tests.
"""

from __future__ import annotations

import datetime
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

MANIFEST_NAME = "manifest.json"
WEIGHTS_NAME = "weights.safetensors"
SCHEMA_VERSION = "3.0-safetensors"


def resolve_bundle_path(path: Path) -> Path:
    """Resolve a bundle path: accepts directory, manifest.json, or legacy .pkl."""
    p = Path(path)
    if p.is_dir() and (p / MANIFEST_NAME).is_file():
        return p
    if p.is_file() and p.name == MANIFEST_NAME:
        return p.parent
    if p.is_file():
        return p
    # If caller passed `.../herbid_v5.2_....pkl` but migrated to `.../herbid_v5.2_.../`
    if p.suffix == ".pkl":
        alt_dir = p.with_suffix("")
        if alt_dir.is_dir() and (alt_dir / MANIFEST_NAME).is_file():
            return alt_dir
    return p


def discover_safe_bundles(bundle_dir: Path) -> List[Dict[str, Any]]:
    """Discover all HerbID bundles in `models/` (prefers safe safetensors dirs over legacy .pkl)."""
    if not bundle_dir.is_dir():
        return []
    found: Dict[str, Dict[str, Any]] = {}

    # 1. Safe safetensors bundle directories: models/herbid_*/manifest.json
    for d in sorted(bundle_dir.iterdir()):
        if not d.is_dir() or not d.name.startswith("herbid_"):
            continue
        mf = d / MANIFEST_NAME
        wf = d / WEIGHTS_NAME
        if mf.is_file() and wf.is_file():
            size_bytes = wf.stat().st_size + mf.stat().st_size
            found[d.name] = {
                "dataset": d.name,
                "filename": f"{d.name}/{WEIGHTS_NAME}",
                "format": "safetensors",
                "size_mb": round(size_bytes / 1048576, 2),
                "path": d,
            }

    # 2. Legacy .pkl fallback (only if no safe directory with same stem exists)
    for p in sorted(bundle_dir.glob("herbid_*.pkl")):
        if "_l4_decision_" in p.name:
            continue
        if p.stem not in found:
            found[p.stem] = {
                "dataset": p.stem,
                "filename": p.name,
                "format": "pickle",
                "size_mb": round(p.stat().st_size / 1048576, 2),
                "path": p,
            }

    return list(found.values())


def save_safe_bundle(bundle_dir: Path, bundle_obj: Dict[str, Any]) -> Path:
    """Persist a HerbID bundle safely as `weights.safetensors` + `manifest.json` (zero pickle)."""
    out_dir = Path(bundle_dir)
    if out_dir.suffix == ".pkl":
        out_dir = out_dir.with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)

    tensors: Dict[str, torch.Tensor] = {}

    # 1. Train-only k-NN reference bank
    emb_np = np.asarray(bundle_obj["train_embeds_norm"], dtype=np.float16)
    y_np = np.asarray(bundle_obj["train_y"], dtype=np.int64)
    tensors["bank.train_embeds_norm"] = torch.from_numpy(np.ascontiguousarray(emb_np))
    tensors["bank.train_y"] = torch.from_numpy(np.ascontiguousarray(y_np))

    # 2. Optional merged backbone LoRA/WiSE-FT patch
    patch_sd = bundle_obj.get("backbone_patch_state_dict") or {}
    for k, v in patch_sd.items():
        t = v.detach().cpu() if isinstance(v, torch.Tensor) else torch.as_tensor(v)
        tensors[f"backbone_patch.{k}"] = t.to(torch.float16).contiguous()

    # 3. Classifier head tensors & metadata
    clf = bundle_obj["clf"]
    head_name = type(clf).__name__
    head_meta: Dict[str, Any] = {"type": head_name}

    if head_name == "ResidualMLPCosineHead":
        for attr in ("w1", "b1", "w2", "b2", "ln_weight", "ln_bias", "cls_weight"):
            arr = np.ascontiguousarray(np.asarray(getattr(clf, attr), dtype=np.float32))
            tensors[f"head.{attr}"] = torch.from_numpy(arr)
        head_meta["scale"] = float(clf.scale)
        head_meta["res_alpha"] = float(clf.res_alpha)
        head_meta["num_sub_centers"] = int(getattr(clf, "num_sub_centers", 1))
    elif head_name == "CosineLogitHead":
        tensors["head.weight"] = torch.from_numpy(np.ascontiguousarray(np.asarray(clf.weight, dtype=np.float32)))
        head_meta["scale"] = float(clf.scale)
    elif head_name == "LinearLogitHead":
        tensors["head.weight"] = torch.from_numpy(np.ascontiguousarray(np.asarray(clf.weight, dtype=np.float32)))
        tensors["head.bias"] = torch.from_numpy(np.ascontiguousarray(np.asarray(clf.bias, dtype=np.float32)))
    elif hasattr(clf, "coef_") and hasattr(clf, "intercept_"):
        # Support sklearn LogisticRegression cleanly as LinearLogitHead without pickle!
        head_meta["type"] = "LinearLogitHead"
        coef = np.ascontiguousarray(np.asarray(clf.coef_, dtype=np.float32))
        inter = np.ascontiguousarray(np.asarray(clf.intercept_, dtype=np.float32))
        if coef.shape[0] == 1:
            # Binary sklearn LogisticRegression stores 1 row; expand to 2 logits [-z, +z]
            coef = np.vstack([-coef, coef])
            inter = np.concatenate([-inter, inter])
        tensors["head.weight"] = torch.from_numpy(coef)
        tensors["head.bias"] = torch.from_numpy(inter)
    else:
        raise TypeError(f"Unsupported classifier head for safe safetensors export: {head_name}")

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": str(bundle_obj.get("created_at") or datetime.datetime.now().isoformat()),
        "dataset": str(bundle_obj.get("dataset") or out_dir.name),
        "dataset_root_rel": str(bundle_obj.get("dataset_root_rel", ".")),
        "backbone_name": str(bundle_obj["backbone_name"]),
        "img_size": int(bundle_obj["img_size"]),
        "head": head_meta,
        "temperature": float(bundle_obj["temperature"]),
        "alpha_retrieval": float(bundle_obj["alpha_retrieval"]),
        "post_fusion_temp": float(bundle_obj.get("post_fusion_temp", 1.0)),
        "knn_k": int(bundle_obj.get("knn_k", 7)),
        "knn_tau": float(bundle_obj.get("knn_tau", 0.04)),
        "use_color_constancy": bool(bundle_obj.get("use_color_constancy", False)),
        "thresholds": dict(bundle_obj["thresholds"]),
        "labels": list(bundle_obj["labels"]),
        "train_paths": list(bundle_obj["train_paths"]),
    }

    # Atomic-style writes
    weights_tmp = out_dir / f".{WEIGHTS_NAME}.tmp"
    manifest_tmp = out_dir / f".{MANIFEST_NAME}.tmp"
    safetensors_save_file(tensors, str(weights_tmp))
    manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    weights_tmp.replace(out_dir / WEIGHTS_NAME)
    manifest_tmp.replace(out_dir / MANIFEST_NAME)
    return out_dir


def load_bundle(path: Path) -> Dict[str, Any]:
    """Load a HerbID bundle from a safe safetensors directory or legacy .pkl file."""
    from herbid.vision.single_image import CosineLogitHead, LinearLogitHead, ResidualMLPCosineHead, _BundleUnpickler

    resolved = resolve_bundle_path(path)
    if resolved.is_dir():
        mf_path = resolved / MANIFEST_NAME
        wf_path = resolved / WEIGHTS_NAME
        if not mf_path.is_file() or not wf_path.is_file():
            raise FileNotFoundError(f"Safe bundle incomplete under {resolved}")

        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
        tensors = safetensors_load_file(str(wf_path), device="cpu")

        # Reconstruct backbone patch dict if present
        patch_sd: Dict[str, torch.Tensor] = {}
        pref = "backbone_patch."
        for k, v in tensors.items():
            if k.startswith(pref):
                patch_sd[k[len(pref):]] = v

        # Reconstruct classifier head
        hmeta = manifest["head"]
        htype = hmeta["type"]
        if htype == "ResidualMLPCosineHead":
            clf: Any = ResidualMLPCosineHead(
                w1=tensors["head.w1"].numpy(),
                b1=tensors["head.b1"].numpy(),
                w2=tensors["head.w2"].numpy(),
                b2=tensors["head.b2"].numpy(),
                ln_weight=tensors["head.ln_weight"].numpy(),
                ln_bias=tensors["head.ln_bias"].numpy(),
                cls_weight=tensors["head.cls_weight"].numpy(),
                scale=float(hmeta["scale"]),
                res_alpha=float(hmeta.get("res_alpha", 0.5)),
                num_sub_centers=int(hmeta.get("num_sub_centers", 1)),
            )
        elif htype == "CosineLogitHead":
            clf = CosineLogitHead(
                weight=tensors["head.weight"].numpy(),
                scale=float(hmeta.get("scale", 16.0)),
            )
        elif htype == "LinearLogitHead":
            clf = LinearLogitHead(
                weight=tensors["head.weight"].numpy(),
                bias=tensors["head.bias"].numpy(),
            )
        else:
            raise ValueError(f"Unknown head type in manifest: {htype}")

        return {
            "schema_version": manifest.get("schema_version", SCHEMA_VERSION),
            "created_at": manifest.get("created_at"),
            "dataset": manifest["dataset"],
            "dataset_root_rel": manifest.get("dataset_root_rel", "."),
            "backbone_name": manifest["backbone_name"],
            **({"backbone_patch_state_dict": patch_sd} if patch_sd else {}),
            "img_size": int(manifest["img_size"]),
            "labels": list(manifest["labels"]),
            "train_embeds_norm": tensors["bank.train_embeds_norm"].numpy(),
            "train_y": tensors["bank.train_y"].numpy(),
            "train_paths": list(manifest["train_paths"]),
            "clf": clf,
            "temperature": float(manifest["temperature"]),
            "alpha_retrieval": float(manifest["alpha_retrieval"]),
            "post_fusion_temp": float(manifest.get("post_fusion_temp", 1.0)),
            "knn_k": int(manifest.get("knn_k", 7)),
            "knn_tau": float(manifest.get("knn_tau", 0.04)),
            "use_color_constancy": bool(manifest.get("use_color_constancy", False)),
            "thresholds": dict(manifest["thresholds"]),
        }

    # Legacy .pkl fallback
    with resolved.open("rb") as f:
        return _BundleUnpickler(f).load()
