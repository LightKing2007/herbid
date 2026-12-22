"""Single-image TCM decoction piece identifier (L0 QC + DINOv2 multi-crop + classifier/retrieval fusion).

Designed for the pharmacy electronic-scale single-photo scenario:
- Zero interactive Q&A (no odor/taste follow-up required).
- 100% local & free (Apple M4 MPS / CPU).
- Combines full-frame + automatic center-crop zoom, calibrated linear head,
  train-only k-NN cosine retrieval, and conservative auto-accept / reject gating.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from torchvision import transforms

from herbid.config import PROJECT_ROOT, assert_dataset_allowed
from herbid.data.splits import SplitRecord, load_splits, validate_splits_no_leakage
from herbid.decision.calibration import (
    PostFusionCalibrator,
    TemperatureScaler,
    calibrate_fused_probs,
    calibrate_operating_thresholds,
)
from herbid.eval.metrics import (
    brier_score,
    expected_calibration_error,
    far_with_upper_bound,
    macro_f1,
    risk_coverage_aurc,
    topk_accuracy,
)
from herbid.vision.bundle_io import load_bundle, resolve_bundle_path, save_safe_bundle
from herbid.vision.color import apply_shades_of_gray
from herbid.vision.models import DINOv2FeatureBackbone, select_device

DEFAULT_BUNDLE_DIR = PROJECT_ROOT / "models"


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        n = float(np.linalg.norm(x))
        return x / max(n, 1e-12)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class LinearLogitHead:
    """Lightweight numpy linear head (`X @ W.T + b`), API-compatible with sklearn decision_function."""

    def __init__(self, weight: np.ndarray, bias: np.ndarray) -> None:
        self.weight = np.asarray(weight, dtype=np.float32)
        self.bias = np.asarray(bias, dtype=np.float32)

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        return arr @ self.weight.T + self.bias


class CosineLogitHead:
    """L2-normalized cosine classifier head (`scale * (X_norm @ W_norm.T)`), immune to class-norm bias."""

    def __init__(self, weight: np.ndarray, scale: float = 16.0) -> None:
        self.weight = _l2_normalize(np.asarray(weight, dtype=np.float32))
        self.scale = float(scale)

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        x_norm = _l2_normalize(np.asarray(x, dtype=np.float32))
        return self.scale * (x_norm @ self.weight.T)


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


class ResidualMLPCosineHead:
    """Lightweight numpy residual MLP adapter + L2-normalized cosine head (zero torch runtime dependency)."""

    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        ln_weight: np.ndarray,
        ln_bias: np.ndarray,
        cls_weight: np.ndarray,
        scale: float = 16.0,
        res_alpha: float = 0.5,
        num_sub_centers: int = 1,
    ) -> None:
        self.w1 = np.asarray(w1, dtype=np.float32)
        self.b1 = np.asarray(b1, dtype=np.float32)
        self.w2 = np.asarray(w2, dtype=np.float32)
        self.b2 = np.asarray(b2, dtype=np.float32)
        self.ln_weight = np.asarray(ln_weight, dtype=np.float32)
        self.ln_bias = np.asarray(ln_bias, dtype=np.float32)
        self.cls_weight = _l2_normalize(np.asarray(cls_weight, dtype=np.float32))
        self.scale = float(scale)
        self.res_alpha = float(res_alpha)
        self.num_sub_centers = int(max(1, num_sub_centers))

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        x_norm = _l2_normalize(np.asarray(x, dtype=np.float32))
        mean = np.mean(x_norm, axis=-1, keepdims=True)
        var = np.var(x_norm, axis=-1, keepdims=True)
        h = (x_norm - mean) / np.sqrt(var + 1e-5)
        h = h * self.ln_weight + self.ln_bias
        h = _gelu_np(h @ self.w1.T + self.b1)
        delta = h @ self.w2.T + self.b2
        adapted = _l2_normalize(x_norm + self.res_alpha * delta)
        k_sub = int(getattr(self, "num_sub_centers", 1))
        sims = adapted @ self.cls_weight.T
        if k_sub > 1:
            num_classes = self.cls_weight.shape[0] // k_sub
            sims = np.max(sims.reshape(sims.shape[0], num_classes, k_sub), axis=-1)
        return self.scale * sims


def _fit_torch_residual_mlp_cosine_head(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    val_emb: np.ndarray,
    val_y: np.ndarray,
    num_classes: int,
    device: torch.device,
    hidden_dim: int = 768,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 2e-3,
    weight_decay: float = 2e-4,
    dropout: float = 0.25,
    label_smoothing: float = 0.03,
    logit_adj_tau: float = 0.15,
    res_alpha: float = 0.5,
    num_sub_centers: int = 1,
    verbose: bool = True,
) -> ResidualMLPCosineHead:
    """Train residual MLP feature adapter + (Sub-Center) Cosine classifier with Logit Adjustment."""
    dim = train_emb.shape[1]
    k_sub = max(1, int(num_sub_centers))
    init_w = np.zeros((num_classes * k_sub, dim), dtype=np.float32)
    counts = np.bincount(train_y, minlength=num_classes).astype(np.float32)
    rng = np.random.default_rng(42)
    for c in range(num_classes):
        mask = train_y == c
        if not np.any(mask):
            continue
        pts = _l2_normalize(train_emb[mask])
        mean_vec = _l2_normalize(np.mean(pts, axis=0))
        if k_sub == 1:
            init_w[c] = mean_vec
        else:
            if len(pts) >= k_sub:
                chosen = [int(rng.integers(0, len(pts)))]
                for _ in range(1, k_sub):
                    sims = pts @ pts[chosen].T
                    min_sim = np.max(sims, axis=1)
                    chosen.append(int(np.argmin(min_sim)))
                centers = pts[chosen].copy()
                for _ in range(5):
                    assign = np.argmax(pts @ centers.T, axis=1)
                    for j in range(k_sub):
                        sub_m = assign == j
                        if np.any(sub_m):
                            centers[j] = _l2_normalize(np.mean(pts[sub_m], axis=0))
                init_w[c * k_sub : (c + 1) * k_sub] = centers
            else:
                for j in range(k_sub):
                    noise = rng.normal(0.0, 0.02, size=dim).astype(np.float32) if j > 0 else 0.0
                    init_w[c * k_sub + j] = _l2_normalize(mean_vec + noise)

    ln = torch.nn.LayerNorm(dim).to(device)
    fc1 = torch.nn.Linear(dim, hidden_dim).to(device)
    drop = torch.nn.Dropout(dropout)
    fc2 = torch.nn.Linear(hidden_dim, dim).to(device)
    torch.nn.init.zeros_(fc2.bias)
    torch.nn.init.normal_(fc2.weight, std=1e-3)
    cls_weight = torch.nn.Parameter(torch.from_numpy(init_w).to(device))
    log_scale = torch.nn.Parameter(torch.tensor(np.log(16.0), dtype=torch.float32, device=device))

    params = list(ln.parameters()) + list(fc1.parameters()) + list(fc2.parameters()) + [cls_weight, log_scale]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    priors = np.clip(counts / max(float(np.sum(counts)), 1.0), 1e-8, 1.0)
    log_prior = torch.from_numpy((logit_adj_tau * np.log(priors)).astype(np.float32)).to(device)

    x_tr = torch.from_numpy(_l2_normalize(train_emb))
    y_tr = torch.from_numpy(train_y)
    x_va = torch.from_numpy(_l2_normalize(val_emb)).to(device)
    n = len(train_emb)

    best_acc = -1.0
    best_snapshot: Optional[Dict[str, Any]] = None

    def _forward(xb: torch.Tensor, training: bool) -> torch.Tensor:
        h = ln(xb)
        h = torch.nn.functional.gelu(fc1(h))
        if training:
            h = drop(h)
        delta = fc2(h)
        adapted = torch.nn.functional.normalize(xb + res_alpha * delta, dim=1)
        w_norm = torch.nn.functional.normalize(cls_weight, dim=1)
        scale = torch.clamp(log_scale.exp(), 4.0, 40.0)
        sims = adapted @ w_norm.T
        if k_sub > 1:
            sims = sims.view(sims.shape[0], num_classes, k_sub).max(dim=-1).values
        return scale * sims

    for ep in range(1, epochs + 1):
        ln.train(); fc1.train(); fc2.train()
        perm = torch.randperm(n)
        tot_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            opt.zero_grad()
            logits = _forward(xb, training=True) + log_prior
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(idx)
        sched.step()

        ln.eval(); fc1.eval(); fc2.eval()
        with torch.no_grad():
            va_pred = _forward(x_va, training=False).argmax(dim=1).cpu().numpy()
            va_acc = float(np.mean(va_pred == val_y))
        if va_acc > best_acc:
            best_acc = va_acc
            best_snapshot = {
                "w1": fc1.weight.detach().cpu().numpy().copy(),
                "b1": fc1.bias.detach().cpu().numpy().copy(),
                "w2": fc2.weight.detach().cpu().numpy().copy(),
                "b2": fc2.bias.detach().cpu().numpy().copy(),
                "ln_weight": ln.weight.detach().cpu().numpy().copy(),
                "ln_bias": ln.bias.detach().cpu().numpy().copy(),
                "cls_weight": torch.nn.functional.normalize(cls_weight.detach(), dim=1).cpu().numpy().copy(),
                "scale": float(torch.clamp(log_scale.detach().exp(), 4.0, 40.0).cpu().item()),
            }
        if verbose and (ep == 1 or ep % 5 == 0 or ep == epochs):
            print(
                f"[res_mlp_cosine] ep {ep:02d}/{epochs} | loss={tot_loss / n:.4f} | val_top1={va_acc:.4f} | best={best_acc:.4f}",
                flush=True,
            )

    assert best_snapshot is not None
    return ResidualMLPCosineHead(
        w1=best_snapshot["w1"],
        b1=best_snapshot["b1"],
        w2=best_snapshot["w2"],
        b2=best_snapshot["b2"],
        ln_weight=best_snapshot["ln_weight"],
        ln_bias=best_snapshot["ln_bias"],
        cls_weight=best_snapshot["cls_weight"],
        scale=best_snapshot["scale"],
        res_alpha=res_alpha,
        num_sub_centers=k_sub,
    )


def _fit_torch_cosine_head(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    val_emb: np.ndarray,
    val_y: np.ndarray,
    num_classes: int,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 1024,
    lr: float = 0.05,
    logit_adj_tau: float = 0.5,
) -> CosineLogitHead:
    """Cosine classifier with Logit Adjustment for long-tail robustness across heterogeneous sources."""
    dim = train_emb.shape[1]
    init_w = np.zeros((num_classes, dim), dtype=np.float32)
    counts = np.bincount(train_y, minlength=num_classes).astype(np.float32)
    for c in range(num_classes):
        mask = train_y == c
        if np.any(mask):
            init_w[c] = _l2_normalize(np.mean(train_emb[mask], axis=0))

    weight = torch.nn.Parameter(torch.from_numpy(init_w).to(device))
    log_scale = torch.nn.Parameter(torch.tensor(np.log(16.0), dtype=torch.float32, device=device))
    opt = torch.optim.AdamW([weight, log_scale], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    priors = np.clip(counts / max(float(np.sum(counts)), 1.0), 1e-8, 1.0)
    log_prior = torch.from_numpy((logit_adj_tau * np.log(priors)).astype(np.float32)).to(device)

    x_tr = torch.from_numpy(_l2_normalize(train_emb))
    y_tr = torch.from_numpy(train_y)
    x_va = torch.from_numpy(_l2_normalize(val_emb)).to(device)
    n = len(train_emb)

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n)
        tot_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            opt.zero_grad()
            w_norm = torch.nn.functional.normalize(weight, dim=1)
            scale = torch.clamp(log_scale.exp(), 4.0, 40.0)
            logits = scale * (xb @ w_norm.T) + log_prior
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(idx)
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            with torch.no_grad():
                w_norm = torch.nn.functional.normalize(weight, dim=1)
                va_pred = (x_va @ w_norm.T).argmax(dim=1).cpu().numpy()
                va_acc = float(np.mean(va_pred == val_y))
            print(
                f"[cosine_head] epoch {ep:02d}/{epochs} | loss={tot_loss / n:.4f} | val_top1={va_acc:.4f} | scale={float(log_scale.detach().exp().item()):.1f}",
                flush=True,
            )

    w_np = torch.nn.functional.normalize(weight.detach(), dim=1).cpu().numpy().astype(np.float32)
    scale_val = float(torch.clamp(log_scale.detach().exp(), 4.0, 40.0).cpu().item())
    return CosineLogitHead(w_np, scale=scale_val)


def _knn_class_probs(
    query_embeds: np.ndarray,
    train_embeds_norm: np.ndarray,
    train_y: np.ndarray,
    num_classes: int,
    k: int = 15,
    tau: float = 0.07,
    chunk_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute memory-safe chunked temperature-weighted k-NN cosine retrieval probabilities."""
    q_all = _l2_normalize(query_embeds)
    n_q = q_all.shape[0]
    k_eff = min(k, train_embeds_norm.shape[0])

    probs = np.zeros((n_q, num_classes), dtype=np.float32)
    min_dists = np.zeros((n_q,), dtype=np.float32)
    all_idxs = np.zeros((n_q, k_eff), dtype=np.int64)

    for start in range(0, n_q, chunk_size):
        end = min(n_q, start + chunk_size)
        q = q_all[start:end]
        sim_mat = q @ train_embeds_norm.T  # [chunk, N_train]
        idxs = np.argpartition(-sim_mat, kth=k_eff - 1, axis=1)[:, :k_eff]
        rows = np.arange(end - start)[:, None]
        part_sims = sim_mat[rows, idxs]
        order = np.argsort(-part_sims, axis=1)
        idxs = idxs[rows, order]
        sims = part_sims[rows, order]

        for local_i in range(end - start):
            gi = start + local_i
            w = np.exp((sims[local_i] - np.max(sims[local_i])) / max(tau, 1e-4))
            for j in range(k_eff):
                probs[gi, int(train_y[idxs[local_i, j]])] += float(w[j])
            probs[gi] /= max(float(np.sum(probs[gi])), 1e-12)
        min_dists[start:end] = np.clip(1.0 - sims[:, 0], 0.0, 1.0).astype(np.float32)
        all_idxs[start:end] = idxs

    return probs, min_dists, all_idxs


def _make_dual_views(img: Image.Image, img_size: int = 224) -> Tuple[Image.Image, Image.Image]:
    """Create EXIF-corrected full view + automatic center-zoom view (65% crop) for texture inspection."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    w, h = rgb.size
    crop_w, crop_h = max(1, int(w * 0.65)), max(1, int(h * 0.65))
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    zoom = rgb.crop((left, top, left + crop_w, top + crop_h))
    return rgb, zoom


def _eval_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


@dataclass
class SingleImagePrediction:
    decision_state: str  # AUTO_SUGGEST | REJECT_TO_PHARMACIST
    reason: str
    candidates: List[Dict[str, Any]]
    nearest_references: List[Dict[str, Any]]
    min_cosine_dist: float
    latency_ms: float
    advisory_notice: str = "仅供药房辅助核对，不可替代执业药师人工签认。"


class _BundleUnpickler(pickle.Unpickler):
    """兼容从 `python -m herbid.vision.single_image` 或寻优脚本保存的自定义分类头模型包。"""

    def find_class(self, module: str, name: str) -> Any:
        if name == "LinearLogitHead":
            return LinearLogitHead
        if name == "CosineLogitHead":
            return CosineLogitHead
        if name == "ResidualMLPCosineHead":
            return ResidualMLPCosineHead
        return super().find_class(module, name)


class SingleImageHerbIdentifier:
    """Runnable single-image identifier backed by a saved DINOv2 + retrieval bundle."""

    def __init__(self, bundle_path: Path, device: Optional[str] = None) -> None:
        self.bundle_path = resolve_bundle_path(Path(bundle_path))
        self.bundle: Dict[str, Any] = load_bundle(self.bundle_path)
        self.device = select_device(device)
        self.img_size: int = int(self.bundle["img_size"])
        self.tf = _eval_transform(self.img_size)
        self.labels: List[str] = list(self.bundle["labels"])
        self.train_embeds_norm: np.ndarray = np.asarray(self.bundle["train_embeds_norm"], dtype=np.float32)
        self.train_y: np.ndarray = np.asarray(self.bundle["train_y"], dtype=np.int64)
        self.train_paths: List[str] = list(self.bundle["train_paths"])
        self.dataset_root: Path = PROJECT_ROOT / self.bundle["dataset_root_rel"]
        self.clf: Any = self.bundle["clf"]
        self.scaler = TemperatureScaler(temperature=float(self.bundle["temperature"]))
        self.alpha_retrieval: float = float(self.bundle["alpha_retrieval"])
        self.post_fusion_temp: float = float(self.bundle.get("post_fusion_temp", 1.0))
        self.knn_k: int = int(self.bundle.get("knn_k", 15))
        self.knn_tau: float = float(self.bundle.get("knn_tau", 0.07))
        self.use_color_constancy: bool = bool(self.bundle.get("use_color_constancy", False))
        self.thresholds: Dict[str, float] = dict(self.bundle["thresholds"])
        self.backbone_name: str = str(self.bundle["backbone_name"])
        self._model: Optional[DINOv2FeatureBackbone] = None

    def _get_model(self) -> DINOv2FeatureBackbone:
        if self._model is None:
            m = DINOv2FeatureBackbone(backbone_name=self.backbone_name, pretrained=True)
            patch_sd = self.bundle.get("backbone_patch_state_dict")
            if patch_sd:
                from herbid.vision.lora import apply_backbone_patch

                apply_backbone_patch(m, patch_sd)
            m = m.to(self.device)
            m.eval()
            self._model = m
        return self._model

    @torch.no_grad()
    def _encode_dual_view(self, image_input: Union[Path, Image.Image]) -> np.ndarray:
        if isinstance(image_input, Image.Image):
            src_im = apply_shades_of_gray(image_input) if self.use_color_constancy else image_input
            full_im, zoom_im = _make_dual_views(src_im, self.img_size)
        else:
            with Image.open(image_input) as im:
                src_im = apply_shades_of_gray(im) if self.use_color_constancy else im
                full_im, zoom_im = _make_dual_views(src_im, self.img_size)
        batch = torch.stack([self.tf(full_im), self.tf(zoom_im)], dim=0).to(self.device)
        use_amp = self.device.type in {"mps", "cuda"}
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
            feats = self._get_model()(batch).float().cpu().numpy()
        # Weighted fusion of full-frame (0.65) + automatic center zoom (0.35)
        fused = 0.65 * _l2_normalize(feats[0]) + 0.35 * _l2_normalize(feats[1])
        return _l2_normalize(fused)[None, :]

    def predict(self, image_input: Union[Path, Image.Image], top_k: int = 5) -> SingleImagePrediction:
        t0 = time.perf_counter()
        if not isinstance(image_input, Image.Image):
            image_input = Path(image_input)

        q_emb = self._encode_dual_view(image_input)
        logits = self.clf.decision_function(q_emb)
        clf_probs = self.scaler.predict_proba(logits)
        ret_probs, min_dists, nn_idxs = _knn_class_probs(
            q_emb,
            self.train_embeds_norm,
            self.train_y,
            num_classes=len(self.labels),
            k=self.knn_k,
            tau=self.knn_tau,
        )

        alpha = self.alpha_retrieval
        fused_raw = (1.0 - alpha) * clf_probs + alpha * ret_probs
        fused_probs = calibrate_fused_probs(fused_raw, temperature=self.post_fusion_temp)
        row = fused_probs[0]
        order = np.argsort(-row)

        top1_p = float(row[order[0]])
        top2_p = float(row[order[1]]) if len(order) > 1 else 0.0
        margin = top1_p - top2_p
        min_dist = float(min_dists[0])

        candidates = []
        for idx in order[:top_k]:
            i = int(idx)
            candidates.append(
                {
                    "name": self.labels[i],
                    "fused_prob": round(float(row[i]), 4),
                    "classifier_prob": round(float(clf_probs[0, i]), 4),
                    "retrieval_prob": round(float(ret_probs[0, i]), 4),
                }
            )

        nearest_refs = []
        for pos in nn_idxs[0][:3]:
            p_idx = int(pos)
            sim = float(np.dot(q_emb[0], self.train_embeds_norm[p_idx]))
            nearest_refs.append(
                {
                    "label": self.labels[int(self.train_y[p_idx])],
                    "rel_path": self.train_paths[p_idx],
                    "similarity": round(sim, 4),
                }
            )

        if (
            top1_p >= self.thresholds["l4_high_conf_min"]
            and margin >= self.thresholds["l4_margin_min"]
        ):
            state = "AUTO_SUGGEST"
            reason = "高置信且前两名分差明确，可建议放行"
        else:
            state = "REJECT_TO_PHARMACIST"
            reasons = []
            if top1_p < self.thresholds["l4_high_conf_min"]:
                reasons.append(f"综合置信度偏低({top1_p:.2f} < {self.thresholds['l4_high_conf_min']:.2f})")
            if margin < self.thresholds["l4_margin_min"]:
                reasons.append(f"前两名分差过小({margin:.2f} < {self.thresholds['l4_margin_min']:.2f})")
            reason = "；".join(reasons) or "未达自动放行门槛，请药师人工复核"

        return SingleImagePrediction(
            decision_state=state,
            reason=reason,
            candidates=candidates,
            nearest_references=nearest_refs,
            min_cosine_dist=round(min_dist, 4),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )


def build_and_eval_single_image_bundle(
    dataset_name: str = "nbtcm",
    track: str = "B",
    backbone_name: str = "vit_small_patch14_dinov2.lvd142m",
    alpha_retrieval: float = 0.55,
    batch_size: int = 32,
    img_size: int = 224,
    out_bundle: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train, calibrate, evaluate, and save a ready-to-serve single-image inference bundle."""
    meta = assert_dataset_allowed(dataset_name, track=track)
    root_dir = PROJECT_ROOT / meta["root_dir"]
    splits_csv = PROJECT_ROOT / meta["splits_csv"]
    records = load_splits(
        splits_csv,
        path_col=meta["path_col"],
        label_col=meta["label_col"],
        split_col=meta["split_col"],
        group_col=meta.get("group_col"),
        part_col=meta.get("part_col"),
        domain_col=meta.get("domain_col"),
    )
    leak = validate_splits_no_leakage(records)
    if not leak["ok"]:
        raise RuntimeError(f"Leakage detected: {leak}")

    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split in {"val", "valid"}]
    test_recs = [r for r in records if r.split == "test"]
    labels = sorted({r.label for r in records})
    label_to_idx = {c: i for i, c in enumerate(labels)}

    device = select_device()
    model = DINOv2FeatureBackbone(backbone_name=backbone_name, pretrained=True).to(device)
    model.eval()
    tf = _eval_transform(img_size)

    @torch.no_grad()
    def encode_records(recs: Sequence[SplitRecord], dual_view: bool, tag: str) -> Tuple[np.ndarray, np.ndarray, float]:
        embs: List[np.ndarray] = []
        ys: List[int] = []
        t0 = time.perf_counter()
        buf: List[torch.Tensor] = []

        def flush_buf() -> None:
            if not buf:
                return
            xb = torch.stack(buf, dim=0).to(device)
            feats = model(xb).cpu().numpy()
            if dual_view:
                feats = feats.reshape(-1, 2, feats.shape[-1])
                f0 = _l2_normalize(feats[:, 0, :])
                f1 = _l2_normalize(feats[:, 1, :])
                fused = _l2_normalize(0.65 * f0 + 0.35 * f1)
                embs.append(fused)
            else:
                embs.append(_l2_normalize(feats))
            buf.clear()

        for rec in recs:
            with Image.open(root_dir / rec.path) as im:
                if dual_view:
                    full_im, zoom_im = _make_dual_views(im, img_size)
                    buf.append(tf(full_im))
                    buf.append(tf(zoom_im))
                else:
                    buf.append(tf(im.convert("RGB")))
            ys.append(label_to_idx[rec.label])
            if len(buf) >= batch_size * (2 if dual_view else 1):
                flush_buf()
        flush_buf()
        dt = time.perf_counter() - t0
        ms = dt * 1000.0 / max(1, len(recs))
        print(f"[single_image/{dataset_name}] {tag}: {len(recs)} imgs in {dt:.1f}s ({ms:.1f} ms/img, device={device})", flush=True)
        return np.concatenate(embs, axis=0), np.array(ys, dtype=np.int64), ms

    # Train index uses full-frame embeddings; val/test use dual-view (full + automatic center zoom)
    train_emb, train_y, _ = encode_records(train_recs, dual_view=False, tag="train")
    val_emb, val_y, _ = encode_records(val_recs, dual_view=True, tag="val_dualview")
    test_emb, test_y, test_ms = encode_records(test_recs, dual_view=True, tag="test_dualview")

    if len(train_emb) > 10000:
        clf: Any = _fit_torch_cosine_head(
            train_emb, train_y, val_emb, val_y, num_classes=len(labels), device=device, epochs=35
        )
    else:
        clf = LogisticRegression(max_iter=1000, C=10.0, class_weight="balanced")
        clf.fit(train_emb, train_y)
    val_logits = clf.decision_function(val_emb)
    test_logits = clf.decision_function(test_emb)

    scaler = TemperatureScaler()
    best_t = scaler.fit(val_logits, val_y)
    val_clf_probs = scaler.predict_proba(val_logits)
    test_clf_probs = scaler.predict_proba(test_logits)

    val_ret_probs, val_min_dists, _ = _knn_class_probs(val_emb, train_emb, train_y, len(labels))
    test_ret_probs, test_min_dists, _ = _knn_class_probs(test_emb, train_emb, train_y, len(labels))

    post_cal = PostFusionCalibrator(alpha_retrieval=alpha_retrieval)
    best_alpha, post_temp = post_cal.fit(val_clf_probs, val_ret_probs, val_y)
    val_fused = post_cal.transform(val_clf_probs, val_ret_probs)
    test_fused = post_cal.transform(test_clf_probs, test_ret_probs)

    op_th = calibrate_operating_thresholds(val_fused, val_y, val_min_dists, target_val_far=0.01)

    y_true = [labels[i] for i in test_y]
    order = np.argsort(-test_fused, axis=1)
    topk_labels = [[labels[j] for j in row[:5]] for row in order]
    y_pred = [row[0] for row in topk_labels]
    top1_conf = [float(test_fused[i, order[i, 0]]) for i in range(len(y_true))]
    top2_conf = [float(test_fused[i, order[i, 1]]) if len(labels) > 1 else 0.0 for i in range(len(y_true))]
    correct = [yp == yt for yp, yt in zip(y_pred, y_true)]

    auto_correct = [
        correct[i]
        for i in range(len(y_true))
        if top1_conf[i] >= op_th["l4_high_conf_min"]
        and (top1_conf[i] - top2_conf[i]) >= op_th["l4_margin_min"]
        and float(test_min_dists[i]) <= op_th["l4_ood_distance_max"]
    ]

    bundle_path = out_bundle or (DEFAULT_BUNDLE_DIR / dataset_name)
    bundle_obj = {
        "schema_version": "3.0-safetensors",
        "created_at": datetime.datetime.now().isoformat(),
        "dataset": dataset_name,
        "dataset_root_rel": meta["root_dir"],
        "backbone_name": backbone_name,
        "img_size": img_size,
        "labels": labels,
        "train_embeds_norm": train_emb,
        "train_y": train_y,
        "train_paths": [r.path for r in train_recs],
        "clf": clf,
        "temperature": best_t,
        "alpha_retrieval": best_alpha,
        "post_fusion_temp": post_temp,
        "thresholds": op_th,
    }
    bundle_path = save_safe_bundle(bundle_path, bundle_obj)

    per_source: Dict[str, Dict[str, Any]] = {}
    if any(r.domain for r in test_recs):
        by_dom: Dict[str, List[bool]] = {}
        for r, ok in zip(test_recs, correct):
            if r.domain:
                by_dom.setdefault(r.domain, []).append(ok)
        for dom, flags in sorted(by_dom.items()):
            per_source[dom] = {"n": len(flags), "top1_acc": round(float(np.mean(flags)), 4)}

    metrics = {
        "bundle_path": str(bundle_path),
        "top1_acc": round(topk_accuracy(y_true, topk_labels, k=1), 4),
        "top5_acc": round(topk_accuracy(y_true, topk_labels, k=5), 4),
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
        "ece": round(expected_calibration_error(top1_conf, correct), 4),
        "brier": round(brier_score(top1_conf, correct), 4),
        "aurc": round(risk_coverage_aurc(top1_conf, correct), 4),
        "auto_coverage": round(len(auto_correct) / max(1, len(y_true)), 4),
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in far_with_upper_bound(auto_correct).items()},
        "thresholds": op_th,
        "avg_latency_ms": round(test_ms, 2),
        **({"per_source_top1": per_source} if per_source else {}),
    }

    day = datetime.datetime.now().strftime("%Y%m%d")
    exp_dir = PROJECT_ROOT / "experiments" / f"{day}_single_image_fusion_{dataset_name}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & evaluate HerbID single-image DINOv2+Retrieval bundle")
    ap.add_argument("--dataset", choices=["nbtcm", "chm100", "zenodo56", "chm315", "custom10", "unified_all"], default="nbtcm")
    ap.add_argument("--track", choices=["A", "B"], default="B")
    ap.add_argument("--alpha-retrieval", type=float, default=0.55)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    res = build_and_eval_single_image_bundle(
        dataset_name=args.dataset,
        track=args.track,
        alpha_retrieval=args.alpha_retrieval,
        batch_size=args.batch_size,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
