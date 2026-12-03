"""L4 probability calibration (Temperature Scaling) and OOD/auto-accept threshold fitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([-arr, arr], axis=1)
    scaled = arr / max(temperature, 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def nll_loss(logits: np.ndarray, y_true_idx: np.ndarray, temperature: float) -> float:
    probs = softmax_np(logits, temperature)
    p_true = np.clip(probs[np.arange(len(y_true_idx)), y_true_idx], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


@dataclass
class TemperatureScaler:
    """Post-hoc temperature scaling fitted strictly on validation logits."""

    temperature: float = 1.0

    def fit(self, val_logits: np.ndarray, val_targets: np.ndarray) -> float:
        # Coarse-to-fine grid search in log-space (deterministic, zero-dependency, fast)
        best_t = 1.0
        best_loss = nll_loss(val_logits, val_targets, 1.0)

        for grid in (
            np.geomspace(0.2, 8.0, 60),
            None,
        ):
            if grid is None:
                grid = np.linspace(max(0.05, best_t * 0.75), best_t * 1.25, 80)
            for t in grid:
                loss = nll_loss(val_logits, val_targets, float(t))
                if loss < best_loss:
                    best_loss = loss
                    best_t = float(t)
        self.temperature = best_t
        return self.temperature

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return softmax_np(logits, self.temperature)


def calibrate_fused_probs(probs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Order-preserving post-fusion probability calibration via log-probability temperature scaling."""
    arr = np.clip(np.asarray(probs, dtype=np.float32), 1e-12, 1.0)
    if abs(temperature - 1.0) < 1e-4:
        return arr / np.clip(np.sum(arr, axis=1, keepdims=True), 1e-12, None)
    log_p = np.log(arr)
    return softmax_np(log_p, temperature=temperature)


@dataclass
class PostFusionCalibrator:
    """Jointly fits optimal retrieval fusion weight (alpha) and post-fusion temperature on val split."""

    alpha_retrieval: float = 0.55
    post_temp: float = 1.0

    def fit(
        self,
        val_clf_probs: np.ndarray,
        val_ret_probs: np.ndarray,
        val_targets: np.ndarray,
        alpha_grid: Tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75),
    ) -> Tuple[float, float]:
        clf_p = np.asarray(val_clf_probs, dtype=np.float32)
        ret_p = np.asarray(val_ret_probs, dtype=np.float32)
        y = np.asarray(val_targets, dtype=np.int64)

        best_alpha = float(self.alpha_retrieval)
        best_temp = 1.0
        best_nll = float("inf")

        for alpha in alpha_grid:
            mix = np.clip((1.0 - alpha) * clf_p + alpha * ret_p, 1e-12, 1.0)
            log_mix = np.log(mix)
            local_t = 1.0
            local_nll = nll_loss(log_mix, y, 1.0)
            for t in np.geomspace(0.25, 4.0, 32):
                loss = nll_loss(log_mix, y, float(t))
                if loss < local_nll:
                    local_nll = loss
                    local_t = float(t)
            for t in np.linspace(max(0.1, local_t * 0.8), local_t * 1.2, 25):
                loss = nll_loss(log_mix, y, float(t))
                if loss < local_nll:
                    local_nll = loss
                    local_t = float(t)
            if local_nll < best_nll:
                best_nll = local_nll
                best_alpha = float(alpha)
                best_temp = float(local_t)

        fine_alphas = np.clip(np.linspace(best_alpha - 0.08, best_alpha + 0.08, 9), 0.05, 0.95)
        for alpha in fine_alphas:
            mix = np.clip((1.0 - alpha) * clf_p + alpha * ret_p, 1e-12, 1.0)
            log_mix = np.log(mix)
            for t in np.linspace(max(0.1, best_temp * 0.85), best_temp * 1.15, 15):
                loss = nll_loss(log_mix, y, float(t))
                if loss < best_nll:
                    best_nll = loss
                    best_alpha = float(alpha)
                    best_temp = float(t)

        self.alpha_retrieval = round(best_alpha, 4)
        self.post_temp = round(best_temp, 4)
        return self.alpha_retrieval, self.post_temp

    def transform(self, clf_probs: np.ndarray, ret_probs: np.ndarray) -> np.ndarray:
        mix = (1.0 - self.alpha_retrieval) * np.asarray(clf_probs, dtype=np.float32) + self.alpha_retrieval * np.asarray(ret_probs, dtype=np.float32)
        return calibrate_fused_probs(mix, temperature=self.post_temp)


def _wilson_upper_95(errors: int, n: int) -> float:
    if n <= 0:
        return 1.0
    p_hat = errors / n
    z = 1.959963984540054
    denom = 1.0 + z * z / n
    center = (p_hat + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p_hat * (1.0 - p_hat) + z * z / (4.0 * n)) / n)) / denom
    return float(min(1.0, center + half))


def calibrate_operating_thresholds(
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    val_min_cosine_dist: np.ndarray,
    target_val_far: float = 0.02,
    ood_quantile: float = 0.95,
    use_wilson_upper: bool = False,
) -> Dict[str, float]:
    """Jointly fit auto-accept (confidence, margin) and OOD distance thresholds strictly on val split.

    Maximizes validation auto-accept coverage subject to error rate (or 95% Wilson upper bound
    when `use_wilson_upper=True`) <= `target_val_far`.
    """
    sorted_idx = np.argsort(-val_probs, axis=1)
    top1_idx = sorted_idx[:, 0]
    top1_prob = val_probs[np.arange(len(val_probs)), top1_idx]
    top2_prob = val_probs[np.arange(len(val_probs)), sorted_idx[:, 1]] if val_probs.shape[1] > 1 else np.zeros_like(top1_prob)
    margins = top1_prob - top2_prob
    correct = top1_idx == val_targets

    ood_dist_max = float(np.quantile(val_min_cosine_dist, ood_quantile)) if len(val_min_cosine_dist) else 0.5
    in_dist = val_min_cosine_dist <= ood_dist_max

    min_samples = max(5, min(20, int(0.05 * len(val_probs))))
    best_cov = -1
    best_hc = 0.95
    best_mg = 0.25

    conf_grid = np.concatenate([
        np.linspace(0.45, 0.98, 54),
        np.array([0.985, 0.99, 0.992, 0.994, 0.995, 0.996, 0.997, 0.998]),
    ])
    margin_grid = np.concatenate([
        np.linspace(0.05, 0.80, 31),
        np.array([0.85, 0.90, 0.94, 0.96, 0.98]),
    ])

    for hc in conf_grid:
        c_mask = in_dist & (top1_prob >= hc)
        if int(np.sum(c_mask)) < min_samples:
            continue
        for mg in margin_grid:
            mask = c_mask & (margins >= mg)
            n_sel = int(np.sum(mask))
            if n_sel < min_samples:
                continue
            errs = int(np.sum(~correct[mask]))
            metric = _wilson_upper_95(errs, n_sel) if use_wilson_upper else (errs / n_sel)
            if metric <= target_val_far:
                if n_sel > best_cov or (n_sel == best_cov and (hc + mg) > (best_hc + best_mg)):
                    best_cov = n_sel
                    best_hc = float(hc)
                    best_mg = float(mg)

    if best_cov < 0:
        correct_margins = margins[correct]
        raw_margin = float(np.quantile(correct_margins, 0.10)) if len(correct_margins) else 0.15
        best_mg = min(0.60, raw_margin)
        best_hc = 0.95

    mid_conf = max(0.35, round(best_hc * 0.6, 3))

    return {
        "l4_high_conf_min": round(best_hc, 4),
        "l4_mid_conf_min": round(mid_conf, 4),
        "l4_margin_min": round(best_mg, 4),
        "l4_ood_distance_max": round(ood_dist_max, 4),
    }
