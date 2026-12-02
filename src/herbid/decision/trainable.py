"""Trainable L4 Decision Models (R1): Groupwise Residual Softmax Ranker, GBDT, MLP, and Logistic.

Key design for cross-domain robustness (web `val` -> pharmacy `test`):
1. Group-relative features (`vision_gap_to_best`, `relative_trait_advantage`,
   `relative_kb_advantage`, `group_vision_margin`, `soft_conflict_count`,
   `fatal_conflict_count`, `r0_prior_score`) let every model compare candidates
   directly within each image's Top-K group.
2. `residual_rank` (default): Listwise Softmax Cross-Entropy over Top-K candidates,
   scoring `s_i = scale * r0_prior_i + w^T x_i` with strong L2 regularization on `w`
   so it optimizes exact groupwise Top-1 ranking without overfitting clean web val.
3. 5-fold Out-of-Fold (OOF) calibration on `val` prevents optimistic temperature and
   operating-threshold overfitting.
4. Distinguishes fatal conflicts (hard block) from soft conflicts (score penalty only).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from herbid.decision.calibration import TemperatureScaler, calibrate_operating_thresholds


FEATURE_NAMES: Tuple[str, ...] = (
    "vision_prob",
    "retrieval_prob",
    "vision_gap_to_best",
    "min_cosine_dist",
    "vlm_trait_match",
    "kb_consistency",
    "soft_conflict_count",
    "fatal_conflict_count",
    "is_confusable_pair",
    "group_vision_margin",
    "relative_trait_advantage",
    "relative_kb_advantage",
    "r0_prior_score",
)


@dataclass(frozen=True)
class CandidateFeatures:
    herb_id: str
    name: str
    vision_prob: float
    retrieval_prob: float
    vision_gap_to_best: float
    min_cosine_dist: float
    vlm_trait_match: float
    kb_consistency: float
    trait_conflict_count: int
    is_confusable_pair: bool
    fatal_conflict_count: int = 0
    risk_level: str = "NORMAL"


def _r0_prior(cf: CandidateFeatures) -> float:
    soft_cnt = max(0, cf.trait_conflict_count - cf.fatal_conflict_count)
    s = 0.35 * cf.vision_prob + 0.45 * cf.retrieval_prob + 0.12 * cf.vlm_trait_match + 0.08 * cf.kb_consistency
    return max(0.0, s - 0.15 * soft_cnt - 0.30 * cf.fatal_conflict_count)


def _group_to_matrix(group: Sequence[CandidateFeatures]) -> np.ndarray:
    v_blends = [0.45 * c.vision_prob + 0.55 * c.retrieval_prob for c in group]
    sorted_v = sorted(v_blends, reverse=True)
    best_v = sorted_v[0] if sorted_v else 0.0
    group_margin = (sorted_v[0] - sorted_v[1]) if len(sorted_v) > 1 else 1.0
    max_trait = max((c.vlm_trait_match for c in group), default=0.5)
    max_kb = max((c.kb_consistency for c in group), default=0.5)

    rows = []
    for cf, vb in zip(group, v_blends):
        soft_cnt = max(0, cf.trait_conflict_count - cf.fatal_conflict_count)
        rel_trait = cf.vlm_trait_match - max_trait
        rel_kb = cf.kb_consistency - max_kb
        gap = max(0.0, best_v - vb)
        rows.append(
            [
                float(cf.vision_prob),
                float(cf.retrieval_prob),
                float(gap),
                float(cf.min_cosine_dist),
                float(cf.vlm_trait_match),
                float(cf.kb_consistency),
                float(soft_cnt),
                float(cf.fatal_conflict_count),
                1.0 if cf.is_confusable_pair else 0.0,
                float(group_margin),
                float(rel_trait),
                float(rel_kb),
                float(_r0_prior(cf)),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _augment_val_groups_for_domain_shift(
    val_groups: Sequence[Sequence[CandidateFeatures]],
    val_true_names: Sequence[str],
    seed: int = 42,
) -> Tuple[List[List[CandidateFeatures]], List[str]]:
    """Simulate pharmacy domain shift on `val` only by adding vision-perturbed copies.

    Preserves exact VLM trait match & KB conflict signals while softening vision
    dominance so decision models learn to rely on VLM+KB when vision is ambiguous.
    """
    rng = np.random.default_rng(seed)
    aug_groups: List[List[CandidateFeatures]] = [list(g) for g in val_groups]
    aug_y: List[str] = list(val_true_names)

    for group, yt in zip(val_groups, val_true_names):
        if len(group) < 2:
            continue
        perturbed: List[CandidateFeatures] = []
        for cf in group:
            noise_v = float(rng.normal(0.0, 0.14))
            noise_r = float(rng.normal(0.0, 0.12))
            nv = float(np.clip(cf.vision_prob * 0.72 + 0.14 + noise_v, 0.02, 0.98))
            nr = float(np.clip(cf.retrieval_prob * 0.72 + 0.14 + noise_r, 0.02, 0.98))
            nd = float(np.clip(cf.min_cosine_dist + abs(rng.normal(0.04, 0.03)), 0.01, 0.60))
            perturbed.append(
                CandidateFeatures(
                    herb_id=cf.herb_id,
                    name=cf.name,
                    vision_prob=nv,
                    retrieval_prob=nr,
                    vision_gap_to_best=0.0,
                    min_cosine_dist=nd,
                    vlm_trait_match=cf.vlm_trait_match,
                    kb_consistency=cf.kb_consistency,
                    trait_conflict_count=cf.trait_conflict_count,
                    is_confusable_pair=cf.is_confusable_pair,
                    fatal_conflict_count=cf.fatal_conflict_count,
                    risk_level=cf.risk_level,
                )
            )
        aug_groups.append(perturbed)
        aug_y.append(yt)
    return aug_groups, aug_y


class _ResidualSoftmaxRanker:
    """Listwise Softmax Cross-Entropy ranker anchored on R0 prior: s_i = alpha * r0_i + w^T x_i."""

    def __init__(self, l2_reg: float = 2.5) -> None:
        self.l2_reg = l2_reg
        self.alpha: float = 6.0
        self.weights: Optional[np.ndarray] = None

    def fit_groups(self, X_groups: Sequence[np.ndarray], prior_groups: Sequence[np.ndarray], target_idxs: Sequence[int]) -> None:
        if not X_groups:
            return
        d = X_groups[0].shape[1]
        # params = [alpha, w_0, ..., w_{d-1}]
        init_params = np.zeros(d + 1, dtype=np.float64)
        init_params[0] = 6.0

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            alpha = params[0]
            w = params[1:]
            n = len(X_groups)
            loss = 0.0
            grad = np.zeros_like(params)
            for Xg, pg, yi in zip(X_groups, prior_groups, target_idxs):
                logits = alpha * pg + Xg @ w
                logits = logits - np.max(logits)
                exps = np.exp(logits)
                probs = exps / np.sum(exps)
                loss -= np.log(max(probs[yi], 1e-12))
                diff = probs.copy()
                diff[yi] -= 1.0
                grad[0] += float(np.dot(diff, pg))
                grad[1:] += Xg.T @ diff
            loss = loss / n + 0.5 * self.l2_reg * float(np.dot(w, w)) + 0.05 * (alpha - 6.0) ** 2
            grad[0] = grad[0] / n + 0.10 * (alpha - 6.0)
            grad[1:] = grad[1:] / n + self.l2_reg * w
            return loss, grad

        # Monotonicity bounds: never let clean web val flip pharmacopoeia trait/conflict signs
        bounds: List[Tuple[Optional[float], Optional[float]]] = [(2.0, 12.0)]  # alpha
        for fname in FEATURE_NAMES:
            if fname in {
                "vision_prob",
                "retrieval_prob",
                "vlm_trait_match",
                "kb_consistency",
                "relative_trait_advantage",
                "relative_kb_advantage",
                "r0_prior_score",
            }:
                bounds.append((0.0, None))
            elif fname in {"vision_gap_to_best", "min_cosine_dist", "soft_conflict_count", "fatal_conflict_count"}:
                bounds.append((None, 0.0))
            else:
                bounds.append((None, None))

        res = minimize(loss_and_grad, init_params, jac=True, method="L-BFGS-B", bounds=bounds)
        self.alpha = float(max(2.0, res.x[0]))
        self.weights = res.x[1:].astype(np.float32)

    def score_group(self, Xg: np.ndarray, pg: np.ndarray) -> np.ndarray:
        assert self.weights is not None
        return (self.alpha * pg + Xg @ self.weights).astype(np.float32)


class TrainableDecisionModel:
    """L4 candidate scoring + OOF temperature calibration + accept/reject gate (R1).

    Supports `model_type`:
      - `"residual_rank"`: Groupwise Listwise Softmax Residual Ranker anchored on R0 prior
      - `"gbdt"`: HistGradientBoostingClassifier (LightGBM-equivalent nonlinear trees)
      - `"mlp"`: 2-layer MLP fusion network
      - `"logistic"`: L2-regularized linear model
    """

    def __init__(
        self,
        model_type: str = "residual_rank",
        c_reg: float = 0.25,
        l2_reg: float = 2.5,
        domain_shift_aug: bool = True,
        seed: int = 42,
    ) -> None:
        if model_type not in {"residual_rank", "gbdt", "mlp", "logistic"}:
            raise ValueError(f"Unsupported model_type: {model_type!r}")
        self.model_type = model_type
        self.c_reg = c_reg
        self.l2_reg = l2_reg
        self.domain_shift_aug = domain_shift_aug
        self.seed = seed
        self.scaler = StandardScaler()
        self.model = self._build_estimator()
        self.temp_scaler = TemperatureScaler(temperature=1.0)
        self.thresholds: Dict[str, float] = {
            "l4_high_conf_min": 0.78,
            "l4_mid_conf_min": 0.45,
            "l4_margin_min": 0.30,
            "l4_ood_distance_max": 0.22,
        }
        self._fitted = False

    def _build_estimator(self) -> Any:
        if self.model_type == "residual_rank":
            return _ResidualSoftmaxRanker(l2_reg=self.l2_reg)
        if self.model_type == "gbdt":
            return HistGradientBoostingClassifier(
                max_iter=60,
                max_depth=3,
                learning_rate=0.05,
                min_samples_leaf=8,
                l2_regularization=3.0,
                random_state=self.seed,
            )
        if self.model_type == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(24, 12),
                activation="relu",
                alpha=0.5,
                max_iter=500,
                early_stopping=False,
                random_state=self.seed,
            )
        return LogisticRegression(max_iter=1000, C=self.c_reg, class_weight="balanced")

    def _fit_estimator(
        self,
        estimator: Any,
        scaler: StandardScaler,
        groups: Sequence[Sequence[CandidateFeatures]],
        y_names: Sequence[str],
    ) -> None:
        X_mats = [_group_to_matrix(g) for g in groups]
        X_all = np.vstack(X_mats)
        scaler.fit(X_all)

        if self.model_type == "residual_rank":
            X_std_groups: List[np.ndarray] = []
            prior_groups: List[np.ndarray] = []
            target_idxs: List[int] = []
            for g, Xg, yt in zip(groups, X_mats, y_names):
                names = [cf.name for cf in g]
                if yt not in names:
                    continue
                X_std_groups.append(scaler.transform(Xg))
                prior_groups.append(np.asarray([_r0_prior(cf) for cf in g], dtype=np.float64))
                target_idxs.append(names.index(yt))
            estimator.fit_groups(X_std_groups, prior_groups, target_idxs)
        else:
            y_rows = [1 if cf.name == yt else 0 for g, yt in zip(groups, y_names) for cf in g]
            estimator.fit(scaler.transform(X_all), np.asarray(y_rows, dtype=np.int64))

    def _score_with_estimator(
        self,
        estimator: Any,
        scaler: StandardScaler,
        group: Sequence[CandidateFeatures],
    ) -> np.ndarray:
        Xg = scaler.transform(_group_to_matrix(group))
        if self.model_type == "residual_rank":
            pg = np.asarray([_r0_prior(cf) for cf in group], dtype=np.float64)
            return estimator.score_group(Xg, pg)
        if hasattr(estimator, "decision_function"):
            return np.asarray(estimator.decision_function(Xg), dtype=np.float32).reshape(-1)
        probs = np.clip(estimator.predict_proba(Xg)[:, 1], 1e-6, 1.0 - 1e-6)
        return np.log(probs / (1.0 - probs)).astype(np.float32)

    def fit(
        self,
        val_candidate_groups: Sequence[Sequence[CandidateFeatures]],
        val_true_names: Sequence[str],
        target_val_far: float = 0.01,
    ) -> Dict[str, Any]:
        fit_groups, fit_y = (
            _augment_val_groups_for_domain_shift(val_candidate_groups, val_true_names, seed=self.seed)
            if self.domain_shift_aug
            else (list(val_candidate_groups), list(val_true_names))
        )

        # 1. Fit final estimator on full (augmented) val
        self._fit_estimator(self.model, self.scaler, fit_groups, fit_y)
        self._fitted = True

        # 2. Out-Of-Fold (OOF) logits on original val groups to calibrate temperature & thresholds honestly
        n_orig = len(val_candidate_groups)
        k_max = max(len(g) for g in val_candidate_groups)
        group_logits: List[np.ndarray] = []
        group_targets: List[int] = []
        group_min_dists: List[float] = []

        if n_orig >= 10:
            n_splits = min(5, n_orig // 2)
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            idx_arr = np.arange(n_orig)
            for tr_idx, va_idx in kf.split(idx_arr):
                tr_g = [val_candidate_groups[i] for i in tr_idx]
                tr_y = [val_true_names[i] for i in tr_idx]
                if self.domain_shift_aug:
                    tr_g, tr_y = _augment_val_groups_for_domain_shift(tr_g, tr_y, seed=self.seed)
                fold_est = self._build_estimator()
                fold_scaler = StandardScaler()
                self._fit_estimator(fold_est, fold_scaler, tr_g, tr_y)
                for i in va_idx:
                    g = val_candidate_groups[i]
                    yt = val_true_names[i]
                    names = [cf.name for cf in g]
                    if yt not in names:
                        continue
                    raw = self._score_with_estimator(fold_est, fold_scaler, g)
                    if len(raw) < k_max:
                        raw = np.pad(raw, (0, k_max - len(raw)), constant_values=-10.0)
                    group_logits.append(raw)
                    group_targets.append(names.index(yt))
                    group_min_dists.append(min(cf.min_cosine_dist for cf in g))
        else:
            for g, yt in zip(val_candidate_groups, val_true_names):
                names = [cf.name for cf in g]
                if yt not in names:
                    continue
                raw = self._score_with_estimator(self.model, self.scaler, g)
                if len(raw) < k_max:
                    raw = np.pad(raw, (0, k_max - len(raw)), constant_values=-10.0)
                group_logits.append(raw)
                group_targets.append(names.index(yt))
                group_min_dists.append(min(cf.min_cosine_dist for cf in g))

        if group_logits:
            logits_mat = np.vstack(group_logits)
            targets_arr = np.asarray(group_targets, dtype=np.int64)
            dists_arr = np.asarray(group_min_dists, dtype=np.float32)
            self.temp_scaler.fit(logits_mat, targets_arr)
            cal_probs = self.temp_scaler.predict_proba(logits_mat)
            self.thresholds = calibrate_operating_thresholds(
                cal_probs, targets_arr, dists_arr, target_val_far=target_val_far
            )

        info: Dict[str, Any] = {
            "model_type": self.model_type,
            "domain_shift_aug": self.domain_shift_aug,
            "train_groups": len(fit_groups),
            "oof_calibrated": n_orig >= 10,
            "temperature": round(self.temp_scaler.temperature, 4),
            "thresholds": self.thresholds,
        }
        if self.model_type == "residual_rank" and self.model.weights is not None:
            info["prior_alpha"] = round(float(self.model.alpha), 4)
            info["residual_weights"] = {name: round(float(w), 4) for name, w in zip(FEATURE_NAMES, self.model.weights)}
        elif self.model_type == "logistic":
            info["feature_weights"] = {name: round(float(w), 4) for name, w in zip(FEATURE_NAMES, self.model.coef_[0])}
        return info

    def score_group(self, group: Sequence[CandidateFeatures]) -> Tuple[List[Dict[str, Any]], str, str]:
        if not self._fitted:
            raise RuntimeError("TrainableDecisionModel must be fitted before scoring.")
        raw_scores = self._score_with_estimator(self.model, self.scaler, group)[None, :]
        probs = self.temp_scaler.predict_proba(raw_scores)[0]

        order = np.argsort(-probs)
        ranked: List[Dict[str, Any]] = []
        for idx in order:
            i = int(idx)
            cf = group[i]
            ranked.append(
                {
                    "herb_id": cf.herb_id,
                    "name": cf.name,
                    "decision_prob": round(float(probs[i]), 4),
                    "vision_prob": round(cf.vision_prob, 4),
                    "retrieval_prob": round(cf.retrieval_prob, 4),
                    "vlm_trait_match": round(cf.vlm_trait_match, 4),
                    "kb_consistency": round(cf.kb_consistency, 4),
                    "trait_conflict_count": cf.trait_conflict_count,
                    "fatal_conflict_count": cf.fatal_conflict_count,
                }
            )

        top1 = group[int(order[0])]
        top1_p = float(probs[order[0]])
        top2_p = float(probs[order[1]]) if len(order) > 1 else 0.0
        margin = top1_p - top2_p
        min_dist = min(cf.min_cosine_dist for cf in group)

        if top1.risk_level == "TOXIC":
            return ranked, "REJECT_TO_PHARMACIST", "L4_TOXIC_HARD_BLOCK"
        if top1.fatal_conflict_count > 0:
            return ranked, "REJECT_TO_PHARMACIST", "L4_FATAL_TRAIT_CONFLICT"

        if (
            top1_p >= self.thresholds["l4_high_conf_min"]
            and margin >= self.thresholds["l4_margin_min"]
            and min_dist <= self.thresholds["l4_ood_distance_max"]
        ):
            return ranked, "AUTO_SUGGEST", "L4_HIGH_CONF_NO_FATAL_CONFLICT"
        return ranked, "REJECT_TO_PHARMACIST", "L4_LOW_CONF_OR_MARGIN"

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "TrainableDecisionModel":
        with Path(path).open("rb") as f:
            return pickle.load(f)
