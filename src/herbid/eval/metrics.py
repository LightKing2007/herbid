"""Unified 5-group evaluation metrics for HerbID (stdlib-only, zero external deps)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple


def topk_accuracy(y_true: Sequence[str], topk_preds: Sequence[Sequence[str]], k: int = 1) -> float:
    if not y_true:
        return 0.0
    hits = sum(1 for yt, preds in zip(y_true, topk_preds) if yt in preds[:k])
    return hits / len(y_true)


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    classes = sorted(set(y_true) | set(y_pred))
    if not classes:
        return 0.0
    tp = Counter()
    fp = Counter()
    fn = Counter()
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            tp[yt] += 1
        else:
            fp[yp] += 1
            fn[yt] += 1
    f1s = []
    for c in classes:
        denom = 2 * tp[c] + fp[c] + fn[c]
        f1s.append((2 * tp[c] / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(f1s)


def hierarchical_consistency(
    pred_parts: Sequence[str],
    pred_herbs: Sequence[str],
    herb_to_part: Dict[str, str],
) -> float:
    valid = 0
    consistent = 0
    for pp, ph in zip(pred_parts, pred_herbs):
        expected_part = herb_to_part.get(ph)
        if expected_part is None:
            continue
        valid += 1
        if pp == expected_part:
            consistent += 1
    return consistent / valid if valid else 0.0


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    n_bins: int = 15,
) -> float:
    n = len(confidences)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i for i, c in enumerate(confidences)
            if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)
        ]
        if not idxs:
            continue
        avg_conf = sum(confidences[i] for i in idxs) / len(idxs)
        avg_acc = sum(1.0 if correct[i] else 0.0 for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return ece


def brier_score(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    if not confidences:
        return 0.0
    return sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in zip(confidences, correct)) / len(confidences)


def risk_coverage_aurc(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    """Area Under the Risk-Coverage Curve (lower is better)."""
    n = len(confidences)
    if n == 0:
        return 0.0
    order = sorted(range(n), key=lambda i: confidences[i], reverse=True)
    cum_errors = 0
    risks = []
    for rank, idx in enumerate(order, start=1):
        if not correct[idx]:
            cum_errors += 1
        risks.append(cum_errors / rank)
    return sum(risks) / n


def ood_auroc(id_scores: Sequence[float], ood_scores: Sequence[float]) -> float:
    """AUROC where higher score = more likely OOD (e.g., FAISS distance or 1 - max_prob)."""
    n_id = len(id_scores)
    n_ood = len(ood_scores)
    if n_id == 0 or n_ood == 0:
        return 0.0
    wins = 0.0
    for s_ood in ood_scores:
        for s_id in id_scores:
            if s_ood > s_id:
                wins += 1.0
            elif s_ood == s_id:
                wins += 0.5
    return wins / (n_id * n_ood)


def far_with_upper_bound(auto_accepted_correct: Sequence[bool], z: float = 1.959964) -> Dict[str, float]:
    """Compute False Acceptance Rate (FAR) and 95% Wilson upper confidence bound."""
    n = len(auto_accepted_correct)
    if n == 0:
        return {"n_auto": 0, "errors": 0, "far": 0.0, "far_upper_95ci": 1.0}
    errors = sum(1 for ok in auto_accepted_correct if not ok)
    p = errors / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return {
        "n_auto": n,
        "errors": errors,
        "far": p,
        "far_upper_95ci": min(1.0, center + half),
    }


def mcnemar_vlm_gate(
    prev_correct: Sequence[bool],
    vlm_correct: Sequence[bool],
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Evaluate VLM net error correction (b - c > 0) and exact two-sided McNemar p-value."""
    b = sum(1 for p, v in zip(prev_correct, vlm_correct) if (not p) and v)
    c = sum(1 for p, v in zip(prev_correct, vlm_correct) if p and (not v))
    n_disc = b + c
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b, c)
        # Exact binomial two-sided test under H0: p = 0.5
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "b_fixed": b,
        "c_broken": c,
        "net_gain": b - c,
        "p_value": p_val,
        "gate_passed": (b - c > 0) and (p_val < alpha),
    }


def active_id_summary(
    initial_correct: Sequence[bool],
    final_correct: Sequence[bool],
    turns_used: Sequence[int],
) -> Dict[str, float]:
    n = len(initial_correct)
    if n == 0:
        return {"initial_acc": 0.0, "final_acc": 0.0, "delta_acc": 0.0, "avg_turns": 0.0}
    init_acc = sum(1 for x in initial_correct if x) / n
    fin_acc = sum(1 for x in final_correct if x) / n
    avg_t = sum(turns_used) / n
    return {
        "initial_acc": init_acc,
        "final_acc": fin_acc,
        "delta_acc": fin_acc - init_acc,
        "avg_turns": avg_t,
    }
