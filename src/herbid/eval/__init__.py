"""Unified 5-group evaluation metrics."""

from herbid.eval.metrics import (
    active_id_summary,
    brier_score,
    expected_calibration_error,
    far_with_upper_bound,
    hierarchical_consistency,
    macro_f1,
    mcnemar_vlm_gate,
    ood_auroc,
    risk_coverage_aurc,
    topk_accuracy,
)

__all__ = [
    "active_id_summary",
    "brier_score",
    "expected_calibration_error",
    "far_with_upper_bound",
    "hierarchical_consistency",
    "macro_f1",
    "mcnemar_vlm_gate",
    "ood_auroc",
    "risk_coverage_aurc",
    "topk_accuracy",
]
