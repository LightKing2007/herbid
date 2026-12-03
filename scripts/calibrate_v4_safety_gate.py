"""P2: Analyze V4 false-accepts on unified_all val split and recalibrate safety gate for FAR 95% CI <= 0.5%.

Strictly zero test leakage:
- All error diagnostics and threshold optimization are performed ONLY on `val` (18,160 images).
- Selected operating points are evaluated once on held-out `test` (18,556 images) and on the
  real-world self-shot blind test (`experiments/20261203_blind_selfie_v4_qc_v2/predictions.csv`).
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from herbid.decision.calibration import TemperatureScaler, calibrate_fused_probs
from herbid.eval.metrics import far_with_upper_bound
from herbid.vision.single_image import _BundleUnpickler, _knn_class_probs, _l2_normalize


def _eval_gate(
    probs: np.ndarray,
    y_true: np.ndarray,
    min_dists: np.ndarray,
    clf_top1: np.ndarray,
    ret_top1: np.ndarray,
    hc: float,
    mg: float,
    ood_max: float,
    require_agree: bool = False,
) -> Dict[str, Any]:
    order = np.argsort(-probs, axis=1)
    top1 = order[:, 0]
    top1_p = probs[np.arange(len(probs)), top1]
    top2_p = probs[np.arange(len(probs)), order[:, 1]]
    margin = top1_p - top2_p
    correct = top1 == y_true

    mask = (top1_p >= hc) & (margin >= mg) & (min_dists <= ood_max)
    if require_agree:
        mask = mask & (clf_top1 == ret_top1)

    sel_correct = correct[mask].tolist()
    stats = far_with_upper_bound(sel_correct)
    return {
        "n_total": int(len(y_true)),
        "auto_coverage": round(len(sel_correct) / max(1, len(y_true)), 4),
        "n_auto": int(stats["n_auto"]),
        "errors": int(stats["errors"]),
        "far": round(float(stats["far"]), 5),
        "far_upper_95ci": round(float(stats["far_upper_95ci"]), 5),
    }


def _eval_selfie_csv(
    csv_path: Path,
    hc: float,
    mg: float,
    ood_max: float,
) -> Dict[str, Any]:
    if not csv_path.is_file():
        return {"error": f"Missing {csv_path}"}
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    auto_ok = 0
    auto_err = 0
    ood_rej = 0
    qc_rej = 0
    for r in rows:
        if r["qc_passed"] != "1":
            qc_rej += 1
            continue
        p = float(r["top1_fused_prob"])
        m = float(r["margin"])
        d = float(r["min_cosine_dist"])
        ok = r["top1_correct"] == "1"
        if d > ood_max:
            ood_rej += 1
            continue
        if p >= hc and m >= mg:
            if ok:
                auto_ok += 1
            else:
                auto_err += 1
    n_auto = auto_ok + auto_err
    return {
        "n": n,
        "qc_reject": qc_rej,
        "ood_reject": ood_rej,
        "n_auto": n_auto,
        "auto_coverage": round(n_auto / max(1, n), 4),
        "auto_correct": auto_ok,
        "auto_errors": auto_err,
        "far_on_auto": round(auto_err / n_auto, 4) if n_auto > 0 else 0.0,
    }


def _search_best_gate_on_val(
    val_probs: np.ndarray,
    val_y: np.ndarray,
    val_dists: np.ndarray,
    val_clf_top1: np.ndarray,
    val_ret_top1: np.ndarray,
    max_val_far_upper: float,
    require_agree: bool = False,
) -> Optional[Dict[str, Any]]:
    order = np.argsort(-val_probs, axis=1)
    top1 = order[:, 0]
    top1_p = val_probs[np.arange(len(val_probs)), top1]
    top2_p = val_probs[np.arange(len(val_probs)), order[:, 1]]
    margin = top1_p - top2_p
    correct = top1 == val_y
    agree = (val_clf_top1 == val_ret_top1) if require_agree else np.ones(len(val_y), dtype=bool)

    hc_grid = [0.85, 0.90, 0.92, 0.94, 0.96, 0.97, 0.98, 0.985, 0.99, 0.992, 0.994, 0.995, 0.996, 0.997, 0.998]
    mg_grid = [0.70, 0.80, 0.85, 0.90, 0.94, 0.96, 0.97, 0.98, 0.985, 0.99, 0.995]
    ood_grid = [0.25, 0.28, 0.30, 0.32, 0.35, 0.38, 0.40, 0.4359]

    best: Optional[Dict[str, Any]] = None
    for ood_max in ood_grid:
        d_mask = agree & (val_dists <= ood_max)
        for hc in hc_grid:
            c_mask = d_mask & (top1_p >= hc)
            if int(np.sum(c_mask)) < 600:
                continue
            for mg in mg_grid:
                if mg > hc:
                    continue
                mask = c_mask & (margin >= mg)
                n_sel = int(np.sum(mask))
                if n_sel < 600:
                    continue
                errs = int(np.sum(~correct[mask]))
                # Fast Wilson 95% upper bound check before calling full helper
                p_hat = errs / n_sel
                z = 1.959963984540054
                denom = 1.0 + z * z / n_sel
                center = (p_hat + z * z / (2.0 * n_sel)) / denom
                half = (z * np.sqrt((p_hat * (1.0 - p_hat) + z * z / (4.0 * n_sel)) / n_sel)) / denom
                upper = min(1.0, center + half)
                if upper <= max_val_far_upper:
                    if best is None or n_sel > best["n_auto"] or (n_sel == best["n_auto"] and upper < best["far_upper_95ci"]):
                        best = {
                            "l4_high_conf_min": round(hc, 4),
                            "l4_mid_conf_min": round(max(0.35, hc * 0.6), 4),
                            "l4_margin_min": round(mg, 4),
                            "l4_ood_distance_max": round(ood_max, 4),
                            "require_agree": require_agree,
                            "n_auto": n_sel,
                            "errors": errs,
                            "auto_coverage": round(n_sel / len(val_y), 4),
                            "far": round(p_hat, 5),
                            "far_upper_95ci": round(float(upper), 5),
                        }
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze V4 val false-accepts & recalibrate safety gate")
    ap.add_argument("--bundle", default="models/unified_all_base_lora_dinov2_single_image.pkl")
    ap.add_argument("--feats", default="models/unified_all_base_lora_feats.npz")
    ap.add_argument("--selfie-csv", default="experiments/20261203_blind_selfie_v4_qc_v2/predictions.csv")
    ap.add_argument("--out-dir", default="experiments/20261203_p2_safety_gate_v4")
    ap.add_argument("--apply-bundle", action="store_true", help="Write calibrated strict 0.5%% thresholds back to V4 bundle")
    args = ap.parse_args()

    bundle_path = Path(args.bundle)
    with bundle_path.open("rb") as f:
        bundle = _BundleUnpickler(f).load()

    z = np.load(args.feats, allow_pickle=True)
    train_emb = _l2_normalize(z["train_emb"].astype(np.float32))
    train_y = z["train_y"].astype(np.int64)
    val_emb = _l2_normalize(z["val_emb"].astype(np.float32))
    val_y = z["val_y"].astype(np.int64)
    test_emb = _l2_normalize(z["test_emb"].astype(np.float32))
    test_y = z["test_y"].astype(np.int64)

    labels: List[str] = list(bundle["labels"])
    clf = bundle["clf"]
    scaler = TemperatureScaler(temperature=float(bundle["temperature"]))
    alpha = float(bundle["alpha_retrieval"])
    post_temp = float(bundle.get("post_fusion_temp", 1.0))
    knn_k = int(bundle.get("knn_k", 7))
    knn_tau = float(bundle.get("knn_tau", 0.04))
    cur_th = dict(bundle["thresholds"])

    print(f"[P2] Loaded bundle & feats | train={len(train_y)} val={len(val_y)} test={len(test_y)}", flush=True)
    print(f"[P2] Current thresholds: {cur_th}", flush=True)

    # Compute val & test probabilities identically to SingleImageHerbIdentifier
    val_clf_probs = scaler.predict_proba(clf.decision_function(val_emb))
    test_clf_probs = scaler.predict_proba(clf.decision_function(test_emb))

    val_ret_probs, val_min_dists, _ = _knn_class_probs(val_emb, train_emb, train_y, len(labels), k=knn_k, tau=knn_tau)
    test_ret_probs, test_min_dists, _ = _knn_class_probs(test_emb, train_emb, train_y, len(labels), k=knn_k, tau=knn_tau)

    val_fused = calibrate_fused_probs((1.0 - alpha) * val_clf_probs + alpha * val_ret_probs, temperature=post_temp)
    test_fused = calibrate_fused_probs((1.0 - alpha) * test_clf_probs + alpha * test_ret_probs, temperature=post_temp)

    val_clf_top1 = np.argmax(val_clf_probs, axis=1)
    val_ret_top1 = np.argmax(val_ret_probs, axis=1)
    test_clf_top1 = np.argmax(test_clf_probs, axis=1)
    test_ret_top1 = np.argmax(test_ret_probs, axis=1)

    # 1. Diagnose current false-accepts on VAL
    val_order = np.argsort(-val_fused, axis=1)
    val_top1 = val_order[:, 0]
    val_top1_p = val_fused[np.arange(len(val_y)), val_top1]
    val_margin = val_top1_p - val_fused[np.arange(len(val_y)), val_order[:, 1]]
    val_correct = val_top1 == val_y

    cur_auto = (
        (val_top1_p >= cur_th["l4_high_conf_min"])
        & (val_margin >= cur_th["l4_margin_min"])
        & (val_min_dists <= cur_th["l4_ood_distance_max"])
    )
    fa_mask = cur_auto & (~val_correct)
    ok_mask = cur_auto & val_correct

    fa_pairs = Counter((labels[int(val_y[i])], labels[int(val_top1[i])]) for i in np.where(fa_mask)[0])
    val_diag = {
        "n_val": int(len(val_y)),
        "current_auto": int(np.sum(cur_auto)),
        "current_false_accepts": int(np.sum(fa_mask)),
        "fa_prob_quantiles": [round(float(x), 4) for x in np.quantile(val_top1_p[fa_mask], [0.1, 0.25, 0.5, 0.75, 0.9])] if np.any(fa_mask) else [],
        "ok_prob_quantiles": [round(float(x), 4) for x in np.quantile(val_top1_p[ok_mask], [0.1, 0.25, 0.5, 0.75, 0.9])],
        "fa_dist_quantiles": [round(float(x), 4) for x in np.quantile(val_min_dists[fa_mask], [0.1, 0.25, 0.5, 0.75, 0.9])] if np.any(fa_mask) else [],
        "ok_dist_quantiles": [round(float(x), 4) for x in np.quantile(val_min_dists[ok_mask], [0.1, 0.25, 0.5, 0.75, 0.9])],
        "fa_clf_ret_disagree_rate": round(float(np.mean(val_clf_top1[fa_mask] != val_ret_top1[fa_mask])), 4) if np.any(fa_mask) else 0.0,
        "ok_clf_ret_disagree_rate": round(float(np.mean(val_clf_top1[ok_mask] != val_ret_top1[ok_mask])), 4),
        "top_10_false_accept_pairs": [[f"{a} -> {b}", c] for (a, b), c in fa_pairs.most_common(10)],
    }

    # 2. Baseline evaluation (current V4 thresholds)
    baseline = {
        "thresholds": cur_th,
        "val": _eval_gate(val_fused, val_y, val_min_dists, val_clf_top1, val_ret_top1, cur_th["l4_high_conf_min"], cur_th["l4_margin_min"], cur_th["l4_ood_distance_max"], False),
        "test": _eval_gate(test_fused, test_y, test_min_dists, test_clf_top1, test_ret_top1, cur_th["l4_high_conf_min"], cur_th["l4_margin_min"], cur_th["l4_ood_distance_max"], False),
        "selfie": _eval_selfie_csv(Path(args.selfie_csv), cur_th["l4_high_conf_min"], cur_th["l4_margin_min"], cur_th["l4_ood_distance_max"]),
    }

    # 3. Pareto frontier on VAL -> evaluate on TEST & SELFIE
    pareto_3param: List[Dict[str, Any]] = []
    pareto_agree: List[Dict[str, Any]] = []
    for target_upper in [0.010, 0.005, 0.003, 0.002, 0.0015, 0.0012, 0.0010, 0.0008]:
        for req_agree, bucket in [(False, pareto_3param), (True, pareto_agree)]:
            cand = _search_best_gate_on_val(
                val_fused, val_y, val_min_dists, val_clf_top1, val_ret_top1,
                max_val_far_upper=target_upper, require_agree=req_agree,
            )
            if cand is None:
                continue
            hc = cand["l4_high_conf_min"]
            mg = cand["l4_margin_min"]
            ood = cand["l4_ood_distance_max"]
            bucket.append({
                "target_val_far_upper_95ci": target_upper,
                "thresholds": {
                    "l4_high_conf_min": hc,
                    "l4_mid_conf_min": cand["l4_mid_conf_min"],
                    "l4_margin_min": mg,
                    "l4_ood_distance_max": ood,
                },
                "val": {k: cand[k] for k in ["auto_coverage", "n_auto", "errors", "far", "far_upper_95ci"]},
                "test": _eval_gate(test_fused, test_y, test_min_dists, test_clf_top1, test_ret_top1, hc, mg, ood, req_agree),
                "selfie": _eval_selfie_csv(Path(args.selfie_csv), hc, mg, ood),
            })

    report = {
        "val_false_accept_diagnosis": val_diag,
        "baseline_current_v4": baseline,
        "pareto_3param_compatible": pareto_3param,
        "pareto_with_clf_ret_agree": pareto_agree,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "safety_gate_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
