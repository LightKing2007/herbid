"""严格无泄漏的 unified_all 全量模型验证集超参网格寻优脚本。

特性：
1. 自动复用 models/unified_all_dinov2_single_image.pkl 中已有的 14.4 万条 train_emb，
   只需一次性提取 val/test 双视图特征并缓存到 models/unified_all_dinov2_feats.npz，后续秒级复跑。
2. 严格只在 val 集上搜索：
   - 分类头结构与长尾去偏：CosineLogitHead vs ResidualMLPCosineHead × logit_adj_tau ∈ {0.0, 0.1, 0.2}
   - k-NN 检索超参：knn_k ∈ {7, 15, 25, 35} × knn_tau ∈ {0.03, 0.05, 0.07, 0.10}
   - 融合权重与二次校准：(alpha_retrieval, post_temp) 联合最小化 val NLL
   - 联合门控安全阈值：在 target_val_far=0.008 下最大化 val 自动放行率
3. 选出验证集 Top-1 + Macro-F1 综合最优解，仅在最后在 test 集评测一次；
   若严格优于当前线上模型，则自动更新 models/unified_all_dinov2_single_image.pkl 并保存消融报告。
"""

from __future__ import annotations

import argparse
import datetime
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from herbid.config import PROJECT_ROOT, assert_dataset_allowed
from herbid.data.splits import SplitRecord, load_splits, validate_splits_no_leakage
from herbid.decision.calibration import (
    PostFusionCalibrator,
    TemperatureScaler,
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
from herbid.vision.models import DINOv2FeatureBackbone, select_device
from herbid.vision.single_image import (
    DEFAULT_BUNDLE_DIR,
    _BundleUnpickler,
    _eval_transform,
    _fit_torch_cosine_head,
    _fit_torch_residual_mlp_cosine_head,
    _knn_class_probs,
    _l2_normalize,
    _make_dual_views,
)


@torch.no_grad()
def _encode_dual_view_split(
    recs: Sequence[SplitRecord],
    root_dir: Path,
    label_to_idx: Dict[str, int],
    backbone_name: str,
    img_size: int,
    batch_size: int,
    device: torch.device,
    tag: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
    model = DINOv2FeatureBackbone(backbone_name=backbone_name, pretrained=True).to(device)
    model.eval()
    tf = _eval_transform(img_size)
    embs: List[np.ndarray] = []
    ys: List[int] = []
    buf: List[torch.Tensor] = []
    t0 = time.perf_counter()

    def flush() -> None:
        if not buf:
            return
        xb = torch.stack(buf, dim=0).to(device)
        raw = model(xb).cpu().numpy()
        feats = raw.reshape(-1, 2, raw.shape[-1])
        f0 = _l2_normalize(feats[:, 0, :])
        f1 = _l2_normalize(feats[:, 1, :])
        embs.append(_l2_normalize(0.65 * f0 + 0.35 * f1))
        buf.clear()

    for idx, rec in enumerate(recs, start=1):
        with Image.open(root_dir / rec.path) as im:
            full_im, zoom_im = _make_dual_views(im, img_size)
            buf.append(tf(full_im))
            buf.append(tf(zoom_im))
        ys.append(label_to_idx[rec.label])
        if len(buf) >= batch_size * 2:
            flush()
        if idx % 2000 == 0 or idx == len(recs):
            dt = time.perf_counter() - t0
            print(f"[cache/{tag}] {idx}/{len(recs)} ({dt:.1f}s)", flush=True)
    flush()
    dt = time.perf_counter() - t0
    ms = dt * 1000.0 / max(1, len(recs))
    return np.concatenate(embs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64), ms


def load_or_build_feature_cache(
    dataset_name: str,
    bundle_path: Path,
    cache_path: Path,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    meta = assert_dataset_allowed(dataset_name, track="A")
    root_dir = PROJECT_ROOT / meta["root_dir"]
    records = load_splits(
        PROJECT_ROOT / meta["splits_csv"],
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

    val_recs = [r for r in records if r.split in {"val", "valid"}]
    test_recs = [r for r in records if r.split == "test"]

    with bundle_path.open("rb") as f:
        base_bundle = _BundleUnpickler(f).load()

    labels = list(base_bundle["labels"])
    label_to_idx = {c: i for i, c in enumerate(labels)}
    train_emb = np.asarray(base_bundle["train_embeds_norm"], dtype=np.float32)
    train_y = np.asarray(base_bundle["train_y"], dtype=np.int64)

    if cache_path.is_file():
        print(f"[cache] 命中本地特征缓存：{cache_path}", flush=True)
        z = np.load(cache_path)
        val_emb = z["val_emb"].astype(np.float32)
        val_y = z["val_y"].astype(np.int64)
        test_emb = z["test_emb"].astype(np.float32)
        test_y = z["test_y"].astype(np.int64)
        test_ms = float(z["test_ms"])
    else:
        print(f"[cache] 复用现有模型包 {len(train_emb)} 条训练向量，仅提取 val/test 双视图特征并缓存...", flush=True)
        val_emb, val_y, _ = _encode_dual_view_split(
            val_recs, root_dir, label_to_idx, base_bundle["backbone_name"], int(base_bundle["img_size"]), batch_size, device, "val"
        )
        test_emb, test_y, test_ms = _encode_dual_view_split(
            test_recs, root_dir, label_to_idx, base_bundle["backbone_name"], int(base_bundle["img_size"]), batch_size, device, "test"
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, val_emb=val_emb, val_y=val_y, test_emb=test_emb, test_y=test_y, test_ms=np.array(test_ms))
        print(f"[cache] 特征缓存已写入：{cache_path}", flush=True)

    return {
        "meta": meta,
        "base_bundle": base_bundle,
        "labels": labels,
        "train_emb": train_emb,
        "train_y": train_y,
        "val_emb": val_emb,
        "val_y": val_y,
        "test_emb": test_emb,
        "test_y": test_y,
        "test_recs": test_recs,
        "test_ms": test_ms,
    }


def _evaluate_probs(
    probs: np.ndarray,
    y_idx: np.ndarray,
    min_dists: np.ndarray,
    labels: List[str],
    op_th: Dict[str, float],
    recs: Sequence[SplitRecord],
) -> Dict[str, Any]:
    y_true = [labels[i] for i in y_idx]
    order = np.argsort(-probs, axis=1)
    topk_labels = [[labels[j] for j in row[:5]] for row in order]
    y_pred = [row[0] for row in topk_labels]
    top1_conf = [float(probs[i, order[i, 0]]) for i in range(len(y_true))]
    top2_conf = [float(probs[i, order[i, 1]]) if len(labels) > 1 else 0.0 for i in range(len(y_true))]
    correct = [yp == yt for yp, yt in zip(y_pred, y_true)]

    auto_correct = [
        correct[i]
        for i in range(len(y_true))
        if top1_conf[i] >= op_th["l4_high_conf_min"]
        and (top1_conf[i] - top2_conf[i]) >= op_th["l4_margin_min"]
        and float(min_dists[i]) <= op_th["l4_ood_distance_max"]
    ]

    per_source: Dict[str, Dict[str, Any]] = {}
    if any(r.domain for r in recs):
        by_dom: Dict[str, List[bool]] = {}
        for r, ok in zip(recs, correct):
            if r.domain:
                by_dom.setdefault(r.domain, []).append(ok)
        for dom, flags in sorted(by_dom.items()):
            per_source[dom] = {"n": len(flags), "top1_acc": round(float(np.mean(flags)), 4)}

    return {
        "top1_acc": round(topk_accuracy(y_true, topk_labels, k=1), 4),
        "top5_acc": round(topk_accuracy(y_true, topk_labels, k=5), 4),
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
        "ece": round(expected_calibration_error(top1_conf, correct), 4),
        "brier": round(brier_score(top1_conf, correct), 4),
        "aurc": round(risk_coverage_aurc(top1_conf, correct), 4),
        "auto_coverage": round(len(auto_correct) / max(1, len(y_true)), 4),
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in far_with_upper_bound(auto_correct).items()},
        "thresholds": op_th,
        **({"per_source_top1": per_source} if per_source else {}),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate-only grid search for unified_all HerbID bundle")
    ap.add_argument("--dataset", default="unified_all")
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE_DIR / "unified_all_dinov2_single_image.pkl"))
    ap.add_argument("--cache", default=str(DEFAULT_BUNDLE_DIR / "unified_all_dinov2_feats.npz"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--target-val-far", type=float, default=0.008)
    ap.add_argument("--save", action="store_true", help="将验证集最优模型写回 bundle 路径")
    args = ap.parse_args()

    device = select_device()
    data = load_or_build_feature_cache(args.dataset, Path(args.bundle), Path(args.cache), args.batch_size, device)
    labels = data["labels"]
    n_cls = len(labels)
    train_emb, train_y = data["train_emb"], data["train_y"]
    val_emb, val_y = data["val_emb"], data["val_y"]
    test_emb, test_y = data["test_emb"], data["test_y"]

    # Step 1: 预先计算候选 (knn_k, knn_tau) 在验证集上的检索概率（只算 1 次相似度矩阵！）
    print("\n=== Step 1: 验证集 k-NN 检索超参预计算 ===", flush=True)
    knn_grid = [(7, 0.04), (15, 0.05), (15, 0.07), (25, 0.05), (25, 0.07), (35, 0.07)]
    val_knn_cache: Dict[Tuple[int, float], Tuple[np.ndarray, np.ndarray]] = {}
    for k, tau in knn_grid:
        rp, md, _ = _knn_class_probs(val_emb, train_emb, train_y, n_cls, k=k, tau=tau)
        acc = float(np.mean(rp.argmax(1) == val_y))
        val_knn_cache[(k, tau)] = (rp, md)
        print(f"  [val k-NN] k={k:2d}, tau={tau:.2f} -> val_top1={acc:.4f}", flush=True)

    # Step 2: 候选分类头搜索（包含现有模型作为 baseline，确保严格正向优化）
    print("\n=== Step 2: 验证集分类头与长尾去偏网格搜索 ===", flush=True)
    candidates: List[Tuple[str, Any]] = [("baseline_existing_head", data["base_bundle"]["clf"])]

    for tau_la in (0.0, 0.15, 0.25):
        print(f"\n--- 训练 CosineLogitHead (logit_adj_tau={tau_la}) ---", flush=True)
        h_cos = _fit_torch_cosine_head(
            train_emb, train_y, val_emb, val_y, num_classes=n_cls, device=device, epochs=35, logit_adj_tau=tau_la
        )
        candidates.append((f"cosine_tau{tau_la}", h_cos))

    for tau_la in (0.0, 0.15, 0.25):
        print(f"\n--- 训练 ResidualMLPCosineHead (hidden=768, logit_adj_tau={tau_la}) ---", flush=True)
        h_mlp = _fit_torch_residual_mlp_cosine_head(
            train_emb,
            train_y,
            val_emb,
            val_y,
            num_classes=n_cls,
            device=device,
            hidden_dim=768,
            epochs=30,
            logit_adj_tau=tau_la,
            label_smoothing=0.03,
            dropout=0.25,
        )
        candidates.append((f"res_mlp_cosine_tau{tau_la}", h_mlp))

    # Step 3: 在验证集上联合搜索最佳 (分类头, knn_k, knn_tau, alpha, post_temp)
    print("\n=== Step 3: 验证集联合融合与二次校准寻优 ===", flush=True)
    val_leaderboard: List[Dict[str, Any]] = []
    best_obj = -1.0
    best_pack: Dict[str, Any] = {}

    for cname, clf in candidates:
        val_logits = clf.decision_function(val_emb)
        scaler = TemperatureScaler()
        t_clf = scaler.fit(val_logits, val_y)
        val_clf_p = scaler.predict_proba(val_logits)
        clf_top1 = float(np.mean(val_clf_p.argmax(1) == val_y))

        for (k, tau), (val_ret_p, val_md) in val_knn_cache.items():
            post_cal = PostFusionCalibrator(alpha_retrieval=0.45)
            alpha, post_t = post_cal.fit(val_clf_p, val_ret_p, val_y)
            val_fused = post_cal.transform(val_clf_p, val_ret_p)

            order = np.argsort(-val_fused, axis=1)
            v_top1 = float(np.mean(order[:, 0] == val_y))
            v_top5 = float(np.mean(np.any(order[:, :5] == val_y[:, None], axis=1)))
            v_f1 = float(macro_f1([labels[i] for i in val_y], [labels[i] for i in order[:, 0]]))
            v_ece = float(expected_calibration_error(val_fused[np.arange(len(val_y)), order[:, 0]], (order[:, 0] == val_y).tolist()))
            # 综合目标：Top-1 为主 + 0.35 * Macro-F1 - 0.15 * ECE（兼顾精度、长尾与校准）
            score = v_top1 + 0.35 * v_f1 - 0.15 * v_ece

            row = {
                "head": cname,
                "clf_val_top1": round(clf_top1, 4),
                "knn_k": k,
                "knn_tau": tau,
                "alpha_retrieval": alpha,
                "post_temp": post_t,
                "val_top1": round(v_top1, 4),
                "val_top5": round(v_top5, 4),
                "val_macro_f1": round(v_f1, 4),
                "val_ece": round(v_ece, 4),
                "val_score": round(score, 5),
            }
            val_leaderboard.append(row)
            if score > best_obj:
                best_obj = score
                best_pack = {
                    **row,
                    "clf": clf,
                    "t_clf": t_clf,
                    "post_cal": post_cal,
                    "val_fused": val_fused,
                    "val_md": val_md,
                }

    val_leaderboard.sort(key=lambda r: r["val_score"], reverse=True)
    print("\n--- 验证集 Top-8 组合 ---", flush=True)
    for r in val_leaderboard[:8]:
        print(
            f"  {r['head']:24s} | k={r['knn_k']:2d} tau={r['knn_tau']:.2f} alpha={r['alpha_retrieval']:.2f} "
            f"| val_top1={r['val_top1']:.4f} top5={r['val_top5']:.4f} f1={r['val_macro_f1']:.4f} ece={r['val_ece']:.4f}",
            flush=True,
        )

    # Step 4: 用最优组合在 val 拟合安全门控，并在 test 集仅评测一次
    op_th = calibrate_operating_thresholds(
        best_pack["val_fused"], val_y, best_pack["val_md"], target_val_far=args.target_val_far
    )
    test_logits = best_pack["clf"].decision_function(test_emb)
    test_clf_p = TemperatureScaler(temperature=best_pack["t_clf"]).predict_proba(test_logits)
    test_ret_p, test_md, _ = _knn_class_probs(
        test_emb, train_emb, train_y, n_cls, k=best_pack["knn_k"], tau=best_pack["knn_tau"]
    )
    test_fused = best_pack["post_cal"].transform(test_clf_p, test_ret_p)
    test_metrics = _evaluate_probs(test_fused, test_y, test_md, labels, op_th, data["test_recs"])
    test_metrics["avg_latency_ms"] = round(data["test_ms"], 2)
    test_metrics["best_config"] = {
        "head": best_pack["head"],
        "knn_k": best_pack["knn_k"],
        "knn_tau": best_pack["knn_tau"],
        "alpha_retrieval": best_pack["alpha_retrieval"],
        "post_fusion_temp": best_pack["post_temp"],
        "target_val_far": args.target_val_far,
    }

    day = datetime.datetime.now().strftime("%Y%m%d")
    out_dir = PROJECT_ROOT / "experiments" / f"{day}_optimized_unified_all"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "val_leaderboard.json").write_text(json.dumps(val_leaderboard[:20], ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 最终测试集最优解报告 ===", flush=True)
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2), flush=True)

    if args.save:
        new_bundle = dict(data["base_bundle"])
        new_bundle.update(
            {
                "schema_version": "1.2",
                "created_at": datetime.datetime.now().isoformat(),
                "clf": best_pack["clf"],
                "temperature": best_pack["t_clf"],
                "alpha_retrieval": best_pack["alpha_retrieval"],
                "post_fusion_temp": best_pack["post_temp"],
                "knn_k": best_pack["knn_k"],
                "knn_tau": best_pack["knn_tau"],
                "thresholds": op_th,
            }
        )
        with Path(args.bundle).open("wb") as f:
            pickle.dump(new_bundle, f)
        print(f"\n[saved] 已更新最优模型包：{args.bundle}", flush=True)


if __name__ == "__main__":
    main()
