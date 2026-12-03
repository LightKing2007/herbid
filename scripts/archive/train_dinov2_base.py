"""exp/dinov2-base-backbone 实验分支：DINOv2-Base (768d) 全量模型训练与验证集寻优脚本。

亮点：
1. 独立产物命名：models/unified_all_base_dinov2_single_image.pkl（绝不覆盖 main 的 Small 模型包，且网页端自动识别）。
2. 全量 768 维特征提取并按 float16 缓存至 models/unified_all_dinov2_base_feats.npz，断点/复跑秒级加载。
3. 针对 768 维特征在验证集上搜索 ResidualMLPCosineHead (hidden=1024/1536) × logit_adj_tau × (knn_k, knn_tau)
   × 二次校准与联合门控，严格零泄漏，仅在最后于测试集评测一次。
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
    _eval_transform,
    _fit_torch_residual_mlp_cosine_head,
    _knn_class_probs,
    _l2_normalize,
    _make_dual_views,
)

DEFAULT_BASE_BACKBONE = "vit_base_patch14_dinov2.lvd142m"


@torch.no_grad()
def _encode_split(
    recs: Sequence[SplitRecord],
    root_dir: Path,
    label_to_idx: Dict[str, int],
    model: DINOv2FeatureBackbone,
    img_size: int,
    batch_size: int,
    device: torch.device,
    dual_view: bool,
    tag: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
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
        if dual_view:
            feats = raw.reshape(-1, 2, raw.shape[-1])
            f0 = _l2_normalize(feats[:, 0, :])
            f1 = _l2_normalize(feats[:, 1, :])
            embs.append(_l2_normalize(0.65 * f0 + 0.35 * f1).astype(np.float16))
        else:
            embs.append(_l2_normalize(raw).astype(np.float16))
        buf.clear()

    flush_limit = batch_size * (2 if dual_view else 1)
    for idx, rec in enumerate(recs, start=1):
        with Image.open(root_dir / rec.path) as im:
            if dual_view:
                full_im, zoom_im = _make_dual_views(im, img_size)
                buf.append(tf(full_im))
                buf.append(tf(zoom_im))
            else:
                buf.append(tf(im.convert("RGB")))
        ys.append(label_to_idx[rec.label])
        if len(buf) >= flush_limit:
            flush()
        if idx % 4000 == 0 or idx == len(recs):
            dt = time.perf_counter() - t0
            speed = dt * 1000.0 / idx
            print(f"[dinov2_base/{tag}] {idx}/{len(recs)} ({dt:.1f}s, {speed:.1f} ms/img)", flush=True)
    flush()
    dt = time.perf_counter() - t0
    ms = dt * 1000.0 / max(1, len(recs))
    return np.concatenate(embs, axis=0), np.array(ys, dtype=np.int64), ms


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
    ap = argparse.ArgumentParser(description="Train & optimize DINOv2-Base (768d) unified_all HerbID bundle")
    ap.add_argument("--dataset", default="unified_all")
    ap.add_argument("--backbone", default=DEFAULT_BASE_BACKBONE)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--dual-view-train", action="store_true", help="训练集也用双视图提特征（更一致但耗时约 2 倍）")
    ap.add_argument("--cache", default=str(DEFAULT_BUNDLE_DIR / "unified_all_dinov2_base_feats.npz"))
    ap.add_argument("--out-bundle", default=str(DEFAULT_BUNDLE_DIR / "unified_all_base_dinov2_single_image.pkl"))
    ap.add_argument("--target-val-far", type=float, default=0.008)
    args = ap.parse_args()

    meta = assert_dataset_allowed(args.dataset, track="A")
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

    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split in {"val", "valid"}]
    test_recs = [r for r in records if r.split == "test"]
    labels = sorted({r.label for r in records})
    label_to_idx = {c: i for i, c in enumerate(labels)}
    n_cls = len(labels)
    device = select_device()
    cache_path = Path(args.cache)

    if cache_path.is_file():
        print(f"[cache] 命中 DINOv2-Base 特征缓存：{cache_path}", flush=True)
        z = np.load(cache_path)
        train_emb = z["train_emb"].astype(np.float32)
        train_y = z["train_y"].astype(np.int64)
        val_emb = z["val_emb"].astype(np.float32)
        val_y = z["val_y"].astype(np.int64)
        test_emb = z["test_emb"].astype(np.float32)
        test_y = z["test_y"].astype(np.int64)
        test_ms = float(z["test_ms"])
    else:
        print(f"[dinov2_base] 加载主干 {args.backbone} (device={device})...", flush=True)
        model = DINOv2FeatureBackbone(backbone_name=args.backbone, pretrained=True).to(device)
        model.eval()
        train_emb16, train_y, _ = _encode_split(
            train_recs, root_dir, label_to_idx, model, args.img_size, args.batch_size, device, args.dual_view_train, "train"
        )
        val_emb16, val_y, _ = _encode_split(
            val_recs, root_dir, label_to_idx, model, args.img_size, args.batch_size, device, True, "val"
        )
        test_emb16, test_y, test_ms = _encode_split(
            test_recs, root_dir, label_to_idx, model, args.img_size, args.batch_size, device, True, "test"
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            train_emb=train_emb16,
            train_y=train_y,
            val_emb=val_emb16,
            val_y=val_y,
            test_emb=test_emb16,
            test_y=test_y,
            test_ms=np.array(test_ms),
        )
        print(f"[cache] 768 维特征缓存已保存：{cache_path}", flush=True)
        train_emb = train_emb16.astype(np.float32)
        val_emb = val_emb16.astype(np.float32)
        test_emb = test_emb16.astype(np.float32)

    # Step 1: 验证集 k-NN 检索预计算
    print("\n=== Step 1: 验证集 k-NN 检索预计算 (768d) ===", flush=True)
    knn_grid = [(7, 0.04), (15, 0.05), (15, 0.07), (25, 0.05)]
    val_knn_cache: Dict[Tuple[int, float], Tuple[np.ndarray, np.ndarray]] = {}
    for k, tau in knn_grid:
        rp, md, _ = _knn_class_probs(val_emb, train_emb, train_y, n_cls, k=k, tau=tau)
        acc = float(np.mean(rp.argmax(1) == val_y))
        val_knn_cache[(k, tau)] = (rp, md)
        print(f"  [val k-NN 768d] k={k:2d}, tau={tau:.2f} -> val_top1={acc:.4f}", flush=True)

    # Step 2: 残差 MLP 余弦适配头搜索（1024 / 1536 隐层 × tau_la）
    print("\n=== Step 2: 训练 768 维 ResidualMLPCosineHead 候选 ===", flush=True)
    candidates: List[Tuple[str, Any]] = []
    for hidden_dim in (1024, 1536):
        for tau_la in (0.0, 0.1):
            cname = f"res_mlp{hidden_dim}_cosine_tau{tau_la}"
            print(f"\n--- 训练 {cname} ---", flush=True)
            head = _fit_torch_residual_mlp_cosine_head(
                train_emb,
                train_y,
                val_emb,
                val_y,
                num_classes=n_cls,
                device=device,
                hidden_dim=hidden_dim,
                epochs=32,
                lr=1.5e-3,
                weight_decay=3e-4,
                dropout=0.30,
                label_smoothing=0.03,
                logit_adj_tau=tau_la,
            )
            candidates.append((cname, head))

    # Step 3: 验证集联合融合与二次校准寻优
    print("\n=== Step 3: 验证集联合寻优 ===", flush=True)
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
            post_cal = PostFusionCalibrator(alpha_retrieval=0.15)
            alpha, post_t = post_cal.fit(val_clf_p, val_ret_p, val_y)
            val_fused = post_cal.transform(val_clf_p, val_ret_p)

            order = np.argsort(-val_fused, axis=1)
            v_top1 = float(np.mean(order[:, 0] == val_y))
            v_top5 = float(np.mean(np.any(order[:, :5] == val_y[:, None], axis=1)))
            v_f1 = float(macro_f1([labels[i] for i in val_y], [labels[i] for i in order[:, 0]]))
            v_ece = float(expected_calibration_error(val_fused[np.arange(len(val_y)), order[:, 0]], (order[:, 0] == val_y).tolist()))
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
    print("\n--- 验证集 Top-6 组合 ---", flush=True)
    for r in val_leaderboard[:6]:
        print(
            f"  {r['head']:26s} | k={r['knn_k']:2d} tau={r['knn_tau']:.2f} alpha={r['alpha_retrieval']:.2f} "
            f"| val_top1={r['val_top1']:.4f} top5={r['val_top5']:.4f} f1={r['val_macro_f1']:.4f} ece={r['val_ece']:.4f}",
            flush=True,
        )

    # Step 4: 在 test 集仅评测一次并保存独立模型包（train_embeds_norm 用 float16 省一半体积）
    op_th = calibrate_operating_thresholds(
        best_pack["val_fused"], val_y, best_pack["val_md"], target_val_far=args.target_val_far
    )
    test_logits = best_pack["clf"].decision_function(test_emb)
    test_clf_p = TemperatureScaler(temperature=best_pack["t_clf"]).predict_proba(test_logits)
    test_ret_p, test_md, _ = _knn_class_probs(
        test_emb, train_emb, train_y, n_cls, k=best_pack["knn_k"], tau=best_pack["knn_tau"]
    )
    test_fused = best_pack["post_cal"].transform(test_clf_p, test_ret_p)
    test_metrics = _evaluate_probs(test_fused, test_y, test_md, labels, op_th, test_recs)
    test_metrics["avg_latency_ms"] = round(test_ms, 2)
    test_metrics["backbone"] = args.backbone
    test_metrics["bundle_path"] = args.out_bundle
    test_metrics["best_config"] = {
        "head": best_pack["head"],
        "knn_k": best_pack["knn_k"],
        "knn_tau": best_pack["knn_tau"],
        "alpha_retrieval": best_pack["alpha_retrieval"],
        "post_fusion_temp": best_pack["post_temp"],
        "target_val_far": args.target_val_far,
    }

    out_bundle = Path(args.out_bundle)
    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    bundle_obj = {
        "schema_version": "1.2",
        "created_at": datetime.datetime.now().isoformat(),
        "dataset": f"{args.dataset}_base",
        "dataset_root_rel": meta["root_dir"],
        "backbone_name": args.backbone,
        "img_size": args.img_size,
        "labels": labels,
        "train_embeds_norm": train_emb.astype(np.float16),
        "train_y": train_y,
        "train_paths": [r.path for r in train_recs],
        "clf": best_pack["clf"],
        "temperature": best_pack["t_clf"],
        "alpha_retrieval": best_pack["alpha_retrieval"],
        "post_fusion_temp": best_pack["post_temp"],
        "knn_k": best_pack["knn_k"],
        "knn_tau": best_pack["knn_tau"],
        "thresholds": op_th,
    }
    with out_bundle.open("wb") as f:
        pickle.dump(bundle_obj, f)

    day = datetime.datetime.now().strftime("%Y%m%d")
    out_dir = PROJECT_ROOT / "experiments" / f"{day}_dinov2_base_unified_all"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "val_leaderboard.json").write_text(json.dumps(val_leaderboard[:20], ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== DINOv2-Base (768d) 最终测试集报告 ===", flush=True)
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"\n[saved] 独立模型包已保存（不影响 main 的 Small 模型）：{out_bundle}", flush=True)


if __name__ == "__main__":
    main()
