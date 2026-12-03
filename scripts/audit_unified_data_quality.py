"""Fast comprehensive data quality audit for `unified_all` (181,182 images) using cached V4 embeddings.

Audits:
1. Header-level integrity & low-resolution / extreme-aspect-ratio scan across all 181,182 images.
2. Cross-split near-duplicate / leakage detection (val & test vs train cosine similarity >= 0.985 / 0.970).
3. Train-internal same-class near-duplicate cluster detection (cosine similarity >= 0.990 / 0.980).
4. Confident-learning mislabeled & severe-outlier detection on train (classifier + prototype + exact LOO k-NN).
5. Exports structured CSVs, JSON summary, and a self-contained visual HTML review report with thumbnails.
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from herbid.config import PROJECT_ROOT
from herbid.decision.calibration import TemperatureScaler
from herbid.vision.single_image import _BundleUnpickler, _l2_normalize


def _thumb_b64(path: Path, max_side: int = 160) -> str:
    if not path.is_file():
        return ""
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            s = min(1.0, max_side / max(w, h))
            if s < 1.0:
                rgb = rgb.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=78)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


def _cross_split_max_sim(
    q_emb: np.ndarray,
    ref_emb: np.ndarray,
    chunk_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """For each query embedding, find max cosine similarity and argmax index in ref_emb."""
    n_q = q_emb.shape[0]
    max_sims = np.zeros((n_q,), dtype=np.float32)
    max_idxs = np.zeros((n_q,), dtype=np.int64)
    for start in range(0, n_q, chunk_size):
        end = min(n_q, start + chunk_size)
        sims = q_emb[start:end] @ ref_emb.T
        idxs = np.argmax(sims, axis=1)
        max_idxs[start:end] = idxs
        max_sims[start:end] = sims[np.arange(end - start), idxs]
    return max_sims, max_idxs


def _exact_loo_knn(
    cand_indices: np.ndarray,
    train_emb: np.ndarray,
    train_y: np.ndarray,
    k: int = 10,
    chunk_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact leave-one-out k-NN majority label, agreement count, and nearest neighbor dist."""
    n_c = len(cand_indices)
    maj_label = np.zeros((n_c,), dtype=np.int64)
    maj_count = np.zeros((n_c,), dtype=np.int32)
    same_cls_count = np.zeros((n_c,), dtype=np.int32)
    nn1_dist = np.zeros((n_c,), dtype=np.float32)

    for start in range(0, n_c, chunk_size):
        end = min(n_c, start + chunk_size)
        idxs = cand_indices[start:end]
        q = train_emb[idxs]
        sims = q @ train_emb.T  # [chunk, N_train]
        # Mask self
        for local_i, gi in enumerate(idxs):
            sims[local_i, gi] = -2.0
        topk = np.argpartition(-sims, kth=k, axis=1)[:, :k]
        rows = np.arange(end - start)[:, None]
        part_sims = sims[rows, topk]
        order = np.argsort(-part_sims, axis=1)
        topk = topk[rows, order]
        part_sims = part_sims[rows, order]

        for local_i, gi in enumerate(idxs):
            out_i = start + local_i
            nn1_dist[out_i] = float(np.clip(1.0 - part_sims[local_i, 0], 0.0, 1.0))
            ny = train_y[topk[local_i]]
            c = Counter(int(x) for x in ny)
            ml, mc = c.most_common(1)[0]
            maj_label[out_i] = ml
            maj_count[out_i] = mc
            same_cls_count[out_i] = c.get(int(train_y[gi]), 0)

    return maj_label, maj_count, same_cls_count, nn1_dist


def main() -> None:
    t0 = time.perf_counter()
    out_dir = PROJECT_ROOT / "experiments" / "20261203_data_audit_v5"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load splits.csv
    splits_path = PROJECT_ROOT / "data" / "unified_all" / "splits.csv"
    with splits_path.open(encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))

    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] in {"val", "valid"}]
    test_rows = [r for r in all_rows if r["split"] == "test"]
    print(f"[audit] Splits loaded: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}", flush=True)

    # Load cached V4 embeddings and bundle
    z = np.load(PROJECT_ROOT / "models" / "unified_all_base_lora_feats.npz")
    train_emb = _l2_normalize(z["train_emb"].astype(np.float32))
    train_y = z["train_y"].astype(np.int64)
    val_emb = _l2_normalize(z["val_emb"].astype(np.float32))
    val_y = z["val_y"].astype(np.int64)
    test_emb = _l2_normalize(z["test_emb"].astype(np.float32))
    test_y = z["test_y"].astype(np.int64)

    assert len(train_rows) == len(train_y) and len(val_rows) == len(val_y) and len(test_rows) == len(test_y)

    with (PROJECT_ROOT / "models" / "unified_all_base_lora_dinov2_single_image.pkl").open("rb") as f:
        bundle = _BundleUnpickler(f).load()
    labels: List[str] = list(bundle["labels"])
    clf = bundle["clf"]
    scaler = TemperatureScaler(temperature=float(bundle["temperature"]))

    # 1. Header-level integrity & low-res scan
    t1 = time.perf_counter()
    corrupted: List[Dict[str, Any]] = []
    low_res: List[Dict[str, Any]] = []
    extreme_ar: List[Dict[str, Any]] = []
    for r in all_rows:
        p = PROJECT_ROOT / r["path"]
        if not p.is_file():
            corrupted.append({**r, "issue": "MISSING"})
            continue
        try:
            with Image.open(p) as im:
                w, h = im.size
            if min(w, h) < 96:
                low_res.append({**r, "w": w, "h": h, "issue": "LOW_RES_LT96"})
            ar = max(w, h) / max(1, min(w, h))
            if ar > 4.0:
                extreme_ar.append({**r, "w": w, "h": h, "ar": round(ar, 2), "issue": "EXTREME_ASPECT"})
        except Exception as exc:
            corrupted.append({**r, "issue": f"CORRUPT:{type(exc).__name__}"})
    print(
        f"[audit] 1. Integrity scan ({time.perf_counter()-t1:.1f}s): corrupted={len(corrupted)}, low_res(<96px)={len(low_res)}, extreme_ar(>4x)={len(extreme_ar)}",
        flush=True,
    )

    # 2. Cross-split near-duplicate audit (val & test vs train)
    t2 = time.perf_counter()
    val_max_sim, val_max_idx = _cross_split_max_sim(val_emb, train_emb)
    test_max_sim, test_max_idx = _cross_split_max_sim(test_emb, train_emb)

    cross_dups: List[Dict[str, Any]] = []
    for split_name, q_rows, q_sims, q_idxs in [
        ("val", val_rows, val_max_sim, val_max_idx),
        ("test", test_rows, test_max_sim, test_max_idx),
    ]:
        hit_i = np.where(q_sims >= 0.970)[0]
        for qi in hit_i:
            ti = int(q_idxs[qi])
            sim = float(q_sims[qi])
            qr = q_rows[int(qi)]
            tr = train_rows[ti]
            cross_dups.append({
                "query_split": split_name,
                "sim": round(sim, 5),
                "severity": "EXACT_OR_NEAR_IDENTICAL(>=0.985)" if sim >= 0.985 else "NEAR_DUP(0.970-0.985)",
                "same_label": int(qr["class"] == tr["class"]),
                "cross_source": int(qr["source_dataset"] != tr["source_dataset"]),
                "query_class": qr["class"],
                "query_source": qr["source_dataset"],
                "query_path": qr["path"],
                "train_class": tr["class"],
                "train_source": tr["source_dataset"],
                "train_path": tr["path"],
            })
    cross_dups.sort(key=lambda x: -x["sim"])
    n_cross_985 = sum(1 for x in cross_dups if x["sim"] >= 0.985)
    n_cross_985_diff_src = sum(1 for x in cross_dups if x["sim"] >= 0.985 and x["cross_source"] == 1)
    n_cross_985_conflict = sum(1 for x in cross_dups if x["sim"] >= 0.985 and x["same_label"] == 0)
    print(
        f"[audit] 2. Cross-split dups ({time.perf_counter()-t2:.1f}s): >=0.985={n_cross_985} (cross-src={n_cross_985_diff_src}, label-conflict={n_cross_985_conflict}), >=0.970={len(cross_dups)}",
        flush=True,
    )

    # 3. Train-internal same-class near-duplicate clusters
    t3 = time.perf_counter()
    by_cls: Dict[int, List[int]] = defaultdict(list)
    for i, y in enumerate(train_y):
        by_cls[int(y)].append(i)

    train_dup_990 = 0
    train_dup_980 = 0
    train_dup_by_source: Counter[str] = Counter()
    redundant_train_indices: List[int] = []
    for c_idx, idxs in by_cls.items():
        if len(idxs) < 2:
            continue
        sub = train_emb[idxs]
        sim_mat = sub @ sub.T
        np.fill_diagonal(sim_mat, -1.0)
        # Union-find / greedy keep-first for >= 0.990
        kept = np.ones(len(idxs), dtype=bool)
        for local_i in range(len(idxs)):
            if not kept[local_i]:
                continue
            dups = np.where(sim_mat[local_i, local_i + 1 :] >= 0.990)[0] + (local_i + 1)
            for d in dups:
                if kept[d]:
                    kept[d] = False
                    train_dup_990 += 1
                    gi = idxs[int(d)]
                    redundant_train_indices.append(gi)
                    train_dup_by_source[train_rows[gi]["source_dataset"]] += 1
        # Count >= 0.980 pairs having any twin
        max_other = np.max(sim_mat, axis=1)
        train_dup_980 += int(np.sum(max_other >= 0.980))

    print(
        f"[audit] 3. Train-internal dups ({time.perf_counter()-t3:.1f}s): redundant_to_drop(>=0.990)={train_dup_990}, imgs_with_twin(>=0.980)={train_dup_980}, by_src={dict(train_dup_by_source)}",
        flush=True,
    )

    # 4. Confident-Learning mislabeled + severe outlier detection on train
    t4 = time.perf_counter()
    # Compute class centroids
    n_cls = len(labels)
    centroids = np.zeros((n_cls, train_emb.shape[1]), dtype=np.float32)
    for c_idx, idxs in by_cls.items():
        centroids[c_idx] = _l2_normalize(np.mean(train_emb[idxs], axis=0))
    sim_to_own_centroid = np.sum(train_emb * centroids[train_y], axis=1)

    # Compute classifier probs in chunks
    tr_probs = np.zeros((len(train_y), n_cls), dtype=np.float32)
    for s in range(0, len(train_y), 4096):
        e = min(len(train_y), s + 4096)
        tr_probs[s:e] = scaler.predict_proba(clf.decision_function(train_emb[s:e]))
    pred_y = np.argmax(tr_probs, axis=1)
    pred_p = tr_probs[np.arange(len(train_y)), pred_y]
    given_p = tr_probs[np.arange(len(train_y)), train_y]

    # Candidate pool for exact LOO k-NN:
    # (a) classifier strongly disagrees with given label (given_p < 0.25 & pred_y != train_y)
    # (b) lowest 1500 similarity-to-own-centroid (outliers)
    mis_cands = np.where((pred_y != train_y) & (given_p < 0.25))[0]
    out_cands = np.argsort(sim_to_own_centroid)[:1500]
    cand_pool = np.unique(np.concatenate([mis_cands, out_cands]))
    print(f"[audit] 4. Running exact LOO k-NN on {len(cand_pool)} suspicious train candidates...", flush=True)
    loo_maj, loo_mc, loo_same, loo_nn1_dist = _exact_loo_knn(cand_pool, train_emb, train_y, k=10)

    suspicious_mislabeled: List[Dict[str, Any]] = []
    severe_outliers: List[Dict[str, Any]] = []
    for pos, gi in enumerate(cand_pool):
        gi_int = int(gi)
        r = train_rows[gi_int]
        gy = int(train_y[gi_int])
        py = int(pred_y[gi_int])
        gp = float(given_p[gi_int])
        pp = float(pred_p[gi_int])
        c_sim = float(sim_to_own_centroid[gi_int])
        lm = int(loo_maj[pos])
        lmc = int(loo_mc[pos])
        lsc = int(loo_same[pos])
        nd = float(loo_nn1_dist[pos])

        if py != gy and gp < 0.10 and pp >= 0.75 and lm != gy and lmc >= 6:
            suspicious_mislabeled.append({
                "train_idx": gi_int,
                "given_class": labels[gy],
                "pred_class": labels[py],
                "loo_knn_class": labels[lm],
                "given_prob": round(gp, 4),
                "pred_prob": round(pp, 4),
                "loo_knn_votes": f"{lmc}/10",
                "loo_same_cls_votes": f"{lsc}/10",
                "centroid_sim": round(c_sim, 4),
                "source_dataset": r["source_dataset"],
                "path": r["path"],
            })
        elif c_sim < 0.45 and lsc <= 2 and nd > 0.35:
            severe_outliers.append({
                "train_idx": gi_int,
                "given_class": labels[gy],
                "pred_class": labels[py],
                "given_prob": round(gp, 4),
                "pred_prob": round(pp, 4),
                "loo_same_cls_votes": f"{lsc}/10",
                "centroid_sim": round(c_sim, 4),
                "nn1_dist": round(nd, 4),
                "source_dataset": r["source_dataset"],
                "path": r["path"],
            })

    suspicious_mislabeled.sort(key=lambda x: (-x["pred_prob"], x["given_prob"]))
    severe_outliers.sort(key=lambda x: x["centroid_sim"])
    print(
        f"[audit] 4. Done ({time.perf_counter()-t4:.1f}s): high-conf mislabeled={len(suspicious_mislabeled)}, severe outliers={len(severe_outliers)}",
        flush=True,
    )

    # Save CSVs
    def _save_csv(name: str, items: List[Dict[str, Any]]) -> None:
        if not items:
            return
        fieldnames: List[str] = []
        for it in items:
            for k in it.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with (out_dir / name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(items)

    _save_csv("cross_split_dups.csv", cross_dups)
    _save_csv("suspicious_mislabeled.csv", suspicious_mislabeled)
    _save_csv("severe_outliers.csv", severe_outliers)
    _save_csv("low_res_and_corrupted.csv", corrupted + low_res + extreme_ar)

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "total_images": len(all_rows),
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "test_images": len(test_rows),
        "integrity": {
            "corrupted_or_missing": len(corrupted),
            "low_res_min_side_lt_96": len(low_res),
            "extreme_aspect_gt_4x": len(extreme_ar),
            "low_res_by_source": dict(Counter(r["source_dataset"] for r in low_res)),
        },
        "cross_split_near_duplicates": {
            "ge_0985_total": n_cross_985,
            "ge_0985_cross_source": n_cross_985_diff_src,
            "ge_0985_label_conflict": n_cross_985_conflict,
            "ge_0970_total": len(cross_dups),
            "by_source_pair_ge_0985": dict(
                Counter(f"{x['query_source']}<->{x['train_source']}" for x in cross_dups if x["sim"] >= 0.985)
            ),
        },
        "train_internal_near_duplicates": {
            "redundant_to_drop_ge_0990": train_dup_990,
            "imgs_with_twin_ge_0980": train_dup_980,
            "redundant_by_source": dict(train_dup_by_source),
        },
        "confident_learning_train_noise": {
            "high_conf_mislabeled": len(suspicious_mislabeled),
            "mislabeled_by_source": dict(Counter(x["source_dataset"] for x in suspicious_mislabeled)),
            "top_mislabeled_pairs": [
                [f"{k[0]} -> {k[1]}", v]
                for k, v in Counter((x["given_class"], x["pred_class"]) for x in suspicious_mislabeled).most_common(12)
            ],
            "severe_outliers": len(severe_outliers),
            "outliers_by_source": dict(Counter(x["source_dataset"] for x in severe_outliers)),
        },
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. Build self-contained visual HTML review report
    html_parts = [
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>",
        "<title>HerbID V5 数据质量审计报告</title>",
        "<style>",
        "body{font-family:-apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif;margin:24px;background:#f8fafc;color:#0f172a;}",
        "h1,h2{margin:16px 0 8px;} .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:24px;}",
        ".card{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:14px;box-shadow:0 1px 2px rgba(0,0,0,.04);}",
        ".card .num{font-size:24px;font-weight:700;color:#2563eb;} .card .lbl{font-size:13px;color:#475569;margin-top:4px;}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px;margin-bottom:28px;}",
        ".item{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:10px;font-size:12px;}",
        ".item img{width:100%;height:150px;object-fit:contain;background:#0f172a0a;border-radius:6px;}",
        ".badge{display:inline-block;padding:2px 6px;border-radius:4px;font-size:11px;font-weight:600;}",
        ".bad{background:#fee2e2;color:#b91c1c;} .good{background:#dcfce7;color:#15803d;} .src{background:#e0f2fe;color:#0369a1;}",
        ".pair-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px;}",
        ".pair{display:flex;gap:8px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:10px;font-size:12px;}",
        ".pair .half{flex:1;min-width:0;} .pair img{width:100%;height:130px;object-fit:contain;background:#0f172a0a;border-radius:6px;}",
        "</style></head><body>",
        "<h1>HerbID V5 数据质量审计报告（unified_all 181,182 张）</h1>",
        "<div class='cards'>",
        f"<div class='card'><div class='num'>{len(corrupted)} / {len(low_res)}</div><div class='lbl'>损坏缺失 / 低清(&lt;96px)</div></div>",
        f"<div class='card'><div class='num'>{n_cross_985}</div><div class='lbl'>跨 Split 近重复 (sim≥0.985)<br>跨源 {n_cross_985_diff_src} · 标签冲突 {n_cross_985_conflict}</div></div>",
        f"<div class='card'><div class='num'>{train_dup_990}</div><div class='lbl'>训练集内部近重复冗余 (≥0.990)</div></div>",
        f"<div class='card'><div class='num'>{len(suspicious_mislabeled)}</div><div class='lbl'>高置信可疑错标 (Confident Learning)</div></div>",
        f"<div class='card'><div class='num'>{len(severe_outliers)}</div><div class='lbl'>严重离群/疑似脏图</div></div>",
        "</div>",
    ]

    html_parts.append(f"<h2>一、Top 60 高置信可疑错标样本（共检出 {len(suspicious_mislabeled)} 张）</h2><div class='grid'>")
    for x in suspicious_mislabeled[:60]:
        b64 = _thumb_b64(PROJECT_ROOT / x["path"])
        html_parts.append(
            f"<div class='item'><img src='{b64}'/>"
            f"<div style='margin-top:6px'><span class='badge bad'>原标: {html.escape(x['given_class'])}</span> "
            f"<span class='badge good'>疑似: {html.escape(x['pred_class'])}</span></div>"
            f"<div style='margin-top:4px;color:#475569'>原标概率 {x['given_prob']} · 疑似概率 {x['pred_prob']} · LOO近邻 {x['loo_knn_votes']}</div>"
            f"<div style='margin-top:2px'><span class='badge src'>{html.escape(x['source_dataset'])}</span></div></div>"
        )
    html_parts.append("</div>")

    html_parts.append(f"<h2>二、Top 40 严重离群 / 疑似非饮片脏图（共检出 {len(severe_outliers)} 张）</h2><div class='grid'>")
    for x in severe_outliers[:40]:
        b64 = _thumb_b64(PROJECT_ROOT / x["path"])
        html_parts.append(
            f"<div class='item'><img src='{b64}'/>"
            f"<div style='margin-top:6px'><span class='badge bad'>原标: {html.escape(x['given_class'])}</span> "
            f"<span class='badge src'>{html.escape(x['source_dataset'])}</span></div>"
            f"<div style='margin-top:4px;color:#475569'>类中心相似度 {x['centroid_sim']} · 同类近邻 {x['loo_same_cls_votes']} · nn1距离 {x['nn1_dist']}</div></div>"
        )
    html_parts.append("</div>")

    html_parts.append(f"<h2>三、Top 24 跨 Split 近重复对（sim ≥ 0.985 共 {n_cross_985} 对）</h2><div class='pair-grid'>")
    for x in cross_dups[:24]:
        b1 = _thumb_b64(PROJECT_ROOT / x["query_path"])
        b2 = _thumb_b64(PROJECT_ROOT / x["train_path"])
        tag = "同标签泄漏" if x["same_label"] else "标签冲突!"
        html_parts.append(
            f"<div class='pair'><div class='half'><img src='{b1}'/><div><b>{x['query_split']}</b>: {html.escape(x['query_class'])} ({html.escape(x['query_source'])})</div></div>"
            f"<div class='half'><img src='{b2}'/><div><b>train</b>: {html.escape(x['train_class'])} ({html.escape(x['train_source'])})</div>"
            f"<div style='margin-top:4px'><span class='badge bad'>sim={x['sim']:.4f} · {tag}</span></div></div></div>"
        )
    html_parts.append("</div></body></html>")

    (out_dir / "audit_review.html").write_text("\n".join(html_parts), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"\n[audit] Visual HTML review report -> {out_dir / 'audit_review.html'}", flush=True)


if __name__ == "__main__":
    main()
