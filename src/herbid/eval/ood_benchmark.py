"""5-fold 20% Open-Set (OOD / Unseen Herb) Rejection Benchmark using saved DINOv2 embeddings."""

from __future__ import annotations

import datetime
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression

from herbid.config import PROJECT_ROOT
from herbid.eval.metrics import ood_auroc
from herbid.vision.single_image import DEFAULT_BUNDLE_DIR


def _fpr_at_95_tpr(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Compute FPR of OOD detection when 95% of OOD samples are caught (higher score = more OOD)."""
    if len(id_scores) == 0 or len(ood_scores) == 0:
        return 1.0
    threshold = float(np.quantile(ood_scores, 0.05))
    return float(np.mean(id_scores >= threshold))


def run_5fold_ood_benchmark(
    bundle_path: Path = DEFAULT_BUNDLE_DIR / "nbtcm_dinov2_single_image.pkl",
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Hold out 20% of classes per fold as unseen OOD herbs; evaluate distance & entropy rejection."""
    with Path(bundle_path).open("rb") as f:
        bundle = pickle.load(f)

    embs = np.asarray(bundle["train_embeds_norm"], dtype=np.float32)
    y = np.asarray(bundle["train_y"], dtype=np.int64)
    labels: List[str] = list(bundle["labels"])
    n_classes = len(labels)

    rng = np.random.default_rng(seed)
    perm_classes = rng.permutation(n_classes)
    folds = np.array_split(perm_classes, n_folds)

    fold_results: List[Dict[str, Any]] = []
    for fold_idx, unseen_cls in enumerate(folds):
        unseen_set = set(int(c) for c in unseen_cls)
        seen_mask = np.array([int(lbl) not in unseen_set for lbl in y], dtype=bool)
        unseen_mask = ~seen_mask

        # Split seen samples 80/20 into seen-train (index) and seen-eval (ID test)
        seen_indices = np.where(seen_mask)[0]
        rng.shuffle(seen_indices)
        cut = int(len(seen_indices) * 0.8)
        idx_train = seen_indices[:cut]
        idx_id_eval = seen_indices[cut:]
        idx_ood_eval = np.where(unseen_mask)[0]

        train_e = embs[idx_train]
        train_y = y[idx_train]
        id_e = embs[idx_id_eval]
        ood_e = embs[idx_ood_eval]

        # Score 1: Nearest-neighbor cosine distance (1 - max cosine sim)
        id_dist = 1.0 - np.max(id_e @ train_e.T, axis=1)
        ood_dist = 1.0 - np.max(ood_e @ train_e.T, axis=1)

        # Score 2: 1 - max softmax probability from linear head on seen classes
        clf = LogisticRegression(max_iter=500, C=10.0).fit(train_e, train_y)
        id_msp = 1.0 - np.max(clf.predict_proba(id_e), axis=1)
        ood_msp = 1.0 - np.max(clf.predict_proba(ood_e), axis=1)

        # Score 3: Fused OOD score (0.6 * cosine_dist + 0.4 * (1 - MSP))
        id_fused = 0.6 * id_dist + 0.4 * id_msp
        ood_fused = 0.6 * ood_dist + 0.4 * ood_msp

        fold_results.append(
            {
                "fold": fold_idx + 1,
                "unseen_classes": [labels[int(c)] for c in unseen_cls],
                "auroc_cosine_dist": round(ood_auroc(id_dist.tolist(), ood_dist.tolist()), 4),
                "fpr95_cosine_dist": round(_fpr_at_95_tpr(id_dist, ood_dist), 4),
                "auroc_msp": round(ood_auroc(id_msp.tolist(), ood_msp.tolist()), 4),
                "auroc_fused": round(ood_auroc(id_fused.tolist(), ood_fused.tolist()), 4),
                "fpr95_fused": round(_fpr_at_95_tpr(id_fused, ood_fused), 4),
            }
        )

    summary = {
        "dataset": bundle.get("dataset", "nbtcm"),
        "n_folds": n_folds,
        "holdout_ratio": 1.0 / n_folds,
        "mean_auroc_cosine_dist": round(float(np.mean([r["auroc_cosine_dist"] for r in fold_results])), 4),
        "mean_fpr95_cosine_dist": round(float(np.mean([r["fpr95_cosine_dist"] for r in fold_results])), 4),
        "mean_auroc_msp": round(float(np.mean([r["auroc_msp"] for r in fold_results])), 4),
        "mean_auroc_fused": round(float(np.mean([r["auroc_fused"] for r in fold_results])), 4),
        "mean_fpr95_fused": round(float(np.mean([r["fpr95_fused"] for r in fold_results])), 4),
        "folds": fold_results,
    }

    day = datetime.datetime.now().strftime("%Y%m%d")
    exp_dir = PROJECT_ROOT / "experiments" / f"{day}_ood_5fold_{summary['dataset']}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_5fold_ood_benchmark()
    print(json.dumps(res, ensure_ascii=False, indent=2))
