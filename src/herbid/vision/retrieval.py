"""Split-isolated vector index for L2/C standard image retrieval & OOD distance scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class RetrievalHit:
    label: str
    path: str
    group: Optional[str]
    cosine_similarity: float
    cosine_distance: float


class TrainOnlyVectorIndex:
    """L2-normalized cosine retrieval index (exact NumPy default, optional FAISS)."""

    def __init__(self, use_faiss: bool = False) -> None:
        self._embeddings: Optional[np.ndarray] = None
        self._labels: List[str] = []
        self._paths: List[str] = []
        self._groups: List[Optional[str]] = []
        self._use_faiss = use_faiss
        self._faiss_index = None

    @staticmethod
    def _l2_normalize(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.clip(norms, 1e-12, None)

    def build(
        self,
        embeddings: np.ndarray,
        labels: Sequence[str],
        paths: Sequence[str],
        splits: Sequence[str],
        groups: Optional[Sequence[Optional[str]]] = None,
    ) -> None:
        """Enforce train-only indexing rule from docs/02."""
        non_train = {s for s in splits if s != "train"}
        if non_train:
            raise ValueError(f"Vector index strictly forbids non-train splits, got: {sorted(non_train)}")
        normed = self._l2_normalize(embeddings)
        self._embeddings = normed
        self._labels = list(labels)
        self._paths = list(paths)
        self._groups = list(groups) if groups is not None else [None] * len(labels)

        if self._use_faiss:
            try:
                import faiss  # type: ignore

                faiss.omp_set_num_threads(1)
                idx = faiss.IndexFlatIP(normed.shape[1])
                idx.add(normed)
                self._faiss_index = idx
            except Exception:
                self._faiss_index = None
        else:
            self._faiss_index = None

    def search(self, query_embeddings: np.ndarray, top_k: int = 5) -> Tuple[List[List[RetrievalHit]], np.ndarray]:
        if self._embeddings is None:
            raise RuntimeError("Index has not been built yet")
        q = self._l2_normalize(query_embeddings)
        k = min(top_k, len(self._labels))

        if self._faiss_index is not None:
            sims, idxs = self._faiss_index.search(q, k)
        else:
            sim_mat = q @ self._embeddings.T
            idxs = np.argpartition(-sim_mat, kth=k - 1, axis=1)[:, :k]
            row_ids = np.arange(q.shape[0])[:, None]
            part_sims = sim_mat[row_ids, idxs]
            order = np.argsort(-part_sims, axis=1)
            idxs = idxs[row_ids, order]
            sims = part_sims[row_ids, order]

        hits_batch: List[List[RetrievalHit]] = []
        min_dists = np.empty(q.shape[0], dtype=np.float32)
        for row_idx in range(q.shape[0]):
            row_hits: List[RetrievalHit] = []
            for j in range(k):
                pos = int(idxs[row_idx, j])
                sim = float(sims[row_idx, j])
                dist = max(0.0, 1.0 - sim)
                row_hits.append(
                    RetrievalHit(
                        label=self._labels[pos],
                        path=self._paths[pos],
                        group=self._groups[pos],
                        cosine_similarity=sim,
                        cosine_distance=dist,
                    )
                )
            min_dists[row_idx] = row_hits[0].cosine_distance if row_hits else 1.0
            hits_batch.append(row_hits)
        return hits_batch, min_dists
