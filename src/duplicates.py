"""Duplicate complaint detection using FAISS cosine similarity + area + time window."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple, Union

import faiss
import numpy as np

from src.config import DEFAULT_DUPLICATE_THRESHOLD, DEFAULT_DUPLICATE_WINDOW_HOURS
from src.preprocess import preprocess_text


def _to_epoch_seconds(ts: Union[str, datetime, float, int]) -> float:
    """Convert timestamp strings or datetimes into epoch seconds."""
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, datetime):
        return ts.timestamp()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(str(ts).strip(), fmt).timestamp()
        except ValueError:
            continue
    return datetime.fromisoformat(str(ts).strip()).timestamp()


class DuplicateDetector:
    """FAISS inner-product index over L2-normalized embeddings for near-duplicate checks."""

    def __init__(
        self,
        threshold: float = DEFAULT_DUPLICATE_THRESHOLD,
        window_hours: int = DEFAULT_DUPLICATE_WINDOW_HOURS,
    ) -> None:
        self.threshold = threshold
        self.window_seconds = window_hours * 3600.0
        self.index: Optional[faiss.IndexFlatIP] = None
        self.complaint_ids: List[str] = []
        self.areas: List[str] = []
        self.timestamps: List[float] = []

    def fit(
        self,
        embeddings: np.ndarray,
        complaint_ids: Sequence[str],
        areas: Sequence[str],
        timestamps: Sequence[Union[str, datetime, float]],
    ) -> "DuplicateDetector":
        """Build FAISS cosine similarity index from normalized embeddings."""
        vecs = np.asarray(embeddings, dtype=np.float32)
        if vecs.ndim != 2 or len(vecs) == 0:
            raise ValueError("embeddings must be a non-empty 2D array")
        faiss.normalize_L2(vecs)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

        self.complaint_ids = [str(cid) for cid in complaint_ids]
        self.areas = [str(a).strip().lower() for a in areas]
        self.timestamps = [_to_epoch_seconds(t) for t in timestamps]
        return self

    def add(
        self,
        embedding: np.ndarray,
        complaint_id: str,
        area: str,
        timestamp: Union[str, datetime, float],
    ) -> None:
        """Append a single complaint vector and metadata to the live FAISS index."""
        vec = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(vec)
        if self.index is None:
            self.index = faiss.IndexFlatIP(vec.shape[1])
        self.index.add(vec)
        self.complaint_ids.append(str(complaint_id))
        self.areas.append(str(area).strip().lower())
        self.timestamps.append(_to_epoch_seconds(timestamp))

    def find_duplicate(
        self,
        query_embedding: np.ndarray,
        area: str,
        timestamp: Union[str, datetime, float],
        exclude_id: Optional[str] = None,
        top_k: int = 40,
    ) -> Tuple[Optional[str], float]:
        """Return (duplicate_of_id, similarity) if a same-area match exceeds threshold."""
        if self.index is None or self.index.ntotal == 0:
            return None, 0.0

        vec = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(vec)
        k = min(top_k, self.index.ntotal)
        sims, idxs = self.index.search(vec, k)

        q_area = str(area).strip().lower()
        q_ts = _to_epoch_seconds(timestamp)
        best_same_area_sim = 0.0

        for sim, idx in zip(sims[0], idxs[0]):
            if idx < 0:
                continue
            cid = self.complaint_ids[idx]
            if exclude_id is not None and cid == exclude_id:
                continue
            if self.areas[idx] != q_area:
                continue
            if abs(q_ts - self.timestamps[idx]) > self.window_seconds:
                continue
            if sim > best_same_area_sim:
                best_same_area_sim = float(sim)
            if sim >= self.threshold:
                return cid, float(sim)

        return None, best_same_area_sim


class BaselineExactDuplicateDetector:
    """Baseline duplicate detector using exact normalized text + area + time window."""

    def __init__(self, window_hours: int = DEFAULT_DUPLICATE_WINDOW_HOURS) -> None:
        self.window_seconds = window_hours * 3600.0
        self.buckets: Dict[Tuple[str, str], List[Tuple[str, float]]] = {}

    def fit(
        self,
        texts: Sequence[str],
        complaint_ids: Sequence[str],
        areas: Sequence[str],
        timestamps: Sequence[Union[str, datetime, float]],
    ) -> "BaselineExactDuplicateDetector":
        self.buckets.clear()
        for text, cid, area, ts in zip(texts, complaint_ids, areas, timestamps):
            key = (str(area).strip().lower(), preprocess_text(text, mask_pii=True))
            self.buckets.setdefault(key, []).append((str(cid), _to_epoch_seconds(ts)))
        return self

    def find_duplicate(
        self,
        text: str,
        area: str,
        timestamp: Union[str, datetime, float],
        exclude_id: Optional[str] = None,
    ) -> Optional[str]:
        key = (str(area).strip().lower(), preprocess_text(text, mask_pii=True))
        q_ts = _to_epoch_seconds(timestamp)
        for cid, ts in self.buckets.get(key, []):
            if exclude_id is not None and cid == exclude_id:
                continue
            if abs(q_ts - ts) <= self.window_seconds:
                return cid
        return None
