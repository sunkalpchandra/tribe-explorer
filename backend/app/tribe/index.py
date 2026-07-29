"""FAISS-backed nearest-neighbour search over TRIBE representations.

Powers the "Nearest Neural Memory" panel: given a brain state, retrieve the
most similar states in the corpus. Embeddings are L2-normalised, so an inner
product index is exact cosine similarity.
"""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover
    import faiss

    HAVE_FAISS = True
except Exception:  # noqa: BLE001
    HAVE_FAISS = False


class NeuralMemory:
    """Thin wrapper so the API and the offline artifact builder share a path."""

    def __init__(self, vectors: np.ndarray, ids: list[str]):
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must align")
        self.ids = ids
        self.id_to_row = {sid: i for i, sid in enumerate(ids)}
        v = np.ascontiguousarray(vectors, dtype=np.float32)
        v /= np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)
        self.vectors = v
        self.backend = "faiss" if HAVE_FAISS else "numpy"
        if HAVE_FAISS:
            self.index = faiss.IndexFlatIP(v.shape[1])
            self.index.add(v)

    def search_vector(self, q: np.ndarray, k: int = 12) -> tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(np.atleast_2d(q), dtype=np.float32)
        q /= np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-9, None)
        if HAVE_FAISS:
            sims, idx = self.index.search(q, k)
        else:
            sims_full = q @ self.vectors.T
            idx = np.argsort(-sims_full, axis=1)[:, :k]
            sims = np.take_along_axis(sims_full, idx, axis=1)
        return sims, idx

    def neighbours_of(self, sample_id: str, k: int = 12) -> list[dict]:
        row = self.id_to_row[sample_id]
        sims, idx = self.search_vector(self.vectors[row], k=k + 1)
        out = []
        for s, i in zip(sims[0], idx[0]):
            if int(i) == row or int(i) < 0:
                continue
            out.append({"id": self.ids[int(i)], "sim": round(float(s), 4)})
            if len(out) == k:
                break
        return out

    def all_neighbours(self, k: int = 12) -> dict[str, list[dict]]:
        sims, idx = self.search_vector(self.vectors, k=k + 1)
        out: dict[str, list[dict]] = {}
        for row, sid in enumerate(self.ids):
            hits = []
            for s, i in zip(sims[row], idx[row]):
                if int(i) == row or int(i) < 0:
                    continue
                hits.append({"id": self.ids[int(i)], "sim": round(float(s), 4)})
                if len(hits) == k:
                    break
            out[sid] = hits
        return out

    def centroid_search(self, rows: list[int], k: int = 12) -> list[dict]:
        c = self.vectors[rows].mean(axis=0)
        sims, idx = self.search_vector(c, k=k)
        return [
            {"id": self.ids[int(i)], "sim": round(float(s), 4)}
            for s, i in zip(sims[0], idx[0])
            if int(i) >= 0
        ]
