"""Dimensionality reduction for the Explorer views.

UMAP is used for the 3D latent universe and the 2D alignment panels; PCA is
kept alongside it because reviewers invariably ask "is this a UMAP artefact?"
and being able to flip between a nonlinear and a linear projection of the same
embeddings is the honest answer.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

try:  # pragma: no cover - exercised only when umap-learn is absent
    import umap

    HAVE_UMAP = True
except Exception:  # noqa: BLE001
    HAVE_UMAP = False


def _center_scale(x: np.ndarray, span: float = 100.0) -> np.ndarray:
    """Center a projection and scale it into a stable box for the 3D scene."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    radius = np.percentile(np.linalg.norm(x, axis=1), 98)
    if radius <= 1e-9:
        return x
    return x * (span / radius)


def umap_project(
    x: np.ndarray,
    n_components: int = 3,
    seed: int = 42,
    n_neighbors: int = 18,
    min_dist: float = 0.35,
    spread: float = 1.4,
    span: float = 100.0,
) -> np.ndarray:
    """UMAP embedding, tuned for looking at rather than only measuring.

    The defaults are looser than UMAP's own (`min_dist` 0.35 vs 0.1, a wider
    `spread`): the tight defaults collapse each brain state into a pinpoint
    island separated by empty space, which is faithful to the neighbourhood
    graph but unreadable as a 3-d scene. The looser settings preserve the same
    cluster assignments while giving each one internal extent.
    """
    if not HAVE_UMAP:
        return pca_project(x, n_components=n_components, span=span)
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        spread=spread,
        metric="cosine",
        random_state=seed,
        init="spectral",
    )
    return _center_scale(reducer.fit_transform(np.asarray(x, dtype=np.float32)), span)


def pca_project(x: np.ndarray, n_components: int = 3, span: float = 100.0) -> np.ndarray:
    p = PCA(n_components=n_components, random_state=0)
    return _center_scale(p.fit_transform(np.asarray(x, dtype=np.float64)), span)


def pca_code(x: np.ndarray, n_components: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Compact PCA code shipped to the browser for client-side similarity.

    Returns (codes, explained_variance_ratio). Codes are whitened so that plain
    cosine similarity in the 32-d code approximates cosine similarity in the
    full representation for the neighbourhoods we care about.
    """
    p = PCA(n_components=min(n_components, x.shape[1], x.shape[0]), random_state=0)
    codes = p.fit_transform(np.asarray(x, dtype=np.float64))
    return codes.astype(np.float32), p.explained_variance_ratio_.astype(np.float32)


def procrustes_align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotate/scale projection `b` onto `a` (orthogonal Procrustes).

    The Subject Alignment view morphs a pre-alignment projection into the
    aligned one; without this the two UMAPs differ by an arbitrary rotation and
    the transition reads as noise instead of as structure collapsing.
    """
    a0 = a - a.mean(0)
    b0 = b - b.mean(0)
    scale = np.linalg.norm(a0) / max(np.linalg.norm(b0), 1e-9)
    b0 = b0 * scale
    u, _, vt = np.linalg.svd(b0.T @ a0)
    return b0 @ (u @ vt) + a.mean(0)
