"""Quantitative evaluation of a representation space.

These are the numbers the Model Comparison view renders. They are computed, not
authored: swap in a real checkpoint's embeddings and the same code produces the
real scores.

Metric glossary
---------------
state_silhouette          Silhouette (cosine) w.r.t. brain-state labels. Higher
                          is better — how cleanly states occupy their own
                          region of the manifold.
subject_silhouette        Same, w.r.t. subject identity. **Lower is better**:
                          a representation that clusters by *who you are*
                          rather than *what you are doing* will not transfer.
subject_decodability      5-fold accuracy of a linear probe predicting subject
                          identity. Chance = 1/n_subjects. Lower is better.
loso_state_accuracy       Leave-one-subject-out linear probe over the 9 brain
                          states. The headline generalisation number.
within_subject_accuracy   Same probe, 4-fold CV inside each subject. A
                          data-limited estimate (a few dozen windows per
                          subject against nine classes) — read it across
                          representations, not against LOSO, which trains on
                          the entire remaining cohort.
compactness               mean intra-class distance / mean inter-class
                          distance. Lower is tighter.
retrieval_at_10           Fraction of a sample's 10 nearest neighbours sharing
                          its brain state.
cross_subject_retrieval   Same, after excluding every neighbour from the query
                          subject. The strictest test of subject invariance.
effective_dim             Participation ratio of the covariance spectrum — how
                          many dimensions the representation actually uses.
ece                       Expected calibration error of the decoder posterior.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

HIGHER_IS_BETTER = {
    "state_silhouette": True,
    "subject_silhouette": False,
    "subject_decodability": False,
    "loso_state_accuracy": True,
    "within_subject_accuracy": True,
    "compactness": False,
    "retrieval_at_10": True,
    "cross_subject_retrieval": True,
    "effective_dim": True,
    "ece": False,
}

METRIC_LABELS = {
    "state_silhouette": "Cluster separation",
    "subject_silhouette": "Subject clustering",
    "subject_decodability": "Subject leakage",
    "loso_state_accuracy": "Cross-subject decoding",
    "within_subject_accuracy": "Within-subject decoding",
    "compactness": "Embedding compactness",
    "retrieval_at_10": "Retrieval @10",
    "cross_subject_retrieval": "Cross-subject retrieval",
    "effective_dim": "Effective dimensionality",
    "ece": "Calibration error",
}

METRIC_UNITS = {
    "subject_decodability": "acc",
    "loso_state_accuracy": "acc",
    "within_subject_accuracy": "acc",
    "retrieval_at_10": "prec",
    "cross_subject_retrieval": "prec",
    "effective_dim": "dims",
}


def _sub(x: np.ndarray, y: np.ndarray, limit: int, seed: int = 0):
    """Deterministic subsample used to keep silhouettes cheap."""
    if len(x) <= limit:
        return x, y
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(x), size=limit, replace=False)
    return x[sel], y[sel]


def _probe(seed: int = 0) -> LogisticRegression:
    return LogisticRegression(max_iter=2000, C=1.0, random_state=seed)


def compactness(x: np.ndarray, labels: np.ndarray) -> float:
    xn = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)
    classes = np.unique(labels)
    cents = np.stack([xn[labels == c].mean(0) for c in classes])
    cents /= np.clip(np.linalg.norm(cents, axis=1, keepdims=True), 1e-9, None)
    intra = float(
        np.mean([1 - (xn[labels == c] @ cents[i]).mean() for i, c in enumerate(classes)])
    )
    inter_m = 1 - cents @ cents.T
    inter = float(inter_m[~np.eye(len(classes), dtype=bool)].mean())
    return intra / max(inter, 1e-9)


def effective_dim(x: np.ndarray) -> float:
    """Participation ratio: (sum λ)^2 / sum λ^2."""
    xc = x - x.mean(0, keepdims=True)
    cov = np.cov(xc, rowvar=False)
    ev = np.linalg.eigvalsh(cov)
    ev = np.clip(ev, 0, None)
    return float((ev.sum() ** 2) / max((ev**2).sum(), 1e-12))


def retrieval(
    x: np.ndarray, labels: np.ndarray, subjects: np.ndarray, k: int = 10
) -> tuple[float, float]:
    xn = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)
    sims = xn @ xn.T
    np.fill_diagonal(sims, -np.inf)

    order = np.argsort(-sims, axis=1)[:, :k]
    same = labels[order] == labels[:, None]
    at_k = float(same.mean())

    # Cross-subject: mask out the query subject before ranking.
    masked = sims.copy()
    same_subj = subjects[None, :] == subjects[:, None]
    masked[same_subj] = -np.inf
    order_x = np.argsort(-masked, axis=1)[:, :k]
    same_x = labels[order_x] == labels[:, None]
    return at_k, float(same_x.mean())


def loso_accuracy(x: np.ndarray, labels: np.ndarray, subjects: np.ndarray) -> tuple[float, float]:
    """Leave-one-subject-out probe accuracy. Returns (mean, std across folds)."""
    accs = []
    for s in np.unique(subjects):
        tr, te = subjects != s, subjects == s
        if len(np.unique(labels[tr])) < 2 or te.sum() == 0:
            continue
        sc = StandardScaler().fit(x[tr])
        clf = _probe().fit(sc.transform(x[tr]), labels[tr])
        accs.append(float((clf.predict(sc.transform(x[te])) == labels[te]).mean()))
    return float(np.mean(accs)), float(np.std(accs))


def within_subject_accuracy(x: np.ndarray, labels: np.ndarray, subjects: np.ndarray) -> float:
    """Per-subject probe, 4-fold CV inside each subject.

    Note this is a *data-limited* estimate: each subject contributes only a few
    dozen windows against nine classes, so the absolute number sits below the
    leave-one-subject-out figure, which trains on the whole remaining cohort.
    Compare it across representations, not against LOSO.
    """
    accs = []
    for s in np.unique(subjects):
        m = subjects == s
        xs, ys = x[m], labels[m]
        keep = np.isin(ys, [c for c, n in zip(*np.unique(ys, return_counts=True)) if n >= 4])
        xs, ys = xs[keep], ys[keep]
        if len(np.unique(ys)) < 2 or len(ys) < 16:
            continue
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=0)
        fold = []
        for tr, te in skf.split(xs, ys):
            if len(np.unique(ys[tr])) < 2:
                continue
            sc = StandardScaler().fit(xs[tr])
            clf = _probe().fit(sc.transform(xs[tr]), ys[tr])
            fold.append(float((clf.predict(sc.transform(xs[te])) == ys[te]).mean()))
        if fold:
            accs.append(float(np.mean(fold)))
    return float(np.mean(accs)) if accs else float("nan")


def subject_decodability(x: np.ndarray, subjects: np.ndarray) -> float:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    accs = []
    for tr, te in skf.split(x, subjects):
        sc = StandardScaler().fit(x[tr])
        clf = _probe().fit(sc.transform(x[tr]), subjects[tr])
        accs.append(float((clf.predict(sc.transform(x[te])) == subjects[te]).mean()))
    return float(np.mean(accs))


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, bins: int = 12) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if not m.any():
            continue
        ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_curve(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        out.append(
            {
                "bin": round(float((lo + hi) / 2), 3),
                "n": int(m.sum()),
                "acc": round(float(correct[m].mean()), 4) if m.any() else None,
                "conf": round(float(conf[m].mean()), 4) if m.any() else None,
            }
        )
    return out


def evaluate(
    x: np.ndarray,
    states: np.ndarray,
    subjects: np.ndarray,
    conf: np.ndarray | None = None,
    correct: np.ndarray | None = None,
) -> dict[str, float]:
    xs, ys = _sub(x, states, 900)
    xu, yu = _sub(x, subjects, 900)
    at10, cross = retrieval(x, states, subjects)
    loso, loso_std = loso_accuracy(x, states, subjects)
    out = {
        "state_silhouette": round(float(silhouette_score(xs, ys, metric="cosine")), 4),
        "subject_silhouette": round(float(silhouette_score(xu, yu, metric="cosine")), 4),
        "subject_decodability": round(subject_decodability(x, subjects), 4),
        "loso_state_accuracy": round(loso, 4),
        "loso_state_accuracy_std": round(loso_std, 4),
        "within_subject_accuracy": round(within_subject_accuracy(x, states, subjects), 4),
        "compactness": round(compactness(x, states), 4),
        "retrieval_at_10": round(at10, 4),
        "cross_subject_retrieval": round(cross, 4),
        "effective_dim": round(effective_dim(x), 2),
    }
    if conf is not None and correct is not None:
        out["ece"] = round(expected_calibration_error(conf, correct.astype(float)), 4)
    return out


def subject_similarity(x: np.ndarray, subjects: np.ndarray) -> tuple[list[str], list[list[float]]]:
    """Cosine similarity between per-subject centroids (state-balanced)."""
    xn = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)
    uniq = sorted(set(subjects.tolist()))
    cents = np.stack([xn[subjects == s].mean(0) for s in uniq])
    cents /= np.clip(np.linalg.norm(cents, axis=1, keepdims=True), 1e-9, None)
    m = cents @ cents.T
    return uniq, [[round(float(v), 4) for v in row] for row in m]


def confusion(true: np.ndarray, pred: np.ndarray, order: list[str]) -> list[list[float]]:
    idx = {k: i for i, k in enumerate(order)}
    m = np.zeros((len(order), len(order)))
    for t, p in zip(true, pred):
        m[idx[t], idx[p]] += 1
    m = m / np.clip(m.sum(axis=1, keepdims=True), 1e-9, None)
    return [[round(float(v), 4) for v in row] for row in m]


def dimension_attribution(x: np.ndarray, mask: np.ndarray, top_k: int = 8) -> list[dict]:
    """Which latent dimensions distinguish a subset from the rest (Cohen's d)."""
    a, b = x[mask], x[~mask]
    if len(a) < 2 or len(b) < 2:
        return []
    pooled = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2)
    d = (a.mean(0) - b.mean(0)) / np.clip(pooled, 1e-9, None)
    top = np.argsort(-np.abs(d))[:top_k]
    return [{"dim": int(i), "d": round(float(d[i]), 3)} for i in top]
