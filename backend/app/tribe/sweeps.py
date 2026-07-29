"""Ablations that were actually run, and a scaling curve that was measured.

The synthetic corpus ships a training ledger — parameter counts, GPU hours,
loss curves — because it is describing a model that was, in the fiction,
trained. There is no training run behind the real datasets, so inventing one
would be a lie in the one place a reader is most likely to take the numbers at
face value.

What replaces it is the honest version of the same question: which parts of the
pipeline earn their place, and how much does cross-subject accuracy improve as
the cohort grows. Every row below is a pipeline that was constructed and
evaluated at generation time, and the wall-clock column is the time it actually
took on the machine that built the artifact.
"""

from __future__ import annotations

import time

import numpy as np

from .encoders import (
    band_power,
    compress,
    covariances,
    csp_features,
    csp_filters,
    euclidean_align,
    l2_normalise,
    mi_bandpass,
    tangent_space,
)
from .metrics import loso_accuracy

SWEEP_DIM = 128


def _log_diagonal(cov: np.ndarray) -> np.ndarray:
    """Log variance per channel — the covariance with its off-diagonal deleted."""
    diag = np.stack([np.diag(c) for c in cov])
    return np.log(np.clip(diag, 1e-12, None)).astype(np.float32)


def _configs(windows: np.ndarray, sfreq: float) -> list[dict]:
    """The pipelines to evaluate, each as a name plus a thunk that builds it."""
    narrow = mi_bandpass(windows, sfreq)

    def cov_narrow() -> np.ndarray:
        return covariances(narrow)

    return [
        {
            "id": "ea_tangent",
            "name": "Riemannian + Euclidean alignment",
            "status": "shipped",
            "tag": "primary",
            "note": "The representation every other view in the app is built on.",
            "build": lambda labels, subjects: compress(
                tangent_space(euclidean_align(cov_narrow(), subjects)), SWEEP_DIM
            ),
        },
        {
            "id": "tangent_only",
            "name": "Riemannian, no alignment",
            "status": "ablation",
            "tag": "−alignment",
            "note": "Drops the per-subject whitening. Isolates what alignment buys.",
            "build": lambda labels, subjects: compress(tangent_space(cov_narrow()), SWEEP_DIM),
        },
        {
            "id": "ea_tangent_32",
            "name": "Riemannian + EA, 32 dimensions",
            "status": "ablation",
            "tag": "−dims",
            "note": "The same features truncated hard, to show how much of the "
            "tangent space is doing work.",
            "build": lambda labels, subjects: compress(
                tangent_space(euclidean_align(cov_narrow(), subjects)), 32
            ),
        },
        {
            "id": "log_diag",
            "name": "Log variance per channel",
            "status": "ablation",
            "tag": "−covariance",
            "note": "Covariance with every off-diagonal term deleted: spatial "
            "power without any spatial relationship.",
            "build": lambda labels, subjects: compress(
                _log_diagonal(euclidean_align(cov_narrow(), subjects)), SWEEP_DIM
            ),
        },
        {
            "id": "alpha_only",
            "name": "Alpha band only (8-13 Hz)",
            "status": "ablation",
            "tag": "−beta",
            "note": "Sensorimotor mu alone, with the beta rhythm filtered out.",
            "build": lambda labels, subjects: compress(
                tangent_space(
                    euclidean_align(covariances(mi_bandpass(windows, sfreq, (8.0, 13.0))), subjects)
                ),
                SWEEP_DIM,
            ),
        },
        {
            "id": "beta_only",
            "name": "Beta band only (13-30 Hz)",
            "status": "ablation",
            "tag": "−alpha",
            "note": "The complementary half of the sensorimotor range.",
            "build": lambda labels, subjects: compress(
                tangent_space(
                    euclidean_align(
                        covariances(mi_bandpass(windows, sfreq, (13.0, 30.0))), subjects
                    )
                ),
                SWEEP_DIM,
            ),
        },
        {
            "id": "csp",
            "name": "CSP + log-variance",
            "status": "baseline",
            "tag": "classical",
            "note": "The standard motor-imagery pipeline, fitted on the whole "
            "corpus — an optimistic reading, not a like-for-like one.",
            "build": lambda labels, subjects: l2_normalise(
                csp_features(narrow, csp_filters(narrow, labels))
            ),
        },
        {
            "id": "bandpower",
            "name": "Band power",
            "status": "baseline",
            "tag": "weak",
            "note": "Log power in five bands per channel. No spatial filtering.",
            "build": lambda labels, subjects: compress(band_power(windows, sfreq), SWEEP_DIM),
        },
    ]


def scaling_curve(
    x: np.ndarray,
    states: np.ndarray,
    subjects: np.ndarray,
    draws: int = 5,
    seed: int = 0,
) -> dict:
    """Accuracy on held-out subjects as the training cohort grows.

    For each cohort size, several random subsets are drawn and each is tested
    on every subject it did not contain. The interval is a 95% confidence
    interval over those draws — it narrows as cohorts get large not because the
    model gets more certain but because there are fewer distinct subsets left
    to draw, which is worth knowing when reading the right-hand end.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    uniq = np.array(sorted(set(subjects.tolist())))
    n = len(uniq)
    if n < 3:
        return {"axis": "training subjects", "points": []}

    ladder = sorted({1, 2, 3, max(1, n // 4), max(1, n // 2), max(1, (3 * n) // 4), n - 1})
    ladder = [k for k in ladder if 1 <= k <= n - 1]

    rng = np.random.default_rng(seed)
    points = []
    for k in ladder:
        accs = []
        for _ in range(draws):
            train_subj = rng.choice(uniq, size=k, replace=False)
            tr = np.isin(subjects, train_subj)
            te = ~tr
            if len(np.unique(states[tr])) < 2 or not te.any():
                continue
            sc = StandardScaler().fit(x[tr])
            clf = LogisticRegression(max_iter=2000, random_state=0).fit(
                sc.transform(x[tr]), states[tr]
            )
            accs.append(float((clf.predict(sc.transform(x[te])) == states[te]).mean()))
        if not accs:
            continue
        mean = float(np.mean(accs))
        sem = float(np.std(accs) / np.sqrt(len(accs))) if len(accs) > 1 else 0.0
        points.append(
            {"subjects": int(k), "loso": round(mean, 4), "ci": round(1.96 * sem, 4)}
        )
    return {"axis": "training subjects", "points": points}


def build_sweep(
    windows: np.ndarray,
    states: np.ndarray,
    subjects: np.ndarray,
    sfreq: float,
    verbose: bool = True,
) -> dict:
    """Evaluate every pipeline config, then measure the scaling curve."""
    runs = []
    baseline: float | None = None
    primary_x: np.ndarray | None = None

    for cfg in _configs(windows, sfreq):
        t0 = time.time()
        x = cfg["build"](states, subjects)
        acc, std = loso_accuracy(x, states, subjects)
        seconds = time.time() - t0
        if baseline is None:
            baseline = acc
            primary_x = x
        runs.append(
            {
                "id": cfg["id"],
                "name": cfg["name"],
                "status": cfg["status"],
                "tag": cfg["tag"],
                "note": cfg["note"],
                "dim": int(x.shape[1]),
                "loso": round(float(acc), 4),
                "losoStd": round(float(std), 4),
                "deltaVsPrimary": round(float(acc - baseline), 4),
                "seconds": round(float(seconds), 2),
            }
        )
        if verbose:
            print(
                f"  sweep {cfg['id']:<16} dim={x.shape[1]:<4} "
                f"LOSO={acc:.3f}±{std:.3f}  ({seconds:.1f}s)",
                flush=True,
            )

    assert primary_x is not None
    if verbose:
        print("  scaling curve ...", flush=True)
    return {
        "runs": runs,
        "scaling": scaling_curve(primary_x, states, subjects),
        "note": (
            "Every row was built and scored while this artifact was generated. "
            "Δ is against the primary pipeline on the same windows and the same "
            "leave-one-subject-out folds."
        ),
    }
