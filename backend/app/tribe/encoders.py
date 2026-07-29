"""Encoders that turn windowed EEG into embeddings.

These are real signal-processing pipelines, not learned checkpoints — which is
deliberate. The point of the Explorer is the *analysis* layer, and a
reproducible encoder that runs on a laptop in seconds lets every metric in the
UI be a genuine measurement of genuine recordings. Swap any of these for a
pretrained foundation model's forward pass and nothing downstream changes.

The four representations mirror the synthetic corpus so both datasets tell the
same story with the same vocabulary:

    tribe_ea      Euclidean-aligned tangent-space features. The "aligned"
                  representation: per-subject covariance whitening (He & Wu,
                  2020) is the standard, well-understood way to remove subject
                  identity from EEG, and it is exactly the operation the
                  synthetic corpus models with its adversarial head.
    tribe_pre     The same features *without* alignment. The pre-alignment
                  representation.
    csp_lda       Supervised common spatial patterns — the classical baseline.
    bandpower     Per-channel log band power. The weak baseline: no spatial
                  filtering at all.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, fractional_matrix_power, logm

BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

# Sensorimotor rhythms carry motor imagery; the covariance features are built
# on this band rather than broadband, which is standard for MI decoding.
MI_BAND = (8.0, 30.0)


def mi_bandpass(x: np.ndarray, sfreq: float, band: tuple[float, float] = MI_BAND) -> np.ndarray:
    """Zero-phase band-pass for the covariance features.

    Windows are stored broadband so the spectral read-out can see delta through
    gamma, which means the covariance path has to narrow the band itself. A
    4th-order Butterworth run forwards and backwards keeps the phase intact —
    covariance is phase-sensitive, so a causal filter would distort exactly the
    cross-channel structure being measured.
    """
    from scipy.signal import butter, sosfiltfilt

    lo, hi = band
    nyq = sfreq / 2.0
    hi = min(hi, nyq * 0.95)
    if lo >= hi:
        return x
    sos = butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=2)


def _regularise(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Shrink toward the identity so log/inverse are well conditioned."""
    n = cov.shape[0]
    trace = np.trace(cov) / n
    return (1 - eps) * cov + eps * trace * np.eye(n)


def covariances(x: np.ndarray) -> np.ndarray:
    """Sample covariance per window. x: (n_windows, n_channels, n_times)."""
    x = x - x.mean(axis=2, keepdims=True)
    n_times = x.shape[2]
    cov = np.einsum("nct,ndt->ncd", x, x) / max(1, n_times - 1)
    return np.stack([_regularise(c) for c in cov])


def euclidean_align(cov: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """Per-subject Euclidean alignment (He & Wu, 2020).

    Each subject's covariances are whitened by the inverse square root of their
    own arithmetic mean, so every subject's reference state becomes the
    identity. This is the real counterpart of TRIBE's alignment objective: it
    removes the subject-specific component without touching class structure.
    """
    out = np.empty_like(cov)
    for s in np.unique(subjects):
        m = subjects == s
        mean = _regularise(cov[m].mean(axis=0))
        whitener = np.real(fractional_matrix_power(mean, -0.5))
        out[m] = whitener @ cov[m] @ whitener
    return out


def tangent_space(cov: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Project SPD covariances to the tangent space at `reference`.

    Riemannian geometry is the strongest classical representation for EEG; the
    tangent-space map turns the manifold of covariance matrices into a vector
    space where ordinary linear probes and cosine similarity behave sensibly —
    which is what the rest of the Explorer assumes.
    """
    if reference is None:
        reference = _regularise(cov.mean(axis=0))
    whitener = np.real(fractional_matrix_power(reference, -0.5))
    n = cov.shape[1]
    iu = np.triu_indices(n)
    # Off-diagonal terms are counted twice in the inner product; sqrt(2) keeps
    # the vectorised form isometric.
    weights = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    out = np.empty((len(cov), len(iu[0])), dtype=np.float32)
    for i, c in enumerate(cov):
        logc = np.real(logm(_regularise(whitener @ c @ whitener)))
        out[i] = (logc[iu] * weights).astype(np.float32)
    return out


def band_power(x: np.ndarray, sfreq: float, bands: dict | None = None) -> np.ndarray:
    """Log band power per channel per band. x: (n_windows, n_channels, n_times)."""
    bands = bands or BANDS
    n_times = x.shape[2]
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    # Hann window before the FFT — rectangular windows leak badly at these lengths.
    win = np.hanning(n_times)[None, None, :]
    spectrum = np.abs(np.fft.rfft(x * win, axis=2)) ** 2

    feats = []
    for lo, hi in bands.values():
        sel = (freqs >= lo) & (freqs < hi)
        feats.append(np.log(spectrum[:, :, sel].mean(axis=2) + 1e-12))
    return np.concatenate(feats, axis=1).astype(np.float32)


def band_power_by_band(x: np.ndarray, sfreq: float) -> dict[str, np.ndarray]:
    """Log band power keyed by band name. Each value is (n_windows, n_channels)."""
    n_times = x.shape[2]
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    win = np.hanning(n_times)[None, None, :]
    spectrum = np.abs(np.fft.rfft(x * win, axis=2)) ** 2
    out = {}
    for name, (lo, hi) in BANDS.items():
        sel = (freqs >= lo) & (freqs < hi)
        out[name] = np.log(spectrum[:, :, sel].mean(axis=2) + 1e-12).astype(np.float32)
    return out


def csp_filters(x: np.ndarray, labels: np.ndarray, n_components: int = 6) -> np.ndarray:
    """Common spatial patterns, one-vs-rest per class.

    Returns a (n_filters, n_channels) projection matrix. Implemented directly
    rather than via mne so the artifact builder has no hard MNE dependency.

    One-vs-rest is redundant when there are only two classes: class A against
    the rest and class B against the rest are the *same* generalised
    eigenproblem with the spectrum reversed, so every filter would appear twice
    and half the feature dimensions would be copies. Several of the MOABB
    datasets are two-class, so the duplicates are removed rather than assumed
    away — collinear filters are dropped, which also cleans up the near-
    duplicates that show up between correlated classes in the many-class case.
    """
    cov = covariances(x)
    classes = np.unique(labels)
    per_class = max(2, n_components // max(1, len(classes)))
    half = max(1, per_class // 2)

    candidates: list[np.ndarray] = []
    for c in classes:
        c1 = _regularise(cov[labels == c].mean(axis=0))
        c2 = _regularise(cov[labels != c].mean(axis=0))
        vals, vecs = eigh(c1, c1 + c2)
        order = np.argsort(vals)
        # Extremes of the generalised spectrum: maximal variance ratio each way.
        keep = np.concatenate([order[:half], order[-half:]])
        candidates.extend(vecs[:, k] for k in keep)

    # Deduplicate by direction only. The vectors themselves keep the scaling
    # eigh gives them (orthonormal with respect to the total covariance), which
    # is the conventional CSP normalisation and what the log-variance read-out
    # downstream expects.
    kept: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    for v in candidates:
        unit = v / max(float(np.linalg.norm(v)), 1e-12)
        if any(abs(float(unit @ u)) > 0.999 for u in directions):
            continue
        directions.append(unit)
        kept.append(v)
    return np.stack(kept if kept else [np.ones(cov.shape[1]) / np.sqrt(cov.shape[1])])


def csp_features(x: np.ndarray, filters: np.ndarray) -> np.ndarray:
    """Log-variance of CSP-projected signals — the classical MI feature."""
    projected = np.einsum("fc,nct->nft", filters, x)
    var = projected.var(axis=2)
    var = var / np.clip(var.sum(axis=1, keepdims=True), 1e-12, None)
    return np.log(var + 1e-12).astype(np.float32)


def l2_normalise(x: np.ndarray) -> np.ndarray:
    return (x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)).astype(np.float32)


def compress(z: np.ndarray, max_dim: int = 256, seed: int = 0) -> np.ndarray:
    """L2-normalise, reducing the dimension first when it is unwieldy."""
    from sklearn.decomposition import PCA

    if z.shape[1] <= max_dim:
        return l2_normalise(z)
    # PCA keeps the tangent-space features tractable without discarding the
    # geometry the metrics depend on.
    n = min(max_dim, z.shape[0], z.shape[1])
    return l2_normalise(PCA(n_components=n, random_state=seed).fit_transform(z))


PRIMARY = "tribe_ea"
PRE_ALIGNMENT = "tribe_pre"

REPRESENTATIONS: list[dict] = [
    {
        "key": "tribe_ea",
        "label": "Riemannian + EA",
        "short": "tangent space · per-subject Euclidean alignment",
        "description": (
            "Covariance per window, whitened by each subject's own mean "
            "covariance (Euclidean alignment; He & Wu, 2020), then projected to "
            "the tangent space at the corpus mean. This is the real counterpart "
            "of an alignment objective: subject identity is removed by "
            "construction rather than learned away."
        ),
    },
    {
        "key": "tribe_pre",
        "label": "Riemannian (pre-alignment)",
        "short": "tangent space · no subject alignment",
        "description": (
            "Identical features with the alignment step removed. Same class "
            "structure, but each subject's covariance offset is left in — the "
            "control that shows what alignment is actually buying."
        ),
    },
    {
        "key": "csp_lda",
        "label": "CSP + log-variance",
        "short": "supervised spatial filters",
        "description": (
            "Common spatial patterns fitted one-vs-rest, read out as log "
            "variance. The classical motor-imagery pipeline. Read its "
            "cross-subject number as an upper bound: the Explorer needs one "
            "fixed space per representation, so the filters are fitted on the "
            "whole corpus and the held-out subject is not held out from them."
        ),
    },
    {
        "key": "bandpower",
        "label": "Band power",
        "short": "log power per channel per band",
        "description": (
            "Log power in five bands per channel, with no spatial filtering at "
            "all. The weak baseline: everything that is left when cross-channel "
            "structure is discarded."
        ),
    },
]


def build_representations(
    windows: np.ndarray,
    labels: np.ndarray,
    subjects: np.ndarray,
    sfreq: float,
    max_dim: int = 256,
) -> dict[str, np.ndarray]:
    """All four representations from broadband windowed EEG.

    windows: (n_windows, n_channels, n_times), broadband. The covariance and
    CSP paths narrow to the sensorimotor band themselves; band power reads the
    broadband signal, which is the only way its wider bands mean anything.
    """
    narrow = mi_bandpass(windows, sfreq)

    cov = covariances(narrow)
    aligned = euclidean_align(cov, subjects)

    return {
        "tribe_ea": compress(tangent_space(aligned), max_dim),
        "tribe_pre": compress(tangent_space(cov), max_dim),
        "csp_lda": l2_normalise(csp_features(narrow, csp_filters(narrow, labels))),
        "bandpower": compress(band_power(windows, sfreq), max_dim),
    }
