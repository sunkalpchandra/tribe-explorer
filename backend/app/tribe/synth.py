"""Synthesis of a TRIBE v2-style neural corpus.

The public TRIBE v2 checkpoint is not distributed with this repository, so the
Explorer ships with a *generative simulator* of its latent space rather than a
pile of random numbers. The simulator reproduces the structural properties that
make a neural foundation model's representation interesting to inspect:

  1. Hierarchy      — task-level centroids with brain-state sub-clusters living
                      in a low-dimensional subspace of R^768.
  2. Subject shift  — a rank-8 subject-identity subspace. How much of it leaks
                      into the representation is what separates TRIBE v2 from
                      its ablations and baselines (see config.REPRESENTATIONS).
  3. Temporal       — sessions are semi-Markov state schedules; consecutive
     structure        windows are correlated and transitions produce genuine
                      *between-cluster* samples rather than outliers.
  4. Nonstationarity— a slow Ornstein-Uhlenbeck drift per session (impedance
                      changes, fatigue) that the model must tolerate.
  5. Calibration    — confidence comes from an actual prototype classifier run
                      in each representation space, so uncertainty is a
                      *consequence* of the geometry instead of a decoration.

Everything is deterministic given a seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C


# ---------------------------------------------------------------------------
# Session protocol: every subject runs the same block design.
# ---------------------------------------------------------------------------
BLOCK_DESIGN: tuple[tuple[str, int], ...] = (
    ("resting_state", 10),
    ("motor_imagery", 16),
    ("attention", 16),
    ("resting_state", 8),
)

# Semi-Markov transition preferences inside a task block.
STATE_TRANSITIONS: dict[str, dict[str, float]] = {
    "mi_prep": {"mi_left": 0.5, "mi_right": 0.5},
    "mi_left": {"mi_prep": 0.75, "mi_right": 0.25},
    "mi_right": {"mi_prep": 0.75, "mi_left": 0.25},
    "att_sustain": {"att_target": 0.55, "att_lapse": 0.45},
    "att_target": {"att_sustain": 0.9, "att_lapse": 0.1},
    "att_lapse": {"att_sustain": 0.85, "att_target": 0.15},
    "rest_open": {"rest_closed": 0.8, "rest_drowsy": 0.2},
    "rest_closed": {"rest_open": 0.55, "rest_drowsy": 0.45},
    "rest_drowsy": {"rest_closed": 0.7, "rest_open": 0.3},
}

# States whose neural signature is intrinsically less distinct. Higher value =>
# noisier window => lower model confidence, entirely through the geometry.
STATE_INSTABILITY: dict[str, float] = {
    "mi_prep": 0.55,
    "mi_left": 0.12,
    "mi_right": 0.14,
    "att_sustain": 0.18,
    "att_target": 0.05,
    "att_lapse": 0.85,
    "rest_open": 0.22,
    "rest_closed": 0.08,
    "rest_drowsy": 0.7,
}

CLASS_SUBSPACE_RANK = 3 + 9 + 1  # tasks + states + shared low-vigilance axis
SUBJECT_SUBSPACE_RANK = 8
DRIFT_SUBSPACE_RANK = 4
TEMPERATURE = 0.062  # prototype-classifier softmax temperature (calibrated: ECE < 0.06)


@dataclass
class Corpus:
    """A fully materialised demo corpus."""

    samples: list[dict]
    embeddings: dict[str, np.ndarray]  # representation key -> (N, dim)
    prototypes: dict[str, np.ndarray]  # representation key -> (n_states, dim)
    posteriors: dict[str, np.ndarray]  # representation key -> (N, n_states)
    subject_vectors: np.ndarray  # (n_subjects, 768) ground-truth nuisance
    rng_seed: int

    @property
    def n(self) -> int:
        return len(self.samples)

    def labels(self, field: str) -> np.ndarray:
        return np.array([s[field] for s in self.samples])


def _orthonormal(rng: np.random.Generator, rank: int, dim: int) -> np.ndarray:
    """`rank` orthonormal directions in R^dim (rows)."""
    q, _ = np.linalg.qr(rng.standard_normal((dim, rank)))
    return q.T


def _build_prototypes(rng: np.random.Generator) -> np.ndarray:
    """State prototypes in R^768 with an explicit task/state hierarchy."""
    basis = _orthonormal(rng, CLASS_SUBSPACE_RANK, C.EMBED_DIM)
    task_axes = {t: basis[i] for i, t in enumerate(C.TASK_KEYS)}
    state_axes = {s: basis[3 + i] for i, s in enumerate(C.STATE_KEYS)}
    low_vigilance = basis[-1]

    protos = np.zeros((len(C.STATE_KEYS), C.EMBED_DIM), dtype=np.float64)
    for i, key in enumerate(C.STATE_KEYS):
        state = C.STATE_BY_KEY[key]
        vec = 1.00 * task_axes[state.task] + 0.62 * state_axes[key]
        # Attention lapses and drowsiness share a vigilance-decrement axis: the
        # two clusters must partially overlap, which is the single most
        # interesting failure mode to surface in the Explorer.
        if key in ("att_lapse", "rest_drowsy"):
            vec = vec + 0.42 * low_vigilance
        # Left/right imagery are near-mirror states: pull them together.
        if key in ("mi_left", "mi_right"):
            vec = vec + 0.18 * task_axes["motor_imagery"]
        protos[i] = vec
    return protos


def _state_schedule(
    rng: np.random.Generator, task: str, n_windows: int
) -> list[tuple[str, float]]:
    """Semi-Markov schedule; returns (state_key, transition_weight) per window.

    `transition_weight` in [0, 0.5] measures how close the window sits to a
    state boundary and is used to blend prototypes, which is what populates the
    space *between* clusters.
    """
    states = C.TASK_BY_KEY[task].states
    # Blocks usually open on their canonical entry state, but not always — a
    # deterministic opener would over-represent it in the corpus.
    entry_weights = np.array([0.55] + [0.45 / (len(states) - 1)] * (len(states) - 1))
    current = str(rng.choice(states, p=entry_weights))
    out: list[tuple[str, float]] = []
    while len(out) < n_windows:
        dwell = max(1, int(round(rng.gamma(shape=4.0, scale=C.STATE_BY_KEY[current].dwell / 4.0))))
        for k in range(dwell):
            if len(out) >= n_windows:
                break
            # ramp: high at the first and last window of a dwell period
            edge = min(k, dwell - 1 - k)
            weight = float(np.clip(0.5 * np.exp(-edge / 0.9), 0.0, 0.5))
            out.append((current, weight))
        probs = STATE_TRANSITIONS[current]
        keys = list(probs)
        current = str(rng.choice(keys, p=np.array([probs[k] for k in keys])))
    return out[:n_windows]


def _ou_drift(
    rng: np.random.Generator, n: int, rank: int, theta: float = 0.12, sigma: float = 1.0
) -> np.ndarray:
    """Ornstein-Uhlenbeck path, (n, rank)."""
    path = np.zeros((n, rank))
    x = rng.standard_normal(rank) * 0.35
    for i in range(n):
        x = x + (-theta * x + sigma * np.sqrt(theta) * rng.standard_normal(rank))
        path[i] = x
    return path / max(1e-6, np.abs(path).max())


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9, None)


def generate_corpus(
    seed: int = C.DEFAULT_SEED,
    n_subjects: int = C.N_SUBJECTS,
    windows_per_session: int = C.WINDOWS_PER_SESSION,
) -> Corpus:
    rng = np.random.default_rng(seed)
    subjects = C.subject_ids(n_subjects)
    n_states = len(C.STATE_KEYS)
    state_index = {k: i for i, k in enumerate(C.STATE_KEYS)}

    prototypes = _build_prototypes(rng)
    subject_basis = _orthonormal(rng, SUBJECT_SUBSPACE_RANK, C.EMBED_DIM)
    drift_basis = _orthonormal(rng, DRIFT_SUBSPACE_RANK, C.EMBED_DIM)

    # Per-subject nuisance vector + a data-quality scalar. Real BCI cohorts have
    # a long tail of "BCI-illiterate" participants; a few subjects here are
    # meaningfully noisier than the rest, which the Explorer should reveal.
    subject_coeffs = rng.standard_normal((n_subjects, SUBJECT_SUBSPACE_RANK))
    subject_vectors = _l2(subject_coeffs @ subject_basis)
    quality = np.clip(rng.normal(1.0, 0.22, size=n_subjects), 0.62, 1.5)
    quality[rng.choice(n_subjects, size=2, replace=False)] = rng.uniform(1.55, 1.85, size=2)

    # Scale the block design to the requested session length.
    design_total = sum(w for _, w in BLOCK_DESIGN)
    scale = windows_per_session / design_total
    design = [(task, max(1, int(round(w * scale)))) for task, w in BLOCK_DESIGN]
    design[-1] = (design[-1][0], max(1, windows_per_session - sum(w for _, w in design[:-1])))

    samples: list[dict] = []
    clean = np.zeros((n_subjects * C.SESSIONS_PER_SUBJECT * windows_per_session, C.EMBED_DIM))
    subj_comp = np.zeros_like(clean)
    drift_comp = np.zeros_like(clean)
    instability = np.zeros(len(clean))

    cursor = 0
    for si, subject in enumerate(subjects):
        for sess in range(C.SESSIONS_PER_SUBJECT):
            session_id = f"{subject}_R{sess + 1:02d}"
            drift = _ou_drift(rng, windows_per_session, DRIFT_SUBSPACE_RANK) @ drift_basis
            w_idx = 0
            for block_i, (task, n_w) in enumerate(design):
                schedule = _state_schedule(rng, task, n_w)
                for k, (state_key, edge_w) in enumerate(schedule):
                    nxt = schedule[k + 1][0] if k + 1 < len(schedule) else state_key
                    prv = schedule[k - 1][0] if k > 0 else state_key
                    neighbour = nxt if (k + 1 < len(schedule) and nxt != state_key) else prv
                    mix = prototypes[state_index[state_key]] * (1 - edge_w) + (
                        prototypes[state_index[neighbour]] * edge_w
                    )
                    clean[cursor] = mix
                    subj_comp[cursor] = subject_vectors[si]
                    drift_comp[cursor] = drift[w_idx]
                    instability[cursor] = (
                        STATE_INSTABILITY[state_key] + 1.15 * edge_w
                    ) * quality[si]
                    samples.append(
                        {
                            "id": f"{session_id}_W{w_idx:03d}",
                            "idx": cursor,
                            "subject": subject,
                            "subject_idx": si,
                            "session": session_id,
                            "block": block_i,
                            "task": task,
                            "state": state_key,
                            "state_idx": state_index[state_key],
                            "t": round(w_idx * C.HOP_SEC, 3),
                            "w": w_idx,
                            "transition": round(float(edge_w) * 2, 4),
                            "neighbour_state": neighbour,
                            "quality": round(float(quality[si]), 4),
                        }
                    )
                    cursor += 1
                    w_idx += 1

    n = cursor
    clean, subj_comp, drift_comp = clean[:n], subj_comp[:n], drift_comp[:n]
    instability = instability[:n]

    # A shared noise draw per window keeps representations comparable: the
    # baselines see *the same* underlying recording, just encoded worse.
    base_noise = rng.standard_normal((n, C.EMBED_DIM))

    embeddings: dict[str, np.ndarray] = {}
    proto_out: dict[str, np.ndarray] = {}
    posteriors: dict[str, np.ndarray] = {}

    for rep in C.REPRESENTATIONS:
        proj = None
        if rep.dim != C.EMBED_DIM:
            proj = rng.standard_normal((C.EMBED_DIM, rep.dim)) / np.sqrt(C.EMBED_DIM)

        z = (
            rep.signal * clean
            + rep.subject_leak * subj_comp
            + (0.34 * rep.noise + 0.10) * drift_comp
            + rep.noise * (0.55 + 0.9 * instability)[:, None] * base_noise / np.sqrt(C.EMBED_DIM) * 5.0
        )
        p = prototypes.copy()
        if proj is not None:
            z = z @ proj
            p = p @ proj
        z = _l2(z)
        p = _l2(p)

        logits = (z @ p.T) / TEMPERATURE
        post = _softmax(logits, axis=1)

        embeddings[rep.key] = z.astype(np.float32)
        proto_out[rep.key] = p.astype(np.float32)
        posteriors[rep.key] = post.astype(np.float32)

    # Attach per-sample decoding outcome for every representation.
    for rep_key, post in posteriors.items():
        pred = post.argmax(axis=1)
        conf = post.max(axis=1)
        ent = -(post * np.log(np.clip(post, 1e-12, None))).sum(axis=1) / np.log(n_states)
        for i, s in enumerate(samples):
            s.setdefault("decode", {})[rep_key] = {
                "pred": C.STATE_KEYS[int(pred[i])],
                "conf": round(float(conf[i]), 4),
                "entropy": round(float(ent[i]), 4),
                "correct": bool(C.STATE_KEYS[int(pred[i])] == s["state"]),
            }

    return Corpus(
        samples=samples,
        embeddings=embeddings,
        prototypes=proto_out,
        posteriors=posteriors,
        subject_vectors=subject_vectors,
        rng_seed=seed,
    )
