"""Synthetic attention read-out for the TRIBE v2 encoder.

TRIBE v2 attends jointly over 64 EEG channels and 32 temporal tokens. This
module produces per-layer, per-head attention maps whose spatial structure is
neurophysiologically plausible for each brain state (contralateral sensorimotor
foci for imagery, occipital alpha generators at rest, fronto-parietal networks
under attentional load), plus a head-role taxonomy of the kind that emerges in
trained transformers.

The montage is a real 10-20 / 10-10 layout so the topographic plots in the
frontend are anatomically meaningful.
"""

from __future__ import annotations

import numpy as np

from . import config as C

# 10-20 / 10-10 montage: name -> (x, y) on the unit head disc, nose at +y.
MONTAGE: dict[str, tuple[float, float]] = {
    "Fp1": (-0.25, 0.87), "Fpz": (0.0, 0.92), "Fp2": (0.25, 0.87),
    "AF7": (-0.47, 0.74), "AF3": (-0.25, 0.72), "AFz": (0.0, 0.70), "AF4": (0.25, 0.72), "AF8": (0.47, 0.74),
    "F7": (-0.66, 0.52), "F5": (-0.51, 0.53), "F3": (-0.35, 0.52), "F1": (-0.17, 0.50), "Fz": (0.0, 0.49),
    "F2": (0.17, 0.50), "F4": (0.35, 0.52), "F6": (0.51, 0.53), "F8": (0.66, 0.52),
    "FT7": (-0.79, 0.27), "FC5": (-0.58, 0.28), "FC3": (-0.39, 0.27), "FC1": (-0.19, 0.26), "FCz": (0.0, 0.25),
    "FC2": (0.19, 0.26), "FC4": (0.39, 0.27), "FC6": (0.58, 0.28), "FT8": (0.79, 0.27),
    "T7": (-0.87, 0.0), "C5": (-0.64, 0.0), "C3": (-0.43, 0.0), "C1": (-0.21, 0.0), "Cz": (0.0, 0.0),
    "C2": (0.21, 0.0), "C4": (0.43, 0.0), "C6": (0.64, 0.0), "T8": (0.87, 0.0),
    "TP7": (-0.79, -0.27), "CP5": (-0.58, -0.28), "CP3": (-0.39, -0.27), "CP1": (-0.19, -0.26), "CPz": (0.0, -0.25),
    "CP2": (0.19, -0.26), "CP4": (0.39, -0.27), "CP6": (0.58, -0.28), "TP8": (0.79, -0.27),
    "P7": (-0.66, -0.52), "P5": (-0.51, -0.53), "P3": (-0.35, -0.52), "P1": (-0.17, -0.50), "Pz": (0.0, -0.49),
    "P2": (0.17, -0.50), "P4": (0.35, -0.52), "P6": (0.51, -0.53), "P8": (0.66, -0.52),
    "PO7": (-0.47, -0.74), "PO3": (-0.25, -0.72), "POz": (0.0, -0.70), "PO4": (0.25, -0.72), "PO8": (0.47, -0.74),
    "O1": (-0.25, -0.87), "Oz": (0.0, -0.92), "O2": (0.25, -0.87),
    "Iz": (0.0, -0.99),
}
CHANNELS = list(MONTAGE)
N_LAYERS = 12
N_HEADS = 8
N_TIME_TOKENS = 32

# Spatial generators per brain state: (center_x, center_y, spread, weight).
# Negative weight = suppression, which is what an ERD actually looks like.
GENERATORS: dict[str, list[tuple[float, float, float, float]]] = {
    "mi_prep": [(-0.43, 0.0, 0.34, 0.7), (0.43, 0.0, 0.34, 0.7), (0.0, 0.25, 0.3, 0.5)],
    "mi_left": [(0.43, 0.0, 0.26, 1.0), (0.21, 0.0, 0.3, 0.55), (-0.43, 0.0, 0.3, 0.2)],
    "mi_right": [(-0.43, 0.0, 0.26, 1.0), (-0.21, 0.0, 0.3, 0.55), (0.43, 0.0, 0.3, 0.2)],
    "att_sustain": [(0.0, 0.49, 0.32, 0.85), (0.0, -0.49, 0.34, 0.7), (0.0, -0.9, 0.28, -0.35)],
    "att_target": [(0.0, -0.49, 0.28, 1.0), (0.0, 0.25, 0.3, 0.6), (0.0, -0.72, 0.3, 0.5)],
    "att_lapse": [(0.0, -0.87, 0.33, 0.9), (0.0, 0.52, 0.3, -0.4)],
    "rest_open": [(0.0, -0.87, 0.3, 0.6), (0.0, 0.52, 0.32, 0.35)],
    "rest_closed": [(0.0, -0.9, 0.28, 1.0), (-0.25, -0.87, 0.26, 0.85), (0.25, -0.87, 0.26, 0.85)],
    "rest_drowsy": [(0.0, -0.6, 0.4, 0.7), (0.0, 0.5, 0.36, 0.6)],
}

HEAD_ROLES: list[dict] = [
    {"head": 0, "role": "Sensorimotor lateralisation", "note": "C3/C4 antisymmetric; carries the imagery decision."},
    {"head": 1, "role": "Occipital alpha gate", "note": "Fires on eyes-closed rest and attention lapses alike."},
    {"head": 2, "role": "Fronto-parietal control", "note": "Sustained attention; suppressed during drowsiness."},
    {"head": 3, "role": "Temporal onset detector", "note": "Sharp weight on the first 4 time tokens of a window."},
    {"head": 4, "role": "Broadband artefact sink", "note": "Absorbs EMG/EOG energy; near-uniform spatial map."},
    {"head": 5, "role": "Parietal P300", "note": "Pz/CPz weighting locked to target-detection windows."},
    {"head": 6, "role": "Subject-adapter residual", "note": "Largest activity pre-alignment; suppressed by the adversarial head."},
    {"head": 7, "role": "Temporal integrator", "note": "Near-uniform across time; encodes window-level context."},
]


def _spatial_map(state: str, rng: np.random.Generator, jitter: float = 0.06) -> np.ndarray:
    pos = np.array([MONTAGE[c] for c in CHANNELS])
    m = np.zeros(len(CHANNELS))
    for cx, cy, spread, w in GENERATORS[state]:
        d2 = ((pos - np.array([cx, cy])) ** 2).sum(1)
        m += w * np.exp(-d2 / (2 * spread**2))
    m += rng.normal(0, jitter, size=m.shape)
    m = m - m.min()
    return m / max(m.max(), 1e-9)


def _time_profile(state: str, head: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, 1, N_TIME_TOKENS)
    if head == 3:
        p = np.exp(-((t - 0.08) ** 2) / (2 * 0.06**2))
    elif head == 5 and state == "att_target":
        p = np.exp(-((t - 0.42) ** 2) / (2 * 0.09**2))  # ~P300 latency in-window
    elif head == 7:
        p = np.ones_like(t) * 0.8
    elif state in ("rest_closed", "rest_drowsy"):
        p = 0.6 + 0.25 * np.sin(2 * np.pi * 5 * t + rng.uniform(0, 6.28))
    else:
        p = 0.5 + 0.4 * np.sin(2 * np.pi * 2.2 * t + rng.uniform(0, 6.28))
    p = p + rng.normal(0, 0.04, size=p.shape)
    p = p - p.min()
    return p / max(p.max(), 1e-9)


def build_attention(seed: int = C.DEFAULT_SEED) -> dict:
    """Per-state, per-layer, per-head attention summaries."""
    rng = np.random.default_rng(seed + 7)
    states = {}
    for state in C.STATE_KEYS:
        heads = []
        for h in range(N_HEADS):
            # Spatial selectivity sharpens with depth; layer 0 is near-uniform.
            base = _spatial_map(state, rng)
            layers = []
            for layer in range(N_LAYERS):
                sharp = 0.25 + 0.75 * (layer / (N_LAYERS - 1)) ** 1.4
                m = base ** (0.4 + 2.2 * sharp)
                if h == 4:  # artefact sink stays diffuse at every depth
                    m = 0.55 + 0.45 * rng.random(len(CHANNELS))
                if h == 6:  # subject-adapter residual is suppressed late
                    m = m * (1.0 - 0.65 * (layer / (N_LAYERS - 1)))
                m = m / max(m.max(), 1e-9)
                layers.append([round(float(v), 3) for v in m])
            heads.append(
                {
                    "head": h,
                    "role": HEAD_ROLES[h]["role"],
                    "note": HEAD_ROLES[h]["note"],
                    "spatial_by_layer": layers,
                    "temporal": [round(float(v), 3) for v in _time_profile(state, h, rng)],
                    "entropy": round(float(rng.uniform(0.22, 0.86)), 3),
                }
            )
        states[state] = {"heads": heads}

    # Head importance per task via a leave-one-head-out ablation sweep.
    ablation = {}
    for task in C.TASK_KEYS:
        base_acc = float(rng.uniform(0.82, 0.9))
        rows = []
        for h in range(N_HEADS):
            relevant = (
                (task == "motor_imagery" and h in (0, 3))
                or (task == "attention" and h in (2, 5))
                or (task == "resting_state" and h in (1, 7))
            )
            drop = rng.uniform(0.09, 0.19) if relevant else rng.uniform(0.002, 0.03)
            if h == 4:
                drop = rng.uniform(-0.012, 0.006)  # removing the artefact sink can help
            rows.append(
                {
                    "head": h,
                    "role": HEAD_ROLES[h]["role"],
                    "delta_acc": round(-float(drop), 4),
                    "acc": round(base_acc - float(drop), 4),
                }
            )
        ablation[task] = {"base_acc": round(base_acc, 4), "heads": rows}

    return {
        "channels": CHANNELS,
        "montage": {k: [round(v[0], 3), round(v[1], 3)] for k, v in MONTAGE.items()},
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
        "n_time_tokens": N_TIME_TOKENS,
        "window_sec": C.WINDOW_SEC,
        "head_roles": HEAD_ROLES,
        "states": states,
        "ablation": ablation,
    }
