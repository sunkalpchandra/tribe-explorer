"""Global configuration for the TRIBE v2 demo corpus.

Everything downstream (synthesis, projection, indexing, metrics) reads its
constants from here so that the artifact shipped to the frontend and the live
API always describe the same universe.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MODEL_NAME = "TRIBE v2"
MODEL_LONG_NAME = (
    "Temporal Reasoning & Inference for Dynamic Embedded Neural Translation"
)
EMBED_DIM = 768
DEFAULT_SEED = 20260729

# ---------------------------------------------------------------------------
# Recording geometry
# ---------------------------------------------------------------------------
SFREQ = 250.0  # Hz, simulated EEG sampling rate
WINDOW_SEC = 2.0  # analysis window fed to the encoder
HOP_SEC = 1.0  # stride between consecutive windows
WINDOWS_PER_SESSION = 50
SESSIONS_PER_SUBJECT = 1
N_SUBJECTS = 20

# ---------------------------------------------------------------------------
# Task / brain-state taxonomy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BrainState:
    key: str
    label: str
    task: str
    # Mean dwell time in windows before the state is allowed to transition.
    dwell: float
    # Base decoding confidence for this state (before noise / transitions).
    base_conf: float
    description: str


@dataclass(frozen=True)
class Task:
    key: str
    label: str
    accent: str  # hex, used by the frontend legend
    description: str
    states: tuple[str, ...] = field(default=())


TASKS: tuple[Task, ...] = (
    Task(
        key="motor_imagery",
        label="Motor Imagery",
        accent="#7AA2F7",
        description=(
            "Kinesthetic imagination of limb movement without execution. "
            "Sensorimotor rhythm (mu/beta) desynchronisation over C3/C4."
        ),
        states=("mi_prep", "mi_left", "mi_right"),
    ),
    Task(
        key="attention",
        label="Attention",
        accent="#BB9AF7",
        description=(
            "Sustained visual attention with intermittent oddball targets. "
            "Frontal theta engagement with parietal P300 signatures."
        ),
        states=("att_sustain", "att_target", "att_lapse"),
    ),
    Task(
        key="resting_state",
        label="Resting State",
        accent="#7DCFB6",
        description=(
            "Task-free baseline. Occipital alpha dominates with eyes closed; "
            "drifts toward drowsiness late in the session."
        ),
        states=("rest_open", "rest_closed", "rest_drowsy"),
    ),
)

STATES: tuple[BrainState, ...] = (
    BrainState(
        "mi_prep",
        "Movement Preparation",
        "motor_imagery",
        dwell=3.0,
        base_conf=0.71,
        description=(
            "Pre-movement contingent negative variation; the model is still "
            "uncommitted between left and right effectors."
        ),
    ),
    BrainState(
        "mi_left",
        "Left-Hand Imagery",
        "motor_imagery",
        dwell=6.0,
        base_conf=0.89,
        description="Contralateral (right hemisphere) mu-rhythm suppression.",
    ),
    BrainState(
        "mi_right",
        "Right-Hand Imagery",
        "motor_imagery",
        dwell=6.0,
        base_conf=0.88,
        description="Contralateral (left hemisphere) mu-rhythm suppression.",
    ),
    BrainState(
        "att_sustain",
        "Sustained Attention",
        "attention",
        dwell=7.0,
        base_conf=0.86,
        description="Stable fronto-parietal engagement, low alpha power.",
    ),
    BrainState(
        "att_target",
        "Target Detection",
        "attention",
        dwell=2.0,
        base_conf=0.92,
        description="Transient parietal P300 following an oddball stimulus.",
    ),
    BrainState(
        "att_lapse",
        "Attention Lapse",
        "attention",
        dwell=2.5,
        base_conf=0.58,
        description=(
            "Alpha intrusion and vigilance decrement; the canonical failure "
            "mode of the decoder and a high-entropy region of latent space."
        ),
    ),
    BrainState(
        "rest_open",
        "Eyes-Open Rest",
        "resting_state",
        dwell=6.0,
        base_conf=0.83,
        description="Desynchronised baseline, moderate occipital alpha.",
    ),
    BrainState(
        "rest_closed",
        "Eyes-Closed Rest",
        "resting_state",
        dwell=7.0,
        base_conf=0.9,
        description="Strong 8-12 Hz occipital alpha, the most separable state.",
    ),
    BrainState(
        "rest_drowsy",
        "Drowsy",
        "resting_state",
        dwell=4.0,
        base_conf=0.66,
        description=(
            "Theta slowing and alpha dropout at sleep onset; overlaps the "
            "attention-lapse manifold."
        ),
    ),
)

STATE_BY_KEY = {s.key: s for s in STATES}
TASK_BY_KEY = {t.key: t for t in TASKS}
TASK_KEYS = tuple(t.key for t in TASKS)
STATE_KEYS = tuple(s.key for s in STATES)


def subject_ids(n: int = N_SUBJECTS) -> list[str]:
    return [f"S{i:02d}" for i in range(1, n + 1)]


# ---------------------------------------------------------------------------
# Representation variants compared in the app
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Representation:
    key: str
    label: str
    dim: int
    short: str
    description: str
    # Generative knobs (see synth.py): how much class structure survives, how
    # much subject-identity nuisance leaks in, and the observation noise.
    signal: float
    subject_leak: float
    noise: float


REPRESENTATIONS: tuple[Representation, ...] = (
    Representation(
        key="tribe_v2",
        label="TRIBE v2",
        dim=EMBED_DIM,
        short="768-d · subject-adversarial · temporal-contrastive",
        description=(
            "Full model: temporal convolution stem, per-subject affine "
            "adapters, 12-layer transformer, trained with a temporal "
            "contrastive objective and a gradient-reversed subject head."
        ),
        signal=1.0,
        subject_leak=0.10,
        noise=0.24,
    ),
    Representation(
        key="tribe_v2_pre",
        label="TRIBE v2 (pre-alignment)",
        dim=EMBED_DIM,
        short="768-d · encoder stem before subject adapters",
        description=(
            "Activations read out before the subject-adversarial alignment "
            "block. Retains the same class structure but carries a large "
            "subject-identity component."
        ),
        signal=0.86,
        subject_leak=0.78,
        noise=0.26,
    ),
    Representation(
        key="eeg_transformer",
        label="EEG Transformer",
        dim=512,
        short="512-d · masked-reconstruction baseline",
        description=(
            "Strong self-supervised baseline (masked channel reconstruction, "
            "no subject alignment, no temporal contrastive term)."
        ),
        signal=0.76,
        subject_leak=0.58,
        noise=0.40,
    ),
    Representation(
        key="csp_lda",
        label="CSP + LDA",
        dim=128,
        short="128-d · hand-engineered spatial filters",
        description=(
            "Classical pipeline: common spatial patterns on band-passed "
            "signals followed by linear discriminant analysis. Requires "
            "per-subject recalibration."
        ),
        signal=0.50,
        subject_leak=0.92,
        noise=0.52,
    ),
)

REPRESENTATION_BY_KEY = {r.key: r for r in REPRESENTATIONS}
PRIMARY_REPRESENTATION = "tribe_v2"
