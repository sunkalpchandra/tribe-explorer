"""MOABB motor-imagery datasets.

MOABB (Mother of all BCI Benchmarks) is the standard harness for cross-dataset
EEG work: it wraps ~30 public corpora behind one download-and-epoch interface,
with the per-dataset quirks — channel naming, event codes, session structure,
trial windows — already handled. Adapting it once therefore buys the Explorer
every dataset it covers, which is the point of doing it this way rather than
writing a bespoke loader per corpus.

What this module adds on top of MOABB is the part MOABB deliberately does not
have an opinion about: a *taxonomy*. MOABB hands back class labels as bare
strings ("left_hand", "feet", …); the Explorer needs those grouped into tasks,
described, and ordered so the views have something to organise themselves
around. `EFFECTOR_TASKS` and `LABEL_STATES` below are that mapping, and an
unknown label degrades to a generated state rather than an error — so a dataset
outside the curated list still loads.

    Aristimunha et al. (2023), Mother of all BCI Benchmarks (v1.1.0).
    https://github.com/NeuroTechX/moabb
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .base import RecordingBundle
from .montage import montage_2d

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MoabbSpec:
    """Everything needed to turn one MOABB dataset into a corpus."""

    key: str
    dataset: str  # class name in moabb.datasets
    name: str
    citation: str
    url: str
    n_subjects: int
    n_channels: int
    sfreq: float
    # Trial window taken relative to cue onset, in seconds. MOABB's own
    # per-dataset interval is used when this is None.
    tmin: float | None = 0.5
    window_sec: float = 3.0
    notes: str = ""


SPECS: tuple[MoabbSpec, ...] = (
    MoabbSpec(
        key="bnci2014_001",
        dataset="BNCI2014_001",
        name="BCI Competition IV-2a (BNCI2014-001)",
        citation="Tangermann et al. 2012, Front. Neurosci. 6:55",
        url="https://www.bbci.de/competition/iv/#dataset2a",
        n_subjects=9,
        n_channels=22,
        sfreq=250.0,
        window_sec=3.0,
        notes=(
            "The reference motor-imagery benchmark: four classes, two sessions "
            "per subject recorded on different days, which makes it the one "
            "dataset here that can show session drift as well as subject drift."
        ),
    ),
    MoabbSpec(
        key="bnci2014_004",
        dataset="BNCI2014_004",
        name="BCI Competition IV-2b (BNCI2014-004)",
        citation="Leeb et al. 2007, IEEE TNSRE 15(4):473-482",
        url="https://www.bbci.de/competition/iv/#dataset2b",
        n_subjects=9,
        n_channels=3,
        sfreq=250.0,
        window_sec=3.0,
        notes=(
            "Three bipolar channels around C3/Cz/C4 only. Useful as the low-"
            "density end of the range: alignment has far less to work with."
        ),
    ),
    MoabbSpec(
        key="zhou2016",
        dataset="Zhou2016",
        name="Zhou 2016",
        citation="Zhou et al. 2016, PLoS ONE 11(9):e0162657",
        url="https://doi.org/10.1371/journal.pone.0162657",
        n_subjects=4,
        n_channels=14,
        sfreq=250.0,
        window_sec=3.0,
        notes="Three classes over three sessions; small cohort, long sessions.",
    ),
    MoabbSpec(
        key="weibo2014",
        dataset="Weibo2014",
        name="Weibo 2014",
        citation="Yi et al. 2014, PLoS ONE 9(12):e114853",
        url="https://doi.org/10.1371/journal.pone.0114853",
        n_subjects=10,
        n_channels=60,
        sfreq=200.0,
        window_sec=3.0,
        notes=(
            "Simple *and* compound imagery (both hands, hand+foot). The "
            "compound classes are where representations tend to come apart."
        ),
    ),
    MoabbSpec(
        key="cho2017",
        dataset="Cho2017",
        name="Cho 2017",
        citation="Cho et al. 2017, GigaScience 6(7):1-8",
        url="https://doi.org/10.5524/100295",
        n_subjects=52,
        n_channels=64,
        sfreq=512.0,
        window_sec=3.0,
        notes=(
            "52 subjects — the largest cohort available here, and the only one "
            "big enough for the subject-scaling curve to be worth reading."
        ),
    ),
)

SPEC_BY_KEY = {s.key: s for s in SPECS}


# --------------------------------------------------------------------------
# Taxonomy: MOABB class labels -> Explorer states and tasks
# --------------------------------------------------------------------------

EFFECTOR_TASKS: dict[str, dict] = {
    "hand_imagery": {
        "label": "Hand Imagery",
        "accent": "#3987e5",
        "description": (
            "Imagined movement of one or both hands. Lateralised mu/beta "
            "desynchronisation over the contralateral sensorimotor strip."
        ),
    },
    "foot_imagery": {
        "label": "Foot & Leg Imagery",
        "accent": "#199e70",
        "description": (
            "Imagined foot or leg movement. The generators sit medially near "
            "Cz, so this class is separated by topography rather than by "
            "laterality — a different axis of the same manifold."
        ),
    },
    "other_imagery": {
        "label": "Tongue & Other",
        "accent": "#d95926",
        "description": (
            "Imagery of effectors with lateral or bilateral representations "
            "(tongue, compound movements)."
        ),
    },
    "resting_state": {
        "label": "Resting State",
        "accent": "#8a6bd1",
        "description": "Task-free or inter-trial baseline.",
    },
}

# label -> (state key, label, task, description)
LABEL_STATES: dict[str, tuple[str, str, str, str]] = {
    "left_hand": (
        "mi_left",
        "Left-Hand Imagery",
        "hand_imagery",
        "Kinesthetic imagery of the left hand; expect right-hemisphere (C4) ERD.",
    ),
    "right_hand": (
        "mi_right",
        "Right-Hand Imagery",
        "hand_imagery",
        "Kinesthetic imagery of the right hand; expect left-hemisphere (C3) ERD.",
    ),
    "both_hands": (
        "mi_both_hands",
        "Both-Hands Imagery",
        "hand_imagery",
        "Bilateral hand imagery — symmetric ERD, and routinely confused with "
        "single-hand imagery by classifiers that only read laterality.",
    ),
    "hands": (
        "mi_hands",
        "Hands Imagery",
        "hand_imagery",
        "Hand imagery without a specified side.",
    ),
    "feet": (
        "mi_feet",
        "Foot Imagery",
        "foot_imagery",
        "Imagined foot movement; medial (Cz) sensorimotor generators.",
    ),
    "right_foot": (
        "mi_right_foot",
        "Right-Foot Imagery",
        "foot_imagery",
        "Imagined right-foot movement.",
    ),
    "left_hand_right_foot": (
        "mi_left_hand_right_foot",
        "Left Hand + Right Foot",
        "other_imagery",
        "Compound imagery; superposes a lateralised and a medial generator.",
    ),
    "right_hand_left_foot": (
        "mi_right_hand_left_foot",
        "Right Hand + Left Foot",
        "other_imagery",
        "Compound imagery; the mirror of the left-hand/right-foot class.",
    ),
    "tongue": (
        "mi_tongue",
        "Tongue Imagery",
        "other_imagery",
        "Imagined tongue movement; ventral sensorimotor, close to the "
        "temporal muscle artefact that often stands in for it.",
    ),
    "rest": (
        "mi_rest",
        "Rest",
        "resting_state",
        "Inter-trial rest — the reference the imagery classes are measured against.",
    ),
}


def _state_for(label: str) -> tuple[str, str, str, str]:
    """Map a MOABB class label onto a state, inventing one if it is unknown."""
    if label in LABEL_STATES:
        return LABEL_STATES[label]
    slug = "".join(c if c.isalnum() else "_" for c in label.lower()).strip("_")
    pretty = label.replace("_", " ").title()
    return (f"mi_{slug}", pretty, "other_imagery", f"MOABB class '{label}'.")


def available() -> list[dict]:
    """The curated MOABB datasets, as plain records for the CLI and API."""
    return [
        {
            "key": s.key,
            "name": s.name,
            "subjects": s.n_subjects,
            "channels": s.n_channels,
            "sfreq": s.sfreq,
            "citation": s.citation,
            "url": s.url,
            "notes": s.notes,
        }
        for s in SPECS
    ]


def _dataset(spec: MoabbSpec):
    import moabb.datasets as ds

    if not hasattr(ds, spec.dataset):
        raise RuntimeError(
            f"moabb has no dataset '{spec.dataset}'. Installed MOABB may be too "
            f"old — try: pip install -U moabb"
        )
    return getattr(ds, spec.dataset)()


def _subsample(idx: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    """Evenly thin a trial index down to `cap`, preserving temporal order."""
    if len(idx) <= cap:
        return idx
    pick = np.linspace(0, len(idx) - 1, cap).round().astype(int)
    return idx[np.unique(pick)]


def load(
    key: str = "bnci2014_001",
    n_subjects: int = 9,
    max_windows_per_state: int = 14,
    window_sec: float | None = None,
    l_freq: float = 1.0,
    h_freq: float = 45.0,
    resample: float | None = 160.0,
    seed: int = 0,
    verbose: bool = True,
) -> RecordingBundle:
    """Download and window one MOABB motor-imagery dataset.

    Loading is per subject rather than in one call: MOABB will happily return
    every trial of every subject as one array, which for a 4-second, 250 Hz,
    22-channel dataset is several gigabytes before anything useful happens to
    it. Subsampling each subject as it arrives keeps the whole thing in a few
    hundred megabytes.
    """
    try:
        import moabb  # noqa: F401
        from moabb.paradigms import MotorImagery
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "MOABB datasets need moabb: pip install -r requirements-real.txt"
        ) from exc

    if key not in SPEC_BY_KEY:
        raise KeyError(f"unknown MOABB dataset '{key}'; known: {sorted(SPEC_BY_KEY)}")
    spec = SPEC_BY_KEY[key]
    win = float(window_sec or spec.window_sec)

    moabb.set_log_level("error")
    dataset = _dataset(spec)
    subject_list = list(dataset.subject_list)[:n_subjects]

    # MOABB applies the band-pass itself; the stored signal stays broadband so
    # the spectral read-out has something outside 8-30 Hz to look at.
    paradigm = MotorImagery(fmin=l_freq, fmax=h_freq, resample=resample)

    rng = np.random.default_rng(seed)
    windows: list[np.ndarray] = []
    labels: list[str] = []
    tasks: list[str] = []
    subj: list[str] = []
    sessions: list[str] = []
    times: list[float] = []
    blocks: list[int] = []
    channels: list[str] | None = None
    sfreq: float | None = None
    seen_states: dict[str, tuple[str, str, str, str]] = {}

    for si, subject in enumerate(subject_list):
        try:
            epochs, y, meta = paradigm.get_data(
                dataset=dataset, subjects=[subject], return_epochs=True
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("subject %s failed to load: %s", subject, exc)
            continue

        if channels is None:
            channels = list(epochs.ch_names)
            sfreq = float(epochs.info["sfreq"])
        elif list(epochs.ch_names) != channels:
            log.warning("subject %s has a different montage — skipped", subject)
            continue

        # Take a fixed window starting `tmin` after cue onset, so every dataset
        # contributes windows of the same length regardless of its trial design.
        start = epochs.tmin if spec.tmin is None else max(epochs.tmin, spec.tmin)
        stop = min(epochs.tmax, start + win)
        if stop - start < win * 0.75:
            start, stop = epochs.tmin, min(epochs.tmax, epochs.tmin + win)
        epochs = epochs.crop(tmin=start, tmax=stop, include_tmax=False)

        data = epochs.get_data(copy=False)
        y = np.asarray(y)
        sess = np.asarray(meta["session"], dtype=str)
        runs = np.asarray(meta["run"], dtype=str) if "run" in meta else np.zeros(len(y), dtype=str)
        sid = f"S{int(subject):03d}"

        run_index = {r: i for i, r in enumerate(sorted(set(runs.tolist())))}

        for session in sorted(set(sess.tolist())):
            for cls in sorted(set(y.tolist())):
                idx = np.flatnonzero((sess == session) & (y == cls))
                for j in _subsample(idx, max_windows_per_state, rng):
                    state = seen_states.setdefault(cls, _state_for(cls))
                    windows.append(data[j])
                    labels.append(state[0])
                    tasks.append(state[2])
                    subj.append(sid)
                    sessions.append(f"{sid}_{session}")
                    # Trial onsets are not exposed uniformly across MOABB
                    # datasets, so time is the trial's position in its session.
                    times.append(float(j) * win)
                    blocks.append(run_index.get(str(runs[j]), 0))

        if verbose:
            print(
                f"  [{si + 1:>3}/{len(subject_list)}] {sid}: {len(windows)} windows total",
                flush=True,
            )

    if not windows:
        raise RuntimeError(f"no windows extracted from '{key}' — check the download")

    assert channels is not None and sfreq is not None
    lengths = {w.shape[1] for w in windows}
    n_times = min(lengths)
    stack = np.stack([w[:, :n_times] for w in windows]).astype(np.float64)
    stack *= 1e6  # volts -> microvolts
    stack -= stack.mean(axis=2, keepdims=True)

    order = [k for k in LABEL_STATES] + sorted(
        k for k in seen_states if k not in LABEL_STATES
    )
    state_defs = [
        {
            "key": seen_states[c][0],
            "label": seen_states[c][1],
            "task": seen_states[c][2],
            "description": seen_states[c][3],
            "baseConf": 0.0,
        }
        for c in order
        if c in seen_states
    ]
    task_defs = [
        {
            "key": tk,
            "label": t["label"],
            "accent": t["accent"],
            "description": t["description"],
            "states": [s["key"] for s in state_defs if s["task"] == tk],
        }
        for tk, t in EFFECTOR_TASKS.items()
        if any(s["task"] == tk for s in state_defs)
    ]

    return RecordingBundle(
        windows=stack,
        labels=np.array(labels),
        tasks=np.array(tasks),
        subjects=np.array(subj),
        sessions=np.array(sessions),
        times=np.array(times, dtype=float),
        blocks=np.array(blocks, dtype=int),
        channels=channels,
        montage=montage_2d(channels),
        sfreq=float(sfreq),
        window_sec=float(n_times) / float(sfreq),
        hop_sec=float(n_times) / float(sfreq),
        dataset_key=spec.key,
        dataset_name=spec.name,
        dataset_citation=spec.citation,
        dataset_url=spec.url,
        task_defs=task_defs,
        state_defs=state_defs,
        notes=(
            f"{len(set(subj))} subjects loaded via MOABB {moabb.__version__}; "
            f"{l_freq:.0f}-{h_freq:.0f} Hz band-pass"
            + (f", resampled to {resample:.0f} Hz" if resample else "")
            + f"; {float(n_times) / float(sfreq):.1f}s windows from cue onset"
            + (f" +{spec.tmin:.1f}s" if spec.tmin else "")
            + ". "
            + spec.notes
        ),
    ).prune()
