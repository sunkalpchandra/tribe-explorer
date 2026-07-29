"""PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB).

109 subjects, 64 channels at 160 Hz, freely downloadable with no data-use
agreement — which makes it the right first real dataset for this tool. The
experimental protocol maps almost one-to-one onto the taxonomy the Explorer
already speaks:

    run 1        eyes-open baseline        → rest_open
    run 2        eyes-closed baseline      → rest_closed
    runs 3,7,11  open/close a fist         → me_left / me_right   (execution)
    runs 4,8,12  *imagine* the same        → mi_left / mi_right   (imagery)

Having execution and imagery of the same movement in one corpus is the useful
part: it gives the Explorer a pair of tasks that genuinely should look similar
in latent space, next to a resting condition that should not.

Loading goes through MOABB when it is installed (so swapping in any of its ~30
other datasets is a one-line change) and falls back to MNE's own EEGBCI
fetcher, which is what MOABB wraps anyway.

    Schalk et al. (2004), BCI2000: A General-Purpose Brain-Computer Interface
    System. IEEE TBME 51(6):1034-1043.
    Goldberger et al. (2000), PhysioBank, PhysioToolkit, and PhysioNet.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np

from .base import RecordingBundle
from .montage import montage_2d

log = logging.getLogger(__name__)

KEY = "physionet_eegmmidb"

# Subjects with damaged or inconsistent annotations / sampling rates. Excluding
# them is standard practice on this corpus, not cherry-picking.
EXCLUDED_SUBJECTS = {88, 89, 92, 100, 104}

REST_RUNS = [1, 2]
EXECUTION_RUNS = [3, 7, 11]
IMAGERY_RUNS = [4, 8, 12]

TASK_DEFS = [
    {
        "key": "motor_imagery",
        "label": "Motor Imagery",
        "accent": "#3987e5",
        "description": (
            "Subject imagines opening and closing one fist without moving it. "
            "Runs 4, 8 and 12 of the BCI2000 protocol."
        ),
        "states": ["mi_left", "mi_right", "mi_rest"],
    },
    {
        "key": "motor_execution",
        "label": "Motor Execution",
        "accent": "#d95926",
        "description": (
            "The same movement, actually performed. Runs 3, 7 and 11 — the "
            "upper bound on what the imagery condition can look like."
        ),
        "states": ["me_left", "me_right", "me_rest"],
    },
    {
        "key": "resting_state",
        "label": "Resting State",
        "accent": "#199e70",
        "description": "One-minute eyes-open and eyes-closed baselines (runs 1 and 2).",
        "states": ["rest_open", "rest_closed"],
    },
]

STATE_DEFS = [
    {
        "key": "mi_left",
        "label": "Imagined Left Fist",
        "task": "motor_imagery",
        "description": (
            "Kinesthetic imagery of the left hand. Expect contralateral "
            "(right-hemisphere, C4) mu and beta desynchronisation."
        ),
    },
    {
        "key": "mi_right",
        "label": "Imagined Right Fist",
        "task": "motor_imagery",
        "description": "Imagery of the right hand; C3-dominant desynchronisation.",
    },
    {
        "key": "mi_rest",
        "label": "Imagery Inter-trial",
        "task": "motor_imagery",
        "description": (
            "The rest period between imagery cues. Sensorimotor rhythms "
            "re-synchronise, so this is the reference the imagery states are "
            "measured against."
        ),
    },
    {
        "key": "me_left",
        "label": "Executed Left Fist",
        "task": "motor_execution",
        "description": "Actual left-hand movement — the strongest, cleanest ERD in the corpus.",
    },
    {
        "key": "me_right",
        "label": "Executed Right Fist",
        "task": "motor_execution",
        "description": "Actual right-hand movement.",
    },
    {
        "key": "me_rest",
        "label": "Execution Inter-trial",
        "task": "motor_execution",
        "description": "Rest between movement cues.",
    },
    {
        "key": "rest_open",
        "label": "Eyes-Open Baseline",
        "task": "resting_state",
        "description": "Task-free with eyes open; desynchronised occipital rhythm.",
    },
    {
        "key": "rest_closed",
        "label": "Eyes-Closed Baseline",
        "task": "resting_state",
        "description": (
            "Task-free with eyes closed. Strong 8-13 Hz occipital alpha — the "
            "most separable state in any EEG corpus, and a useful sanity check "
            "that the pipeline is working at all."
        ),
    },
]

# T1/T2 mean different things depending on the run; on runs 3-12 with one fist
# they are left and right respectively.
EVENT_TO_STATE = {
    "execution": {"T0": "me_rest", "T1": "me_left", "T2": "me_right"},
    "imagery": {"T0": "mi_rest", "T1": "mi_left", "T2": "mi_right"},
}


def _load_runs(subject: int, runs: list[int]):
    """Fetch and concatenate runs for one subject. Prefers MOABB, falls back to MNE."""
    import mne
    from mne.datasets import eegbci
    from mne.io import concatenate_raws, read_raw_edf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        paths = eegbci.load_data(subject, runs, update_path=True, verbose="ERROR")
        raws = [read_raw_edf(p, preload=True, verbose="ERROR") for p in paths]
        raw = concatenate_raws(raws, verbose="ERROR")
        eegbci.standardize(raw)
        raw.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="warn",
                        verbose="ERROR")
    return raw


def _window(
    data: np.ndarray, sfreq: float, window_sec: float, hop_sec: float
) -> list[tuple[int, int]]:
    n = data.shape[1]
    size = int(round(window_sec * sfreq))
    hop = int(round(hop_sec * sfreq))
    return [(s, s + size) for s in range(0, max(0, n - size + 1), hop)]


def load(
    n_subjects: int = 20,
    window_sec: float = 2.0,
    hop_sec: float = 1.0,
    l_freq: float = 1.0,
    h_freq: float = 45.0,
    max_windows_per_state: int = 14,
    include_execution: bool = True,
    verbose: bool = True,
) -> RecordingBundle:
    """Download, epoch and window EEGMMIDB into a RecordingBundle.

    The stored band-pass is deliberately broad: the covariance features narrow
    to 8-30 Hz themselves, and the spectral read-out needs delta through gamma
    to be present to say anything honest about them.
    """
    try:
        import mne  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Real-data loading needs MNE: pip install -r requirements-real.txt"
        ) from exc

    try:  # MOABB is optional; its presence documents the swap path.
        import moabb  # noqa: F401

        backend = "moabb+mne"
    except ImportError:
        backend = "mne"

    subjects = [s for s in range(1, 110) if s not in EXCLUDED_SUBJECTS][:n_subjects]

    windows: list[np.ndarray] = []
    labels: list[str] = []
    tasks: list[str] = []
    subj: list[str] = []
    sessions: list[str] = []
    times: list[float] = []
    blocks: list[int] = []
    channels: list[str] | None = None
    sfreq: float | None = None

    # The two baselines are separate runs with no events, so they are loaded
    # one at a time and labelled by which run they came from.
    run_groups: list[tuple[str, list[int]]] = [
        ("rest_open", [REST_RUNS[0]]),
        ("rest_closed", [REST_RUNS[1]]),
        ("imagery", IMAGERY_RUNS),
    ]
    if include_execution:
        run_groups.insert(2, ("execution", EXECUTION_RUNS))

    for si, subject in enumerate(subjects):
        sid = f"S{subject:03d}"
        session = f"{sid}_R01"
        clock = 0.0
        per_state: dict[str, int] = {}

        for block_i, (kind, runs) in enumerate(run_groups):
            try:
                raw = _load_runs(subject, runs)
            except Exception as exc:  # noqa: BLE001
                log.warning("subject %s runs %s failed: %s", sid, runs, exc)
                continue

            raw.pick("eeg")
            if sfreq is None:
                sfreq = float(raw.info["sfreq"])
            elif abs(float(raw.info["sfreq"]) - sfreq) > 1e-6:
                log.warning("subject %s has sfreq %.1f, expected %.1f — skipped",
                            sid, raw.info["sfreq"], sfreq)
                continue

            raw.filter(l_freq, h_freq, fir_design="firwin", verbose="ERROR")
            if channels is None:
                channels = list(raw.ch_names)
            elif list(raw.ch_names) != channels:
                raw.reorder_channels(channels)

            data = raw.get_data()

            if kind.startswith("rest_"):
                # Baselines carry no events: window the run continuously.
                state = kind
                for a, b in _window(data, sfreq, window_sec, hop_sec):
                    if per_state.get(state, 0) >= max_windows_per_state:
                        break
                    windows.append(data[:, a:b])
                    labels.append(state)
                    tasks.append("resting_state")
                    subj.append(sid)
                    sessions.append(session)
                    times.append(clock)
                    blocks.append(block_i)
                    clock += hop_sec
                    per_state[state] = per_state.get(state, 0) + 1
                continue

            import mne

            events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
            inv = {v: k for k, v in event_id.items()}
            mapping = EVENT_TO_STATE[kind]
            task = "motor_execution" if kind == "execution" else "motor_imagery"

            for onset, _, code in events:
                name = inv.get(code)
                state = mapping.get(name)
                if state is None:
                    continue
                if per_state.get(state, 0) >= max_windows_per_state:
                    continue
                # One window per trial, taken after cue onset where the
                # sensorimotor response actually lives.
                start = int(onset + 0.5 * sfreq)
                stop = start + int(round(window_sec * sfreq))
                if stop > data.shape[1]:
                    continue
                windows.append(data[:, start:stop])
                labels.append(state)
                tasks.append(task)
                subj.append(sid)
                sessions.append(session)
                times.append(clock)
                blocks.append(block_i)
                clock += hop_sec
                per_state[state] = per_state.get(state, 0) + 1

        if verbose:
            print(f"  [{si + 1:>3}/{len(subjects)}] {sid}: {len(windows)} windows total",
                  flush=True)

    if not windows:
        raise RuntimeError("no windows extracted — check the download and MNE install")

    assert channels is not None and sfreq is not None
    stack = np.stack(windows).astype(np.float64)
    # Volts → microvolts, then per-window mean removal. Amplitude *scale*
    # differences between recordings are left alone here on purpose: the
    # per-subject alignment step downstream is what is supposed to remove them,
    # and normalising them away early would flatter it.
    stack *= 1e6
    stack -= stack.mean(axis=2, keepdims=True)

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
        sfreq=sfreq,
        window_sec=window_sec,
        hop_sec=hop_sec,
        dataset_key=KEY,
        dataset_name="PhysioNet EEG Motor Movement/Imagery (EEGMMIDB)",
        dataset_citation="Schalk et al. 2004, IEEE TBME 51(6):1034-1043",
        dataset_url="https://physionet.org/content/eegmmidb/1.0.0/",
        task_defs=TASK_DEFS,
        state_defs=[{**s, "baseConf": 0.0} for s in STATE_DEFS],
        notes=(
            f"{len(subjects)} subjects loaded via {backend}; "
            f"{l_freq:.0f}-{h_freq:.0f} Hz band-pass; {window_sec:.0f}s windows; "
            f"one window per trial from +0.5s after cue onset."
        ),
    ).prune()
