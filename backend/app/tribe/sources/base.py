"""The contract every dataset adapter fulfils."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RecordingBundle:
    """Windowed recordings plus everything needed to describe them.

    windows   (n_windows, n_channels, n_times) — broadband, in acquisition order
    labels    (n_windows,) brain-state key per window
    tasks     (n_windows,) task key per window
    subjects  (n_windows,) subject id per window
    sessions  (n_windows,) session id per window
    times     (n_windows,) seconds from the start of that session
    blocks    (n_windows,) run / block index within the session

    Windows are stored broadband (roughly 1-45 Hz) rather than pre-narrowed to
    the sensorimotor range. The covariance features apply their own 8-30 Hz
    band-pass, and keeping the wider signal here is what lets the spectral
    read-out say anything true about delta, theta or gamma.
    """

    windows: np.ndarray
    labels: np.ndarray
    tasks: np.ndarray
    subjects: np.ndarray
    sessions: np.ndarray
    times: np.ndarray
    blocks: np.ndarray
    channels: list[str]
    montage: dict[str, tuple[float, float]]
    sfreq: float
    window_sec: float
    hop_sec: float
    dataset_key: str
    dataset_name: str
    dataset_citation: str
    dataset_url: str
    task_defs: list[dict] = field(default_factory=list)
    state_defs: list[dict] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self) -> None:
        n = len(self.windows)
        for name in ("labels", "tasks", "subjects", "sessions", "times", "blocks"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} has {len(getattr(self, name))} entries, expected {n}")

    @property
    def n_windows(self) -> int:
        return len(self.windows)

    @property
    def subject_ids(self) -> list[str]:
        return sorted(set(self.subjects.tolist()))

    @property
    def state_keys(self) -> list[str]:
        """Declared state order, restricted to states that actually occur."""
        present = set(self.labels.tolist())
        return [s["key"] for s in self.state_defs if s["key"] in present]

    @property
    def task_keys(self) -> list[str]:
        present = set(self.tasks.tolist())
        return [t["key"] for t in self.task_defs if t["key"] in present]

    def prune(self) -> "RecordingBundle":
        """Drop declared tasks/states that no window ended up carrying.

        A partial download or an aggressive per-state cap can leave a task with
        no windows behind it; leaving the definition in place would put an empty
        row in every legend downstream.
        """
        states = set(self.state_keys)
        self.state_defs = [s for s in self.state_defs if s["key"] in states]
        self.task_defs = [
            {**t, "states": [s for s in t["states"] if s in states]}
            for t in self.task_defs
            if any(s in states for s in t["states"])
        ]
        return self
