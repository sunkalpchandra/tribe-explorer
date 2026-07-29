"""Adapters that turn real recordings into the corpus shape the Explorer uses.

Everything downstream of a source — projection, retrieval, metrics, the
artifact, every view — consumes the same `RecordingBundle`, so adding a dataset
means writing one adapter and changing nothing else.

Two are wired up:

    physionet_eegmmidb   PhysioNet EEG Motor Movement/Imagery, fetched through
                         MNE. Motor *execution* and motor *imagery* of the same
                         movement plus two resting baselines — the only corpus
                         here with more than one task family in it.
    moabb:<key>          Any of the curated MOABB motor-imagery datasets
                         (`moabb:bnci2014_001`, `moabb:cho2017`, …).
"""

from __future__ import annotations

from .base import RecordingBundle
from .montage import montage_2d, region_of, regions

__all__ = [
    "RecordingBundle",
    "available",
    "load",
    "montage_2d",
    "region_of",
    "regions",
]

PHYSIONET_KEY = "physionet_eegmmidb"


def available() -> list[dict]:
    """Every dataset that can be loaded, as plain records.

    MOABB entries are listed even when moabb is not importable — the point of
    the list is to say what exists, and the failure to import is reported at
    load time with an actionable message.
    """
    out = [
        {
            "key": PHYSIONET_KEY,
            "name": "PhysioNet EEG Motor Movement/Imagery (EEGMMIDB)",
            "subjects": 109,
            "channels": 64,
            "sfreq": 160.0,
            "citation": "Schalk et al. 2004, IEEE TBME 51(6):1034-1043",
            "url": "https://physionet.org/content/eegmmidb/1.0.0/",
            "notes": (
                "Execution and imagery of the same movement, plus eyes-open and "
                "eyes-closed baselines. Free, no data-use agreement."
            ),
        }
    ]
    try:
        from . import moabb_mi

        out += [{**d, "key": f"moabb:{d['key']}"} for d in moabb_mi.available()]
    except Exception:  # noqa: BLE001 — listing must not depend on the install
        pass
    return out


def load(key: str = PHYSIONET_KEY, **kwargs) -> RecordingBundle:
    """Load a dataset by key. `moabb:<name>` routes to the MOABB adapter."""
    if key == PHYSIONET_KEY:
        from . import physionet

        return physionet.load(**kwargs)

    if key.startswith("moabb:"):
        from . import moabb_mi

        return moabb_mi.load(key.split(":", 1)[1], **kwargs)

    known = ", ".join(d["key"] for d in available())
    raise KeyError(f"unknown dataset '{key}'. Available: {known}")
