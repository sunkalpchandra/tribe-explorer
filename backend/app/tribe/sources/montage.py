"""Electrode positions, shared by every adapter.

The frontend draws topographies on a unit disc with the nose at +y, so each
adapter has to hand it 2-d coordinates. Rather than let every dataset invent
its own layout, they all resolve their channel names against the standard
10-05 montage and project the same way — which is what makes a topography from
one dataset directly comparable to a topography from another.
"""

from __future__ import annotations

import numpy as np


def montage_2d(channels: list[str]) -> dict[str, tuple[float, float]]:
    """Azimuthal-equidistant projection of the 10-05 montage onto the unit disc.

    This is the projection convention EEG topographies are conventionally drawn
    in: polar angle from the vertex becomes radius, so Cz sits at the origin and
    the equator (T7/T8) lands on the rim. Channels the standard montage does not
    know are dropped rather than guessed at.
    """
    import mne

    montage = mne.channels.make_standard_montage("standard_1005")
    pos = montage.get_positions()["ch_pos"]
    lookup = {k.lower(): v for k, v in pos.items()}

    out: dict[str, tuple[float, float]] = {}
    for ch in channels:
        p = lookup.get(ch.lower())
        if p is None or not np.isfinite(p).all():
            continue
        x, y, z = p
        norm = float(np.linalg.norm([x, y, z]))
        if norm < 1e-9:
            out[ch] = (0.0, 0.0)
            continue
        r = np.arccos(np.clip(z / norm, -1, 1)) / (np.pi / 2)
        theta = np.arctan2(y, x)
        out[ch] = (float(r * np.cos(theta)), float(r * np.sin(theta)))

    # Scale so the outermost electrode sits just inside the head outline.
    if out:
        extent = max(np.hypot(x, y) for x, y in out.values()) or 1.0
        scale = 0.92 / extent
        out = {k: (round(x * scale, 4), round(y * scale, 4)) for k, (x, y) in out.items()}
    return out


# Scalp regions used by the ablation read-out. Membership is by position on the
# projected disc, so it works for any montage rather than only the 64-channel
# one: a 22-channel dataset simply contributes fewer electrodes per region.
REGIONS: list[tuple[str, str]] = [
    ("frontal", "Frontal"),
    ("central_left", "Left sensorimotor"),
    ("central_mid", "Midline sensorimotor"),
    ("central_right", "Right sensorimotor"),
    ("parietal", "Parietal"),
    ("occipital", "Occipital"),
    ("temporal", "Temporal"),
]


def region_of(x: float, y: float) -> str:
    """Assign a projected electrode position to a scalp region."""
    if y > 0.42:
        return "frontal"
    if y < -0.62:
        return "occipital"
    if y < -0.2:
        return "parietal"
    # Sensorimotor band: split by laterality, with the temporal chain excluded.
    if abs(x) > 0.72:
        return "temporal"
    if x < -0.14:
        return "central_left"
    if x > 0.14:
        return "central_right"
    return "central_mid"


def regions(montage: dict[str, tuple[float, float]]) -> dict[str, list[str]]:
    """region key -> channel names, keeping only regions that have electrodes."""
    out: dict[str, list[str]] = {k: [] for k, _ in REGIONS}
    for ch, (x, y) in montage.items():
        out[region_of(x, y)].append(ch)
    return {k: v for k, v in out.items() if v}
