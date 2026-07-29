"""What the real recordings actually contain, per state and per scalp region.

The synthetic corpus ships a transformer attention read-out. Real recordings
have no transformer to read out, and dressing a measurement up as one would be
the single most dishonest thing this project could do — so the same slot in the
app is filled by the thing that is genuinely there:

    spectral topographies   Power in each classical band, per state, as a
                            contrast against the corpus mean. This is the
                            physiology the whole taxonomy rests on: if
                            eyes-closed rest does not light up occipital alpha
                            here, nothing downstream should be believed.
    region ablation         Accuracy when a scalp region's electrodes are
                            removed and the representation is rebuilt from
                            what is left. It answers the question head
                            ablation answers for a trained model — which part
                            of the signal is load-bearing — by actually
                            removing the signal.

Both are measurements. Neither is a model interpretation, and the frontend says
so.
"""

from __future__ import annotations

import numpy as np

from .encoders import BANDS, covariances, euclidean_align, mi_bandpass, tangent_space
from .sources.montage import REGIONS, regions as scalp_regions

# Natural log -> decibels.
LOG_TO_DB = 10.0 / np.log(10.0)

N_TIME_BINS = 24

BAND_NOTES: dict[str, str] = {
    "delta": "1-4 Hz. Mostly artefact in awake recordings — drifts, sweat, movement.",
    "theta": "4-8 Hz. Frontal midline theta rises with effort and drowsiness alike.",
    "alpha": "8-13 Hz. Occipital alpha at rest; its sensorimotor sibling (mu) "
    "suppresses over the contralateral hand area during imagery.",
    "beta": "13-30 Hz. Sensorimotor beta desynchronises with movement and "
    "rebounds sharply after it.",
    "gamma": "30-45 Hz. Small and easily contaminated by muscle; included so "
    "that contamination is visible rather than hidden.",
}


def _band_envelopes(
    windows: np.ndarray, sfreq: float, n_bins: int = N_TIME_BINS
) -> dict[str, np.ndarray]:
    """Mean band power in `n_bins` time bins across the window.

    band -> (n_windows, n_bins). Computed from the band-limited signal rather
    than from a spectrogram, which at two-second windows would have too few
    frames per band to say anything.
    """
    n_times = windows.shape[2]
    edges = np.linspace(0, n_times, n_bins + 1).round().astype(int)
    out: dict[str, np.ndarray] = {}
    for name, band in BANDS.items():
        if band[0] >= sfreq / 2:
            out[name] = np.zeros((len(windows), n_bins))
            continue
        filt = mi_bandpass(windows, sfreq, band)
        power = filt**2
        out[name] = np.stack(
            [power[:, :, a:b].mean(axis=(1, 2)) for a, b in zip(edges[:-1], edges[1:])],
            axis=1,
        )
    return out


def build_spectral(
    windows: np.ndarray,
    states: np.ndarray,
    channels: list[str],
    montage: dict[str, tuple[float, float]],
    sfreq: float,
    state_keys: list[str],
    window_sec: float,
) -> dict:
    """Per-state, per-band topographies and time courses, measured."""
    from .encoders import band_power_by_band

    log_power = band_power_by_band(windows, sfreq)  # band -> (n, n_channels)
    envelopes = _band_envelopes(windows, sfreq)

    bands = [
        {
            "key": name,
            "label": name.capitalize(),
            "lo": lo,
            "hi": hi,
            "note": BAND_NOTES.get(name, ""),
        }
        for name, (lo, hi) in BANDS.items()
    ]

    # Contrast is against the corpus mean, so a topography reads as "this state
    # relative to everything else in the recording" rather than as an absolute
    # power that is dominated by electrode impedance.
    corpus_mean = {k: v.mean(axis=0) for k, v in log_power.items()}

    db_by_state: dict[str, dict[str, np.ndarray]] = {}
    for key in state_keys:
        mask = states == key
        if not mask.any():
            continue
        db_by_state[key] = {
            band: (log_power[band][mask].mean(axis=0) - corpus_mean[band]) * LOG_TO_DB
            for band in log_power
        }

    # One symmetric colour scale per band across every state: comparing two
    # topographies is only meaningful if they share a scale.
    scale = {
        band: float(
            max(
                (np.abs(db_by_state[s][band]).max() for s in db_by_state),
                default=1.0,
            )
        )
        or 1.0
        for band in log_power
    }

    env_peak = {
        band: float(max((envelopes[band][states == s].mean(0).max() for s in db_by_state), default=1.0))
        or 1.0
        for band in envelopes
    }

    out_states: dict[str, dict] = {}
    for key, per_band in db_by_state.items():
        mask = states == key
        rows = []
        for band in log_power:
            db = per_band[band]
            # Both extremes are reported, not just the larger one. A suppression
            # is as informative as an enhancement here — sensorimotor mu
            # desynchronisation, the basis of motor-imagery decoding, is
            # entirely a negative contrast — so naming only the strongest would
            # hide the effect the corpus exists to show half the time.
            hi = int(np.argmax(db))
            lo = int(np.argmin(db))
            strongest = hi if abs(db[hi]) >= abs(db[lo]) else lo
            rows.append(
                {
                    "key": band,
                    # 0.5 is "no change"; the frontend labels the key in dB.
                    "spatial": [
                        round(float(np.clip(0.5 + 0.5 * v / scale[band], 0.0, 1.0)), 4)
                        for v in db
                    ],
                    "db": [round(float(v), 3) for v in db],
                    "scale": round(scale[band], 3),
                    "temporal": [
                        round(float(np.clip(v / env_peak[band], 0.0, 1.0)), 4)
                        for v in envelopes[band][mask].mean(axis=0)
                    ],
                    "peakChannel": channels[strongest],
                    "peakDb": round(float(db[strongest]), 3),
                    "maxChannel": channels[hi],
                    "maxDb": round(float(db[hi]), 3),
                    "minChannel": channels[lo],
                    "minDb": round(float(db[lo]), 3),
                }
            )
        out_states[key] = {"n": int(mask.sum()), "bands": rows}

    return {
        "channels": channels,
        "montage": {k: list(v) for k, v in montage.items()},
        "sfreq": sfreq,
        "windowSec": window_sec,
        "nTimeBins": N_TIME_BINS,
        "bands": bands,
        "states": out_states,
    }


def _loso_accuracy(x: np.ndarray, states: np.ndarray, subjects: np.ndarray) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    accs = []
    for s in np.unique(subjects):
        tr, te = subjects != s, subjects == s
        if len(np.unique(states[tr])) < 2 or not te.any():
            continue
        sc = StandardScaler().fit(x[tr])
        clf = LogisticRegression(max_iter=2000, random_state=0).fit(sc.transform(x[tr]), states[tr])
        accs.append(float((clf.predict(sc.transform(x[te])) == states[te]).mean()))
    return float(np.mean(accs)) if accs else float("nan")


def _features_from_cov(cov: np.ndarray, subjects: np.ndarray, max_dim: int = 128) -> np.ndarray:
    from .encoders import compress

    return compress(tangent_space(euclidean_align(cov, subjects)), max_dim)


def build_ablation(
    windows: np.ndarray,
    states: np.ndarray,
    subjects: np.ndarray,
    tasks: np.ndarray,
    channels: list[str],
    montage: dict[str, tuple[float, float]],
    sfreq: float,
    task_keys: list[str],
    verbose: bool = True,
) -> dict:
    """Cross-subject accuracy with each scalp region's electrodes removed.

    The representation is rebuilt from the surviving channels every time — the
    covariance of a channel subset is the corresponding block of the full
    covariance, so this is a genuine retrain on less data, not a masked
    read-out of the full one.
    """
    region_channels = scalp_regions(montage)
    region_label = dict(REGIONS)
    index = {c: i for i, c in enumerate(channels)}
    narrow = mi_bandpass(windows, sfreq)
    cov_all = covariances(narrow)

    out: dict[str, dict] = {}
    for task in task_keys:
        tmask = tasks == task
        y, subj = states[tmask], subjects[tmask]
        if len(np.unique(y)) < 2:
            continue
        cov = cov_all[tmask]

        base = _loso_accuracy(_features_from_cov(cov, subj), y, subj)
        rows = []
        for key, chans in region_channels.items():
            drop = {index[c] for c in chans if c in index}
            keep = [i for i in range(len(channels)) if i not in drop]
            if len(keep) < 2:
                continue
            sub = cov[:, keep][:, :, keep]
            acc = _loso_accuracy(_features_from_cov(sub, subj), y, subj)
            rows.append(
                {
                    "key": key,
                    "label": region_label.get(key, key),
                    "channels": sorted(chans),
                    "nChannels": len(drop),
                    "acc": round(float(acc), 4),
                    "deltaAcc": round(float(acc - base), 4),
                }
            )
        rows.sort(key=lambda r: r["deltaAcc"])
        out[task] = {"baseAcc": round(float(base), 4), "regions": rows}
        if verbose:
            worst = rows[0] if rows else None
            print(
                f"  ablation {task:<16} base={base:.3f}"
                + (f"  most costly: {worst['label']} ({worst['deltaAcc']:+.3f})" if worst else ""),
                flush=True,
            )
    return out
