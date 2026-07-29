"""A real decoder, so every per-window number in the app is out-of-fold.

The synthetic corpus can hand the frontend a posterior because it invented the
generative process. On real recordings there is no such shortcut: a confidence
attached to a window has to come from a classifier that never saw that window,
or the calibration curve, the confusion matrix and the error-mode views are all
measuring the model's memory instead of its generalisation.

So the posteriors here are leave-one-subject-out. Every window is scored by a
probe fitted on the other subjects only — which is also the quantity the
headline metric reports, meaning the confidence a user hovers and the accuracy
on the metrics page are the same number seen two ways.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _probe(seed: int = 0) -> LogisticRegression:
    return LogisticRegression(max_iter=2000, C=1.0, random_state=seed)


def loso_posteriors(
    x: np.ndarray,
    states: np.ndarray,
    subjects: np.ndarray,
    classes: list[str],
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold posteriors over `classes`, one row per window.

    Returns (n_windows, n_classes). A subject whose fold cannot be fitted — one
    class in the training set, which only happens on tiny cohorts — falls back
    to the training-set class prior rather than to a fabricated confidence.
    """
    index = {c: i for i, c in enumerate(classes)}
    post = np.zeros((len(x), len(classes)), dtype=np.float64)

    for s in np.unique(subjects):
        tr, te = subjects != s, subjects == s
        if not te.any():
            continue
        if len(np.unique(states[tr])) < 2:
            prior = np.array([float((states[tr] == c).sum()) for c in classes])
            post[te] = prior / max(prior.sum(), 1.0)
            continue
        scaler = StandardScaler().fit(x[tr])
        clf = _probe(seed).fit(scaler.transform(x[tr]), states[tr])
        proba = clf.predict_proba(scaler.transform(x[te]))
        # The fold's classes are a subset of the corpus classes; scatter into
        # the full-width matrix so every row is comparable.
        cols = [index[c] for c in clf.classes_]
        block = np.zeros((int(te.sum()), len(classes)))
        block[:, cols] = proba
        post[te] = block

    return post


def decode_summary(post: np.ndarray, states: np.ndarray, classes: list[str]) -> list[dict]:
    """Per-window prediction, confidence and normalised entropy."""
    arr = np.asarray(classes)
    pred_idx = post.argmax(axis=1)
    conf = post.max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(post * np.log(np.clip(post, 1e-12, None))).sum(axis=1) / np.log(len(classes))
    pred = arr[pred_idx]
    return [
        {
            "pred": str(pred[i]),
            "conf": round(float(conf[i]), 4),
            "entropy": round(float(np.clip(ent[i], 0.0, 1.0)), 4),
            "correct": bool(pred[i] == states[i]),
        }
        for i in range(len(post))
    ]


def decode_all(
    reps: dict[str, np.ndarray],
    states: np.ndarray,
    subjects: np.ndarray,
    classes: list[str],
    seed: int = 0,
    on_progress=None,
) -> tuple[dict[str, list[dict]], dict[str, np.ndarray]]:
    """Run the leave-one-subject-out decoder for every representation."""
    decoded: dict[str, list[dict]] = {}
    posteriors: dict[str, np.ndarray] = {}
    for key, x in reps.items():
        post = loso_posteriors(x, states, subjects, classes, seed=seed)
        posteriors[key] = post
        decoded[key] = decode_summary(post, states, classes)
        if on_progress is not None:
            acc = float(np.mean([d["correct"] for d in decoded[key]]))
            on_progress(key, acc)
    return decoded, posteriors


def window_quality(windows: np.ndarray) -> np.ndarray:
    """A per-window signal-quality score in [0, 1].

    Amplitude excursions are what actually ruin an EEG window — eye blinks,
    movement, electrode pops — so quality is scored as the fraction of samples
    that stay inside a robust amplitude envelope, calibrated on the corpus
    rather than on an absolute microvolt threshold (different datasets and
    references are on genuinely different scales).
    """
    absx = np.abs(windows)
    # Median absolute deviation of the whole corpus, per channel.
    scale = np.median(absx, axis=(0, 2)) * 1.4826 + 1e-9
    excursions = absx > (6.0 * scale[None, :, None])
    clean = 1.0 - excursions.mean(axis=(1, 2))
    return np.clip(clean, 0.0, 1.0)


def transition_weight(
    states: np.ndarray, sessions: np.ndarray, times: np.ndarray
) -> np.ndarray:
    """How close each window sits to a change of brain state, in [0, 1].

    In the synthetic corpus this is known exactly. Here it is recovered from the
    label sequence: a window whose temporal neighbour within the same session
    carries a different state is on a boundary, and boundary windows are where
    the decoder is entitled to be uncertain.
    """
    out = np.zeros(len(states), dtype=float)
    for sess in np.unique(sessions):
        idx = np.flatnonzero(sessions == sess)
        idx = idx[np.argsort(times[idx], kind="stable")]
        seq = states[idx]
        for pos, i in enumerate(idx):
            before = seq[pos - 1] if pos > 0 else seq[pos]
            after = seq[pos + 1] if pos + 1 < len(seq) else seq[pos]
            edge = (before != seq[pos]) + (after != seq[pos])
            out[i] = 0.5 * float(edge)
    return out
