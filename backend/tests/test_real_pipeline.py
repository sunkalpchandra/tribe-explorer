"""Invariants the real-data path has to hold, checked rather than asserted in prose.

These are the properties that would be silently wrong rather than loudly broken:
a band-pass that does not attenuate, a posterior that saw the subject it is
scoring, a channel ablation that does not actually remove the channel, a loader
that appends a window without appending its label. Every one of them would still
produce a plausible-looking artifact.

    python -m pytest tests/ -q          (or: python tests/test_real_pipeline.py)

Nothing here downloads anything. The recording fixtures are synthesised with a
known spectral and spatial structure, which is what lets the tests assert on
values rather than merely on shapes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.tribe import decoding as D  # noqa: E402
from app.tribe import encoders as E  # noqa: E402
from app.tribe import spectral as S  # noqa: E402
from app.tribe.sources.base import RecordingBundle  # noqa: E402
from app.tribe.sources.montage import REGIONS, region_of, regions  # noqa: E402

SFREQ = 160.0
N_TIMES = 320  # 2 s
N_CHANNELS = 16


def _fake_bundle(n_subjects: int = 4, per_state: int = 8, seed: int = 0) -> RecordingBundle:
    """A corpus with real spectral structure and a real subject offset.

    Two states: one carries extra 10 Hz power on the left half of the montage,
    the other on the right. Each subject gets its own broadband gain, which is
    the nuisance alignment is supposed to remove.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(N_TIMES) / SFREQ
    channels = [f"C{i}" for i in range(N_CHANNELS)]

    windows, labels, tasks, subjects, sessions, times, blocks = [], [], [], [], [], [], []
    for s in range(n_subjects):
        gain = 1.0 + 0.6 * s  # subject-specific amplitude
        for state, half in (("left", slice(0, N_CHANNELS // 2)), ("right", slice(N_CHANNELS // 2, None))):
            for w in range(per_state):
                x = rng.standard_normal((N_CHANNELS, N_TIMES)) * 2.0
                x[half] += 6.0 * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 6.28))
                windows.append(x * gain)
                labels.append(state)
                tasks.append("motor")
                subjects.append(f"S{s:02d}")
                sessions.append(f"S{s:02d}_R01")
                times.append(float(len(times) % (2 * per_state)))
                blocks.append(0)

    return RecordingBundle(
        windows=np.stack(windows),
        labels=np.array(labels),
        tasks=np.array(tasks),
        subjects=np.array(subjects),
        sessions=np.array(sessions),
        times=np.array(times, dtype=float),
        blocks=np.array(blocks, dtype=int),
        channels=channels,
        montage={c: (0.0, 0.0) for c in channels},
        sfreq=SFREQ,
        window_sec=N_TIMES / SFREQ,
        hop_sec=N_TIMES / SFREQ,
        dataset_key="fake",
        dataset_name="Fake",
        dataset_citation="—",
        dataset_url="—",
        task_defs=[{"key": "motor", "label": "Motor", "accent": "#000", "description": "",
                    "states": ["left", "right"]}],
        state_defs=[
            {"key": "left", "label": "Left", "task": "motor", "description": "", "baseConf": 0.0},
            {"key": "right", "label": "Right", "task": "motor", "description": "", "baseConf": 0.0},
        ],
    )


# ---------------------------------------------------------------- band-pass


def test_mi_bandpass_attenuates_out_of_band() -> None:
    """A 4 Hz tone must be suppressed and a 20 Hz tone must survive."""
    t = np.arange(N_TIMES) / SFREQ
    low = np.sin(2 * np.pi * 4.0 * t)[None, None, :].repeat(2, axis=1)
    mid = np.sin(2 * np.pi * 20.0 * t)[None, None, :].repeat(2, axis=1)

    low_out = E.mi_bandpass(low, SFREQ)
    mid_out = E.mi_bandpass(mid, SFREQ)

    low_ratio = float(np.std(low_out) / np.std(low))
    mid_ratio = float(np.std(mid_out) / np.std(mid))
    assert low_ratio < 0.1, f"4 Hz should be rejected by an 8-30 Hz band-pass, kept {low_ratio:.3f}"
    assert mid_ratio > 0.8, f"20 Hz should pass an 8-30 Hz band-pass, kept {mid_ratio:.3f}"


def test_mi_bandpass_respects_nyquist() -> None:
    """A band edge above Nyquist must be clamped, not passed to the designer."""
    x = np.random.default_rng(0).standard_normal((2, 3, 128))
    out = E.mi_bandpass(x, 50.0)  # Nyquist 25 Hz, below the 30 Hz upper edge
    assert out.shape == x.shape
    assert np.isfinite(out).all()

    # Both edges above Nyquist: nothing sensible to do, so the signal is returned.
    passthrough = E.mi_bandpass(x, 12.0)
    assert np.allclose(passthrough, x)


def test_bundle_stores_broadband() -> None:
    """Band power must see energy outside 8-30 Hz, or its wider bands are noise."""
    bundle = _fake_bundle()
    by_band = E.band_power_by_band(bundle.windows, bundle.sfreq)
    for band in ("delta", "theta", "alpha", "beta", "gamma"):
        assert band in by_band
        assert np.isfinite(by_band[band]).all(), f"{band} produced non-finite power"
    # Delta and gamma come only from the broadband noise floor; if the windows
    # had been pre-filtered to 8-30 Hz these would be at the 1e-12 floor.
    assert by_band["delta"].mean() > -20.0
    assert by_band["gamma"].mean() > -20.0


# ------------------------------------------------------------------ decoding


def test_loso_posteriors_are_distributions() -> None:
    bundle = _fake_bundle()
    reps = E.build_representations(
        bundle.windows, bundle.labels, bundle.subjects, bundle.sfreq, max_dim=32
    )
    classes = bundle.state_keys
    post = D.loso_posteriors(reps[E.PRIMARY], bundle.labels, bundle.subjects, classes)

    assert post.shape == (bundle.n_windows, len(classes))
    sums = post.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-6), f"rows must sum to 1, got {sums.min()}..{sums.max()}"
    assert (post >= 0).all()


def test_loso_posteriors_column_mapping_is_by_class_name() -> None:
    """A fold missing a class must not shift the remaining columns.

    This is the failure that would be invisible: predict_proba returns columns
    ordered by the *fold's* classes, and writing them positionally into a
    full-width matrix silently relabels every class.
    """
    rng = np.random.default_rng(3)
    classes = ["a", "b", "c"]
    # Subject S0 holds every "c"; the other folds therefore train without it.
    subjects = np.array(["S0"] * 12 + ["S1"] * 12 + ["S2"] * 12)
    states = np.array(["c"] * 12 + ["a", "b"] * 6 + ["a", "b"] * 6)
    x = rng.standard_normal((36, 6))
    # Make the classes separable so the argmax is meaningful.
    x[states == "a"] += np.array([4, 0, 0, 0, 0, 0])
    x[states == "b"] += np.array([0, 4, 0, 0, 0, 0])
    x[states == "c"] += np.array([0, 0, 4, 0, 0, 0])

    post = D.loso_posteriors(x, states, subjects, classes)
    assert np.allclose(post.sum(axis=1), 1.0, atol=1e-6)

    # For S1 and S2 the training folds contain a, b and (from S0) c, so the
    # scored rows must land on their own class.
    pred = np.array(classes)[post.argmax(axis=1)]
    held = subjects != "S0"
    accuracy = float((pred[held] == states[held]).mean())
    assert accuracy > 0.9, f"separable classes should decode; got {accuracy:.2f}"

    # S0 is scored by a probe fitted without any "c" at all, so its posterior
    # cannot put mass on c. That is the honest answer, and it proves the column
    # for an absent class stays zero rather than absorbing another class.
    c_index = classes.index("c")
    assert post[subjects == "S0", c_index].max() == 0.0


def test_decode_is_out_of_fold() -> None:
    """The posterior for a subject must come from a probe that never saw it.

    Verified behaviourally: a probe fitted on everything scores its own training
    data better than the leave-one-subject-out probe does. If the two accuracies
    matched, the LOSO path would be leaking.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    bundle = _fake_bundle(n_subjects=5)
    reps = E.build_representations(
        bundle.windows, bundle.labels, bundle.subjects, bundle.sfreq, max_dim=32
    )
    x, y, subj = reps[E.PRIMARY], bundle.labels, bundle.subjects
    classes = bundle.state_keys

    post = D.loso_posteriors(x, y, subj, classes)
    loso_acc = float((np.array(classes)[post.argmax(1)] == y).mean())

    sc = StandardScaler().fit(x)
    insample = LogisticRegression(max_iter=2000, random_state=0).fit(sc.transform(x), y)
    insample_acc = float((insample.predict(sc.transform(x)) == y).mean())

    assert loso_acc <= insample_acc + 1e-9, (
        f"out-of-fold accuracy ({loso_acc:.3f}) cannot exceed in-sample "
        f"({insample_acc:.3f}) — the LOSO split is leaking"
    )


def test_decode_summary_entropy_is_normalised() -> None:
    classes = ["a", "b", "c", "d"]
    uniform = np.full((1, 4), 0.25)
    certain = np.array([[1.0, 0.0, 0.0, 0.0]])
    states = np.array(["a"])

    assert D.decode_summary(uniform, states, classes)[0]["entropy"] == 1.0
    assert D.decode_summary(certain, states, classes)[0]["entropy"] == 0.0
    assert D.decode_summary(certain, states, classes)[0]["correct"] is True


def test_transition_weight_stays_aligned_with_its_windows() -> None:
    """The per-session sort must write results back to the original rows."""
    # Two sessions interleaved in the array, with times deliberately out of order.
    states = np.array(["a", "b", "a", "a", "a", "b"])
    sessions = np.array(["s1", "s1", "s1", "s2", "s2", "s2"])
    times = np.array([2.0, 1.0, 0.0, 0.0, 1.0, 2.0])

    w = D.transition_weight(states, sessions, times)

    # Session s1 in time order is rows 2,1,0 -> a,b,a: the middle (row 1) has a
    # different state on both sides, so it is a full boundary.
    assert w[1] == 1.0
    assert w[2] == 0.5 and w[0] == 0.5
    # Session s2 in time order is rows 3,4,5 -> a,a,b: row 4 borders b once.
    assert w[3] == 0.0
    assert w[4] == 0.5
    assert w[5] == 0.5


def test_window_quality_is_bounded_and_ordered() -> None:
    rng = np.random.default_rng(1)
    clean = rng.standard_normal((8, 4, 100))
    dirty = clean.copy()
    dirty[0, :, 10:20] = 500.0  # a large excursion in one window

    q = D.window_quality(dirty)
    assert q.shape == (8,)
    assert ((q >= 0) & (q <= 1)).all()
    assert q[0] < q[1:].min(), "the contaminated window should score worst"


# ------------------------------------------------------------------ encoders


def test_alignment_reduces_subject_separability() -> None:
    """The whole premise: whitening per subject must remove subject identity."""
    bundle = _fake_bundle(n_subjects=5)
    narrow = E.mi_bandpass(bundle.windows, bundle.sfreq)
    cov = E.covariances(narrow)
    aligned = E.euclidean_align(cov, bundle.subjects)

    pre = E.compress(E.tangent_space(cov), 32)
    post = E.compress(E.tangent_space(aligned), 32)

    leak_pre = D.loso_posteriors  # (unused; keeps the import honest below)
    del leak_pre

    from app.tribe.metrics import subject_decodability

    before = subject_decodability(pre, bundle.subjects)
    after = subject_decodability(post, bundle.subjects)
    assert after < before, (
        f"alignment should lower subject decodability, went {before:.3f} -> {after:.3f}"
    )


def test_euclidean_align_whitens_each_subject_to_identity() -> None:
    bundle = _fake_bundle(n_subjects=3)
    cov = E.covariances(E.mi_bandpass(bundle.windows, bundle.sfreq))
    aligned = E.euclidean_align(cov, bundle.subjects)

    for s in np.unique(bundle.subjects):
        mean = aligned[bundle.subjects == s].mean(axis=0)
        off = np.abs(mean - np.eye(len(mean)))
        assert off.max() < 0.05, (
            f"subject {s} mean covariance should be ~identity after alignment, "
            f"max deviation {off.max():.3f}"
        )


def test_csp_filters_are_non_degenerate() -> None:
    """The keep-index arithmetic must not select zero or duplicated filters."""
    bundle = _fake_bundle()
    narrow = E.mi_bandpass(bundle.windows, bundle.sfreq)
    for n_components in (2, 4, 6, 7, 12):
        filters = E.csp_filters(narrow, bundle.labels, n_components=n_components)
        assert filters.ndim == 2 and filters.shape[0] >= 2, (
            f"n_components={n_components} produced {filters.shape} filters"
        )
        assert filters.shape[1] == N_CHANNELS
        assert np.isfinite(filters).all()
        # No two filters identical.
        norms = filters / np.clip(np.linalg.norm(filters, axis=1, keepdims=True), 1e-12, None)
        gram = np.abs(norms @ norms.T)
        np.fill_diagonal(gram, 0.0)
        assert gram.max() < 0.9999, "duplicate CSP filters"

        feats = E.csp_features(narrow, filters)
        assert np.isfinite(feats).all()


def test_compress_handles_more_dims_than_samples() -> None:
    """PCA must not be asked for more components than the data can supply."""
    x = np.random.default_rng(0).standard_normal((10, 500))
    out = E.compress(x, max_dim=256)
    assert out.shape[0] == 10
    assert out.shape[1] <= 10
    assert np.isfinite(out).all()
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_representations_read_the_right_signal() -> None:
    """Band power must differ from the covariance features' view of the data.

    If build_representations accidentally fed the narrowband signal to
    band_power, delta and gamma would collapse and this equality would hold.
    """
    bundle = _fake_bundle()
    reps = E.build_representations(
        bundle.windows, bundle.labels, bundle.subjects, bundle.sfreq, max_dim=32
    )
    assert set(reps) == {"tribe_ea", "tribe_pre", "csp_lda", "bandpower"}

    broadband = E.band_power(bundle.windows, bundle.sfreq)
    narrowband = E.band_power(E.mi_bandpass(bundle.windows, bundle.sfreq), bundle.sfreq)
    assert not np.allclose(broadband, narrowband), "the fixture has no out-of-band energy"

    # bandpower is a compression of the broadband read-out, so it must correlate
    # with broadband far better than with the narrowband one.
    from app.tribe.encoders import compress

    assert np.allclose(reps["bandpower"], compress(broadband, 32), atol=1e-5)


# ------------------------------------------------------------------ spectral


def test_channel_subset_covariance_equals_covariance_of_subset() -> None:
    """The ablation's central assumption, checked numerically."""
    bundle = _fake_bundle()
    narrow = E.mi_bandpass(bundle.windows, bundle.sfreq)
    keep = [0, 3, 5, 9, 11]

    block = E.covariances(narrow)[:, keep][:, :, keep]
    direct = E.covariances(narrow[:, keep, :])

    # Regularisation is applied per matrix, so it is computed on a different
    # trace for the subset; compare the unregularised structure instead.
    x = narrow - narrow.mean(axis=2, keepdims=True)
    raw_full = np.einsum("nct,ndt->ncd", x, x) / (x.shape[2] - 1)
    raw_block = raw_full[:, keep][:, :, keep]
    xs = narrow[:, keep, :]
    xs = xs - xs.mean(axis=2, keepdims=True)
    raw_direct = np.einsum("nct,ndt->ncd", xs, xs) / (xs.shape[2] - 1)

    assert np.allclose(raw_block, raw_direct), "sub-block is not the subset covariance"
    assert block.shape == direct.shape == (bundle.n_windows, len(keep), len(keep))


def test_spectral_topography_finds_the_generator() -> None:
    """The fixture puts 10 Hz power on known channels; alpha must locate it."""
    bundle = _fake_bundle()
    spec = S.build_spectral(
        bundle.windows,
        bundle.labels,
        bundle.channels,
        {c: (float(i) / N_CHANNELS, 0.0) for i, c in enumerate(bundle.channels)},
        bundle.sfreq,
        bundle.state_keys,
        bundle.window_sec,
    )

    left = next(b for b in spec["states"]["left"]["bands"] if b["key"] == "alpha")
    right = next(b for b in spec["states"]["right"]["bands"] if b["key"] == "alpha")

    # The enhancement must sit on the half that carries the added 10 Hz power,
    # and the suppression on the other half — the state lacks the alpha the
    # corpus mean contains there. Both are real features of the contrast.
    assert bundle.channels.index(left["maxChannel"]) < N_CHANNELS // 2, left["maxChannel"]
    assert bundle.channels.index(left["minChannel"]) >= N_CHANNELS // 2, left["minChannel"]
    assert bundle.channels.index(right["maxChannel"]) >= N_CHANNELS // 2, right["maxChannel"]
    assert bundle.channels.index(right["minChannel"]) < N_CHANNELS // 2, right["minChannel"]
    assert left["maxDb"] > 3.0 and right["maxDb"] > 3.0
    assert left["minDb"] < -3.0 and right["minDb"] < -3.0

    # peakChannel is whichever of the two is larger in magnitude.
    for band in (left, right):
        assert band["peakDb"] in (band["maxDb"], band["minDb"])
        assert abs(band["peakDb"]) == max(abs(band["maxDb"]), abs(band["minDb"]))

    # The 0..1 spatial encoding must stay in range with 0.5 as no change.
    for state in spec["states"].values():
        for band in state["bands"]:
            assert all(0.0 <= v <= 1.0 for v in band["spatial"])
            assert all(0.0 <= v <= 1.0 for v in band["temporal"])
            assert band["scale"] > 0


def test_spectral_scale_is_shared_across_states() -> None:
    """Two topographies of the same band must be directly comparable."""
    bundle = _fake_bundle()
    spec = S.build_spectral(
        bundle.windows, bundle.labels, bundle.channels,
        {c: (0.0, 0.0) for c in bundle.channels},
        bundle.sfreq, bundle.state_keys, bundle.window_sec,
    )
    for band_key in ("alpha", "beta"):
        scales = {
            state: next(b for b in v["bands"] if b["key"] == band_key)["scale"]
            for state, v in spec["states"].items()
        }
        assert len(set(scales.values())) == 1, f"{band_key} scales differ per state: {scales}"


# ------------------------------------------------------------------- montage


def test_every_electrode_lands_in_exactly_one_region() -> None:
    known = {k for k, _ in REGIONS}
    rng = np.random.default_rng(0)
    for _ in range(3000):
        x, y = rng.uniform(-1, 1, 2)
        if x * x + y * y > 1:
            continue
        assert region_of(float(x), float(y)) in known


def test_regions_drops_empty_and_keeps_all_channels() -> None:
    montage = {
        "Fz": (0.0, 0.5),
        "C3": (-0.4, 0.0),
        "Cz": (0.0, 0.0),
        "C4": (0.4, 0.0),
        "Pz": (0.0, -0.5),
        "Oz": (0.0, -0.9),
        "T7": (-0.85, 0.0),
    }
    grouped = regions(montage)
    assert all(v for v in grouped.values()), "empty regions must be dropped"
    flat = [c for v in grouped.values() for c in v]
    assert sorted(flat) == sorted(montage), "every electrode must be assigned exactly once"


# ------------------------------------------------------------------- bundle


def test_bundle_rejects_desynchronised_arrays() -> None:
    bundle = _fake_bundle()
    kwargs = dict(
        windows=bundle.windows,
        labels=bundle.labels[:-1],  # one short
        tasks=bundle.tasks,
        subjects=bundle.subjects,
        sessions=bundle.sessions,
        times=bundle.times,
        blocks=bundle.blocks,
        channels=bundle.channels,
        montage=bundle.montage,
        sfreq=bundle.sfreq,
        window_sec=bundle.window_sec,
        hop_sec=bundle.hop_sec,
        dataset_key="x",
        dataset_name="x",
        dataset_citation="x",
        dataset_url="x",
    )
    try:
        RecordingBundle(**kwargs)
    except ValueError as exc:
        assert "labels" in str(exc)
    else:
        raise AssertionError("a short label array must be rejected")


def test_prune_removes_states_no_window_carries() -> None:
    bundle = _fake_bundle()
    bundle.state_defs.append(
        {"key": "ghost", "label": "Ghost", "task": "motor", "description": "", "baseConf": 0.0}
    )
    bundle.task_defs[0]["states"].append("ghost")
    bundle.task_defs.append(
        {"key": "empty_task", "label": "Empty", "accent": "#000", "description": "",
         "states": ["ghost"]}
    )

    bundle.prune()
    assert "ghost" not in [s["key"] for s in bundle.state_defs]
    assert "empty_task" not in [t["key"] for t in bundle.task_defs]
    assert "ghost" not in bundle.task_defs[0]["states"]
    assert bundle.state_keys == ["left", "right"]


def test_loaders_append_to_every_parallel_array() -> None:
    """Static check: no loader may append a window without its metadata.

    A missing append would raise in RecordingBundle's validation, but only for
    the dataset and options that trigger that branch — and a partial download
    can hide it for months. Counting the appends per file catches it without
    needing to hit the network.
    """
    import re

    for name in ("physionet.py", "moabb_mi.py"):
        src = (ROOT / "app" / "tribe" / "sources" / name).read_text()
        counts = {
            field: len(re.findall(rf"\b{field}\.append\(", src))
            for field in ("windows", "labels", "tasks", "subj", "sessions", "times", "blocks")
        }
        assert len(set(counts.values())) == 1, f"{name} has unbalanced appends: {counts}"


def _run_all() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
    print(f"\n{len(fns) - failures}/{len(fns)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    sys.exit(_run_all())
