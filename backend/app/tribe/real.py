"""Builds the Explorer artifact from real recordings.

This is the real-data twin of `artifact.py`. It emits the same schema — same
sample records, same metric block, same projections — from a `RecordingBundle`
instead of from the generative model, so every view in the frontend works
against either without knowing which it has.

Three fields differ, and they differ because the honest answer differs:

    meta.synthetic   false, with a `dataset` block naming the corpus, its
                     citation and exactly what preprocessing was applied.
    spectral         measured band topographies and a real electrode-region
                     ablation, in place of the synthetic attention read-out.
                     There is no transformer here, so there are no heads.
    sweep            pipeline ablations that were actually run, in place of the
                     invented training ledger.

Everything else is the same computation on different numbers, which is the
whole argument for having built it this way.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import decoding as D
from . import encoders as E
from . import metrics as M
from .index import NeuralMemory
from .projections import HAVE_UMAP, pca_code, pca_project, procrustes_align, umap_project
from .sources import RecordingBundle
from .spectral import build_ablation, build_spectral
from .sweeps import build_sweep

NEIGHBOURS_K = 12


def _round(a, nd: int = 2) -> list:
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def build_real_artifact(
    bundle: RecordingBundle,
    seed: int = 0,
    max_dim: int = 256,
    with_sweep: bool = True,
    with_ablation: bool = True,
    verbose: bool = True,
) -> tuple[dict, dict[str, np.ndarray]]:
    t0 = time.time()

    def log(msg: str) -> None:
        if verbose:
            print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    states = bundle.labels
    tasks = bundle.tasks
    subjects = bundle.subjects
    state_keys = bundle.state_keys
    task_keys = bundle.task_keys
    n_subjects = len(bundle.subject_ids)

    log(
        f"{bundle.n_windows} windows x {len(bundle.channels)} channels "
        f"@ {bundle.sfreq:.0f} Hz across {n_subjects} subjects"
    )

    # ------------------------------------------------------------- encoding
    log("encoding representations ...")
    reps = E.build_representations(
        bundle.windows, states, subjects, bundle.sfreq, max_dim=max_dim
    )
    primary = reps[E.PRIMARY]
    for key, x in reps.items():
        log(f"  {key:<12} {x.shape[1]}-d")

    # ------------------------------------------------------------- decoding
    log("decoding (leave-one-subject-out) ...")
    decoded, _ = D.decode_all(
        reps,
        states,
        subjects,
        state_keys,
        seed=seed,
        on_progress=lambda k, acc: log(f"  {k:<12} out-of-fold accuracy {acc:.3f}"),
    )

    quality = D.window_quality(bundle.windows)
    transition = D.transition_weight(states, bundle.sessions, bundle.times)

    # ---------------------------------------------------------- projections
    log(f"projecting (umap={'yes' if HAVE_UMAP else 'no — falling back to PCA'}) ...")
    xyz = {k: umap_project(v, 3, seed=seed % 10_000, span=100.0) for k, v in reps.items()}
    xyz_pca = pca_project(primary, 3, span=100.0)
    xy_aligned = umap_project(primary, 2, seed=seed % 10_000, span=100.0)
    xy_pre = procrustes_align(
        xy_aligned,
        umap_project(reps[E.PRE_ALIGNMENT], 2, seed=seed % 10_000, span=100.0),
    )

    # ------------------------------------------------------------ retrieval
    ids = [
        f"{bundle.sessions[i]}_W{i:05d}" for i in range(bundle.n_windows)
    ]
    memory = NeuralMemory(primary, ids)
    log(f"indexing neighbours (backend={memory.backend}) ...")
    neighbours = memory.all_neighbours(k=min(NEIGHBOURS_K, bundle.n_windows - 1))

    codes, evr = pca_code(primary, min(32, primary.shape[1], bundle.n_windows))

    # -------------------------------------------------------------- metrics
    log("evaluating representations ...")
    rep_metrics = {}
    for key, x in reps.items():
        conf = np.array([d["conf"] for d in decoded[key]])
        correct = np.array([d["correct"] for d in decoded[key]])
        rep_metrics[key] = M.evaluate(x, states, subjects, conf=conf, correct=correct)
        log(
            f"  {key:<12} LOSO={rep_metrics[key]['loso_state_accuracy']:.3f}  "
            f"subject-leak={rep_metrics[key]['subject_decodability']:.3f}"
        )

    subj_order, subj_sim_aligned = M.subject_similarity(primary, subjects)
    _, subj_sim_pre = M.subject_similarity(reps[E.PRE_ALIGNMENT], subjects)

    state_dims = {
        key: M.dimension_attribution(primary, states == key, top_k=8) for key in state_keys
    }

    pred = np.array([d["pred"] for d in decoded[E.PRIMARY]])
    conf_primary = np.array([d["conf"] for d in decoded[E.PRIMARY]])
    correct_primary = np.array([d["correct"] for d in decoded[E.PRIMARY]], dtype=float)

    # ---------------------------------------------------------- per-sample z
    mu, sd = primary.mean(0), primary.std(0) + 1e-9
    z = (primary - mu) / sd

    # Window index within its session, in acquisition order.
    w_index = np.zeros(bundle.n_windows, dtype=int)
    for sess in np.unique(bundle.sessions):
        idx = np.flatnonzero(bundle.sessions == sess)
        idx = idx[np.argsort(bundle.times[idx], kind="stable")]
        w_index[idx] = np.arange(len(idx))

    out_samples = []
    for i in range(bundle.n_windows):
        top = np.argsort(-np.abs(z[i]))[:8]
        out_samples.append(
            {
                "id": ids[i],
                "i": i,
                "subject": str(subjects[i]),
                "session": str(bundle.sessions[i]),
                "task": str(tasks[i]),
                "state": str(states[i]),
                "t": round(float(bundle.times[i]), 3),
                "w": int(w_index[i]),
                "block": int(bundle.blocks[i]),
                "transition": round(float(transition[i]), 4),
                "quality": round(float(quality[i]), 4),
                "xyz": _round(xyz[E.PRIMARY][i], 2),
                "xyzPca": _round(xyz_pca[i], 2),
                "xy": _round(xy_aligned[i], 2),
                "xyPre": _round(xy_pre[i], 2),
                "conf": decoded[E.PRIMARY][i]["conf"],
                "entropy": decoded[E.PRIMARY][i]["entropy"],
                "pred": decoded[E.PRIMARY][i]["pred"],
                "correct": decoded[E.PRIMARY][i]["correct"],
                "code": _round(codes[i], 3),
                "dims": [{"d": int(d), "z": round(float(z[i, d]), 2)} for d in top],
                "neighbors": neighbours[ids[i]],
                "decode": {k: decoded[k][i] for k in reps},
            }
        )

    sessions: dict[str, dict] = {}
    for i, sid in enumerate(bundle.sessions):
        sessions.setdefault(
            str(sid), {"id": str(sid), "subject": str(subjects[i]), "samples": []}
        )["samples"].append(i)

    # ------------------------------------------------------- measured extras
    log("measuring spectral topographies ...")
    spectral = build_spectral(
        bundle.windows,
        states,
        bundle.channels,
        bundle.montage,
        bundle.sfreq,
        state_keys,
        bundle.window_sec,
    )
    if with_ablation:
        log("ablating scalp regions (rebuilds the representation each time) ...")
        spectral["ablation"] = build_ablation(
            bundle.windows,
            states,
            subjects,
            tasks,
            bundle.channels,
            bundle.montage,
            bundle.sfreq,
            task_keys,
            verbose=verbose,
        )
    else:
        spectral["ablation"] = {}

    sweep = None
    if with_sweep:
        log("sweeping pipeline configurations ...")
        sweep = build_sweep(bundle.windows, states, subjects, bundle.sfreq, verbose=verbose)

    representations = [
        {**r, "dim": int(reps[r["key"]].shape[1])}
        for r in E.REPRESENTATIONS
        if r["key"] in reps
    ]

    artifact = {
        "meta": {
            "model": bundle.dataset_name,
            "modelLongName": (
                "Riemannian tangent-space features with per-subject Euclidean "
                "alignment — a reproducible encoder, not a pretrained model"
            ),
            "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": seed,
            "nSamples": bundle.n_windows,
            "dim": int(primary.shape[1]),
            "nSubjects": n_subjects,
            "sfreq": bundle.sfreq,
            "windowSec": bundle.window_sec,
            "hopSec": bundle.hop_sec,
            "projection": "umap" if HAVE_UMAP else "pca",
            "retrieval": memory.backend,
            "pcaExplainedVariance": _round(evr[:8], 4),
            "synthetic": False,
            "primaryRepresentation": E.PRIMARY,
            "preRepresentation": E.PRE_ALIGNMENT,
            "dataset": {
                "key": bundle.dataset_key,
                "name": bundle.dataset_name,
                "citation": bundle.dataset_citation,
                "url": bundle.dataset_url,
                "channels": len(bundle.channels),
                "notes": bundle.notes,
            },
        },
        "tasks": bundle.task_defs,
        "states": bundle.state_defs,
        "representations": representations,
        "subjects": bundle.subject_ids,
        "samples": out_samples,
        "sessions": list(sessions.values()),
        "metrics": {
            "byRepresentation": rep_metrics,
            "labels": M.METRIC_LABELS,
            "higherIsBetter": M.HIGHER_IS_BETTER,
            "units": M.METRIC_UNITS,
            "confusion": {
                "order": state_keys,
                "matrix": M.confusion(states, pred, state_keys),
            },
            "reliability": M.reliability_curve(conf_primary, correct_primary),
        },
        "alignment": {
            "subjects": subj_order,
            "aligned": subj_sim_aligned,
            "pre": subj_sim_pre,
        },
        "stateDimensions": state_dims,
        "comparisonProjections": {k: [_round(p, 2) for p in v] for k, v in xyz.items()},
        "spectral": spectral,
        "sweep": sweep,
    }
    log("artifact assembled")
    return artifact, reps


def write_real_artifact(
    bundle: RecordingBundle,
    out_json: Path,
    out_npz: Path | None = None,
    extra_json: list[Path] | None = None,
    **kwargs,
) -> dict:
    artifact, reps = build_real_artifact(bundle, **kwargs)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(artifact, separators=(",", ":")))
    size = out_json.stat().st_size / 1e6
    print(f"wrote {out_json}  ({size:.1f} MB)")

    for path in extra_json or []:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(artifact, separators=(",", ":")))
        print(f"wrote {path}  ({size:.1f} MB)")

    if out_npz is not None:
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_npz,
            ids=np.array([s["id"] for s in artifact["samples"]]),
            **{f"emb_{k}": v for k, v in reps.items()},
        )
        print(f"wrote {out_npz}  ({out_npz.stat().st_size / 1e6:.1f} MB)")
    return artifact
