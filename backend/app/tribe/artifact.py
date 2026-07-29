"""Builds the artifact the Explorer runs on.

One command produces everything: the corpus, the projections, the FAISS
neighbour lists, the evaluation metrics, the attention read-out and the
experiment ledger — written once as a single JSON file the frontend can serve
statically, plus the raw `.npy` embeddings the API uses for live search.

The frontend therefore works with or without the backend running, and both
paths describe the same numbers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import config as C
from . import metrics as M
from .attention import build_attention
from .experiments import build_experiments
from .index import NeuralMemory
from .projections import HAVE_UMAP, pca_code, pca_project, procrustes_align, umap_project
from .synth import Corpus, generate_corpus

NEIGHBOURS_K = 12


def _round(a: np.ndarray, nd: int = 2) -> list:
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def build_artifact(
    seed: int = C.DEFAULT_SEED,
    n_subjects: int = C.N_SUBJECTS,
    windows_per_session: int = C.WINDOWS_PER_SESSION,
    verbose: bool = True,
) -> tuple[dict, Corpus]:
    t0 = time.time()

    def log(msg: str) -> None:
        if verbose:
            print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    log(f"synthesising corpus (seed={seed}) ...")
    corpus = generate_corpus(seed, n_subjects, windows_per_session)
    samples = corpus.samples
    primary = corpus.embeddings[C.PRIMARY_REPRESENTATION]
    states = corpus.labels("state")
    tasks = corpus.labels("task")
    subjects = corpus.labels("subject")
    log(f"  {len(samples)} windows x {primary.shape[1]}-d across {n_subjects} subjects")

    # ---------------------------------------------------------------- projections
    log(f"projecting (umap={'yes' if HAVE_UMAP else 'no — falling back to PCA'}) ...")
    xyz = {}
    for rep in C.REPRESENTATIONS:
        xyz[rep.key] = umap_project(corpus.embeddings[rep.key], 3, seed=seed % 10_000, span=100.0)
    xyz_pca = pca_project(primary, 3, span=100.0)
    xy_aligned = umap_project(primary, 2, seed=seed % 10_000, span=100.0)
    xy_pre = procrustes_align(
        xy_aligned,
        umap_project(corpus.embeddings["tribe_v2_pre"], 2, seed=seed % 10_000, span=100.0),
    )

    # ------------------------------------------------------------------ retrieval
    ids = [s["id"] for s in samples]
    memory = NeuralMemory(primary, ids)
    log(f"indexing neighbours (backend={memory.backend}) ...")
    neighbours = memory.all_neighbours(k=NEIGHBOURS_K)

    codes, evr = pca_code(primary, 32)

    # -------------------------------------------------------------------- metrics
    log("evaluating representations ...")
    rep_metrics = {}
    for rep in C.REPRESENTATIONS:
        conf = np.array([s["decode"][rep.key]["conf"] for s in samples])
        correct = np.array([s["decode"][rep.key]["correct"] for s in samples])
        rep_metrics[rep.key] = M.evaluate(
            corpus.embeddings[rep.key], states, subjects, conf=conf, correct=correct
        )
        log(f"  {rep.label:<26} LOSO={rep_metrics[rep.key]['loso_state_accuracy']:.3f}  "
            f"subject-leak={rep_metrics[rep.key]['subject_decodability']:.3f}")

    subj_order, subj_sim_aligned = M.subject_similarity(primary, subjects)
    _, subj_sim_pre = M.subject_similarity(corpus.embeddings["tribe_v2_pre"], subjects)

    pred = np.array([s["decode"][C.PRIMARY_REPRESENTATION]["pred"] for s in samples])
    conf_primary = np.array([s["decode"][C.PRIMARY_REPRESENTATION]["conf"] for s in samples])
    correct_primary = np.array(
        [s["decode"][C.PRIMARY_REPRESENTATION]["correct"] for s in samples], dtype=float
    )

    # Per-state signatures: which latent dimensions define each brain state.
    state_dims = {}
    for key in C.STATE_KEYS:
        mask = states == key
        state_dims[key] = M.dimension_attribution(primary, mask, top_k=8)

    # --------------------------------------------------------------- per-sample z
    mu, sd = primary.mean(0), primary.std(0) + 1e-9
    z = (primary - mu) / sd

    out_samples = []
    for i, s in enumerate(samples):
        top = np.argsort(-np.abs(z[i]))[:8]
        out_samples.append(
            {
                "id": s["id"],
                "i": i,
                "subject": s["subject"],
                "session": s["session"],
                "task": s["task"],
                "state": s["state"],
                "t": s["t"],
                "w": s["w"],
                "block": s["block"],
                "transition": s["transition"],
                "quality": s["quality"],
                "xyz": _round(xyz[C.PRIMARY_REPRESENTATION][i], 2),
                "xyzPca": _round(xyz_pca[i], 2),
                "xy": _round(xy_aligned[i], 2),
                "xyPre": _round(xy_pre[i], 2),
                "conf": s["decode"][C.PRIMARY_REPRESENTATION]["conf"],
                "entropy": s["decode"][C.PRIMARY_REPRESENTATION]["entropy"],
                "pred": s["decode"][C.PRIMARY_REPRESENTATION]["pred"],
                "correct": s["decode"][C.PRIMARY_REPRESENTATION]["correct"],
                "code": _round(codes[i], 3),
                "dims": [{"d": int(d), "z": round(float(z[i, d]), 2)} for d in top],
                "neighbors": neighbours[s["id"]],
                "decode": {
                    k: {
                        "conf": v["conf"],
                        "entropy": v["entropy"],
                        "correct": v["correct"],
                        "pred": v["pred"],
                    }
                    for k, v in s["decode"].items()
                },
            }
        )

    sessions = {}
    for i, s in enumerate(samples):
        sessions.setdefault(
            s["session"], {"id": s["session"], "subject": s["subject"], "samples": []}
        )["samples"].append(i)

    comparison_xyz = {
        rep.key: [_round(p, 2) for p in xyz[rep.key]] for rep in C.REPRESENTATIONS
    }

    artifact = {
        "meta": {
            "model": C.MODEL_NAME,
            "modelLongName": C.MODEL_LONG_NAME,
            "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": seed,
            "nSamples": len(samples),
            "dim": C.EMBED_DIM,
            "nSubjects": n_subjects,
            "sfreq": C.SFREQ,
            "windowSec": C.WINDOW_SEC,
            "hopSec": C.HOP_SEC,
            "projection": "umap" if HAVE_UMAP else "pca",
            "retrieval": memory.backend,
            "pcaExplainedVariance": _round(evr[:8], 4),
            "synthetic": True,
            "primaryRepresentation": C.PRIMARY_REPRESENTATION,
            "preRepresentation": "tribe_v2_pre",
        },
        "tasks": [
            {
                "key": t.key,
                "label": t.label,
                "accent": t.accent,
                "description": t.description,
                "states": list(t.states),
            }
            for t in C.TASKS
        ],
        "states": [
            {
                "key": s.key,
                "label": s.label,
                "task": s.task,
                "description": s.description,
                "baseConf": s.base_conf,
            }
            for s in C.STATES
        ],
        "representations": [
            {
                "key": r.key,
                "label": r.label,
                "dim": r.dim,
                "short": r.short,
                "description": r.description,
            }
            for r in C.REPRESENTATIONS
        ],
        "subjects": C.subject_ids(n_subjects),
        "samples": out_samples,
        "sessions": list(sessions.values()),
        "metrics": {
            "byRepresentation": rep_metrics,
            "labels": M.METRIC_LABELS,
            "higherIsBetter": M.HIGHER_IS_BETTER,
            "units": M.METRIC_UNITS,
            "confusion": {
                "order": list(C.STATE_KEYS),
                "matrix": M.confusion(states, pred, list(C.STATE_KEYS)),
            },
            "reliability": M.reliability_curve(conf_primary, correct_primary),
        },
        "alignment": {
            "subjects": subj_order,
            "aligned": subj_sim_aligned,
            "pre": subj_sim_pre,
        },
        "stateDimensions": state_dims,
        "comparisonProjections": comparison_xyz,
        "attention": build_attention(seed),
        "experiments": build_experiments(),
    }
    log("artifact assembled")
    return artifact, corpus


def write_artifact(
    out_json: Path,
    out_npz: Path | None = None,
    extra_json: list[Path] | None = None,
    **kwargs,
) -> dict:
    artifact, corpus = build_artifact(**kwargs)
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
            ids=np.array([s["id"] for s in corpus.samples]),
            **{f"emb_{k}": v for k, v in corpus.embeddings.items()},
            **{f"proto_{k}": v for k, v in corpus.prototypes.items()},
        )
        print(f"wrote {out_npz}  ({out_npz.stat().st_size / 1e6:.1f} MB)")
    return artifact
