"""TRIBE Explorer API.

Serves the demo artifact, live FAISS retrieval over the 768-d embeddings,
selection statistics, AI interpretations, and an upload path that runs a
researcher's own embedding matrix through the same pipeline.

    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .tribe import config as C
from .tribe import metrics as M
from .tribe.explain import explain, provider_status, summarise_selection
from .tribe.index import NeuralMemory
from .tribe.projections import HAVE_UMAP, umap_project

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ARTIFACT_PATH = DATA_DIR / "tribe_demo.json"
EMBEDDINGS_PATH = DATA_DIR / "tribe_embeddings.npz"

app = FastAPI(
    title="TRIBE Explorer API",
    version="2.0.0",
    description="Visual analytics over TRIBE v2 latent representations.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Lazily-loaded state
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def artifact() -> dict:
    if not ARTIFACT_PATH.exists():
        raise HTTPException(
            503,
            "Demo artifact missing. Run: python scripts/generate_dataset.py",
        )
    return json.loads(ARTIFACT_PATH.read_text())


@lru_cache(maxsize=1)
def embeddings() -> dict[str, np.ndarray]:
    if not EMBEDDINGS_PATH.exists():
        raise HTTPException(
            503, "Embeddings missing. Run: python scripts/generate_dataset.py"
        )
    z = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    return {k[4:]: z[k] for k in z.files if k.startswith("emb_")}


@lru_cache(maxsize=8)
def memory(rep: str) -> NeuralMemory:
    embs = embeddings()
    if rep not in embs:
        raise HTTPException(404, f"unknown representation '{rep}'")
    ids = [s["id"] for s in artifact()["samples"]]
    return NeuralMemory(embs[rep], ids)


@lru_cache(maxsize=1)
def id_to_row() -> dict[str, int]:
    return {s["id"]: i for i, s in enumerate(artifact()["samples"])}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    id: str | None = Field(None, description="Query by sample id.")
    ids: list[str] | None = Field(None, description="Query by centroid of several samples.")
    vector: list[float] | None = Field(None, description="Query by raw embedding vector.")
    k: int = Field(12, ge=1, le=100)
    representation: str = C.PRIMARY_REPRESENTATION
    exclude_subject: bool = Field(
        False, description="Drop neighbours from the query subject (cross-subject retrieval)."
    )


class ExplainRequest(BaseModel):
    ids: list[str] = Field(..., min_length=1)
    representation: str = C.PRIMARY_REPRESENTATION
    provider: Literal["auto", "anthropic", "template"] = "auto"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, Any]:
    ready = ARTIFACT_PATH.exists() and EMBEDDINGS_PATH.exists()
    out = {
        "status": "ok" if ready else "missing-data",
        "model": C.MODEL_NAME,
        "umap": HAVE_UMAP,
        "providers": provider_status(),
    }
    if ready:
        out["nSamples"] = artifact()["meta"]["nSamples"]
        out["retrieval"] = artifact()["meta"]["retrieval"]
    return out


@app.get("/api/dataset")
def dataset() -> dict:
    """The full artifact — identical to the static bundle the frontend ships."""
    return artifact()


@app.get("/api/samples/{sample_id}")
def sample(sample_id: str) -> dict:
    rows = id_to_row()
    if sample_id not in rows:
        raise HTTPException(404, f"unknown sample '{sample_id}'")
    return artifact()["samples"][rows[sample_id]]


@app.post("/api/search")
def search(req: SearchRequest) -> dict:
    """Nearest Neural Memory: retrieve the most similar brain states."""
    mem = memory(req.representation)
    rows = id_to_row()
    samples = artifact()["samples"]

    if req.vector is not None:
        q = np.asarray(req.vector, dtype=np.float32)
        if q.shape[-1] != mem.vectors.shape[1]:
            raise HTTPException(
                400, f"vector must have {mem.vectors.shape[1]} dimensions, got {q.shape[-1]}"
            )
        exclude, query_ids = set(), []
    elif req.ids:
        missing = [i for i in req.ids if i not in rows]
        if missing:
            raise HTTPException(404, f"unknown samples: {missing[:5]}")
        query_ids = req.ids
        q = mem.vectors[[rows[i] for i in req.ids]].mean(0)
        exclude = set(req.ids)
    elif req.id:
        if req.id not in rows:
            raise HTTPException(404, f"unknown sample '{req.id}'")
        query_ids = [req.id]
        q = mem.vectors[rows[req.id]]
        exclude = {req.id}
    else:
        raise HTTPException(400, "provide one of: id, ids, vector")

    banned_subjects = set()
    if req.exclude_subject:
        banned_subjects = {samples[rows[i]]["subject"] for i in query_ids}

    # Over-fetch, then filter — exclusions can eat a large share of the top-k.
    fetch = min(len(samples), req.k + len(exclude) + (len(samples) // 4 if banned_subjects else 0) + 1)
    sims, idx = mem.search_vector(q, k=fetch)

    hits = []
    for sim, i in zip(sims[0], idx[0]):
        if int(i) < 0:
            continue
        s = samples[int(i)]
        if s["id"] in exclude or s["subject"] in banned_subjects:
            continue
        hits.append(
            {
                "id": s["id"],
                "similarity": round(float(sim), 4),
                "subject": s["subject"],
                "task": s["task"],
                "state": s["state"],
                "t": s["t"],
                "conf": s["conf"],
                "i": s["i"],
            }
        )
        if len(hits) == req.k:
            break

    return {
        "query": {"ids": query_ids, "representation": req.representation},
        "backend": mem.backend,
        "excludedSubjects": sorted(banned_subjects),
        "results": hits,
    }


@app.post("/api/explain")
def explain_selection(req: ExplainRequest) -> dict:
    """AI Latent Explainer: statistics plus an interpretation of a selection."""
    rows = id_to_row()
    missing = [i for i in req.ids if i not in rows]
    if missing:
        raise HTTPException(404, f"unknown samples: {missing[:5]}")

    art = artifact()
    embs = embeddings()
    if req.representation not in embs:
        raise HTTPException(404, f"unknown representation '{req.representation}'")

    # summarise_selection reads decode[] from the corpus-shaped record.
    samples = [
        {**s, "decode": s["decode"], "transition": s["transition"]} for s in art["samples"]
    ]
    stats = summarise_selection(
        samples, embs[req.representation], [rows[i] for i in req.ids], req.representation
    )
    prefer = None if req.provider == "auto" else req.provider
    return {"stats": stats, "interpretation": explain(stats, prefer=prefer)}


@app.get("/api/metrics")
def get_metrics() -> dict:
    return artifact()["metrics"]


@app.get("/api/attention")
def get_attention(state: str | None = None, layer: int | None = None) -> dict:
    att = artifact()["attention"]
    if state is None:
        return att
    if state not in att["states"]:
        raise HTTPException(404, f"unknown state '{state}'")
    payload = {k: v for k, v in att.items() if k != "states"}
    heads = att["states"][state]["heads"]
    if layer is not None:
        if not 0 <= layer < att["n_layers"]:
            raise HTTPException(400, f"layer must be in [0, {att['n_layers']})")
        heads = [
            {**h, "spatial": h["spatial_by_layer"][layer], "spatial_by_layer": None}
            for h in heads
        ]
    payload["state"] = state
    payload["heads"] = heads
    return payload


@app.get("/api/experiments")
def get_experiments() -> dict:
    return artifact()["experiments"]


@app.get("/api/alignment")
def get_alignment() -> dict:
    return artifact()["alignment"]


@app.post("/api/upload")
async def upload(
    file: UploadFile = File(..., description=".npy / .npz / .csv matrix of shape (n, d)"),
    labels: UploadFile | None = File(None, description="Optional CSV of per-row metadata"),
    label_column: str = Form("state"),
    subject_column: str = Form("subject"),
) -> dict:
    """Run a researcher's own embeddings through the Explorer pipeline.

    Returns 3-d/2-d projections, neighbour lists, and — when labels are
    supplied — the same evaluation metrics the demo corpus is scored on.
    """
    raw = await file.read()
    name = (file.filename or "").lower()
    try:
        if name.endswith(".npy"):
            x = np.load(io.BytesIO(raw), allow_pickle=False)
        elif name.endswith(".npz"):
            z = np.load(io.BytesIO(raw), allow_pickle=False)
            key = "embeddings" if "embeddings" in z.files else z.files[0]
            x = z[key]
        elif name.endswith(".csv") or name.endswith(".txt"):
            x = np.loadtxt(io.BytesIO(raw), delimiter=",")
        else:
            raise HTTPException(400, "expected a .npy, .npz, .csv or .txt file")
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"could not parse embeddings: {exc}") from exc

    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    if x.ndim != 2 or x.shape[0] < 8:
        raise HTTPException(400, f"expected a 2-d matrix with >= 8 rows, got {x.shape}")
    if x.shape[0] > 20_000:
        raise HTTPException(413, "limit is 20,000 rows per upload")
    if not np.isfinite(x).all():
        raise HTTPException(400, "embeddings contain NaN or Inf")

    meta: list[dict] = [{} for _ in range(len(x))]
    states = subjects = None
    if labels is not None:
        text = (await labels.read()).decode("utf-8", errors="replace").strip().splitlines()
        if len(text) >= 2:
            header = [h.strip() for h in text[0].split(",")]
            rows = [dict(zip(header, [c.strip() for c in line.split(",")])) for line in text[1:]]
            if len(rows) != len(x):
                raise HTTPException(
                    400, f"labels have {len(rows)} rows but embeddings have {len(x)}"
                )
            meta = rows
            if label_column in header:
                states = np.array([r.get(label_column, "?") for r in rows])
            if subject_column in header:
                subjects = np.array([r.get(subject_column, "?") for r in rows])

    xyz = umap_project(x, 3, span=100.0)
    xy = umap_project(x, 2, span=100.0)
    ids = [meta[i].get("id") or f"row_{i:05d}" for i in range(len(x))]
    mem = NeuralMemory(x, ids)
    neighbours = mem.all_neighbours(k=min(10, len(x) - 1))

    computed: dict[str, float] = {}
    if states is not None and len(np.unique(states)) > 1:
        subj = subjects if subjects is not None else np.array(["S00"] * len(x))
        try:
            computed = M.evaluate(x, states, subj)
        except Exception as exc:  # noqa: BLE001
            computed = {"error": str(exc)}  # type: ignore[dict-item]

    return {
        "meta": {
            "nSamples": int(x.shape[0]),
            "dim": int(x.shape[1]),
            "projection": "umap" if HAVE_UMAP else "pca",
            "retrieval": mem.backend,
            "hasLabels": states is not None,
            "hasSubjects": subjects is not None,
        },
        "samples": [
            {
                "id": ids[i],
                "i": i,
                "xyz": [round(float(v), 2) for v in xyz[i]],
                "xy": [round(float(v), 2) for v in xy[i]],
                "state": (states[i] if states is not None else None),
                "subject": (subjects[i] if subjects is not None else None),
                "neighbors": neighbours[ids[i]],
                "meta": meta[i],
            }
            for i in range(len(x))
        ],
        "metrics": computed,
    }


@app.get("/api/providers")
def providers() -> dict:
    return provider_status()
