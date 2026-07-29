"""The AI Latent Explainer.

Turning a selection of points in a latent space into a claim a neuroscientist
can argue with requires two things: statistics that are actually computed from
the embeddings, and language that stays inside what those statistics support.

`summarise_selection` does the first — composition, purity, subject spread,
confidence, the latent dimensions that separate the selection from the rest of
the corpus, and the nearest competing cluster. `explain` does the second: it
hands those statistics to an LLM when a key is configured, and falls back to a
deterministic template that reads the same numbers when one is not.

The fallback is not a stub. Every sentence it emits is a rendered statistic, so
the offline demo and the online demo make the same claims.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from . import config as C
from .metrics import dimension_attribution

SYSTEM_PROMPT = """You are a research assistant embedded in TRIBE Explorer, an \
interpretability tool for TRIBE v2 — a neural foundation model that encodes EEG \
into a 768-dimensional latent space.

A researcher has selected a region of that latent space. You are given only \
computed statistics about the selection. Write an interpretation for a \
computational neuroscientist.

Rules:
- Ground every claim in the supplied statistics. Cite the numbers.
- Distinguish what the geometry shows from what it would mean neurally. Mark \
neuroscientific reading as interpretation, not fact.
- If subject entropy is high relative to log(n_subjects), that is evidence of \
subject-invariant encoding. If it is low, say the cluster may be subject-specific.
- Name the concrete failure mode when confidence is low or purity is poor.
- No hedging filler, no restating the question, no markdown headers.

Return strict JSON matching the provided schema."""

EXPLANATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "headline": {"type": "string", "description": "One sentence, <=90 chars."},
        "interpretation": {
            "type": "string",
            "description": "2-4 sentences on what this region of latent space encodes.",
        },
        "evidence": {
            "type": "array",
            "items": {"type": "string"},
            "description": "3-5 bullet claims, each citing a supplied statistic.",
        },
        "anomalies": {
            "type": "array",
            "items": {"type": "string"},
            "description": "0-3 outliers, failure modes, or contradictions.",
        },
        "followups": {
            "type": "array",
            "items": {"type": "string"},
            "description": "2-3 concrete next analyses.",
        },
    },
    "required": ["headline", "interpretation", "evidence", "anomalies", "followups"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _entropy(counts: np.ndarray) -> float:
    p = counts / max(counts.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def summarise_selection(
    samples: list[dict],
    embeddings: np.ndarray,
    selection: list[int],
    rep_key: str = C.PRIMARY_REPRESENTATION,
) -> dict:
    """Compute everything the explainer is allowed to talk about."""
    n_total = len(samples)
    sel = sorted(set(int(i) for i in selection if 0 <= int(i) < n_total))
    if not sel:
        raise ValueError("empty selection")

    mask = np.zeros(n_total, dtype=bool)
    mask[sel] = True
    chosen = [samples[i] for i in sel]

    states = [s["state"] for s in chosen]
    tasks = [s["task"] for s in chosen]
    subjects = [s["subject"] for s in chosen]

    state_counts = {k: states.count(k) for k in sorted(set(states))}
    task_counts = {k: tasks.count(k) for k in sorted(set(tasks))}
    subject_counts = {k: subjects.count(k) for k in sorted(set(subjects))}

    dom_state, dom_state_n = max(state_counts.items(), key=lambda kv: kv[1])
    dom_task, dom_task_n = max(task_counts.items(), key=lambda kv: kv[1])

    subj_ent = _entropy(np.array(list(subject_counts.values()), dtype=float))
    subj_ent_max = float(np.log(len(C.subject_ids()))) if len(C.subject_ids()) > 1 else 1.0

    conf = np.array([s["decode"][rep_key]["conf"] for s in chosen])
    ent = np.array([s["decode"][rep_key].get("entropy", float("nan")) for s in chosen])
    if not np.isfinite(ent).all():  # uploaded corpora may carry confidence only
        ent = np.clip(1.0 - conf, 0.0, 1.0)
    correct = np.array([s["decode"][rep_key]["correct"] for s in chosen], dtype=float)
    transition = np.array([s.get("transition", 0.0) for s in chosen])

    # Which latent dimensions separate the selection from everything else.
    dims = dimension_attribution(embeddings, mask, top_k=6)

    # Nearest competing cluster: closest state centroid the selection is *not*.
    xn = embeddings / np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-9, None)
    centroid = xn[sel].mean(0)
    centroid /= max(np.linalg.norm(centroid), 1e-9)
    rivals = []
    for key in C.STATE_KEYS:
        if key == dom_state:  # a cluster is not its own rival
            continue
        rows = [i for i, s in enumerate(samples) if s["state"] == key and not mask[i]]
        if len(rows) < 5:
            continue
        c = xn[rows].mean(0)
        c /= max(np.linalg.norm(c), 1e-9)
        rivals.append({"state": key, "sim": round(float(centroid @ c), 4)})
    rivals.sort(key=lambda r: -r["sim"])

    # Spread: how tight is the selection relative to the corpus?
    radius = float(np.mean(1 - (xn[sel] @ centroid)))
    corpus_radius = float(np.mean(1 - (xn @ (xn.mean(0) / max(np.linalg.norm(xn.mean(0)), 1e-9)))))

    worst = sorted(chosen, key=lambda s: s["decode"][rep_key]["conf"])[:3]

    return {
        "representation": rep_key,
        "n_selected": len(sel),
        "n_total": n_total,
        "state_counts": state_counts,
        "task_counts": task_counts,
        "subject_counts": subject_counts,
        "n_subjects": len(subject_counts),
        "dominant_state": dom_state,
        "dominant_state_label": C.STATE_BY_KEY[dom_state].label,
        "state_purity": round(dom_state_n / len(sel), 4),
        "dominant_task": dom_task,
        "dominant_task_label": C.TASK_BY_KEY[dom_task].label,
        "task_purity": round(dom_task_n / len(sel), 4),
        "subject_entropy": round(float(subj_ent), 4),
        "subject_entropy_max": round(subj_ent_max, 4),
        "subject_entropy_ratio": round(float(subj_ent / subj_ent_max), 4),
        "mean_confidence": round(float(conf.mean()), 4),
        "min_confidence": round(float(conf.min()), 4),
        "mean_entropy": round(float(ent.mean()), 4),
        "accuracy": round(float(correct.mean()), 4),
        "mean_transition_weight": round(float(transition.mean()), 4),
        "top_dimensions": dims,
        "nearest_other_states": rivals[:3],
        "compactness": round(radius, 4),
        "corpus_compactness": round(corpus_radius, 4),
        "state_description": C.STATE_BY_KEY[dom_state].description,
        "task_description": C.TASK_BY_KEY[dom_task].description,
        "low_confidence_examples": [
            {
                "id": s["id"],
                "subject": s["subject"],
                "state": s["state"],
                "conf": s["decode"][rep_key]["conf"],
                "pred": s["decode"][rep_key]["pred"],
            }
            for s in worst
        ],
    }


# ---------------------------------------------------------------------------
# Deterministic explanation (no API key required)
# ---------------------------------------------------------------------------


def template_explanation(st: dict) -> dict:
    n = st["n_selected"]
    purity = st["state_purity"]
    ratio = st["subject_entropy_ratio"]
    subjects = sorted(st["subject_counts"], key=lambda k: -st["subject_counts"][k])
    dims = ", ".join(f"d{d['dim']} (d={d['d']:+.2f})" for d in st["top_dimensions"][:3])
    rival = st["nearest_other_states"][0] if st["nearest_other_states"] else None

    if purity >= 0.75:
        core = (
            f"This region is a coherent {st['dominant_state_label']} cluster: "
            f"{purity:.0%} of the {n} selected windows carry that label."
        )
    elif st["task_purity"] >= 0.75:
        core = (
            f"This region encodes {st['dominant_task_label']} at the task level "
            f"({st['task_purity']:.0%} of {n} windows) but does not resolve a single "
            f"brain state — {st['dominant_state_label']} is only {purity:.0%} of it."
        )
    else:
        core = (
            f"This is a mixed region rather than a cluster: {n} windows spanning "
            f"{len(st['state_counts'])} brain states with no majority label "
            f"({st['dominant_state_label']} leads at {purity:.0%})."
        )

    if ratio >= 0.75:
        invariance = (
            f"Subjects are spread near-uniformly across it ({st['n_subjects']} subjects, "
            f"entropy {st['subject_entropy']:.2f}/{st['subject_entropy_max']:.2f} = "
            f"{ratio:.0%} of maximum), which is the signature of subject-invariant "
            f"encoding — TRIBE v2 is grouping these windows by what the brain is doing, "
            f"not by whose brain it is."
        )
    elif ratio >= 0.45:
        invariance = (
            f"Subject coverage is partial ({st['n_subjects']} subjects at {ratio:.0%} of "
            f"maximum entropy); the cluster is shared but leans toward "
            f"{', '.join(subjects[:3])}."
        )
    else:
        invariance = (
            f"Subject coverage is narrow ({st['n_subjects']} subjects, {ratio:.0%} of "
            f"maximum entropy, dominated by {subjects[0]}). Treat this as a possibly "
            f"subject-specific pocket rather than a shared latent state."
        )

    physiology = st["state_description"].rstrip(".")
    physiology = physiology[0].lower() + physiology[1:]
    interpretation = (
        f"{core} {invariance} Neurophysiologically this is the signature of {physiology} — "
        f"consistent with the geometry, though the projection alone cannot establish the "
        f"generator."
    )

    evidence = [
        f"{n}/{st['n_total']} windows selected; label purity {purity:.0%} for "
        f"{st['dominant_state_label']}.",
        f"{st['n_subjects']} subjects present; subject entropy {ratio:.0%} of maximum.",
        f"Mean decoder confidence {st['mean_confidence']:.2f} with normalised entropy "
        f"{st['mean_entropy']:.2f}; prototype accuracy {st['accuracy']:.0%}.",
        f"Most discriminative latent dimensions: {dims}.",
        f"Selection is {st['compactness']:.3f} mean cosine distance from its own centroid "
        f"vs {st['corpus_compactness']:.3f} for the corpus as a whole.",
    ]
    if rival:
        evidence.append(
            f"Nearest competing state centroid is {C.STATE_BY_KEY[rival['state']].label} "
            f"at cosine {rival['sim']:.2f}."
        )

    anomalies = []
    if st["mean_confidence"] < 0.7:
        anomalies.append(
            f"Low mean confidence ({st['mean_confidence']:.2f}) — this region sits near a "
            f"decision boundary rather than inside a well-formed basin."
        )
    if st["mean_transition_weight"] > 0.25:
        anomalies.append(
            f"{st['mean_transition_weight']:.0%} average transition weight: much of this "
            f"selection is state-boundary windows, not steady-state activity."
        )
    if rival and rival["sim"] > 0.6:
        anomalies.append(
            f"Heavy overlap with {C.STATE_BY_KEY[rival['state']].label} "
            f"(cosine {rival['sim']:.2f}); the two manifolds are not linearly separable here."
        )
    for ex in st["low_confidence_examples"][:2]:
        if ex["conf"] >= 0.55:
            continue
        if ex["pred"] != ex["state"]:
            anomalies.append(
                f"{ex['id']} ({ex['subject']}) is labelled {C.STATE_BY_KEY[ex['state']].label} "
                f"but decoded as {C.STATE_BY_KEY[ex['pred']].label} at {ex['conf']:.2f}."
            )
        else:
            anomalies.append(
                f"{ex['id']} ({ex['subject']}) decodes to the right state but at only "
                f"{ex['conf']:.2f} — the posterior is nearly flat there."
            )

    followups = [
        f"Run the same selection through the pre-alignment representation to see how much "
        f"of this structure the subject-adversarial head is responsible for.",
        f"Open the Timeline for {subjects[0]} and check whether these windows are "
        f"temporally contiguous or scattered across the session.",
    ]
    if rival:
        followups.append(
            f"Inspect the attention maps for {C.STATE_BY_KEY[rival['state']].label} to see "
            f"whether the overlap is spatial or purely temporal."
        )

    return {
        "headline": f"{st['dominant_state_label']} · {purity:.0%} pure · "
        f"{st['n_subjects']} subjects",
        "interpretation": interpretation,
        "evidence": evidence,
        "anomalies": anomalies,
        "followups": followups,
        "source": "deterministic",
        "model": None,
    }


# ---------------------------------------------------------------------------
# LLM-backed explanation
# ---------------------------------------------------------------------------

OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-opus-5")


def _openai_explain(stats: dict) -> dict | None:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    try:
        from openai import OpenAI  # imported lazily: optional dependency
    except ImportError:
        return None
    try:
        client = OpenAI(api_key=key)
        completion = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(stats, indent=2)},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "latent_interpretation",
                    "strict": True,
                    "schema": EXPLANATION_SCHEMA,
                },
            },
        )
        payload = json.loads(completion.choices[0].message.content or "{}")
        payload["source"] = "openai"
        payload["model"] = OPENAI_MODEL
        return payload
    except Exception:  # noqa: BLE001 - never let the panel fail closed
        return None


def _anthropic_explain(stats: dict) -> dict | None:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic  # imported lazily: optional dependency
    except ImportError:
        return None
    try:
        client = anthropic.Anthropic(api_key=key)
        # max_tokens covers thinking + response on current models; the payload
        # itself is small, so 8k is generous headroom for a bounded JSON object.
        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=8000,
            system=SYSTEM_PROMPT,
            output_config={"format": {"type": "json_schema", "schema": EXPLANATION_SCHEMA}},
            messages=[{"role": "user", "content": json.dumps(stats, indent=2)}],
        )
        if response.stop_reason == "refusal":
            return None
        text = next((b.text for b in response.content if b.type == "text"), "{}")
        payload = json.loads(text)
        payload["source"] = "anthropic"
        payload["model"] = ANTHROPIC_MODEL
        return payload
    except Exception:  # noqa: BLE001
        return None


def explain(stats: dict, prefer: str | None = None) -> dict:
    """Interpretation for a latent selection.

    Tries OpenAI, then Anthropic, then the deterministic renderer. The renderer
    is always a valid answer, so the panel never fails closed.
    """
    order = [_openai_explain, _anthropic_explain]
    if prefer == "anthropic":
        order.reverse()
    elif prefer == "template":
        order = []
    for fn in order:
        out = fn(stats)
        if out:
            out.setdefault("anomalies", [])
            out.setdefault("followups", [])
            return out
    return template_explanation(stats)


def provider_status() -> dict:
    return {
        "openai": bool(os.environ.get("OPENAI_API_KEY")),
        "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "openai_model": OPENAI_MODEL,
        "anthropic_model": ANTHROPIC_MODEL,
    }
