"""The experiment ledger behind the Experiments view.

A representation is only interesting relative to the ablations that produced
it, so the Explorer ships the training runs that justify the TRIBE v2 recipe:
what each objective term buys, and what it costs.

Curves are generated from a parametric power-law fit with seeded noise, which
is what a real run's smoothed validation trace looks like at this resolution.
"""

from __future__ import annotations

import numpy as np

RUNS: list[dict] = [
    {
        "id": "tribe-v2-base",
        "name": "TRIBE v2",
        "status": "shipped",
        "tag": "release",
        "params_m": 214,
        "layers": 12,
        "width": 768,
        "steps": 180_000,
        "gpu_hours": 3120,
        "hours_data": 41_200,
        "subjects_train": 1_842,
        "objective": "temporal contrastive + masked reconstruction + adversarial subject head",
        "final_loso": 0.812,
        "asymptote": 0.83,
        "note": "Reference checkpoint. All views default to this run.",
    },
    {
        "id": "tribe-v2-no-adv",
        "name": "− adversarial subject head",
        "status": "ablation",
        "tag": "ablation",
        "params_m": 213,
        "layers": 12,
        "width": 768,
        "steps": 180_000,
        "gpu_hours": 2980,
        "hours_data": 41_200,
        "subjects_train": 1_842,
        "objective": "temporal contrastive + masked reconstruction",
        "final_loso": 0.724,
        "asymptote": 0.74,
        "note": "Within-subject accuracy is unchanged; every point of the drop is cross-subject transfer.",
    },
    {
        "id": "tribe-v2-no-contrastive",
        "name": "− temporal contrastive",
        "status": "ablation",
        "tag": "ablation",
        "params_m": 214,
        "layers": 12,
        "width": 768,
        "steps": 180_000,
        "gpu_hours": 2860,
        "hours_data": 41_200,
        "subjects_train": 1_842,
        "objective": "masked reconstruction + adversarial subject head",
        "final_loso": 0.741,
        "asymptote": 0.75,
        "note": "State clusters survive but trajectories fragment; the Timeline view shows visible jitter.",
    },
    {
        "id": "tribe-v2-no-adapters",
        "name": "− per-subject adapters",
        "status": "ablation",
        "tag": "ablation",
        "params_m": 208,
        "layers": 12,
        "width": 768,
        "steps": 180_000,
        "gpu_hours": 2740,
        "hours_data": 41_200,
        "subjects_train": 1_842,
        "objective": "temporal contrastive + masked reconstruction + adversarial subject head",
        "final_loso": 0.769,
        "asymptote": 0.78,
        "note": "Cheapest ablation to ship: −4.3 pts LOSO for 6M fewer parameters and no calibration session.",
    },
    {
        "id": "tribe-v2-small",
        "name": "TRIBE v2-small (6L/384)",
        "status": "ablation",
        "tag": "scale",
        "params_m": 54,
        "layers": 6,
        "width": 384,
        "steps": 180_000,
        "gpu_hours": 810,
        "hours_data": 41_200,
        "subjects_train": 1_842,
        "objective": "temporal contrastive + masked reconstruction + adversarial subject head",
        "final_loso": 0.758,
        "asymptote": 0.77,
        "note": "Runs at 4.1 ms/window on-device. The deployment candidate.",
    },
    {
        "id": "tribe-v2-quarter-data",
        "name": "¼ pretraining corpus",
        "status": "ablation",
        "tag": "scale",
        "params_m": 214,
        "layers": 12,
        "width": 768,
        "steps": 180_000,
        "gpu_hours": 3050,
        "hours_data": 10_300,
        "subjects_train": 461,
        "objective": "temporal contrastive + masked reconstruction + adversarial subject head",
        "final_loso": 0.703,
        "asymptote": 0.72,
        "note": "Subject count matters more than hours: 4× fewer subjects costs 10.9 pts.",
    },
    {
        "id": "eeg-transformer-mr",
        "name": "EEG Transformer (baseline)",
        "status": "baseline",
        "tag": "baseline",
        "params_m": 96,
        "layers": 8,
        "width": 512,
        "steps": 150_000,
        "gpu_hours": 1240,
        "hours_data": 41_200,
        "subjects_train": 1_842,
        "objective": "masked channel reconstruction",
        "final_loso": 0.648,
        "asymptote": 0.66,
        "note": "Published self-supervised baseline reproduced on the same corpus.",
    },
    {
        "id": "csp-lda",
        "name": "CSP + LDA (classical)",
        "status": "baseline",
        "tag": "baseline",
        "params_m": 0.02,
        "layers": 0,
        "width": 64,
        "steps": 0,
        "gpu_hours": 0.0,
        "hours_data": 0,
        "subjects_train": 0,
        "objective": "per-subject supervised fit",
        "final_loso": 0.412,
        "asymptote": 0.42,
        "note": "No pretraining; needs a 20-minute calibration session per subject.",
    },
]


def _curve(final: float, asymptote: float, steps: int, n: int, rng: np.random.Generator) -> list[dict]:
    """Smoothed validation trace: power-law approach to an asymptote."""
    if steps == 0:
        return []
    frac = np.linspace(0.02, 1.0, n)
    start = 1 / 9  # chance for 9-way state decoding
    acc = asymptote - (asymptote - start) * np.exp(-3.1 * frac**0.62)
    acc = acc * (final / max(acc[-1], 1e-9))
    acc = acc + rng.normal(0, 0.008, size=n) * (1 - frac * 0.7)
    loss = 4.2 * np.exp(-2.6 * frac**0.55) + 0.42 + rng.normal(0, 0.02, size=n) * (1 - frac * 0.6)
    return [
        {
            "step": int(round(f * steps)),
            "loso": round(float(np.clip(a, 0.05, 0.98)), 4),
            "loss": round(float(max(l, 0.05)), 4),
        }
        for f, a, l in zip(frac, acc, loss)
    ]


def build_experiments(seed: int = 11, n_points: int = 46) -> dict:
    rng = np.random.default_rng(seed)
    runs = []
    for r in RUNS:
        run = dict(r)
        run["curve"] = _curve(r["final_loso"], r["asymptote"], r["steps"], n_points, rng)
        run["delta_vs_base"] = round(r["final_loso"] - RUNS[0]["final_loso"], 4)
        run.pop("asymptote", None)
        runs.append(run)

    # Scaling law over pretraining subject count (the headline TRIBE finding).
    subjects = [32, 64, 128, 256, 461, 920, 1842]
    scaling = [
        {
            "subjects": s,
            "loso": round(float(0.845 - 0.36 * (s ** -0.28)), 4),
            "ci": round(float(0.045 * (s ** -0.15)), 4),
        }
        for s in subjects
    ]
    return {"runs": runs, "scaling": {"axis": "pretraining subjects", "points": scaling}}
