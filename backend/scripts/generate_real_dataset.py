#!/usr/bin/env python
"""Build a TRIBE Explorer artifact from real EEG recordings.

    python scripts/generate_real_dataset.py --list
    python scripts/generate_real_dataset.py                       # PhysioNet, 20 subjects
    python scripts/generate_real_dataset.py --subjects 40
    python scripts/generate_real_dataset.py --dataset moabb:bnci2014_001
    python scripts/generate_real_dataset.py --quick               # skip the sweep

The first run downloads the corpus (MNE and MOABB both cache under ~/mne_data),
which for twenty PhysioNet subjects is roughly 200 MB and a few minutes. Every
run after that is compute-bound rather than network-bound.

Writes:
    backend/data/tribe_real.json              artifact consumed by the API
    backend/data/tribe_real_embeddings.npz    representations for live search
    frontend/public/data/tribe_real.json      static copy for the frontend
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

# scipy 1.18 rejects an option scikit-learn 1.6 still passes to lbfgs. It is
# harmless, and this script fits a few hundred probes — left alone it buries
# the progress output entirely.
warnings.filterwarnings("ignore", message="Unknown solver options", category=Warning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.tribe import sources  # noqa: E402
from app.tribe.real import write_real_artifact  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(
        description="Build the Explorer artifact from a real EEG dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--dataset", default=sources.PHYSIONET_KEY, help="dataset key")
    p.add_argument("--list", action="store_true", help="list available datasets and exit")
    p.add_argument("--subjects", type=int, default=20, help="how many subjects to load")
    p.add_argument(
        "--windows-per-state",
        type=int,
        default=14,
        help="cap on windows per state per subject; the main size/time knob",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-dim", type=int, default=256, help="PCA ceiling on the features")
    p.add_argument(
        "--quick",
        action="store_true",
        help="skip the configuration sweep and the region ablation",
    )
    p.add_argument("--no-sweep", action="store_true", help="skip the configuration sweep")
    p.add_argument("--no-ablation", action="store_true", help="skip the region ablation")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "tribe_real.json")
    p.add_argument("--npz", type=Path, default=ROOT / "data" / "tribe_real_embeddings.npz")
    p.add_argument("--no-frontend-copy", action="store_true")
    args = p.parse_args()

    if args.list:
        print(f"{'key':<28} {'subjects':>8} {'chan':>5}  name")
        for d in sources.available():
            print(f"{d['key']:<28} {d['subjects']:>8} {d['channels']:>5}  {d['name']}")
        return

    t0 = time.time()
    print(f"loading {args.dataset} ({args.subjects} subjects) ...", flush=True)
    load_kwargs: dict = {
        "n_subjects": args.subjects,
        "max_windows_per_state": args.windows_per_state,
    }
    if args.dataset.startswith("moabb:"):
        load_kwargs["seed"] = args.seed
    bundle = sources.load(args.dataset, **load_kwargs)
    print(
        f"loaded {bundle.n_windows} windows from {len(bundle.subject_ids)} subjects "
        f"in {time.time() - t0:.0f}s",
        flush=True,
    )

    extra = []
    if not args.no_frontend_copy:
        extra.append(ROOT.parent / "frontend" / "public" / "data" / args.out.name)

    write_real_artifact(
        bundle,
        out_json=args.out,
        out_npz=args.npz,
        extra_json=extra,
        seed=args.seed,
        max_dim=args.max_dim,
        with_sweep=not (args.quick or args.no_sweep),
        with_ablation=not (args.quick or args.no_ablation),
    )
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
