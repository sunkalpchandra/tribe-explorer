#!/usr/bin/env python
"""Generate the TRIBE Explorer demo corpus.

    python scripts/generate_dataset.py                  # defaults: 1000 windows
    python scripts/generate_dataset.py --subjects 40 --windows 60 --seed 7

Writes:
    backend/data/tribe_demo.json          artifact consumed by the API
    backend/data/tribe_embeddings.npz     raw 768-d embeddings + prototypes
    frontend/public/data/tribe_demo.json  static copy for the standalone frontend
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.tribe import config as C  # noqa: E402
from app.tribe.artifact import write_artifact  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Generate the TRIBE v2 demo corpus.")
    p.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    p.add_argument("--subjects", type=int, default=C.N_SUBJECTS)
    p.add_argument("--windows", type=int, default=C.WINDOWS_PER_SESSION,
                   help="analysis windows per subject session")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "tribe_demo.json")
    p.add_argument("--npz", type=Path, default=ROOT / "data" / "tribe_embeddings.npz")
    p.add_argument("--no-frontend-copy", action="store_true")
    args = p.parse_args()

    extra = []
    if not args.no_frontend_copy:
        extra.append(ROOT.parent / "frontend" / "public" / "data" / "tribe_demo.json")

    write_artifact(
        out_json=args.out,
        out_npz=args.npz,
        extra_json=extra,
        seed=args.seed,
        n_subjects=args.subjects,
        windows_per_session=args.windows,
    )


if __name__ == "__main__":
    main()
