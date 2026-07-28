#!/usr/bin/env python3
"""Build the MIMIC-IV CV-ICU MCRD 24h-landmark dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from medfactorgen.cvicu.mimic_pipeline import MimicCvicuConfig, run_mimic_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=ROOT / "datasets" / "raw" / "mimic-iv-3.1",
        help="Path to raw MIMIC-IV v3.1 directory with hosp/ and icu/ subfolders.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "datasets" / "derived" / "cvicu_mcrd" / "v1_strict_a" / "mimic",
    )
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=20260518)
    parser.add_argument("--max-stays", type=int, default=None, help="Optional first-N CV-ICU stays for smoke runs.")
    parser.add_argument("--skip-chartevents", action="store_true", help="Skip heavy first-24h chartevents extraction.")
    parser.add_argument("--cohort-only", action="store_true", help="Build only cohort/count outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = MimicCvicuConfig(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        chunksize=args.chunksize,
        seed=args.seed,
        max_stays=args.max_stays,
        skip_chartevents=args.skip_chartevents,
        cohort_only=args.cohort_only,
    )
    run_mimic_pipeline(config)


if __name__ == "__main__":
    main()

