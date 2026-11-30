"""CLI runner for Stage 1 V3 causal data audit, extraction, and sealing.

Usage:
    python scripts/build_v3_causal_dataset.py
    python scripts/build_v3_causal_dataset.py --mimic-root D:\\path\\to\\mimic-iv-3.1
    python scripts/build_v3_causal_dataset.py --reuse-raw-cache
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from domain.etl.v3_causal_pipeline import (
    DEFAULT_V3_DIR,
    V3_HOURS,
    run_full_v3_pipeline,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build V3 strictly causal ICU dataset and storetime audit.")
    ap.add_argument("--mimic-root", default=None, help="Path to MIMIC-IV 3.1 root containing hosp/ and icu/")
    ap.add_argument("--out-dir", default=str(DEFAULT_V3_DIR), help="Output directory (default: artifacts/v3)")
    ap.add_argument("--hours", default=",".join(str(h) for h in V3_HOURS), help="Comma-separated prediction hours")
    ap.add_argument("--no-sensitivity", action="store_true", help="Skip COALESCE(storetime, charttime) sensitivity build")
    ap.add_argument("--reuse-raw-cache", action="store_true", help="Reuse existing artifacts/v3/raw_cache/*.parquet")
    ap.add_argument("--sequential", action="store_true", help="Run labevents and chartevents sequentially")
    args = ap.parse_args()

    hours = tuple(int(x.strip()) for x in args.hours.split(",") if x.strip())
    summary = run_full_v3_pipeline(
        mimic_root=Path(args.mimic_root) if args.mimic_root else None,
        out_dir=Path(args.out_dir),
        hours=hours,
        build_sensitivity=not args.no_sensitivity,
        reuse_raw_cache=bool(args.reuse_raw_cache),
        parallel_stream=not args.sequential,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
