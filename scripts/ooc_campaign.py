#!/usr/bin/env python
"""Out-of-core generation campaign for one (rule, pair) — WS-D / M-E3.

Runs the map-reduce generation (single-node degenerate mode: local worker
processes, spills on a scratch dir) and then validates the substitution gate
by streaming the sharded store — shipped coefficients of both loops must
satisfy every equation exactly.

Usage:
  python scripts/ooc_campaign.py cusp 11 \
      --spill-dir $TMPDIR/spills --out-dir data/equations/cusp_11_10 \
      --engine nauty --processes 40
"""

import argparse
import platform
import resource
import sys
import time
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from bootstrap_rules.outofcore import (  # noqa: E402
    generate_pair,
    loop_coeffs,
    store_shards,
)


def validate_store_streaming(store_dir, rule, coeffs_L, coeffs_Lm1):
    """Substitution gate over a sharded store, one row group at a time.

    Store rows of one equation are consecutive (writer invariant), possibly
    split across shard boundaries; equation ids are globally unique and
    ascending, so accumulation across the boundary is safe.
    """
    import pyarrow.parquet as pq

    n_eq = 0
    failures = 0
    cur_eq = None
    acc = Fraction(0)

    def close_eq():
        nonlocal failures, n_eq
        if cur_eq is None:
            return
        n_eq += 1
        if acc != 0:
            failures += 1
            if failures <= 10:
                print(f"  FAIL equation {cur_eq}: residual {acc}", flush=True)

    for path in store_shards(store_dir):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1 << 16):
            for e, side, idx, num, den in zip(
                batch.column("equation").to_pylist(),
                batch.column("side").to_pylist(),
                batch.column("index").to_pylist(),
                batch.column("num").to_pylist(),
                batch.column("den").to_pylist(),
            ):
                if e != cur_eq:
                    close_eq()
                    cur_eq, acc = e, Fraction(0)
                c = Fraction(num, den)
                if side == "lhs":
                    if coeffs_L[idx]:
                        acc += c * coeffs_L[idx]
                else:
                    if coeffs_Lm1[idx]:
                        acc -= c * coeffs_Lm1[idx]
    close_eq()
    return n_eq, failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rule", choices=["cusp", "triangle"])
    ap.add_argument("loop", type=int, help="upper loop L of the pair")
    ap.add_argument("--spill-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--engine", default="nauty", choices=["pure", "nauty"])
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--target-fgraphs", type=int, default=50_000)
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args()

    L = args.loop
    print(f"host {platform.node()}: {args.rule} {L}->{L - 1}, "
          f"engine={args.engine}, processes={args.processes}", flush=True)
    t0 = time.time()
    stats = generate_pair(args.rule, L, args.spill_dir, args.out_dir,
                          processes=args.processes,
                          target_fgraphs=args.target_fgraphs,
                          engine=args.engine)
    t_gen = time.time() - t0
    print(f"generation: {stats} in {t_gen:.0f}s", flush=True)

    if not args.no_validate:
        t1 = time.time()
        coeffs_L = loop_coeffs(L)
        coeffs_Lm1 = loop_coeffs(L - 1)
        # triangle stores already carry the factor 2 in the rhs coefficients
        n_eq, failures = validate_store_streaming(
            args.out_dir, args.rule, coeffs_L, coeffs_Lm1)
        print(f"substitution: OK {n_eq - failures}, FAIL {failures} "
              f"({time.time() - t1:.0f}s)", flush=True)
        if failures:
            sys.exit(1)

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    print(f"peak RSS: driver {rss:.1f} GB, max worker {child_rss:.1f} GB; "
          f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
