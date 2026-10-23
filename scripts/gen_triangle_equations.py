#!/usr/bin/env python
"""Generate, validate, and store the triangle-rule system for one loop pair.

Usage: python scripts/gen_triangle_equations.py L [--no-validate] [--out DIR]
Writes data/equations/triangle_<L>_<L-1>.parquet.
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from bootstrap_rules.datasets import load_loop  # noqa: E402
from bootstrap_rules.rules.triangle import (  # noqa: E402
    triangle_equations,
    validate_triangle,
    write_triangle_equations,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("loop", type=int)
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--out", default=str(REPO / "data" / "equations"))
    ap.add_argument("--progress", type=int, default=10_000)
    args = ap.parse_args()

    L = args.loop
    t0 = time.time()
    dL, dLm1 = load_loop(L), load_loop(L - 1)
    print(f"loaded {len(dL)} + {len(dLm1)} f-graphs; generating ...", flush=True)
    eqs = triangle_equations(dL, dLm1, progress=args.progress)
    t1 = time.time()
    n_lhs_only = sum(1 for e in eqs if not e.rhs)
    n_rhs_only = sum(1 for e in eqs if not e.lhs)
    print(f"{L}->{L - 1}: {len(eqs)} triangle equations "
          f"(lhs-only {n_lhs_only}, rhs-only {n_rhs_only}) in {t1 - t0:.0f}s",
          flush=True)

    out = Path(args.out) / f"triangle_{L}_{L - 1}.parquet"
    write_triangle_equations(eqs, out)
    print(f"wrote {out}", flush=True)

    if not args.no_validate:
        n_ok, failures = validate_triangle(eqs, dL.coeffs, dLm1.coeffs)
        print(f"substitution: OK {n_ok}, FAIL {len(failures)}", flush=True)
        if failures:
            sys.exit(1)


if __name__ == "__main__":
    main()
