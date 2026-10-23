#!/usr/bin/env python
"""Generate, validate, and store the cusp-rule system for one loop pair.

Usage: python scripts/gen_cusp_equations.py L [--no-validate] [--out DIR]

Writes data/equations/cusp_<L>_<L-1>.parquet and prints generation stats +
the substitution-validation verdict (every equation must be exactly satisfied
by the shipped coefficients of both loops).
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from bootstrap_rules.datasets import load_loop  # noqa: E402
from bootstrap_rules.equations import write_equations  # noqa: E402
from bootstrap_rules.rules.cusp import cusp_equations, validate_substitution  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("loop", type=int, help="upper loop L of the pair L -> L-1")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--out", default=str(REPO / "data" / "equations"))
    ap.add_argument("--progress", type=int, default=10_000)
    args = ap.parse_args()

    L = args.loop
    t0 = time.time()
    print(f"loading loops {L} and {L - 1} ...", flush=True)
    dL, dLm1 = load_loop(L), load_loop(L - 1)
    t1 = time.time()
    print(f"loaded {len(dL)} + {len(dLm1)} f-graphs in {t1 - t0:.0f}s; generating ...",
          flush=True)
    eqs = cusp_equations(dL, dLm1, progress=args.progress)
    t2 = time.time()
    n_zero = sum(1 for e in eqs if e.rhs is None)
    n_empty = sum(1 for e in eqs if not e.lhs)
    print(f"{L}->{L - 1}: {len(eqs)} equations ({n_zero} rhs=0, {n_empty} empty-lhs) "
          f"in {t2 - t1:.0f}s", flush=True)

    out = Path(args.out) / f"cusp_{L}_{L - 1}.parquet"
    write_equations(eqs, L, out)
    print(f"wrote {out}", flush=True)

    if not args.no_validate:
        n_ok, failures = validate_substitution(eqs, dL.coeffs, dLm1.coeffs)
        print(f"substitution: OK {n_ok}, FAIL {len(failures)}", flush=True)
        for eq, r in failures[:10]:
            print(f"  FAIL image={eq.key.hex()} rhs={eq.rhs} residual={r}")
        if failures:
            sys.exit(1)


if __name__ == "__main__":
    main()
