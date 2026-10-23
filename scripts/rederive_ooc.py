#!/usr/bin/env python
"""Re-derive a loop's coefficients from sharded out-of-core stores — M-E4.

Anchored mode: lower-loop coefficients fixed; the cascade (WS-E layer 1,
calibrated at M-E0) plus the exact Fraction eliminator on any residual
solves for loop L. Joint mode: both loops unknown up to one reference
anchor; every rule equation is homogeneous, so full determination means the
homogeneous system has rank deficit exactly 1 (as in Phase 4).

Certification (§6.4): explicit free-variable accounting, conflict count
(must be 0), and an exact diff against the shipped coefficients of every
determined variable. The substitution gate runs separately in
scripts/ooc_campaign.py at generation time.

Usage:
  python scripts/rederive_ooc.py 11 \
      --cusp data/equations/cusp_11_10 --triangle data/equations/triangle_11_10 \
      --mode both
"""

import argparse
import resource
import sys
import time
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from bootstrap_rules.cascade_solver import (  # noqa: E402
    append_anchor,
    cascade,
    load_store_arrays,
    solve_residual,
)
from bootstrap_rules.outofcore import loop_coeffs  # noqa: E402


def report(label, assignments, conflicts, res, shipped, n_vars_total):
    det = len(assignments)
    free = n_vars_total - det
    mism = [(v, val) for v, val in assignments.items() if val != shipped[v]]
    extra = ""
    if res is not None:
        extra = (f"; residual eliminator: {len(res.assignments)} assigned, "
                 f"{len(res.free_vars)} free, "
                 f"{len(res.inconsistent)} inconsistent")
    print(f"[{label}] determined {det}/{n_vars_total}, free {free}, "
          f"conflicts {len(conflicts)}, mismatches-vs-shipped {len(mism)}"
          f"{extra}", flush=True)
    for v, val in mism[:10]:
        print(f"  MISMATCH var {v}: derived {val}, shipped {shipped[v]}")
    # An inconsistent residual system voids the certificate even when every
    # variable got a value (solve_sparse's assignments are then meaningless).
    return (free == 0 and not conflicts and not mism
            and (res is None or res.consistent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("loop", type=int)
    ap.add_argument("--cusp", help="sharded cusp store dir")
    ap.add_argument("--triangle", help="sharded triangle store dir")
    ap.add_argument("--mode", choices=["anchored", "joint", "both"],
                    default="both")
    args = ap.parse_args()
    L = args.loop
    stores = []
    if args.cusp:
        stores.append(("cusp", args.cusp))
    if args.triangle:
        stores.append(("triangle", args.triangle))
    if not stores:
        ap.error("at least one of --cusp/--triangle required")

    print(f"loading shipped coefficients for loops {L} and {L - 1}", flush=True)
    coeffs_L = loop_coeffs(L)
    coeffs_Lm1 = loop_coeffs(L - 1)
    n_vars = len(coeffs_L)
    ok = True

    if args.mode in ("anchored", "both"):
        t0 = time.time()
        sys_a = load_store_arrays(stores, coeffs_Lm1, n_vars, joint=False)
        print(f"anchored system: {sys_a.n_equations()} equations, "
              f"{len(sys_a.terms_var)} terms (load {time.time() - t0:.0f}s)",
              flush=True)
        t0 = time.time()
        assignments, conflicts, residual = cascade(sys_a)
        print(f"cascade: {len(assignments)} assigned, "
              f"{len(residual)} residual equations ({time.time() - t0:.0f}s)",
              flush=True)
        res = None
        if residual:
            assignments, res = solve_residual(sys_a, assignments, residual,
                                              progress=1_000_000)
        ok &= report("anchored", assignments, conflicts, res, coeffs_L, n_vars)
        del sys_a, assignments

    if args.mode in ("joint", "both"):
        t0 = time.time()
        sys_j = load_store_arrays(stores, coeffs_Lm1, n_vars, joint=True)
        j_ref = next(j for j, c in enumerate(coeffs_Lm1) if c != 0)
        append_anchor(sys_j, n_vars + j_ref, coeffs_Lm1[j_ref])
        print(f"joint system: {sys_j.n_equations()} equations, "
              f"{len(sys_j.terms_var)} terms, anchor M[{j_ref}] "
              f"(load {time.time() - t0:.0f}s)", flush=True)
        t0 = time.time()
        assignments, conflicts, residual = cascade(sys_j)
        print(f"cascade: {len(assignments)} assigned, "
              f"{len(residual)} residual equations ({time.time() - t0:.0f}s)",
              flush=True)
        res = None
        if residual:
            assignments, res = solve_residual(sys_j, assignments, residual,
                                              progress=1_000_000)
        shipped = list(coeffs_L) + list(coeffs_Lm1)
        okj = report("joint", assignments, conflicts, res, shipped,
                     n_vars + len(coeffs_Lm1))
        if okj:
            print("[joint] homogeneous rank deficit is exactly 1", flush=True)
        ok &= okj

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"peak RSS {rss:.1f} GB", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
