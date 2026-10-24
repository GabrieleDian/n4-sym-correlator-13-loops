#!/usr/bin/env python
"""Phase 4 flagship: re-derive loop-L coefficients from loop L-1.

Runs mode (a) anchored (cusp only, then cusp + triangle) and mode (b) joint
(cusp + triangle), printing a runbook-style report per loop.

Usage: python scripts/run_rederivation.py L [L ...] [--md OUT.md]
Requires the equation stores data/equations/{cusp,triangle}_<L>_<L-1>.parquet.
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from bootstrap_rules.datasets import load_loop  # noqa: E402
from bootstrap_rules.experiments import rederive_anchored, rederive_joint  # noqa: E402


def fmt(rep):
    lines = [
        f"  equations:    {rep['equations']}",
        f"  unknowns:     {rep['unknowns']}",
        f"  determined:   {rep['determined']}",
        f"  undetermined: {rep['undetermined']}"
        + (f"  {rep['undetermined_vars']}" if rep["undetermined_vars"] else ""),
        f"  mismatches:   {rep['mismatches']}",
        f"  inconsistent: {rep['inconsistent']}",
    ]
    if rep["mode"] == "joint":
        lines.append(f"  rank deficit exactly 1: {rep['rank_deficit_is_one']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("loops", type=int, nargs="+")
    ap.add_argument("--md", default=None, help="append markdown report to this file")
    args = ap.parse_args()

    report, bad = [], []
    for L in args.loops:
        data = {L: load_loop(L), L - 1: load_loop(L - 1)}
        for label, fn, kw in (
            ("anchored, cusp only", rederive_anchored, {}),
            ("anchored, cusp + triangle", rederive_anchored, {"use_triangle": True}),
            ("joint, cusp + triangle", rederive_joint, {"use_triangle": True}),
        ):
            t0 = time.time()
            rep = fn(L, data=data, **kw)
            dt = time.time() - t0
            block = f"### L = {L} -> {L - 1}: {label} ({dt:.1f}s)\n\n```\n{fmt(rep)}\n```\n"
            print(block, flush=True)
            report.append(block)
            if rep["mismatches"] or rep["inconsistent"] or (rep["mode"] == "joint" and not rep["rank_deficit_is_one"]):
                bad.append(f"L = {L}, {label}")

    if args.md:
        out = Path(args.md)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a") as fh:
            fh.write("\n".join(report))
        print(f"appended report to {out}")
    if bad:
        print(f"FAIL: a mismatch with the published coefficients, an inconsistency or a rank deficit other than 1: "
              f"{'; '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
