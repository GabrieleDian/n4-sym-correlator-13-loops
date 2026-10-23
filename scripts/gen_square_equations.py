#!/usr/bin/env python
"""Generate, validate, and store the direct square (rung) rule system for one
loop pair L -> L-1 (rung-equivalence M-R0: the first direct 11->10 square run
closes the Phase-2 gap and anchors the L = 11 timing).

Usage:
  python scripts/gen_square_equations.py L [--engine nauty] [--processes N]
      [--out DIR] [--summary PATH]

Two paths, one store schema (the standard equation-store columns
equation/image_digest/side/index/num/den; no rhs row = forced zero):
- L <= 9 (default): in-RAM via datasets.load_loop + rules.square
  .square_equations, single file data/equations/square_<L>_<L-1>.parquet
  (equations.read_equations-compatible), substitution-validated.
- L >= 10 (or --stream): streaming shard-parallel (never load_loop(L)) via
  rung_classes.gen_square_pair; sharded store directory
  data/equations/square_<L>_<L-1>/shard_*.parquet (the cusp_11_10/
  convention), substitution validated inline. image_digest values are
  engine-scoped to the run (stamped in the summary), as in the OOC stores.

Every genuine-f-graph image missing from the lower dataset (K-0) is a hard
failure, mirroring the square.py:158 assertion. Exit 1 on any violation.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from bootstrap_rules.rung_classes import gen_square_pair  # noqa: E402
from bootstrap_rules.symmetry import set_engine  # noqa: E402


def run_inram(L, args, out_path):
    from bootstrap_rules.datasets import cert_index, load_loop
    from bootstrap_rules.equations import write_equations
    from bootstrap_rules.rules.cusp import validate_substitution
    from bootstrap_rules.rules.square import square_equations, square_faces

    t0 = time.time()
    dL, dLm1 = load_loop(L), load_loop(L - 1)
    idx = cert_index(dLm1)
    t_prep = time.time() - t0
    t1 = time.time()
    eqs = square_equations(dL, idx)
    t_pass = time.time() - t1
    _, failures = validate_substitution(eqs, dL.coeffs, dLm1.coeffs)
    write_equations(eqs, L, out_path)
    fixed = {next(iter(e.lhs)) for e in eqs}
    zeroed = {next(iter(e.lhs)) for e in eqs if e.rhs is None}
    return {
        "pair": f"{L}->{L - 1}",
        "path": "in-RAM",
        "fgraphs": len(dL),
        "one_loop_squares": sum(len(square_faces(fg)) for fg in dL.fgraphs),
        "square_equalities": len(eqs),
        "zero_equalities": sum(1 for e in eqs if e.rhs is None),
        "coefficients_fixed": len(fixed),
        "coefficients_unfixed": len(dL) - len(fixed),
        "forced_zero": len(zeroed),
        "substitution_failures": [
            {"index": next(iter(e.lhs)), "rhs": e.rhs, "residual": str(r)}
            for e, r in failures],
        "k0_violations": [],  # square_equations raises on K-0 instead
        "prep_s": round(t_prep, 2),
        "pass_wall_s": round(t_pass, 2),
        "pass_core_s": round(t_pass, 2),
        "ms_per_graph_core": round(1000 * t_pass / len(dL), 3),
        "processes": 1,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("loop", type=int, help="upper loop L of the pair L -> L-1")
    ap.add_argument("--engine", default="nauty", choices=["pure", "nauty"])
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--stream", action="store_true",
                    help="force the streaming path below L = 10")
    ap.add_argument("--out", default=str(REPO / "data" / "equations"))
    ap.add_argument("--summary", default=None,
                    help="summary JSON path (default: rung_equivalence "
                         "evidence dir)")
    ap.add_argument("--target-fgraphs", type=int, default=25_000)
    args = ap.parse_args()

    L = args.loop
    set_engine(args.engine)

    if L >= 10 or args.stream:
        out_path = Path(args.out) / f"square_{L}_{L - 1}"
        summary = gen_square_pair(
            L, out_path, processes=args.processes, engine=args.engine,
            target_fgraphs=args.target_fgraphs, progress=True)
    else:
        out_path = Path(args.out) / f"square_{L}_{L - 1}.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        summary = run_inram(L, args, out_path)

    summary["engine"] = args.engine
    summary["commit"] = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
        text=True).stdout.strip()
    summary["host"] = platform.node()
    summary["store"] = str(out_path)

    spath = Path(args.summary) if args.summary else (
        REPO / "scientific_log" / "rung_equivalence" / "evidence"
        / f"square_{L}_{L - 1}_run.json")
    spath.parent.mkdir(parents=True, exist_ok=True)
    spath.write_text(json.dumps(summary, indent=1))

    n_fail = len(summary["substitution_failures"])
    n_k0 = len(summary["k0_violations"])
    print(f"{summary['pair']}: {summary['square_equalities']} equalities "
          f"({summary['zero_equalities']} forced-zero) over "
          f"{summary['fgraphs']} f-graphs | fixed "
          f"{summary['coefficients_fixed']}, unfixed "
          f"{summary['coefficients_unfixed']}, forced-zero graphs "
          f"{summary['forced_zero']} | substitution FAIL {n_fail}, "
          f"K-0 {n_k0} | {summary['ms_per_graph_core']} ms/graph-core, "
          f"{summary['pass_wall_s']}s wall", flush=True)
    print(f"wrote {out_path} and {spath}", flush=True)
    if n_fail or n_k0:
        for f in summary["substitution_failures"][:10]:
            print(f"  FAIL {f}")
        for v in summary["k0_violations"][:10]:
            print(f"  K-0 {v}")
        sys.exit(1)


if __name__ == "__main__":
    main()
