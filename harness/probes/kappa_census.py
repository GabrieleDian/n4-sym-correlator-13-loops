"""gpu_feasibility G-0: census of vertex-3-connectivity of the denominator (solid) graph, per dataset row.

The solid graph is the Dial graph (the dataset ships fully cancelled f-graphs, so no numerator removes a solid edge
and kappa is a property of the row). The test is a batched BITSET one, the shape a GPU kernel would take: for every
vertex pair {i, j}, G - {i, j} must be connected (n >= 5), decided by a frontier BFS on per-vertex neighbour masks,
vectorized over a batch of rows with numpy. Cross-checked against the production predicate
embedding_cusp.image_is_3_connected on a sample plus every non-3-connected row found (--check).

    python kappa_census.py <L> [<L> ...] [--procs=6] [--check=20000]
Prints, per loop: rows, f-graphs, and the 2x2 table (kappa >= 3 or not) x (any nonzero coefficient or not), and the
number of nonzero COEFFICIENTS on non-3-connected rows (the conjecture kappa < 3 => c = 0 predicts 0).
"""
import os
import random
import sys
from itertools import combinations
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "f_graphs")


def masks(dials):
    n = dials[0].count(",") + 1
    a = np.zeros((len(dials), n), dtype=np.uint32)
    for r, d in enumerate(dials):
        for v, field in enumerate(d.split(",")):
            m = 0
            for ch in field:
                m |= 1 << (ord(ch) - 97)
            a[r, v] = m
    return a


def three_connected(a):
    """Bool array: the solid graph of each row is vertex-3-connected (n >= 5 assumed)."""
    B, n = a.shape
    full = np.uint32((1 << n) - 1)
    ok = np.ones(B, dtype=bool)
    for i, j in combinations(range(n), 2):
        alive = np.uint32(full & ~np.uint32((1 << i) | (1 << j)))
        start = 0 if 0 not in (i, j) else (1 if 1 not in (i, j) else 2)
        reach = np.full(B, np.uint32(1 << start), dtype=np.uint32)
        while True:
            new = reach.copy()
            for v in range(n):
                if v == i or v == j:
                    continue
                hit = ((reach >> np.uint32(v)) & np.uint32(1)).astype(bool)
                new[hit] |= a[hit, v]
            new &= alive
            if np.array_equal(new, reach):
                break
            reach = new
        ok &= reach == alive
    return ok


def work(args):
    L, start, dials, coeffs = args
    k3 = three_connected(masks(dials))
    nzrow = np.array([set(c) != {"0"} for c in coeffs])
    nzcoef_bad = sum(len(c) - c.count("0") for c, k in zip(coeffs, k3) if not k)
    nfg = sum(len(c) for c in coeffs)
    bad_rows = [start + r for r in np.flatnonzero(~k3)]
    bad_nz_rows = [start + r for r in np.flatnonzero(~k3 & nzrow)]
    return (len(dials), nfg, int((k3 & nzrow).sum()), int((k3 & ~nzrow).sum()), int((~k3 & nzrow).sum()),
            int((~k3 & ~nzrow).sum()), nzcoef_bad, sum(len(c) for c, k in zip(coeffs, k3) if not k), bad_rows,
            bad_nz_rows)


def batches(L, size=250_000):
    pf = pq.ParquetFile(f"{DATA}/f_graph_{L}.parquet")
    start = 0
    for b in pf.iter_batches(columns=["Dial", "Coefficients"], batch_size=size):
        d, c = b.column(0).to_pylist(), b.column(1).to_pylist()
        yield L, start, d, c
        start += len(d)


def check(L, bad_rows, k):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
    from bootstrap_rules.embedding_cusp import image_is_3_connected
    from bootstrap_rules.graph import fgraph_from_row
    t = pq.read_table(f"{DATA}/f_graph_{L}.parquet", columns=["Dial", "Numerators"])
    N = t.num_rows
    rng = random.Random(L)
    rows = sorted(set(bad_rows) | set(rng.sample(range(N), min(k, N))))
    dials = [t.column(0)[r].as_py() for r in rows]
    nums = [t.column(1)[r].as_py().split(";")[0] for r in rows]
    mine = three_connected(masks(dials))
    ref = np.array([image_is_3_connected(fgraph_from_row(d, x)) for d, x in zip(dials, nums)])
    return len(rows), int((mine != ref).sum()), int((~ref).sum())


def main():
    Ls = [int(x) for x in sys.argv[1:] if not x.startswith("--")]
    opt = dict(x[2:].split("=") for x in sys.argv[1:] if x.startswith("--"))
    procs, k = int(opt.get("procs", 6)), int(opt.get("check", 20000))
    for L in Ls:
        tot = np.zeros(8, dtype=np.int64)
        bad, bad_nz = [], []
        with Pool(procs) as p:
            for r in p.imap_unordered(work, batches(L)):
                tot += np.array(r[:8])
                bad += r[8]
                bad_nz += r[9]
        rows, fg, k3nz, k3z, bnz, bz, nzcoef_bad, fg_bad = (int(x) for x in tot)
        print(f"L={L:2d} rows={rows:,} f-graphs={fg:,} | kappa>=3: nonzero rows {k3nz:,}, zero rows {k3z:,} | "
              f"kappa<3: nonzero rows {bnz:,}, zero rows {bz:,} ({fg_bad:,} f-graphs) | "
              f"nonzero coefficients on kappa<3 rows: {nzcoef_bad}", flush=True)
        if bad_nz:
            print(f"   COUNTEREXAMPLE rows: {sorted(bad_nz)[:20]}", flush=True)
        if k:
            n, dis, ref_bad = check(L, bad, k)
            print(f"   cross-check vs image_is_3_connected: {n:,} rows ({ref_bad:,} non-3-connected), "
                  f"{dis} disagreements", flush=True)


if __name__ == "__main__":
    main()
