#!/usr/bin/env python
"""The statistics of section 6 of the paper (tables tab:counts and tab:values, and the numbers in the text), from the
released files.

    python scripts/paper_tables.py [--release=data/release/f_graphs] [--published=data/f_graphs] [--out=stats.json]

--release: the released coefficients (scripts/fetch_release.sh), one nonzero f-graph per row with columns Dial,
           Numerator, coeff_num, coeff_den. The rows of a file are sorted by Dial, so its d-graphs are counted as the
           changes of Dial along the file (checked).
--published: the published data of arXiv:2503.15593 (scripts/fetch_published.sh), for the number of all f-graphs,
           zeros included, at loops 6 to 12. Optional: without it that column is left out.

Prints table tab:counts (loops 6 to 13), table tab:values (loop 13), and the numbers of section 6's text: the
largest denominator, the share of the values +-1/8, +-1/4, +-1/2 and +-1, the coefficients outside [-5, 5], the
values new at thirteen loops, and the f-graphs in the intervals (5, 14), (-14, -5) and (-42, -14) at 12 and 13
loops.
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def opts(argv):
    return dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))


def release_stats(path):
    """-> (number of f-graphs per value {Fraction: n}, number of d-graphs)"""
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    counts = {}
    dgraphs = 0
    last = None
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=["Dial", "coeff_num", "coeff_den"])
        num = t.column("coeff_num").to_numpy()
        den = t.column("coeff_den").to_numpy()
        if (den <= 0).any() or (num == 0).any():
            raise SystemExit(f"refusal: {path} has a zero coefficient or a non-positive denominator")
        pairs, n = np.unique(np.stack([num.astype(np.int64), den.astype(np.int64)], axis=1), axis=0,
                             return_counts=True)
        for (a, b), c in zip(pairs.tolist(), n.tolist()):
            if np.gcd(a, b) != 1:
                raise SystemExit(f"refusal: {path}: {a}/{b} is not in lowest terms")
            counts[Fraction(a, b)] = counts.get(Fraction(a, b), 0) + c
        dial = t.column("Dial")
        if len(dial):
            prev = dial.slice(0, len(dial) - 1)
            nxt = dial.slice(1)
            if pc.any(pc.less(nxt, prev)).as_py():
                raise SystemExit(f"refusal: {path}: the rows are not sorted by Dial")
            dgraphs += int(pc.sum(pc.not_equal(nxt, prev).cast("int64")).as_py() or 0)
            first = dial[0].as_py()
            if last is not None and first < last:
                raise SystemExit(f"refusal: {path}: the rows are not sorted by Dial")
            dgraphs += first != last
            last = dial[-1].as_py()
    return counts, dgraphs


def published_total(path):
    """-> the number of f-graphs, zeros included, of a file in the authors' columns (one character per numerator)"""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    tot = 0
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=["Coefficients"])
        tot += int(pc.sum(pc.utf8_length(t.column(0))).as_py())
    return tot


def frac(q):
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def main(argv):
    o = opts(argv)
    rel = Path(o.get("release", ROOT / "data" / "release" / "f_graphs"))
    pub = Path(o["published"]) if "published" in o else ROOT / "data" / "f_graphs"
    V, D, T = {}, {}, {}
    for L in range(1, 14):
        V[L], D[L] = release_stats(rel / f"f_graph_{L}.parquet")
        if L <= 12 and (pub / f"f_graph_{L}.parquet").exists():
            T[L] = published_total(pub / f"f_graph_{L}.parquet")
    unit = {Fraction(s, d) for s in (1, -1) for d in (1, 2, 4, 8)}
    rep = {"loops": {}}
    print("table tab:counts")
    print(f"{'L':>3} {'f-graphs':>12} {'nonzero f':>12} {'nonzero d':>11} {'values':>6} {'range':>10} "
          f"{'outside [-1,1]':>15}")
    for L in range(1, 14):
        v = V[L]
        nz = sum(v.values())
        out1 = sum(c for x, c in v.items() if abs(x) > 1)
        rec = {"fgraphs_all": T.get(L), "nonzero_fgraphs": nz, "nonzero_dgraphs": D[L], "values": len(v),
               "min": frac(min(v)), "max": frac(max(v)), "max_denominator": max(x.denominator for x in v),
               "outside_unit": out1, "outside_unit_share": out1 / nz,
               "outside_5": sum(c for x, c in v.items() if abs(x) > 5),
               "unit_values_share": sum(c for x, c in v.items() if x in unit) / nz}
        rep["loops"][L] = rec
        if L >= 6:
            tot = f"{T[L]:,}" if L in T else "-"
            print(f"{L:>3} {tot:>12} {nz:>12,} {D[L]:>11,} {len(v):>6} {'[' + frac(min(v)) + ',' + frac(max(v)) + ']':>10} "
                  f"{100 * out1 / nz:>14.2f}%")

    v13 = V[13]
    print("\ntable tab:values (loop 13): the values with more than 250,000 f-graphs, then those with |c| >= 5")
    big = sorted((x for x, c in v13.items() if c > 250_000), key=lambda x: (abs(x), x))
    for x in big:
        print(f"  {frac(x):>6} {v13[x]:>12,}")
    print("  --")
    for x in sorted(x for x in v13 if abs(x) >= 5):
        print(f"  {frac(x):>6} {v13[x]:>12,}")
    rep["values13"] = {frac(x): c for x, c in sorted(v13.items())}

    r = rep["loops"][13]
    seen = set().union(*(set(V[L]) for L in range(1, 13)))
    new13 = sorted(set(v13) - seen)
    print(f"\nloop 13: {r['values']} values, from {r['min']} to {r['max']}, largest denominator {r['max_denominator']}")
    print(f"  the values +-1/8, +-1/4, +-1/2, +-1: {100 * r['unit_values_share']:.1f}% of the nonzero f-graphs")
    print(f"  outside [-1,1]: {100 * r['outside_unit_share']:.2f}%; outside [-5,5]: {r['outside_5']} f-graphs")
    print(f"  {len(new13)} values first appearing at 13 loops: {', '.join(map(frac, new13))}")
    print(f"  twelve-loop values absent at 13 loops: {', '.join(map(frac, sorted(set(V[12]) - set(v13)))) or 'none'}")
    for L in (12, 13):
        for lo, hi in ((5, 14), (-14, -5), (-42, -14)):
            inside = {frac(x): c for x, c in sorted(V[L].items()) if lo < x < hi}
            print(f"  loop {L}, ({lo},{hi}): {inside or 'empty'}")
    rep["new13"] = list(map(frac, new13))
    if "out" in o:
        json.dump(rep, open(o["out"], "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
