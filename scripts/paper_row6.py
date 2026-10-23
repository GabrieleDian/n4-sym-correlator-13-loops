#!/usr/bin/env python
"""The triangle equation of the corrected twelve-loop f-graph (paper section 7 and table tab:row6 of appendix A).

    python scripts/paper_row6.py --pltri=L12_pub.json [--loop=12] [--row=6] [--numerator=0] [--data=data/f_graphs]
                                 [--nz-dir=data/packed_loops_nz] [--out=row6.json]
    python scripts/paper_row6.py --pull [same options]

The target is the f-graph at (row, numerator) of the published loop-L data. Each image M of its triangles has one
equation of the triangle rule,
    sum_f |Aut(M)| / |f^tri| c(f) = sum_g 2 |Aut(M)| / |g^edge| c(g),
over the loop-L (f-graph, triangle orbit) pairs whose triangle shrinks to M and the loop-(L-1) (f-graph, edge orbit)
pairs whose edge collapses to M. Its nonzero terms come from
  --pltri: the json of `pltri pub <g3 dir of L> <out> --override=<target digest>:<value> --terms` (docs/REPRODUCE.md
           step 5), which scans every triangle of every nonzero loop-L f-graph and every edge of every nonzero
           loop-(L-1) one and lists the terms of every violated equation. With the published value the equation of
           row 6 is the one violated. Minutes on one node.
  --pull:  M itself, by inverting the two shrinks (`bootstrap_rules.unshrink`): unshrink_triangle(M) and
           uncollapse_edge(M) generate every pre-image, zero or not. An independent route; it enumerates the whole
           fibre of M in Python, hours on one core at twelve loops.
With both, the two lists of nonzero terms must agree.

Each pre-image is looked up by digest in the nonzero packed files of loops L-1 and L (`packed_input.py filter-nonzero`,
`build-nonzero`; docs/REPRODUCE.md step 0); one not there has coefficient zero. Its row and numerator in the published
data are recovered from the file order and checked against the published row (same digest). With --pltri, the json's
value of every term must be its published coefficient, except the target's, which is the override.

Prints, per image: the terms (row, numerator, weight, coefficient), the weighted sums of the two sides, the value the
equation fixes for the target, and the residual with the target's value (the published one, or the override).
BOOTSTRAP_RULES_ENGINE=nauty, as for the packed files.
"""
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from bootstrap_rules.canonical import cert_digest  # noqa: E402
from bootstrap_rules.fgraphs import COEFF_DECODE_ALL  # noqa: E402
from bootstrap_rules.graph import fgraph_from_row  # noqa: E402
from bootstrap_rules.highlights import highlight_orbits  # noqa: E402
from bootstrap_rules.pinch import shrink_triangle  # noqa: E402
from bootstrap_rules.symmetry import graph_key  # noqa: E402


def opts(argv):
    return dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))


def digest(fg):
    return cert_digest(graph_key(fg)[0])


def nonzero_cumsum(path):
    """-> numpy array: the number of nonzero f-graphs in rows 0..r of the published file, for every r. The nonzero
    packed file holds them in this order."""
    import numpy as np
    import pyarrow.parquet as pq
    zero = {ch for ch, v in COEFF_DECODE_ALL.items() if v == 0}
    counts = []
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=200_000, columns=["Coefficients"]):
        counts.append(np.fromiter((len(cs) - sum(cs.count(z) for z in zero) for cs in batch.column(0).to_pylist()),
                                  dtype=np.int64))
    return np.cumsum(np.concatenate(counts))


def published_rows(path, rows):
    """-> {row: (Dial, [numerators], Coefficients)} for the given rows"""
    import pyarrow.parquet as pq
    want = set(rows)
    out = {}
    pf = pq.ParquetFile(path)
    base = 0
    for g in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        hit = [r for r in want if base <= r < base + n]
        if hit:
            t = pf.read_row_group(g, columns=["Dial", "Numerators", "Coefficients"])
            cols = [t.column(c) for c in ("Dial", "Numerators", "Coefficients")]
            for r in hit:
                d, ns, cs = (c[r - base].as_py() for c in cols)
                out[r] = (d, ns.split(";"), cs)
        base += n
    return out


class Lookup:
    """digest -> (row, numerator, published coefficient) in the published loop-L data, through the nonzero packed
    file; None for an f-graph not there (coefficient zero)"""

    def __init__(self, loop, data, nz_dir):
        from packed_input import PackedIndex, PackedLoop, index_path
        self.pk = PackedLoop(str(Path(nz_dir) / f"loop_{loop}.pkl0"))
        if not self.pk.nonzero_only or self.pk.loop != loop:
            raise SystemExit(f"refusal: {nz_dir}/loop_{loop}.pkl0 is not the nonzero loop-{loop} file")
        self.idx = PackedIndex(str(index_path(loop, nz_dir)), self.pk)
        self.loop, self.path = loop, Path(data) / f"f_graph_{loop}.parquet"
        self.cum = nonzero_cumsum(self.path)
        if int(self.cum[-1]) != len(self.pk):
            raise SystemExit(f"refusal: {self.path} has {int(self.cum[-1])} nonzero f-graphs, the packed file "
                             f"{len(self.pk)}")

    def __call__(self, digests):
        import numpy as np
        pos = {}
        for d in digests:
            i = self.idx.find(d)
            if i >= 0:
                r = int(np.searchsorted(self.cum, i, side="right"))
                pos[d] = (r, i - (int(self.cum[r - 1]) if r else 0))
        rows = published_rows(self.path, {r for r, _ in pos.values()})
        out = {d: None for d in digests}
        for d, (r, j) in pos.items():
            dial, nums, cs = rows[r]
            k = [k for k, ch in enumerate(cs) if COEFF_DECODE_ALL[ch] != 0][j]
            if digest(fgraph_from_row(dial, nums[k], keep_rotation=False)) != d:
                raise SystemExit(f"refusal: loop {self.loop} row {r} numerator {k} is not the pre-image {d.hex()}")
            out[d] = (r, k, Fraction(COEFF_DECODE_ALL[cs[k]]))
        return out


def pull_terms(M):
    """-> {side: [(digest, weight)]}: every pre-image of M, zero or not (side 0: loop L, 1: loop L-1)"""
    from bootstrap_rules.unshrink import uncollapse_edge, unshrink_triangle
    return {0: [(digest(g), Fraction(c)) for g, _raw, _h, c in unshrink_triangle(M.fg, M.merged)],
            1: [(digest(g), 2 * Fraction(c)) for g, _raw, _h, c in uncollapse_edge(M.fg, M.merged)]}


def pltri_terms(js, site):
    """-> {side: [(digest, weight, value)]}: the terms pltri lists for the violated equation at `site`"""
    for d, ts in js.get("violation_terms", []):
        if bytes.fromhex(d) == site:
            out = {0: [], 1: []}
            for side, _rec, pd, aut, sym, val in ts:
                out[side].append((bytes.fromhex(pd), (2 if side else 1) * Fraction(aut, sym), Fraction(val)))
            return out
    return None


def frac(q):
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def main(argv):
    o = opts(argv)
    if os.environ.get("BOOTSTRAP_RULES_ENGINE") != "nauty":
        raise SystemExit("refusal: run with BOOTSTRAP_RULES_ENGINE=nauty (the packed files' digests)")
    if "pltri" not in o and "pull" not in o:
        raise SystemExit("refusal: give --pltri=<json>, --pull, or both")
    L, row, num = int(o.get("loop", 12)), int(o.get("row", 6)), int(o.get("numerator", 0))
    data = o.get("data", str(ROOT / "data" / "f_graphs"))
    nz_dir = o.get("nz-dir", str(ROOT / "data" / "packed_loops_nz"))

    (dial, nums, cs), = published_rows(Path(data) / f"f_graph_{L}.parquet", [row]).values()
    F = fgraph_from_row(dial, nums[num], keep_rotation=False)
    target = digest(F)
    published = Fraction(COEFF_DECODE_ALL[cs[num]])
    value, js = published, None
    if "pltri" in o:
        js = json.load(open(o["pltri"]))
        if "violation_terms" not in js:
            raise SystemExit(f"refusal: {o['pltri']} has no terms (pltri pub ... --terms)")
        ov = js.get("override", "")
        if not ov.startswith(target.hex()):
            raise SystemExit(f"refusal: {o['pltri']} does not override the target {target.hex()}: '{ov}'")
        value = Fraction(ov.rsplit("-> ", 1)[1])
    _, orbits = highlight_orbits(F, "triangle")
    images = {}
    for orb in orbits:
        img = shrink_triangle(F, orb.rep)
        images.setdefault(cert_digest(img.cert), (img, []))[1].append(orb)
    print(f"loop {L} row {row} numerator {num}: digest {target.hex()}, published {frac(published)}"
          + (f", in {o['pltri']} {frac(value)} ({js['violations']} violated equation(s))" if js else "")
          + f"; {sum(x.size for x in orbits)} triangles in {len(orbits)} orbit(s), "
          f"{len(images)} image(s)")

    look = {0: Lookup(L, data, nz_dir), 1: Lookup(L - 1, data, nz_dir)}
    rep = {"loop": L, "row": row, "numerator": num, "digest": target.hex(), "published": frac(published),
           "value": frac(value), "equations": []}
    for site, (M, orbs) in sorted(images.items()):
        print(f"\nimage {site.hex()} (|Aut(M)| = {M.aut}), from {len(orbs)} triangle orbit(s)")
        sides = {}
        if js is not None:
            pt = pltri_terms(js, site)
            if pt is None:
                raise SystemExit(f"refusal: the equation of {site.hex()} is not among the violated ones of "
                                 f"{o['pltri']}")
            for s in (0, 1):
                found = look[s]([d for d, _w, _v in pt[s]])
                for d, w, v in pt[s]:
                    if found[d] is None:
                        raise SystemExit(f"refusal: pltri's pre-image {d.hex()} is not a nonzero loop-{L - s} f-graph")
                    if v != (value if d == target else found[d][2]):
                        raise SystemExit(f"refusal: pltri's value {frac(v)} for {d.hex()} is not the published "
                                         f"{frac(found[d][2])}")
                sides[s] = sorted((found[d][0], found[d][1], w, found[d][2], d) for d, w, _v in pt[s])
        if "pull" in o:
            gen = pull_terms(M)
            pulled = {}
            for s in (0, 1):
                found = look[s]([d for d, _w in gen[s]])
                pulled[s] = sorted((found[d][0], found[d][1], w, found[d][2], d) for d, w in gen[s] if found[d])
                print(f"  pull: {len(gen[s])} loop-{L - s} pre-images, {len(pulled[s])} nonzero")
            if sides and sides != pulled:
                raise SystemExit(f"refusal: the pulled terms of {site.hex()} are not pltri's")
            sides = pulled
        own = [t for t in sides[0] if t[4] == target]
        if not own:
            raise SystemExit(f"refusal: the target is not on the loop-{L} side of {site.hex()}")
        w_own = sum(t[2] for t in own)
        known = sum(w * v for r, k, w, v, d in sides[0] if d != target)
        rhs = sum(w * v for r, k, w, v, d in sides[1])
        fixed = (rhs - known) / w_own
        print(f"\n  loop      row  num   weight  coefficient")
        for s in (0, 1):
            for r, k, w, v, d in sides[s]:
                print(f"  {L - s:4d} {r:8d} {k:4d} {frac(w):>8} {('c' if d == target else frac(v)):>12}")
        print(f"\n  loop-{L} side: {frac(w_own)} c + {frac(known)}; loop-{L - 1} side: {frac(rhs)}")
        print(f"  the equation fixes c = {frac(fixed)}; with {frac(value)} the residual is "
              f"{frac(w_own * value + known - rhs)}")
        rep["equations"].append({
            "image": site.hex(), "image_aut": M.aut, "triangle_orbits": len(orbs),
            "terms": {str(L - s): [{"row": r, "numerator": k, "weight": frac(w), "coefficient": frac(v),
                                    "digest": d.hex()} for r, k, w, v, d in sides[s]] for s in (0, 1)},
            "target_weight": frac(w_own), "known": frac(known), "rhs": frac(rhs), "fixed": frac(fixed),
            "residual": frac(w_own * value + known - rhs)})
    if "out" in o:
        json.dump(rep, open(o["out"], "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
