#!/usr/bin/env python
"""The LOCAL cusp system around a set of loop-13 f-graphs, solved from the PUBLISHED loop-12 data alone (PROBE-ONLY).

Question (scientific_log/fishnet_threading/EXCEPTION.md section 5): G's smallest cusp equation forces c(G) = 3 given
the computed vector's c(A) = -2 and c(B) = -1. Do the cusp equations, with right-hand sides from the published
12-loop coefficients only, fix c(A), c(B) and c(G) -- without the computed loop-13 vector?

The system. Every loop-13 coefficient is an unknown. For a loop-13 graph X and each of its double-triangle orbits:
the pinch image I (loop 12), the fibre of I -- by production's fast generators, the embedding split for a covered
planar image and sideways_gen's class walk otherwise (complete in every sector), both checked equal to the reference
`unpinch` (scripts/fishnet_generator_check.py; fishnet_certificate_check.py re-derives every equation a certificate
uses with `unpinch`) -- and the equation
  sum_{Y in fibre(I)} w_Y c(Y) = c12(I),
c12(I) the published coefficient of I if I is a planar, connected, single-pole f-graph (the published loop 12 is
complete, so absent = 0), and 0 otherwise. Equations are keyed by the image's cusp-highlighted certificate, so each is
generated once however many members reach it.

Growth. Layer 0 is the seeds; layer k+1 is every member of layer k's equations not yet expanded. After each layer the
system is reduced exactly (Fractions, sparse Gauss-Jordan to full RREF); a target is DETERMINED iff e_target lies in
the row space (it is a pivot and its row has no free column), and the reduction also reports any INCONSISTENT row.
With --certificate=1, once every target is determined, the reduction is repeated tracking row combinations, and each
target gets a CERTIFICATE: coefficients y_i with sum_i y_i row_i = e_target, re-verified by direct summation
(verify_certificate, independent of the reduction); its value sum_i y_i rhs_i, and the published loop-12 values it
uses, are reported.

Cross-check, not input: each equation is also evaluated on the computed loop-13 vector (absent = 0), and the counts
of equations that hold / fail on it are reported. The solve never reads that vector.

Loop 12's row 6 (1a4288ab...): published 57/8, the run's 25/8 (candidate erratum). If its image occurs as a right-hand
side the report says so, and --row6=25/8 re-solves with the run's value.

    BOOTSTRAP_RULES_ENGINE=nauty python scripts/fishnet_local_system.py --seeds=<json of {name: adj}> \
        [--l13=<f_graph_13.parquet>] --layers=3 --max-graphs=20000 [--certificate=1] --out=<json> [--row6=25/8]
"""
import json
import sys
import time
from bisect import bisect_left
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "harness")]

from bootstrap_rules.canonical import cert_digest  # noqa: E402
from bootstrap_rules.graph import FGraph  # noqa: E402
from bootstrap_rules.highlights import highlight_orbits  # noqa: E402
from bootstrap_rules.pinch import pinch_double_triangle  # noqa: E402
from bootstrap_rules.symmetry import graph_key  # noqa: E402
from bootstrap_rules.unpinch import unpinch  # noqa: E402

ROW6 = "1a4288ab"


def digest(fg):
    return cert_digest(graph_key(fg)[0]).hex()


# ------------------------------------------------------------------ data

class Published12:
    def __init__(self):
        from packed_input import PackedIndex, PackedLoop
        d = ROOT / "data" / "packed_loops_nz"
        self.pk = PackedLoop(d / "loop_12.pkl0")
        self.idx = PackedIndex(d / "loop_12.idx", self.pk)

    def coeff(self, fg):
        dg = cert_digest(graph_key(fg)[0])
        r = self.idx.find(dg)
        return dg.hex(), (Fraction(0) if r < 0 else Fraction(self.pk.coeffs[r]))


class Computed13:
    """Batched lookups in the 13-loop file by the writer's canonical dial + numerator string (absent = 0). Either
    format: the authors' three columns (harness/gr12_export.py), one row per dial; or the released one
    (release/flatten.py), one nonzero f-graph per row, whose rows of one dial may span two row groups."""

    def __init__(self, path):
        import pyarrow.parquet as pq
        self.f = pq.ParquetFile(path)
        self.release = "coeff_num" in self.f.schema_arrow.names
        md = self.f.metadata
        ci = self.f.schema_arrow.get_field_index("Dial")
        self.ranges = [(md.row_group(g).column(ci).statistics.min, md.row_group(g).column(ci).statistics.max)
                       for g in range(md.num_row_groups)]
        self.cache = {}

    @staticmethod
    def key(fg):
        import spec_codec
        from gr12_export import dial_strings, map_one
        from bootstrap_rules.sideways_embed import solid_rotation
        r = map_one(fg.n, dict(fg.adj))
        if r[0] != "ok":
            raise ValueError(r)
        n, adj = spec_codec.unpack(r[1])
        rot = solid_rotation(FGraph(n, adj))
        return min(dial_strings([[w - 1 for w in nb] for nb in rot])), r[2]

    def values(self, items):
        """items: {digest: fg} -> {digest: Fraction}"""
        from bootstrap_rules.fgraphs import COEFF_DECODE_ALL
        out, by_group = {}, {}
        for d, fg in items.items():
            if d in self.cache:
                out[d] = self.cache[d]
                continue
            dial, num = self.key(fg)
            gs = [g for g, (lo, hi) in enumerate(self.ranges) if lo <= dial <= hi]
            out[d] = Fraction(0)
            for g in (gs if self.release else gs[:1]):
                by_group.setdefault(g, []).append((d, dial, num))
        for g, want in sorted(by_group.items()):
            cols = ["Dial", "Numerator", "coeff_num", "coeff_den"] if self.release else ["Dial", "Numerators", "Coefficients"]
            t = self.f.read_row_group(g, columns=cols)
            dials = t.column("Dial").to_pylist()
            for d, dial, num in want:
                k = bisect_left(dials, dial)
                if self.release:
                    while k < len(dials) and dials[k] == dial:
                        if t.column("Numerator")[k].as_py() == num:
                            out[d] = Fraction(t.column("coeff_num")[k].as_py(), t.column("coeff_den")[k].as_py())
                            break
                        k += 1
                elif k < len(dials) and dials[k] == dial:
                    ns = t.column("Numerators")[k].as_py().split(";")
                    if num in ns:
                        out[d] = COEFF_DECODE_ALL[t.column("Coefficients")[k].as_py()[ns.index(num)]]
            del t
        for d in items:
            self.cache[d] = out[d]
        return out


# ------------------------------------------------------------------ the equations

def class_fibre(fg, u, v, wings):
    """The pinch fibre through pre-image fg at double triangle (u, v | wings) by sideways_gen's class walk -- the
    whole split lattice enumerated by solid class, complete in every sector (its docstring; gated fibre for fibre
    against the full-lattice BFS) -- keeping each member's graph: {digest: (sum over its inequivalent double triangles
    of 1/|Aut|, fg)}. The walk keeps certificates only, so its canonicalization call is wrapped to capture the
    candidate behind each certificate; production code is not modified."""
    from bootstrap_rules import sideways_gen as sg
    captured = {}
    orig = sg.highlighted_key_fast

    def wrap(cand, edges):
        r = orig(cand, edges)
        captured.setdefault(r[0], cand)
        return r
    sg.highlighted_key_fast = wrap
    try:
        terms = sg.sideways_fiber_classes(fg, u, v, wings)
    finally:
        sg.highlighted_key_fast = orig
    out = {}
    for cert, aut in terms.items():
        d = cert_digest(cert[0]).hex()
        w, c = out.get(d, (Fraction(0), captured[cert]))
        out[d] = (w + Fraction(1, aut), c)
    return out


def fibre(fg, orb, img):
    """{digest: (weight, member fg)} with unpinch's normalisation, weight = |f^vee(image)| / |f^diamond(member)| summed
    over the member's inequivalent double triangles: the embedding split for a covered planar image, else the class
    walk. -> (terms, generator name)"""
    from bootstrap_rules.embedding_cusp import covers, embedding_unpinch
    if not img.double_pole and img.connected and img.planar:
        if img.fg.rot is None:                     # the image's clockwise rotation (unique: covers asks 3-connected)
            from bootstrap_rules.sideways_embed import solid_rotation
            img.fg.rot = tuple(tuple(nb) for nb in solid_rotation(img.fg))
    if not img.double_pole and img.connected and img.planar and covers(img.fg, img.apex, img.wings):
        terms = {}
        for cand, dt_cert, c in embedding_unpinch(img.fg, img.apex, img.wings):
            d = cert_digest(dt_cert[0]).hex()
            w, _ = terms.get(d, (Fraction(0), cand))
            terms[d] = (w + c, cand)
        return terms, "embedding"
    (u, v), wings = sorted(orb.rep[0]), orb.rep[1]
    vee = img.aut
    return {d: (vee * w, c) for d, (w, c) in class_fibre(fg, u, v, wings).items()}, "class-walk"


def equations_of(fg, seen_images, pub, gen=None):
    """New equations of one loop-13 graph: [(image_cert, kind, rhs, rhs_digest, {digest: (weight, fg)})]. `gen`
    'unpinch' forces the reference generator (the validation leg)."""
    out = []
    _, orbs = highlight_orbits(fg, "double_triangle")
    for orb in orbs:
        img = pinch_double_triangle(fg, orb.rep)
        ic = img.cert
        if ic in seen_images:
            continue
        seen_images.add(ic)
        rhs_d = None
        if img.double_pole or not img.connected:
            kind, rhs = "zero-image", Fraction(0)
        elif not img.planar:
            kind, rhs = "non-planar", Fraction(0)
        else:
            kind = "planar"
            rhs_d, rhs = pub.coeff(img.fg)
        if gen == "unpinch":
            terms = {}
            for cand, _, _, c in unpinch(img.fg, img.apex, img.wings):
                d = digest(cand)
                w, _ = terms.get(d, (Fraction(0), cand))
                terms[d] = (w + c, cand)
            how = "unpinch"
        else:
            terms, how = fibre(fg, orb, img)
        GEN_COUNT[how] = GEN_COUNT.get(how, 0) + 1
        out.append((ic, kind, rhs, rhs_d, terms))
    return out


GEN_COUNT = {}


# ------------------------------------------------------------------ exact sparse reduction

def reduce_system(rows, track=False):
    """rows: [({var: coeff}, rhs)] -> (pivots {var: (row, rhs, comb)} in full RREF, inconsistent count). Each pivot
    row has coefficient 1 on its pivot and 0 on every other pivot. With `track`, comb = {original row index: y} is the
    combination of the input rows that gives the pivot row -- the certificate."""
    piv = {}
    bad = 0

    def axpy(r, c, pr):                        # r -= c * pr, in place
        for u, cu in pr.items():
            x = r.get(u, 0) - c * cu
            if x:
                r[u] = x
            else:
                r.pop(u, None)

    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    for i in order:
        r = {v: c for v, c in rows[i][0].items() if c}
        b = rows[i][1]
        comb = {i: Fraction(1)} if track else None
        for v in [v for v in r if v in piv]:   # pivot rows hold no other pivot: one pass suffices
            c = r[v]
            pr, pb, pc = piv[v]
            axpy(r, c, pr)
            b -= c * pb
            if track:
                axpy(comb, c, pc)
        if not r:
            bad += b != 0
            continue
        v = min(r, key=lambda u: (u not in TARGET_SET, u))   # pivot on a non-target where possible: a target is
        c = r[v]                                               # pivoted only when forced
        r = {u: x / c for u, x in r.items()}
        b = b / c
        if track:
            comb = {u: x / c for u, x in comb.items()}
        for u, (pr, pb, pc) in list(piv.items()):              # back-substitute: full RREF
            if v in pr:
                k = pr[v]
                nr = dict(pr)
                axpy(nr, k, r)
                nc = None
                if track:
                    nc = dict(pc)
                    axpy(nc, k, comb)
                piv[u] = (nr, pb - k * b, nc)
        piv[v] = (r, b, comb)
    return piv, bad


def verify_certificate(rows, t, comb):
    """Independent of the reduction: sum_i y_i row_i == e_t exactly -> the value sum_i y_i rhs_i, else None."""
    acc, val = {}, Fraction(0)
    for i, y in comb.items():
        for u, x in rows[i][0].items():
            acc[u] = acc.get(u, 0) + y * x
        val += y * rows[i][1]
    acc = {u: x for u, x in acc.items() if x}
    return val if acc == {t: 1} else None


TARGET_SET = set()


def determined(piv, t):
    """-> value of t if e_t is in the row space (t is a pivot and its row has no free column), else None."""
    if t in piv and len(piv[t][0]) == 1:
        return piv[t][1]
    return None


# ------------------------------------------------------------------ main

def main(argv):
    o = dict(x[2:].split("=", 1) for x in argv if x.startswith("--") and "=" in x)
    seeds = {k: FGraph(max(max(e) for e in map(tuple, (a for a, _ in v))), {tuple(a): m for a, m in v})
             for k, v in json.load(open(o["seeds"])).items()}
    layers = int(o.get("layers", 3))
    cap = int(o.get("max-graphs", 20000))
    row6 = Fraction(o["row6"]) if "row6" in o else None
    pub = Published12()
    comp = Computed13(o["l13"]) if "l13" in o else None
    names = {digest(fg): k for k, fg in seeds.items()}
    TARGET_SET.update(names)
    graphs = {digest(fg): fg for fg in seeds.values()}
    expanded, seen_images, eqs = set(), set(), []
    frontier = list(graphs)
    report = {"seeds": names, "layers": []}
    t0 = time.time()
    for layer in range(layers + 1):
        if layer > 0:
            nxt = sorted({d for e in eqs for d in e[4] if d not in expanded and d not in frontier_set})
            frontier = nxt
        frontier_set = set(frontier)
        if len(expanded) + len(frontier) > cap:
            report["stopped"] = f"layer {layer}: {len(expanded) + len(frontier)} graphs > cap {cap}"
            print(report["stopped"], flush=True)
            break
        for k, d in enumerate(frontier):
            fg = graphs[d]
            for e in equations_of(fg, seen_images, pub):
                eqs.append(e)
                for m, (_, cfg) in e[4].items():
                    graphs.setdefault(m, cfg)
            expanded.add(d)
            if k % 500 == 499:
                print(f"  layer {layer}: {k + 1}/{len(frontier)} expanded, {len(eqs)} equations, "
                      f"{time.time() - t0:.0f} s", flush=True)
        rows = []
        row6_hits = 0
        for ic, kind, rhs, rhs_d, terms in eqs:
            if rhs_d and rhs_d.startswith(ROW6):
                row6_hits += 1
                if row6 is not None:
                    rhs = row6
            rows.append(({d: w for d, (w, _) in terms.items()}, rhs))
        piv, bad = reduce_system(rows)
        # an inconsistent system determines nothing (review round 2): no value, no certificate
        res = {name: (determined(piv, d) if not bad else None) for d, name in names.items()}
        if all(v is not None for v in res.values()) and "certificate" in o:
            piv, bad = reduce_system(rows, track=True)
            certs = {}
            for d, name in names.items():
                comb = {i: y for i, y in piv[d][2].items() if y}
                val = verify_certificate(rows, d, comb)
                used = sorted(comb)
                certs[name] = {
                    "value": None if val is None else str(val), "equations_used": len(used),
                    "planar_rhs_used": sorted({(eqs[i][3], str(eqs[i][2])) for i in used if eqs[i][1] == "planar"}),
                    "combination": [{"y": str(comb[i]), "kind": eqs[i][1], "rhs": str(rows[i][1]),
                                     "rhs_digest": eqs[i][3],
                                     "members": {m: str(w) for m, (w, _) in eqs[i][4].items()}} for i in used]}
                print(f"certificate {name}: value {val}, {len(used)} equations, "
                      f"{len(certs[name]['planar_rhs_used'])} published loop-12 values", flush=True)
            report["certificates"] = certs
        unknowns = len({d for r, _ in rows for d in r})
        info = {"layer": layer, "expanded": len(expanded), "equations": len(eqs), "unknowns": unknowns,
                "rank": len(piv), "inconsistent": bad, "row6_rhs": row6_hits,
                "kinds": {k: sum(e[1] == k for e in eqs) for k in ("planar", "non-planar", "zero-image")},
                "planar_nonzero_rhs": sum(e[1] == "planar" and e[2] != 0 for e in eqs),
                "determined": {k: (None if v is None else str(v)) for k, v in res.items()},
                "seconds": round(time.time() - t0)}
        print(json.dumps(info), flush=True)
        report["layers"].append(info)
        if all(v is not None for v in res.values()):
            break
    if comp is not None:
        vals = comp.values({d: graphs[d] for d in {d for e in eqs for d in e[4]}})
        held = failed = 0
        fails = []
        for ic, kind, rhs, rhs_d, terms in eqs:
            lhs = sum(w * vals[d] for d, (w, _) in terms.items())
            r = rhs if not (row6 is not None and rhs_d and rhs_d.startswith(ROW6)) else row6
            if lhs == r:
                held += 1
            else:
                failed += 1
                fails.append({"kind": kind, "rhs": str(r), "rhs_digest": rhs_d, "lhs": str(lhs),
                              "members": {d: [str(w), str(vals[d])] for d, (w, _) in terms.items()}})
        report["computed_vector"] = {"equations_hold": held, "equations_fail": failed, "fails": fails[:50],
                                     "seed_values": {n: str(vals.get(d)) for d, n in names.items()}}
        print(json.dumps({k: v for k, v in report["computed_vector"].items() if k != "fails"}), flush=True)
    json.dump(report, open(o["out"], "w"), indent=1)
    bad = [f"layer {x['layer']}: {x['inconsistent']} inconsistent" for x in report["layers"] if x["inconsistent"]]
    if report.get("computed_vector", {}).get("equations_fail"):
        bad.append(f"{report['computed_vector']['equations_fail']} equations fail on the 13-loop file")
    if bad:
        print("FAIL: " + "; ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
