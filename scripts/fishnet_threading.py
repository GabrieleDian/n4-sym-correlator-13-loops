#!/usr/bin/env python
"""Polygon-framed fishnets by THREADING, and the generalized Catalan conjecture (arXiv:2503.15593, section "The
Generalized Catalan Conjecture", Figs. 3-5 and footnotes 3-4). PROBE-ONLY: nothing in the production path imports it.

The construction, as the paper states it:
  - a 2m-point anti-prism is an m-gon FRAME o_0..o_{m-1} (its outer face) plus m threads, one along each short
    diagonal (i, i+2); thread i crosses threads i-1 and i+1, and those m crossings are the m inner vertices;
  - THREADING adds a thread along a diagonal direction (a, b) of the m-gon -- short or long -- "together with a
    numerator connecting the endpoints of the diagonal", x[o_a, o_b];
  - "any two intersecting threads intersect normally (not tangentially) at a valency-4 vertex, and all threads along
    the same diagonal direction must lie in parallel" (footnote 3); equivalently, choose a multiset of diagonals that
    contains every (i, i+2) and thicken each into a bunch of parallel threads (footnote 4).
So a fishnet is fixed by m and the multiplicity n_d of every diagonal d (n_(i,i+2) >= 1). m >= 4 here: the triangle
(m = 3) has no diagonals, its "short diagonals" are its sides, and its only fishnet is the anti-prism itself, the
2-loop octahedron (coefficient 1 = A_3; tests/test_fishnet_threading.py checks it on the published data). Threads of interleaving
diagonals cross once, threads of non-interleaving ones (a shared endpoint, or disjoint) never; the denominator is the
frame's m edges plus the threads cut at their crossings; the numerator is prod_d x[o_d]^(n_d - base_d), base_d the
number of anti-prism threads along d (1 for a short diagonal, 2 for m = 4, whose two short diagonals each carry two;
0 for a long one). Every vertex then has conformal weight 4.

THE CONJECTURE: the coefficient of a polygon-framed fishnet is prod A_p over its faces inside the frame (its p-gon
tiles), A_p = (-1)^(p-1) C_(p-3): A_3..A_9 = 1, -1, 2, -5, 14, -42, 132.

Realisation: the frame on a circle (vertex angles jittered off the regular polygon, so that no three threads are
concurrent), every thread a straight chord whose copies are shifted by a tiny normal offset in the middle and fan into
the shared endpoints. Where three diagonals cross pairwise the arrangement of their threads is not unique (a
triangle can flip); `realisations` samples jitters and keeps every distinct f-graph it meets, but SAMPLING CAN MISS
ARRANGEMENTS (review 2026-10-22: at m = 8 with (0,4), (1,5), (2,7) added, loop 21, 24 samples see one f-graph,
prediction -50, and another valid one, -32, exists). Without such a triple the arrangement is unique -- the order of
the crossings along every thread is fixed by the frame's cyclic order -- so `enumerate` marks each multiset with
`pairwise_crossing_triples(m, mult)`; the census is complete exactly where that list is empty (all 124 multisets at
L <= 13).

    BOOTSTRAP_RULES_ENGINE=nauty python scripts/fishnet_threading.py enumerate --max-loop=12 --out=<json>
    ... check --in=<json> --out=<json> [--l13=<f_graph_13.parquet>]   (the released file, or the authors' three columns)
    ... local --in=<json> --digest=<hex prefix> --l13=<f_graph_13.parquet> --out=<json>
        every cusp equation of one L = 13 f-graph (its double-triangle orbits pinched; the fibre by unpinch from the
        built image -- exhaustive inverse surgery, complete for a non-planar image too, cross-checked against the
        exchange-move lattice by scripts/fishnet_fibre_check.py), each member's value from the file (absent = 0),
        the right-hand side 0 or the published loop-12 value
    ... tikz --m=6 --add=0-3,1-4 [--numerators=0-4,1-3] [--nofill] [--rotate=deg] [--expect=<hex>] --out=<tex>
        one fishnet drawn in the paper's style (scripts/fishnet_figures.py builds the notes' figures)

`paper_figure(name)` reads one of the paper's own figures (external/arXiv-2503.15593/figures/<name>.pdf, from scripts/fetch_external.sh; whose
LaTeXiT payload is the TikZ source) back into an f-graph: the tests compare the construction with the authors'
drawings graph for graph.
"""
import itertools
import json
import math
import os
import random
import sys
import time
from bisect import bisect_left
from fractions import Fraction
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from bootstrap_rules.graph import FGraph, check_weights  # noqa: E402


def A(p):
    """A_p = (-1)^(p-1) C_(p-3), the signed Catalan number of the 2p-point anti-prism (A_3 = 1)."""
    n = p - 3
    return (-1) ** (p - 1) * comb(2 * n, n) // (n + 1)


def diagonals(m):
    return [(a, b) for a in range(m) for b in range(a + 2, m) if not (a == 0 and b == m - 1)]


def base_counts(m):
    """The anti-prism's threads: one per i along (i, i+2 mod m)."""
    c = {}
    for i in range(m):
        d = tuple(sorted((i, (i + 2) % m)))
        c[d] = c.get(d, 0) + 1
    return c


def interleave(d, e):
    (a, b), (c, f) = d, e
    if len({a, b, c, f}) < 4:
        return False
    return (a < c < b) != (a < f < b)


def crossings(m, mult):
    ds = sorted(mult)
    return sum(mult[d] * mult[e] for d, e in itertools.combinations(ds, 2) if interleave(d, e))


def pairwise_crossing_triples(m, mult):
    """Triples of distinct diagonals of the multiset that cross pairwise: where the threads' arrangement can flip and
    the sampled census may be incomplete. Empty -> the arrangement is unique."""
    ds = sorted(d for d, k in mult.items() if k > 0)
    return [t for t in itertools.combinations(ds, 3)
            if interleave(t[0], t[1]) and interleave(t[0], t[2]) and interleave(t[1], t[2])]


# ------------------------------------------------------------------ the geometric realisation

def _seg_x(p, q, r, s):
    """Proper intersection of segments pq and rs -> (t along pq, u along rs, point) or None."""
    d1 = (q[0] - p[0], q[1] - p[1])
    d2 = (s[0] - r[0], s[1] - r[1])
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-300:
        return None
    w = (r[0] - p[0], r[1] - p[1])
    t = (w[0] * d2[1] - w[1] * d2[0]) / den
    u = (w[0] * d1[1] - w[1] * d1[0]) / den
    if 1e-12 < t < 1 - 1e-12 and 1e-12 < u < 1 - 1e-12:
        return t, u, (p[0] + t * d1[0], p[1] + t * d1[1])
    return None


def realise(m, mult, rng, jitter=0.25, tau=1e-4, eps=1e-7):
    """One straight-line realisation. -> dict (fg, faces, tiles, prediction, ...) or None (not in general position)."""
    th = [2 * math.pi * v / m + rng.uniform(-jitter, jitter) * 2 * math.pi / m for v in range(m)]
    P = [(math.cos(t), math.sin(t)) for t in th]
    base = base_counts(m)
    threads = []                                   # (chord, polyline points)
    copy = []                                      # per thread: its index within its diagonal's bunch
    for d in sorted(mult):
        a, b = d
        k = mult[d]
        A_, B_ = P[a], P[b]
        u = (B_[0] - A_[0], B_[1] - A_[1])
        L = math.hypot(*u)
        nrm = (-u[1] / L, u[0] / L)
        for j in range(k):
            s = (j - (k - 1) / 2) * eps
            p1 = (A_[0] + tau * u[0] + s * nrm[0], A_[1] + tau * u[1] + s * nrm[1])
            p2 = (A_[0] + (1 - tau) * u[0] + s * nrm[0], A_[1] + (1 - tau) * u[1] + s * nrm[1])
            threads.append((d, [A_, p1, p2, B_]))
            copy.append(j)
    T = len(threads)
    pts = list(P)                                  # vertex coordinates; frame vertices 0..m-1
    on = [[] for _ in range(T)]                    # per thread: (arc parameter, vertex)
    pair = []                                      # per crossing: its two diagonals
    for i, j in itertools.combinations(range(T), 2):
        (di, li), (dj, lj) = threads[i], threads[j]
        hits = []
        for si in range(3):
            for sj in range(3):
                x = _seg_x(li[si], li[si + 1], lj[sj], lj[sj + 1])
                if x:
                    hits.append((si + x[0], sj + x[1], x[2]))
        want = 1 if interleave(di, dj) else 0
        if len(hits) != want:
            return None                            # a crossing in a fan, or a missing one: not this construction
        for ti, tj, pt in hits:
            if not (1 < ti < 2 and 1 < tj < 2):
                return None                        # a crossing inside a fan: offsets too large for this jitter
            v = len(pts)
            pts.append(pt)
            pair.append((di, dj))
            on[i].append((ti, v))
            on[j].append((tj, v))
    n = len(pts)
    # general position: crossings of different diagonal pairs well apart (a bundle's grid spans ~eps)
    for x, y in itertools.combinations(range(m, n), 2):
        if pair[x - m] != pair[y - m] and math.dist(pts[x], pts[y]) < 1e-5:
            return None
    nb = [dict() for _ in range(n)]                # vertex -> {neighbour: outgoing direction}
    edges = {}                                     # edge -> (diagonal, copy) of the thread it lies on; None: frame

    def link(v, w, dv, dw, d=None):
        if w in nb[v]:
            raise ValueError("a double edge")
        nb[v][w] = math.atan2(dv[1], dv[0])
        nb[w][v] = math.atan2(dw[1], dw[0])
        edges[(min(v, w), max(v, w))] = d
    for v in range(m):
        w = (v + 1) % m
        dv = (P[w][0] - P[v][0], P[w][1] - P[v][1])
        link(v, w, dv, (-dv[0], -dv[1]))
    for i, (d, line) in enumerate(threads):
        a, b = d
        seq = [(0.0, a)] + sorted(on[i]) + [(3.0, b)]
        mid = (line[2][0] - line[1][0], line[2][1] - line[1][1])
        for (t0, v), (t1, w) in zip(seq, seq[1:]):
            dv = (line[1][0] - line[0][0], line[1][1] - line[0][1]) if v == a else mid
            dw = (line[2][0] - line[3][0], line[2][1] - line[3][1]) if w == b else (-mid[0], -mid[1])
            link(v, w, dv, dw, (d, copy[i]))
    rot = [sorted(nb[v], key=lambda w: nb[v][w]) for v in range(n)]   # counter-clockwise
    pos = [{w: k for k, w in enumerate(r)} for r in rot]
    seen, faces = set(), []
    for v in range(n):
        for w in rot[v]:
            if (v, w) in seen:
                continue
            f, cur = [], (v, w)
            while cur not in seen:
                seen.add(cur)
                x, y = cur
                f.append(x)
                r = rot[y]
                cur = (y, r[(pos[y][x] - 1) % len(r)])   # the next dart clockwise around y: a face on the left
            faces.append(f)
    if n - len(edges) + len(faces) != 2:
        raise ValueError("Euler fails")
    area = [sum(pts[f[k]][0] * pts[f[(k + 1) % len(f)]][1] - pts[f[(k + 1) % len(f)]][0] * pts[f[k]][1]
                for k in range(len(f))) / 2 for f in faces]
    neg = [k for k, a_ in enumerate(area) if a_ < 0]
    pos_ = [k for k, a_ in enumerate(area) if a_ > 0]
    outer = neg if len(neg) == 1 else pos_
    if len(outer) != 1 or sorted(faces[outer[0]]) != list(range(m)):
        raise ValueError(f"the outer face is not the frame: {outer}")
    tiles = sorted(len(f) for k, f in enumerate(faces) if k != outer[0])
    adj = {(v + 1, w + 1): 1 for v, w in edges}
    for d, k in mult.items():
        e = base.get(d, 0)
        if k < e:
            raise ValueError("fewer threads than the anti-prism's")
        if k > e:
            key = (d[0] + 1, d[1] + 1)
            if key in adj:
                raise ValueError("a numerator on a denominator edge")
            adj[key] = -(k - e)
    fg = FGraph(n, adj)
    check_weights(fg)
    pred = 1
    for p in tiles:
        pred *= A(p)
    return {"fg": fg, "tiles": tiles, "prediction": pred, "rot": rot, "pts": pts, "faces": faces,
            "outer": outer[0], "edges": edges}


def realisations(m, mult, tries=24, seed=0):
    """Distinct f-graphs (by certificate) over `tries` jittered realisations."""
    from bootstrap_rules.symmetry import graph_key
    from bootstrap_rules.canonical import cert_digest
    rng = random.Random(seed)
    out = {}
    for _ in range(tries):
        r = realise(m, mult, rng)
        if r is None:
            continue
        dg = cert_digest(graph_key(r["fg"])[0])
        out.setdefault(dg, r)
    return out


def multisets(m, max_vertices, max_extra=None):
    """Every diagonal multiset containing the anti-prism's, with m + crossings <= max_vertices."""
    base = base_counts(m)
    ds = diagonals(m)
    budget = max_vertices - m
    out = []

    def rec(i, mult):
        out.append(dict(mult))
        for j in range(i, len(ds)):
            d = ds[j]
            mult[d] = mult.get(d, 0) + 1
            if crossings(m, mult) <= budget:
                rec(j, mult)
            mult[d] -= 1
            if mult[d] == 0:
                del mult[d]
    if crossings(m, base) <= budget:
        rec(0, dict(base))
    return out


# ------------------------------------------------------------------ the data

class Truth:
    """digest -> coefficient for loops <= 12 (the published data), and the L = 13 file by its sorted dials."""

    def __init__(self, l13=None):
        self.cache = {}
        self.l13 = l13

    def _loop(self, L):
        if L in self.cache:
            return self.cache[L]
        from bootstrap_rules.canonical import cert_digest
        from bootstrap_rules.symmetry import graph_key
        if L <= 9:
            from bootstrap_rules.datasets import load_loop
            dl = load_loop(L)
            t = ("dict", {cert_digest(graph_key(fg)[0]): c for fg, c in zip(dl.fgraphs, dl.coeffs)})
        elif L <= 12:
            from packed_input import PackedIndex, PackedLoop
            d = ROOT / "data" / "packed_loops_nz"
            pk = PackedLoop(d / f"loop_{L}.pkl0")
            t = ("packed", (pk, PackedIndex(d / f"loop_{L}.idx", pk)))
        else:
            t = ("l13", None)
        self.cache[L] = t
        return t

    def coeff(self, fg):
        """-> (coefficient or None if the loop is not covered, how it was found)."""
        from bootstrap_rules.canonical import cert_digest
        from bootstrap_rules.symmetry import graph_key
        L = fg.n - 4
        kind, t = self._loop(L)
        if kind == "dict":
            return t.get(cert_digest(graph_key(fg)[0]), Fraction(0)), "published"
        if kind == "packed":
            pk, idx = t
            r = idx.find(cert_digest(graph_key(fg)[0]))
            return (Fraction(0) if r < 0 else pk.coeffs[r]), "published (nonzero file; absent = 0)"
        if self.l13 is None or L != 13:
            return None, "no data"
        return self._l13(fg), "computed L = 13 (nonzero rows only; absent = 0 in the computed vector)"

    def _l13(self, fg):
        sys.path.insert(0, str(ROOT / "harness"))
        import pyarrow.parquet as pq
        import spec_codec
        from gr12_export import dial_strings, map_one
        from bootstrap_rules.fgraphs import COEFF_DECODE_ALL
        from bootstrap_rules.sideways_embed import solid_rotation
        r = map_one(fg.n, dict(fg.adj))
        if r[0] != "ok":
            raise ValueError(r)
        n, adj = spec_codec.unpack(r[1])
        rot = solid_rotation(FGraph(n, adj))
        dial = min(dial_strings([[w - 1 for w in nb] for nb in rot]))
        f = pq.ParquetFile(self.l13)
        md = f.metadata
        ci = f.schema_arrow.get_field_index("Dial")
        if "coeff_num" in f.schema_arrow.names:
            # the released file (release/flatten.py): one nonzero f-graph per row, sorted by (Dial, Numerator); the rows
            # of one Dial may span two row groups
            for g in range(md.num_row_groups):
                st = md.row_group(g).column(ci).statistics
                if st is None or not (st.min <= dial <= st.max):
                    continue
                t = f.read_row_group(g, columns=["Dial", "Numerator", "coeff_num", "coeff_den"])
                dials = t.column("Dial").to_pylist()
                k = bisect_left(dials, dial)
                while k < len(dials) and dials[k] == dial:
                    if t.column("Numerator")[k].as_py() == r[2]:
                        return Fraction(t.column("coeff_num")[k].as_py(), t.column("coeff_den")[k].as_py())
                    k += 1
            return Fraction(0)
        for g in range(md.num_row_groups):
            st = md.row_group(g).column(ci).statistics
            if st is None or not (st.min <= dial <= st.max):
                continue
            t = f.read_row_group(g)
            dials = t.column("Dial").to_pylist()
            k = bisect_left(dials, dial)
            if k < len(dials) and dials[k] == dial:
                cs = t.column("Coefficients")[k].as_py()
                ns = t.column("Numerators")[k].as_py().split(";")
                if r[2] in ns:
                    return COEFF_DECODE_ALL[cs[ns.index(r[2])]]
            return Fraction(0)
        return Fraction(0)


# ------------------------------------------------------------------ commands

def cmd_enumerate(o):
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    maxL = int(o.get("max-loop", 12))
    tries = int(o.get("tries", 24))
    seen = {}
    stats = {"multisets": 0, "unrealised": 0, "sampled_only": 0, "several_arrangements": 0}
    t0 = time.time()
    for m in range(4, (maxL + 4) // 2 + 1):
        for mult in multisets(m, maxL + 4):
            rs = realisations(m, mult, tries=tries)
            stats["multisets"] += 1
            stats["unrealised"] += not rs
            stats["sampled_only"] += bool(pairwise_crossing_triples(m, mult))
            stats["several_arrangements"] += len(rs) > 1
            for dg, r in rs.items():
                fg = r["fg"]
                spec = {"m": m, "mult": {f"{a},{b}": k for (a, b), k in sorted(mult.items())},
                        "tiles": r["tiles"], "prediction": str(r["prediction"]),
                        "sampled_only": bool(pairwise_crossing_triples(m, mult))}
                e = seen.setdefault(dg.hex(), {"loop": fg.n - 4, "adj": sorted([list(k), v] for k, v in fg.adj.items()),
                                               "constructions": []})
                if spec not in e["constructions"]:
                    e["constructions"].append(spec)
        print(f"m = {m}: {len(seen)} distinct f-graphs so far, {time.time() - t0:.0f} s", flush=True)
    print(json.dumps(stats), "-- complete" if not stats["sampled_only"] and not stats["unrealised"] else
          "-- INCOMPLETE: some multisets rest on sampling (a pairwise-crossing triple) or were not realised")
    json.dump({"max_loop": maxL, "tries": tries, "stats": stats, "fgraphs": seen}, open(o["out"], "w"), indent=0)


def cmd_check(o):
    data = json.load(open(o["in"]))
    truth = Truth(l13=o.get("l13"))
    rows = []
    for dg, e in sorted(data["fgraphs"].items(), key=lambda kv: (kv[1]["loop"], kv[0])):
        adj = {tuple(k): v for k, v in e["adj"]}
        fg = FGraph(max(max(k) for k in adj), adj)
        preds = sorted({c["prediction"] for c in e["constructions"]})
        c, how = truth.coeff(fg)
        rows.append({"digest": dg, "loop": e["loop"], "predictions": preds,
                     "coefficient": None if c is None else str(c), "source": how,
                     "agree": None if c is None else (len(preds) == 1 and Fraction(preds[0]) == c),
                     "constructions": e["constructions"]})
    by = {}
    for r in rows:
        k = by.setdefault(r["loop"], {"fgraphs": 0, "agree": 0, "disagree": 0, "no_data": 0})
        k["fgraphs"] += 1
        k["agree" if r["agree"] else "no_data" if r["agree"] is None else "disagree"] += 1
    rep = {"by_loop": by, "disagreements": [r for r in rows if r["agree"] is False], "rows": rows}
    json.dump(rep, open(o["out"], "w"), indent=1)
    print(json.dumps({"by_loop": by, "n_disagree": len(rep["disagreements"])}, indent=1))
    # the exit status: 0 iff the disagreements are exactly the expected ones (--expect-disagree=<digest prefixes>) and
    # every f-graph has a coefficient (unless --allow-no-data)
    want = [h for h in o.get("expect-disagree", "").split(",") if h]
    got = [r["digest"] for r in rep["disagreements"]]
    matched = [[g for g in got if g.startswith(h)] for h in want]     # one-to-one: each prefix one disagreement
    ok = len(got) == len(want) and all(len(m) == 1 for m in matched) and len({m[0] for m in matched}) == len(want)
    nodata = sum(k["no_data"] for k in by.values())
    if not ok:
        print(f"FAIL: disagreements {[g[:12] for g in got]}, expected {want}")
    if nodata and "allow-no-data" not in o:
        print(f"FAIL: {nodata} f-graph(s) without a coefficient")
    return 0 if ok and (not nodata or "allow-no-data" in o) else 1


def cmd_local(o):
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.highlights import highlight_orbits
    from bootstrap_rules.pinch import pinch_double_triangle
    from bootstrap_rules.symmetry import graph_key
    from bootstrap_rules.unpinch import unpinch
    data = json.load(open(o["in"]))
    data = data.get("fgraphs", data)
    key = [k for k in data if k.startswith(o["digest"])]
    if len(key) != 1:
        raise SystemExit(f"{len(key)} f-graphs match {o['digest']}")
    adj = {tuple(k): v for k, v in data[key[0]]["adj"]}
    fg = FGraph(max(max(k) for k in adj), adj)
    me = cert_digest(graph_key(fg)[0])
    truth = Truth(l13=o["l13"])
    _, orbs = highlight_orbits(fg, "double_triangle")
    eqs = []
    for orb in orbs:
        img = pinch_double_triangle(fg, orb.rep)
        if img.double_pole or not img.connected:
            kind, rhs = "double pole or disconnected", Fraction(0)
        elif not img.planar:
            kind, rhs = "non-planar", Fraction(0)
        else:
            kind, rhs = "planar", truth.coeff(img.fg)[0]
        terms, rep_ = {}, {}
        for cand, _, _, c in unpinch(img.fg, img.apex, img.wings):
            d = cert_digest(graph_key(cand)[0])
            terms[d] = terms.get(d, Fraction(0)) + c
            rep_[d] = cand
        vals = {d: truth._l13(rep_[d]) for d in terms}
        lhs = sum(terms[d] * vals[d] for d in terms)
        eqs.append({"image": kind, "rhs": str(rhs), "self_weight": str(terms.get(me)), "holds": lhs == rhs,
                    "members": [{"digest": d.hex(), "weight": str(terms[d]), "value": str(vals[d]),
                                 "self": d == me, "adj": sorted([list(k), v] for k, v in rep_[d].adj.items())}
                                for d in sorted(terms, key=lambda d: (vals[d] == 0, d))]})
        print(f"{kind:>28}: rhs {rhs}, {len(terms)} members ({sum(v != 0 for v in vals.values())} nonzero in the "
              f"file), self weight {terms.get(me)}, LHS {lhs} -> {'holds' if lhs == rhs else 'FAILS'}", flush=True)
    json.dump({"fgraph": me.hex(), "value": str(truth._l13(fg)), "equations": eqs}, open(o["out"], "w"), indent=1)
    if not all(e["holds"] for e in eqs):
        print("FAIL: an equation does not hold")
        return 1
    return 0


# ------------------------------------------------------------------ the paper's own figures, read back

PAPER_FIGURES = ROOT / "external" / "arXiv-2503.15593" / "figures"     # scripts/fetch_external.sh


def paper_figure_source(name):
    """The TikZ source of one of the paper's figures: its LaTeXiT payload (a zlib'd plist, base64, in the PDF)."""
    import base64
    import re
    import zlib
    b = (PAPER_FIGURES / f"{name}.pdf").read_bytes()
    for mt in re.finditer(rb"stream\r?\n(.*?)endstream", b, re.S):
        try:
            s = zlib.decompress(mt.group(1)).decode("latin1")
        except zlib.error:
            continue
        mm = re.search(r'<latexit sha1_base64="[^"]*">(.*?)</latexit>', s, re.S)
        if mm:
            src = zlib.decompress(base64.b64decode(mm.group(1))[4:]).decode("utf8", "replace")
            i, j = src.find(r"\begin{tikzpicture}"), src.find(r"\end{tikzpicture}")
            return src[i:j + len(r"\end{tikzpicture}")]
    raise ValueError(f"{name}: no LaTeXiT source")


def paper_figure(name):
    """One of the paper's fishnet figures as drawn: -> (FGraph, frame, extra) with `frame` the outer polygon's vertices
    in angular order (the corners of the convex hull) and `extra` the diagonals (a, b) of the frame indices that
    carry a numerator, one entry per numerator line. Every \\draw[...line] path made of `--` segments is a chain of
    denominators (dline, hrline, hgline, ...; a highlight redrawn over a dline is one edge, denominators being
    simple); every dotted \\draw[n...line] `to` is one numerator; fills (draw=none) are skipped."""
    import re
    # TeX comments are not drawing (review round 2): drop everything after an unescaped %
    src = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in paper_figure_source(name).split("\n"))
    known = re.compile(r"\\draw\[(?:draw=none[^\]]*|[a-z]+)\]")
    for cmd in re.findall(r"\\draw\[[^\]]*\]", src):
        if not known.fullmatch(cmd):
            raise ValueError(f"{name}: unsupported drawing command {cmd}")
    xy = {int(v): (float(x), float(y))
          for v, x, y in re.findall(r"\\coordinate\(v(\d+)\)\s*at\s*\(([-\d.]+),\s*([-\d.]+)\)", src)}
    adj = {}
    for style, path in re.findall(r"\\draw\[([a-z]+)\]((?:\(v\d+\)(?:--|\s*to\s*(?:\[[^\]]*\])?\s*))+\(v\d+\))", src):
        vs = [int(v) for v in re.findall(r"\(v(\d+)\)", path)]
        if style.startswith("n"):
            assert len(vs) == 2, (name, path)
            e = tuple(sorted(vs))
            adj[e] = adj.get(e, 0) - 1
        else:
            for a, b in zip(vs, vs[1:]):
                e = tuple(sorted((a, b)))
                if adj.get(e, 0) < 0:
                    raise ValueError(f"{name}: {e} is both a numerator and a denominator")
                adj[e] = 1
    n = max(xy)
    assert sorted(xy) == list(range(1, n + 1)), name
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    hull = []                                      # Andrew's monotone chain: strict corners only
    for seq in (sorted(xy, key=lambda v: xy[v]), sorted(xy, key=lambda v: xy[v], reverse=True)):
        part = []
        for v in seq:
            while len(part) >= 2 and cross(xy[part[-2]], xy[part[-1]], xy[v]) <= 1e-9:
                part.pop()
            part.append(v)
        hull += part[:-1]
    cx, cy = sum(xy[v][0] for v in hull) / len(hull), sum(xy[v][1] for v in hull) / len(hull)
    frame = sorted(hull, key=lambda v: math.atan2(xy[v][1] - cy, xy[v][0] - cx))
    idx = {v: k for k, v in enumerate(frame)}
    extra = sorted(tuple(sorted((idx[a], idx[b]))) for (a, b), k in adj.items() if k < 0 for _ in range(-k))
    return FGraph(n, adj), frame, extra


# ------------------------------------------------------------------ the figure, in the paper's style

# the paper's figure preamble (its LaTeXiT sources, e.g. figures/m6ex1.pdf; colours from header_data.tex)
TIKZ_PREAMBLE = r"""\definecolor{hblue}{rgb}{0,0,0.575}
\definecolor{hred}{rgb}{0.575,0.0,0.225}
\definecolor{hgreen}{rgb}{0.0,0.4,0.2}
\definecolor{hteal}{rgb}{0.0,0.545,0.7451}
\tikzset{dline/.style={black,line width=0.6pt,line cap=round,rounded corners=1pt}}
\tikzset{hrline/.style={hred,line width=0.6pt,line cap=round,rounded corners=1pt}}
\tikzset{bdot/.style={fill=black,circle,minimum size=0.25*10,inner sep=0}}
\tikzset{nline/.style={hred,line width=0.6pt,dotted,line cap=round,rounded corners=0.2pt}}
"""


def tikz_picture(m, mult, numerators=None, fill=True, colours=("hblue", "hteal", "hred", "hgreen"), rotate=0.0,
                 scale=1.0, expect=None, eps=1e-7, tau=1e-4, tutte=True):
    """One fishnet as a tikzpicture in the paper's style: the frame and the anti-prism's threads black, the added
    threads hred, the numerators dotted hred chords, the non-triangular tiles filled (h-colour!50, opacity 0.7) in
    the order of `colours`, larger tiles first, then by the tiles' centroid angle. The regular polygon is tried first, then small jitters; the
    drawn signed graph (denominator and the numerators actually drawn) must have the digest `expect` (if given). The drawing is the realisation's Tutte embedding
    (`tutte`), or the straight-line realisation itself. -> (tikz source, [(p, colour)] of the filled tiles)."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    base = base_counts(m)
    if numerators is None:
        numerators = {d: k - base.get(d, 0) for d, k in mult.items() if k > base.get(d, 0)}

    def drawn(r):
        """The signed graph the picture shows: the realisation's denominator with `numerators` (review round 2:
        an override of the numerators is checked too, not just the construction)."""
        adj = {(v + 1, w + 1): 1 for v, w in r["edges"]}
        for (a, b), k in numerators.items():
            adj[(a + 1, b + 1)] = adj.get((a + 1, b + 1), 0) - k
        return FGraph(len(r["pts"]), adj)
    r = None
    for k in range(200):
        r = realise(m, mult, random.Random(k), jitter=0.0 if k == 0 else 0.04, tau=tau, eps=eps)
        if r is not None and (expect is None or cert_digest(graph_key(drawn(r))[0]).hex().startswith(expect)):
            break
        r = None
    if r is None:
        raise ValueError("no drawable realisation")
    if tutte:
        # Tutte's barycentric embedding: the frame on the regular polygon, every inner vertex at the mean of its
        # neighbours (planar, with the realisation's faces, for a 3-connected graph); Gauss-Seidel to convergence
        nbrs = [[w for w in r["rot"][v]] for v in range(len(r["pts"]))]
        xy = [(math.cos(2 * math.pi * v / m), math.sin(2 * math.pi * v / m)) for v in range(m)] + list(r["pts"][m:])
        for _ in range(5000):
            delta = 0.0
            for v in range(m, len(xy)):
                nx = sum(xy[w][0] for w in nbrs[v]) / len(nbrs[v])
                ny = sum(xy[w][1] for w in nbrs[v]) / len(nbrs[v])
                delta = max(delta, abs(nx - xy[v][0]) + abs(ny - xy[v][1]))
                xy[v] = (nx, ny)
            if delta < 1e-12:
                break
    else:
        xy = r["pts"]
    c, s_ = math.cos(math.radians(rotate)), math.sin(math.radians(rotate))
    pts = [(scale * (c * x - s_ * y), scale * (s_ * x + c * y)) for x, y in xy]
    out = [r"\begin{tikzpicture}[baseline=-2.0pt,scale=1]"]
    out += [rf"\coordinate(v{v + 1})at({x:.3f},{y:.3f});" for v, (x, y) in enumerate(pts)]
    filled = []
    if fill:
        tiles = [f for k, f in enumerate(r["faces"]) if k != r["outer"] and len(f) > 3]
        def ang(f):
            cx, cy = sum(pts[v][0] for v in f) / len(f), sum(pts[v][1] for v in f) / len(f)
            return math.atan2(cy, cx) % (2 * math.pi)
        for f, col in zip(sorted(tiles, key=lambda f: (-len(f), ang(f))), itertools.cycle(colours)):
            out.append(rf"\draw[draw=none,line width=0,fill={col}!50,opacity=0.7]"
                       + "--".join(f"(v{v + 1})" for v in f) + ";")
            filled.append((len(f), col))
    for (v, w), dj in sorted(r["edges"].items()):
        added = dj is not None and dj[1] >= base.get(dj[0], 0)
        out.append(rf"\draw[{'hrline' if added else 'dline'}](v{v + 1})--(v{w + 1});")
    for (a, b), k in sorted(numerators.items()):
        bends = [10] if k == 1 else [7 * (2 * j - k + 1) for j in range(k)]
        for bd in bends:
            out.append(rf"\draw[nline](v{a + 1})to [bend {'left' if bd >= 0 else 'right'}={abs(bd)}](v{b + 1});")
    out.append(rf"\foreach\n in{{1,...,{len(pts)}}}{{\node[bdot]at(v\n){{}};}}")
    out.append(r"\end{tikzpicture}")
    return "\n".join(out), filled


def cmd_tikz(o):
    """--m=6 --add=0-3,1-4 [--numerators=0-4,1-3] [--nofill] [--rotate=deg] [--expect=<hex>] --out=<.tex snippet>"""
    m = int(o["m"])
    mult = base_counts(m)
    for t in filter(None, o.get("add", "").split(",")):
        a, b = map(int, t.split("-"))
        d = (min(a, b), max(a, b))
        mult[d] = mult.get(d, 0) + 1
    num = None
    if "numerators" in o:
        num = {}
        for t in o["numerators"].split(","):
            a, b = map(int, t.split("-"))
            num[(min(a, b), max(a, b))] = num.get((min(a, b), max(a, b)), 0) + 1
    src, filled = tikz_picture(m, mult, numerators=num, fill="nofill" not in o, rotate=float(o.get("rotate", 0)),
                               expect=o.get("expect"))
    open(o["out"], "w").write(src + "\n")
    print(json.dumps({"filled": filled}))


def main(argv):
    cmd = argv[0]
    o = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in argv[1:] if a.startswith("--"))
    return {"enumerate": cmd_enumerate, "check": cmd_check, "local": cmd_local, "tikz": cmd_tikz}[cmd](o) or 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
