"""What A_9 rests on (paper, section 8): the first step of ap_local.py's eighteen-point system with every thirteen-loop
coefficient left as an unknown.

    python ap_inputs.py --D=<run dir> --dtless=<dtless_final.json> [--procs=N] --out=<out.json>

1. The anti-prism's cusp equation and those of its members not found to vanish are generated as in ap_local.py, with a
   symbol in place of every thirteen-loop coefficient. The computed coefficients choose which members are opened, as in
   the run, and are otherwise not used before point 4.
2. The rung rule on every graph found, as equalities c(graph) = x(image), or 0 for a non-planar image. Each distinct
   (graph, image) is checked to be a cusp equation: the fibre of the corresponding double triangle is opened and must
   have the graph as its only member, with weight one and that image.
3. Everything but A_9 and the five coefficients x_1..x_5 is eliminated modulo two primes. Exactly one relation must
   remain, A_9 = -2 x_1 + (48/5) x_2 + x_3 + x_4 + 3 x_5.
4. The five coefficients in the computed vector, their connectivity, their double triangles and their rung images, and
   the resulting A_9.

Exit status 0 requires every check of 2 and 3 to hold, and A_9 = 132.
"""
import json
import os
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction as F
from multiprocessing import get_context

import numpy as np

os.environ.setdefault("BOOTSTRAP_RULES_ENGINE", "nauty")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import ap_local as ap  # noqa: E402  (puts src/, scripts/ and the harness on sys.path)
from ap_local import Aff, Refusal, W, g10  # noqa: E402
import pipeline_prototype as pp  # noqa: E402
from antiprism_probe import antiprism  # noqa: E402
from bootstrap_rules.canonical import cert_digest  # noqa: E402
from bootstrap_rules.graph import FGraph  # noqa: E402
from bootstrap_rules.pinch import pinch_double_triangle  # noqa: E402
from bootstrap_rules.rules.square import apply_square, square_faces  # noqa: E402
from bootstrap_rules.symmetry import graph_key  # noqa: E402

FIVE = ["b33600528ada6bb2b2a9a92e2646ef4a", "0404d6ea6f1c9dd4f8438e5928902d81", "c80d4786b93bbf16fcfa7757c868b6ca",
        "6cd8320e4b1c2d2bd6f4827ecdad4dc4", "dc4895b94acf1a5194475757dcd9b49e"]
WANT = [F(-2), F(48, 5), F(1), F(1), F(3)]                    # A_9 = sum WANT_i x_i
PRIMES = (2147483647, 2147483629)
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)


class Symbol:
    """every thirteen-loop coefficient is the symbol s: a record's right-hand side is then its image's weight"""

    def value(self, d):
        return Aff(0, 1, 0)


def graph(sp):
    return FGraph(*pp.unpack_spec(sp))


def digest(fg):
    return cert_digest(graph_key(fg)[0])


def rungs(arg):
    """the rung rule on one graph: its digest, {image digest (None: non-planar): one (centre, corner, opposite corners)},
    and the number of configurations. The double triangle whose shared edge joins the centre to a corner has that image."""
    d, sp = arg
    fg, out, n = graph(sp), {}, 0
    for z, cyc in square_faces(fg):
        mv = apply_square(fg, z, cyc)
        if mv.double_pole:
            continue
        n += 1
        out.setdefault(digest(mv.fg_image) if mv.planar else None, (z, cyc))
    return d, out, n


def is_cusp_equation(arg):
    """the fibre of the double triangle (centre, corner; the two neighbouring corners): one member, the graph itself,
    with weight one, and the rung rule's image"""
    d, sp, im, (z, (u1, u2, u3, u4)) = arg
    img = pinch_double_triangle(graph(sp), (frozenset((z, u2)), frozenset((u1, u3))))
    if img.double_pole or not img.connected:
        return False
    got = digest(img.fg) if img.planar else None
    key = cert_digest(img.cert)
    u, v = sorted((z, u2))
    (rkey, digs, auts, rhs, _specs, _), _ = pp._open_job((key, sp, (u, v, tuple(sorted((u1, u3))))))
    r = g10.parse_val(rhs)
    # sum_members c / |stab| = c(image) / |stab(image)|: weight one is the ratio of the two orders
    weight = r.s * int(auts[0]) == 1 if im is not None else r.zero()
    return rkey == key and got == im and len(auts) == 1 and bytes(digs[:16]) == d and weight


def eliminate(rows, keep, p):
    """rows {variable: value mod p}; the relations left among `keep` when every other variable is eliminated"""
    ks = set(keep)
    while True:                                          # a variable in a single row: that row only defines it
        c = Counter(k for r in rows for k in r if k not in ks)
        left = [r for r in rows if not any(c[k] == 1 for k in r if k not in ks)]
        if len(left) == len(rows):
            break
        rows = left
    cols = sorted({k for r in rows for k in r} - ks, key=repr) + list(keep)
    ix = {k: j for j, k in enumerate(cols)}
    B = np.zeros((len(rows), len(cols)), dtype=np.int64)
    for i, r in enumerate(rows):
        for k, v in r.items():
            B[i, ix[k]] = v
    rank, out, nk = 0, [], len(keep)
    for j in range(len(cols)):
        if rank == len(rows):
            break
        nz = np.flatnonzero(B[rank:, j])
        if not len(nz):
            continue
        i = rank + nz[0]
        B[[rank, i]] = B[[i, rank]]
        B[rank] = B[rank] * pow(int(B[rank, j]), -1, p) % p
        for s in np.flatnonzero(B[rank + 1:, j]) + rank + 1:
            B[s, j:] = (B[s, j:] - B[s, j] * B[rank, j:]) % p
        if j >= len(cols) - nk:
            out.append(B[rank, -nk:].tolist())
        rank += 1
    return B.shape, rank, out


def images(arg):
    """those of the five graphs that are an image of this one, under the rung rule or a pinch"""
    from bootstrap_rules.highlights import raw_double_triangles
    fg, out, want = graph(arg), {}, {bytes.fromhex(h) for h in FIVE}
    for im in [apply_square(fg, z, c).fg_image for z, c in square_faces(fg)] \
            + [pinch_double_triangle(fg, r).fg for r in raw_double_triangles(fg)]:
        if not im.has_double_pole() and im.is_solid_planar():
            k = digest(im)
            if k in want:
                out[k] = (im.n, sorted(im.adj.items()))
    return out


def main(argv):
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    if not {"D", "dtless", "out"} <= set(o):
        raise SystemExit(__doc__)
    procs, ctx, out = int(o.get("procs", os.cpu_count() or 1)), get_context("fork"), {}
    real = ap.FinalValues(o["D"], json.load(open(o["dtless"]))["system"]["determined_dtless"])
    pp._prev_coeff, pp._oracle = g10._prev, g10._oracle_sym

    class Shim:
        fgraphs, coeffs = [], []
    pp._G.clear()
    pp._G.update(dlm1=Shim(), known=frozenset())
    W["values"] = Symbol()

    # 1. the first step's cusp equations
    A = antiprism(9)
    dA, spA = digest(A), pp.pack_spec(A.n, sorted(A.adj.items()))
    spec, rows, opened = {dA: spA}, [], set()

    def take(res):
        (key, digs, auts, rhs, specs, _), imd, _, _ = res
        if key in opened:
            raise Refusal(f"key {key.hex()} opened twice")
        opened.add(key)
        spec.update(specs)
        r = g10.parse_val(rhs)
        if r.c != 0 or r.l != 0 or (imd is None and r.s != 0):
            raise Refusal(f"key {key.hex()}: right-hand side {rhs}")
        rows.append(([(digs[16 * i:16 * i + 16], int(a)) for i, a in enumerate(auts)], r.s, imd))

    (k0, rep0), = g10._w_survey((dA, spA))[1]
    take(g10._w_open((k0, spA, rep0)))
    mem = [d for d, _ in rows[0][0]]
    rel, nconf = {}, 0
    with ctx.Pool(procs) as pool:
        for d, im, n in pool.imap_unordered(rungs, [(d, spec[d]) for d in mem], 4):
            rel[d], nconf = im, nconf + n
    front = [d for d in mem if None not in rel[d] and (not rel[d] or any(not real.value(x).zero() for x in rel[d]))]
    reps = {}
    with ctx.Pool(procs) as pool:
        for d, orbs in pool.imap(g10._w_survey, [(d, spec[d]) for d in sorted(front)], 1):
            for k, rp in orbs:
                if k not in opened:
                    reps.setdefault(k, (d, rp))
    pp._G["known"] = frozenset(spec)
    with ctx.Pool(procs) as pool:
        for x in pool.imap_unordered(g10._w_open, [(k, spec[d], rp) for k, (d, rp) in sorted(reps.items())], 2):
            take(x)
    out["first_step"] = {"members": len(mem), "opened": len(front), "cusp_equations": len(rows), "graphs": len(spec)}
    say("first step:", out["first_step"])

    # 2. the rung rule on every graph, each use checked to be a cusp equation
    with ctx.Pool(procs) as pool:
        for d, im, n in pool.imap_unordered(rungs, [(d, s) for d, s in spec.items() if d not in rel], 32):
            rel[d], nconf = im, nconf + n
    pp._G["known"] = frozenset(spec)
    tasks = [(d, spec[d], im, rp) for d in sorted(rel) for im, rp in rel[d].items()]
    good = 0
    with ctx.Pool(procs) as pool:
        for ok in pool.imap_unordered(is_cusp_equation, tasks, 16):
            good += ok
    xs = {i for im in rel.values() for i in im if i} | {r[2] for r in rows if r[2]}
    out["rung_rule"] = {"configurations": nconf, "distinct": len(tasks), "single_member_cusp_equations": good}
    out["thirteen_loop_unknowns"] = len(xs)
    say("rung rule:", out["rung_rule"], "| thirteen-loop unknowns:", len(xs))

    # 3. the elimination, after merging the variables the rung rule equates
    par = {}

    def find(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for d, ims in rel.items():
        for i in ims:
            par[find(("g", d))] = find("ZERO" if i is None else ("x", i))
    keep = [find(("g", dA))] + [find(("x", bytes.fromhex(h))) for h in FIVE]
    distinct = len(set(keep)) == 6 and find("ZERO") not in keep
    out["elimination"] = []
    relation = distinct
    for p in PRIMES:
        mod = lambda x: x.numerator * pow(x.denominator, -1, p) % p  # noqa: E731
        M = []
        for terms, w, imd in rows:
            r = defaultdict(int)
            for d, a in terms:
                r[find(("g", d))] += pow(a, -1, p)       # the record holds the order of the stabiliser
            if imd:
                r[find(("x", imd))] -= mod(w)
            r.pop(find("ZERO"), None)
            r = {k: v % p for k, v in r.items() if v % p}
            if r:
                M.append(r)
        shape, rank, left = eliminate(M, keep, p)
        ok = left == [[1] + [mod(-c) for c in WANT]]
        relation = relation and ok
        out["elimination"].append({"prime": p, "rows": len(M), "matrix": list(shape), "rank": rank,
                                   "relations_left": len(left), "is_the_paper_relation": ok})
        say(out["elimination"][-1])

    # 4. the five coefficients
    import networkx as nx
    from bootstrap_rules.highlights import raw_double_triangles
    found = {}
    with ctx.Pool(procs) as pool:
        for f in pool.imap_unordered(images, list(spec.values()), 32):
            found.update(f)
    vals, out["five"] = [], []
    for h in FIVE:
        k = bytes.fromhex(h)
        r = real.row(k)
        if r is None or k not in found:
            raise Refusal(f"{h}: not in the thirteen-loop vector, or not an image of the first step's graphs")
        fg = FGraph(found[k][0], dict(found[k][1]))
        if digest(fg) != k:
            raise Refusal(f"{h}: the graph found is another one")
        vals.append(real.value(k).c)
        out["five"].append({"digest": h, "value": str(vals[-1]),
                            "connectivity": nx.node_connectivity(nx.Graph([e for e, m in fg.adj.items() if m > 0])),
                            "double_triangles": len(raw_double_triangles(fg)),
                            "rung_images": sum(1 for z, c in square_faces(fg) if not apply_square(fg, z, c).double_pole)})
        say(out["five"][-1])
    a9 = sum(c * v for c, v in zip(WANT, vals))
    out["A_9"] = str(a9)
    out["pass"] = bool(relation and good == len(tasks) > 0 and a9 == 132)
    out["wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open(o["out"], "w"), indent=1)
    say("A_9 =", a9, "->", "PASS" if out["pass"] else "FAIL")
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
