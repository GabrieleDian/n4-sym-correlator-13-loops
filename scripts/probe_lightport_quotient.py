"""Exhaustive test of the LIGHT-PORT τ-quotient conjecture (§5g / notes
§10.1): for every connected-image fibre with unbalanced but light apex
numerator (some port negative, all ports N >= -1), is the planar move
graph Γ_E connected modulo τ?

Context: the τ-quotient statement is a THEOREM for balanced fibres
(§5e shrink-normalization) and FALSE in general — all known
counterexamples (the 22 §5f sideways fibres at 9->8 and the §5e dataset
fibre at 7->6) carry a heavy port N <= -2. This probe scans EVERY
unbalanced light-port fibre of a pair (both sectors, dedup by image
cert digest), enumerates the full split lattice by classes (M-G1
machinery), builds Γ_E on the emitted splits, quotients by τ and counts
components.

Counting note: workers dedup fibres by image cert digest per CHUNK, so
the printed fibre totals are instances (a fibre spanning chunks counts
more than once — harmless for a 0-exception claim); counterexamples are
deduplicated exactly by digest in the evidence JSON
("counterexamples_unique").

Usage: python scripts/probe_lightport_quotient.py <L> [--procs=P]
"""

import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _e(a, b):
    return (a, b) if a < b else (b, a)


def emitted_splits(fg, u, v, wings):
    """All emitted (planar) splits of the fibre as mv-vectors over the
    ports, plus the port list and N — via the class DFS."""
    from bootstrap_rules.graph import FGraph

    w1, w2 = sorted(wings)
    dt_edges = [_e(a, b) for a in (u, v) for b in (w1, w2)] + [_e(u, v)]
    n = fg.n
    others = [x for x in range(1, n + 1) if x not in (u, v, w1, w2)]
    fixed = {e: m for e, m in fg.adj.items() if u not in e and v not in e}
    for e in dt_edges:
        fixed[e] = 1
    fixed_solid = [e for e, m in fixed.items() if m > 0]
    N = {x: fg.adj.get(_e(u, x), 0) + fg.adj.get(_e(v, x), 0)
         for x in others}

    opts = []
    for x in others:
        Nx = N[x]
        if Nx >= 2:
            opts.append([('b', 1, 0)])
        elif Nx == 1:
            opts.append([('v', 1, 0), ('u', 0, 0)])
        else:
            opts.append([('v', 1, 0), ('u', Nx - 1, 0), ('n', 0, Nx)])
    k = len(others)
    max_p = [0] * (k + 1)
    min_pf = [0] * (k + 1)
    for i in range(k - 1, -1, -1):
        max_p[i] = max_p[i + 1] + max(o[1] for o in opts[i])
        min_pf[i] = min_pf[i + 1] + min(o[1] + o[2] for o in opts[i])

    out = []
    sides = [None] * k

    def emit_class(p):
        solid = list(fixed_solid)
        mv_side = {}
        free = []
        for i, x in enumerate(others):
            s = sides[i]
            if s == 'v':
                solid.append(_e(v, x))
                mv_side[x] = 1
            elif s == 'u':
                solid.append(_e(u, x))
                mv_side[x] = N[x] - 1
            elif s == 'b':
                solid.append(_e(u, x))
                solid.append(_e(v, x))
                mv_side[x] = 1
            else:
                free.append(x)
        sk = FGraph(n, {e: 1 for e in solid})
        if not (sk.is_solid_planar() and sk.is_solid_connected()):
            return
        target = 1 - p
        lo_suf = [0] * (len(free) + 1)
        for i in range(len(free) - 1, -1, -1):
            lo_suf[i] = lo_suf[i + 1] + N[free[i]]

        def rec(i, rem):
            if i == len(free):
                out.append(tuple(mv_side.get(x, 0) for x in others))
                return
            x = free[i]
            lo = max(N[x], rem)
            hi = min(0, rem - lo_suf[i + 1])
            for mvx in range(lo, hi + 1):
                mv_side[x] = mvx
                rec(i + 1, rem - mvx)
            mv_side.pop(x, None)

        rec(0, target)

    def dfs(i, p, freeN):
        if i == k:
            if p >= 1 and p + freeN <= 1:
                emit_class(p)
            return
        if p + max_p[i] < 1:
            return
        if p + freeN + min_pf[i] > 1:
            return
        for s, dp, df in opts[i]:
            sides[i] = s
            dfs(i + 1, p + dp, freeN + df)
        sides[i] = None

    dfs(0, 0, 0)
    return others, N, out


def quotient_components(others, N, splits):
    """Component sizes (in τ-orbits) of Γ_E / τ on the emitted splits."""
    idx = {s: i for i, s in enumerate(splits)}
    parent = list(range(len(splits)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    k = len(others)
    tau_of = {}
    for s in splits:
        # single-move neighbours: +1 at position i, -1 at position j
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                t = list(s)
                t[i] += 1
                t[j] -= 1
                t = tuple(t)
                o = idx.get(t)
                if o is not None:
                    union(idx[s], o)
        # τ
        tau = tuple(N[x] - m for x, m in zip(others, s))
        o = idx.get(tau)
        assert o is not None, "tau not closed on emitted set"
        tau_of[idx[s]] = o
        union(idx[s], o)
    comps = {}
    for i in range(len(splits)):
        comps.setdefault(find(i), set()).add(i)
    # size in τ-orbits: pairs count once, τ-fixed splits once
    sizes = []
    for c in comps.values():
        orbits = {frozenset({i, tau_of[i]}) for i in c}
        sizes.append(len(orbits))
    return sorted(sizes, reverse=True)


_G = {}


def _chunk(rng):
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.highlights import highlight_orbits
    from bootstrap_rules.pinch import pinch_double_triangle

    dL = _G["dL"]
    stats = Counter()
    bad = []
    seen = set()
    for gi in rng:
        fg = dL.fgraphs[gi]
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            shared, wings = o.rep
            u, v = sorted(shared)
            w = tuple(sorted(wings))
            img = pinch_double_triangle(fg, o.rep)
            if img.double_pole or not img.connected:
                continue
            # light + unbalanced filter on the ports
            mn = min((m for e, m in img.fg.adj.items() if img.apex in e),
                     default=0)
            if mn != -1:
                continue                    # balanced (0) or heavy (<=-2)
            d = cert_digest(img.cert)
            if d in seen:
                continue
            seen.add(d)
            others, N, splits = emitted_splits(fg, u, v, w)
            sizes = quotient_components(others, N, splits)
            nc = len(sizes)
            sector = "dataset" if img.planar else "sideways"
            stats[(sector, nc)] += 1
            if nc != 1:
                bad.append({"graph": gi, "u": u, "v": v, "wings": list(w),
                            "sector": sector, "n_splits": len(splits),
                            "comp_tau_orbit_sizes": sizes,
                            "digest": d.hex()})
    return stats, bad


def main(L, procs):
    from bootstrap_rules.datasets import load_loop

    dL = load_loop(L)
    _G["dL"] = dL
    chunks = [range(s, min(s + 50, len(dL)))
              for s in range(0, len(dL), 50)]
    stats = Counter()
    bad = []
    with Pool(procs) as pool:
        for k, (st, b) in enumerate(pool.imap_unordered(_chunk, chunks)):
            stats.update(st)
            bad.extend(b)
            if (k + 1) % 40 == 0 or k + 1 == len(chunks):
                print(f"  {k + 1}/{len(chunks)} chunks, "
                      f"{sum(stats.values())} light-port unbalanced "
                      f"fibres, {len(bad)} disconnected quotients",
                      flush=True)
    print(f"pair {L}->{L - 1}: (sector, #quotient components) census: "
          f"{dict(sorted(stats.items()))}")
    if bad:
        import json
        uniq = {}
        for r in bad:
            uniq.setdefault(r["digest"], r)
        ev = Path(os.environ.get("N4_WORK", Path(__file__).resolve().parents[1] / "work")) / \
            f"lightport_quotient_L{L}.json"
        ev.parent.mkdir(parents=True, exist_ok=True)
        ev.write_text(json.dumps({
            "pair": f"{L}->{L - 1}", "engine": "nauty",
            "n_fibre_instances": sum(stats.values()),
            "census_instances": {f"{k[0]},{k[1]}": v
                                 for k, v in sorted(stats.items())},
            "n_unique_counterexamples": len(uniq),
            "counterexamples": bad,
            "counterexamples_unique": sorted(uniq.values(),
                                             key=lambda r: r["digest"]),
        }, indent=1))
        pinned = [r for r in uniq.values()
                  if 1 in r["comp_tau_orbit_sizes"]]
        print(f"COUNTEREXAMPLES: {len(uniq)} unique fibres "
              f"({len(bad)} instances) -> {ev.name}; unique with a "
              f"PINNED tau-orbit (quotient comp of size 1): "
              f"{len(pinned)}")
        for rec in list(uniq.values())[:10]:
            print(f"  {rec}")
        print("LIGHT-PORT CONJECTURE FALSIFIED")
    else:
        print("LIGHT-PORT QUOTIENT CONNECTED — 0 exceptions")
    return len(bad)


if __name__ == "__main__":
    L = int(sys.argv[1])
    procs = next((int(a.split("=")[1]) for a in sys.argv
                  if a.startswith("--procs=")), 1)
    sys.exit(1 if main(L, procs) else 0)
