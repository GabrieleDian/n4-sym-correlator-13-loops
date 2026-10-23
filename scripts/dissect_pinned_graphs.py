"""Cross-DT conspiracy dissection (notes §12.1): for every PINNED
τ-orbit in a bad fibre (the 3 light-dataset + 4 heavy fibres at 9->8),
materialize the pinned split's GRAPH, locate it in the dataset, and find
what un-pins it — the other DTs whose fibres give it planar non-mirror
neighbours — classifying each un-pinning fibre (sector, mu_a, min port,
balanced?).

The conspiracy (measured, L <= 10): such a graph always has at least one
un-pinning DT, which is why LP stays exact globally even though the
per-fibre property (P) fails in these fibres.

Usage: python scripts/dissect_pinned_graphs.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probe_lightport_quotient import emitted_splits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "scientific_log" / "graph_of_graphs" / "evidence"
EV5F = ROOT / "scientific_log" / "inverse_cusp_rule" / "evidence" / \
    "fast_splits_9_8.json"


def _e(a, b):
    return (a, b) if a < b else (b, a)


def pinned_splits(fg, u, v, wings):
    """The splits of pinned τ-orbits (quotient components of size 1)."""
    others, N, splits = emitted_splits(fg, u, v, wings)
    idx = {s: i for i, s in enumerate(splits)}
    parent = list(range(len(splits)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    k = len(others)
    tau_of = {}
    for s in splits:
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                t = list(s)
                t[i] += 1
                t[j] -= 1
                o = idx.get(tuple(t))
                if o is not None:
                    ra, rb = find(idx[s]), find(o)
                    if ra != rb:
                        parent[ra] = rb
        tau = tuple(N[x] - m for x, m in zip(others, s))
        tau_of[idx[s]] = idx[tau]
        ra, rb = find(idx[s]), find(idx[tau])
        if ra != rb:
            parent[ra] = rb
    comps = {}
    for i in range(len(splits)):
        comps.setdefault(find(i), set()).add(i)
    out = []
    for c in comps.values():
        orbits = {frozenset({i, tau_of[i]}) for i in c}
        if len(orbits) == 1 and len(comps) > 1:
            out.append(splits[min(c)])
    return others, N, out


def split_graph(fg, u, v, wings, others, N, mv):
    from bootstrap_rules.graph import FGraph

    w1, w2 = sorted(wings)
    dt = [_e(a, b) for a in (u, v) for b in (w1, w2)] + [_e(u, v)]
    adj = {e: m for e, m in fg.adj.items() if u not in e and v not in e}
    for e in dt:
        adj[e] = 1
    for x, m in zip(others, mv):
        mu = N[x] - m
        if mu:
            adj[_e(u, x)] = mu
        if m:
            adj[_e(v, x)] = m
    return FGraph(fg.n, adj)


def main():
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.datasets import cert_index, load_loop
    from bootstrap_rules.highlights import highlight_orbits
    from bootstrap_rules.pinch import pinch_double_triangle
    from metagraph_local_pinning import locally_pinned

    from bootstrap_rules import symmetry

    assert symmetry.ENGINE == "nauty", \
        "evidence digests are nauty-specific — set BOOTSTRAP_RULES_ENGINE"
    d9 = load_loop(9)
    idx9 = cert_index(d9)
    from bootstrap_rules.symmetry import graph_key

    # bad fibres: 3 pinned light-dataset + the 22 heavy (4 pinned)
    fibres = []
    dl = json.loads((EV / "lightport_quotient_L9.json").read_text())
    assert dl["engine"] == "nauty"
    for r in dl["counterexamples_unique"]:
        fibres.append(("light-dataset", r["graph"], r["u"], r["v"],
                       tuple(r["wings"])))
    n_light = len(dl["counterexamples_unique"])
    dh = json.loads(EV5F.read_text())
    assert dh["engine"] == "nauty"
    want = {rec["digest"] for rec in dh["split"]}
    done = set()
    for rec in dh["split"]:
        for gi in rec["seed_graphs"]:
            fg = d9.fgraphs[gi]
            _, orbits = highlight_orbits(fg, "double_triangle")
            for o in orbits:
                img = pinch_double_triangle(fg, o.rep)
                dg = cert_digest(img.cert).hex()
                if dg not in want or dg in done:
                    continue
                done.add(dg)
                shared, wings = o.rep
                u, v = sorted(shared)
                fibres.append(("heavy-sideways", gi, u, v,
                               tuple(sorted(wings))))

    assert len(fibres) == n_light + 22, \
        f"expected {n_light} light + 22 heavy fibres, got {len(fibres)}"

    n_pinned_graphs = 0
    conspiracy_ok = True
    mua1_witness_ok = True
    for kind, gi, u, v, w in fibres:
        fg = d9.fgraphs[gi]
        others, N, pins = pinned_splits(fg, u, v, w)
        for mv in pins:
            pg = split_graph(fg, u, v, w, others, N, mv)
            cert, aut = graph_key(pg)
            pi = idx9[cert]
            n_pinned_graphs += 1
            # find the un-pinning DTs of the pinned graph
            pfg = d9.fgraphs[pi]
            _, orbits = highlight_orbits(pfg, "double_triangle")
            unpin = []
            for o in orbits:
                shared, wings2 = o.rep
                uu, vv = sorted(shared)
                ww = tuple(sorted(wings2))
                if not locally_pinned(pfg, uu, vv, ww):
                    img = pinch_double_triangle(pfg, o.rep)
                    mn = min((m for e, m in img.fg.adj.items()
                              if img.apex in e), default=0)
                    mu_a = -sum(m for e, m in img.fg.adj.items()
                                if img.apex in e and m < 0)
                    sector = ("double_pole" if img.double_pole else
                              "disconnected" if not img.connected else
                              "dataset" if img.planar else "sideways")
                    unpin.append((sector, mu_a, mn))
            if not unpin:
                conspiracy_ok = False
            if not any(mu <= 1 for _s, mu, _mn in unpin):
                mua1_witness_ok = False
            from collections import Counter
            print(f"[{kind}] fibre g{gi} DT({u},{v}|{w}) pinned graph "
                  f"-> dataset #{pi} (c={d9.coeffs[pi]}, |Aut|={aut}); "
                  f"{len(orbits)} DTs, un-pinning: "
                  f"{dict(Counter(unpin))}")
    print(f"\npinned graphs: {n_pinned_graphs}; conspiracy "
          f"{'HOLDS (every pinned graph un-pinned elsewhere)' if conspiracy_ok else 'FAILS'}")
    print(f"mu_a<=1 witness (sharpened conjecture): "
          f"{'HOLDS for every pinned graph' if mua1_witness_ok else 'FAILS'}")
    assert conspiracy_ok and mua1_witness_ok


if __name__ == "__main__":
    main()
