"""Constructive no-artifact pipeline test (M13-5a(ii)): run the G13a
pipeline at L -> L-1 discovering everything from below — no meta-graph
artifact and no loop-L dataset sweep IN DISCOVERY. The loop-L dataset
is loaded only afterwards, to certify the result (values + system
comparison vs the artifact-based rehearsal run with the same rule).

Mechanics:
  pull:    for each NONZERO loop-(L-1) graph G and each cusp orbit
           (a, {w1, w2}) of G, build a pre-image template F0 (split the
           apex; one unit of v-share on an A-port), enumerate the fibre
           with the class-walk (complete unconditionally), and
           materialize the emitted members as actual graphs;
  closure: for frontier member graphs (undetermined or determined
           nonzero), enumerate their DT orbits, key each fibre by the
           pinch image's cusp-highlighted cert digest, and activate the
           inactive ones (rule "nonzero" — no budget, so the discovered
           set is choice-order independent);
  solve:   exact Fraction propagation on the discovered equations
           (sum c_i/a_i = c(G)/|f^vee| for dataset images, 0 sideways).

Certification: every determined value equals shipped, and the
discovered SYSTEM matches the artifact-based rehearsal (rule=nonzero)
as a multiset of equations (frozenset of member indices, sorted auts,
rhs) — true set identity, not count equality. Discovery is
no-artifact and no-loop-L-sweep; certification necessarily loads the
shipped loop-L dataset (values + cert index).

Usage: python scripts/constructive_pipeline.py <L> [--procs=P]
"""

import json
import sys
import time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap_rules.sideways_gen import _e  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "scientific_log" / \
    "loop13_programme"

_G = {}


def pull_template(G, a, w1, w2):
    """A (possibly non-planar) pre-image template of image G at cusp
    (a, {w1, w2}): apex split u = a, v = n+1, one unit of v-share on
    the first A-port."""
    from bootstrap_rules.graph import FGraph

    n = G.n + 1
    v = n
    adj = dict(G.adj)
    key = _e(w1, w2)
    m = adj.get(key, 0) - 1
    if m == 0:
        adj.pop(key, None)
    else:
        adj[key] = m
    ports = [x for x in range(1, G.n + 1) if x not in (a, w1, w2)]
    apex = next(x for x in ports if G.adj.get(_e(a, x), 0) == 1)
    # move one unit a->x* onto v
    adj.pop(_e(a, apex))
    adj[_e(v, apex)] = 1
    for e in ((a, v), (v, w1), (v, w2)):
        adj[_e(*e)] = 1
    return FGraph(n, adj), a, v


def fibre_data(fg, u, v, wings):
    """(members, auts, member_graphs) of the fibre at (u,v|wings):
    weights from the class-walk, graphs materialized from the splits."""
    from bootstrap_rules.sideways_gen import sideways_fiber_classes
    from bootstrap_rules.symmetry import graph_key
    from dissect_pinned_graphs import split_graph
    from probe_lightport_quotient import emitted_splits

    fib = sideways_fiber_classes(fg, u, v, wings)
    others, N, splits = emitted_splits(fg, u, v, tuple(sorted(wings)))
    by_cert = {}
    for s in splits:
        pg = split_graph(fg, u, v, tuple(sorted(wings)), others, N,
                         list(s))
        c, _aut = graph_key(pg)
        by_cert.setdefault(c, pg)
    members, auts, graphs = [], [], []
    for cert, aut in fib.items():
        members.append(cert[0])
        auts.append(aut)
        graphs.append(by_cert[cert[0]])
    return members, auts, graphs


def _pull_job(arg):
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.highlights import highlight_orbits

    gi = arg
    dlm1 = _G["dlm1"]
    G = dlm1.fgraphs[gi]
    out = []
    _, orbits = highlight_orbits(G, "cusp")
    for o in orbits:
        a, ws = o.rep
        w1, w2 = sorted(ws)
        fg, u, v = pull_template(G, a, w1, w2)
        members, auts, graphs = fibre_data(fg, u, v, (w1, w2))
        rhs = Fraction(dlm1.coeffs[gi]) / o.sym
        out.append((cert_digest(o.cert), members, auts,
                    [(g.n, sorted(g.adj.items())) for g in graphs],
                    str(rhs)))
    return out


def _closure_job(arg):
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.graph import FGraph
    from bootstrap_rules.highlights import highlight_orbits
    from bootstrap_rules.pinch import pinch_double_triangle
    from bootstrap_rules.symmetry import graph_key

    n, adj_items = arg
    fg = FGraph(n, dict(adj_items))
    skip = _G["skip"]
    idx_prev = _G["idx_prev"]
    dlm1 = _G["dlm1"]
    out = []
    _, orbits = highlight_orbits(fg, "double_triangle")
    for o in orbits:
        img = pinch_double_triangle(fg, o.rep)
        d = cert_digest(img.cert)
        if d in skip:
            continue
        shared, wings = o.rep
        u, v = sorted(shared)
        w = tuple(sorted(wings))
        members, auts, graphs = fibre_data(fg, u, v, w)
        if not img.double_pole and img.connected and img.planar:
            j = idx_prev[graph_key(img.fg)[0]]
            rhs = Fraction(dlm1.coeffs[j]) / img.aut
        else:
            rhs = Fraction(0)
        out.append((d, members, auts,
                    [(g.n, sorted(g.adj.items())) for g in graphs],
                    str(rhs)))
    return out


def main(L, procs):
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.datasets import cert_index, load_loop
    from bootstrap_rules.symmetry import graph_key

    t0 = time.time()
    dlm1 = load_loop(L - 1)
    _G["dlm1"] = dlm1
    _G["idx_prev"] = cert_index(dlm1)

    fibres = {}          # digest -> (member plain certs, auts, rhs str)
    graphs = {}          # plain cert -> (n, adj_items)
    val = {}             # plain cert -> Fraction

    def add_fibre(d, members, auts, graph_specs, rhs):
        fibres[d] = (members, auts, rhs)
        for c, spec in zip(members, graph_specs):
            graphs.setdefault(c, spec)

    stage = {"pull": 0.0, "closure": 0.0, "solve": 0.0,
             "certify": 0.0}
    nz_prev = [i for i in range(len(dlm1)) if dlm1.coeffs[i] != 0]
    print(f"L={L} constructive: pulling {len(nz_prev)} nonzero "
          f"loop-{L - 1} images")
    ts = time.time()
    with Pool(procs) as pool:
        for out in pool.imap_unordered(_pull_job, nz_prev, chunksize=4):
            for rec in out:
                add_fibre(*rec)
    stage["pull"] = time.time() - ts
    n_pull_fibres = len(fibres)
    print(f"  round 0: {len(fibres)} fibres, {len(graphs)} graphs "
          f"({time.time()-t0:.0f}s)")

    def propagate():
        moved = True
        while moved:
            moved = False
            for d, (mem, auts, rhs) in fibres.items():
                acc = Fraction(rhs)
                unknown, coef, ok = None, Fraction(0), True
                for c, a in zip(mem, auts):
                    if c in val:
                        acc -= val[c] / a
                    elif unknown is None or unknown == c:
                        unknown = c
                        coef += Fraction(1, a)
                    else:
                        ok = False
                        break
                if not ok:
                    continue
                if unknown is None:
                    assert acc == 0, "inconsistent fibre"
                else:
                    val[unknown] = acc / coef
                    moved = True

    expanded = set()     # graph certs whose DTs are fully activated
    r = 0
    while True:
        ts = time.time()
        propagate()
        stage["solve"] += time.time() - ts
        frontier = [c for c in graphs
                    if c not in expanded
                    and (c not in val or val[c] != 0)]
        print(f"  round {r}: fibres {len(fibres)}, graphs "
              f"{len(graphs)}, determined {len(val)}, frontier "
              f"{len(frontier)} ({time.time()-t0:.0f}s)")
        if not frontier:
            break
        _G["skip"] = frozenset(fibres)   # inherited by fork
        jobs = [(graphs[c][0], graphs[c][1]) for c in frontier]
        ts = time.time()
        with Pool(procs) as pool:
            for out in pool.imap_unordered(_closure_job, jobs,
                                           chunksize=8):
                for rec in out:
                    if rec[0] not in fibres:
                        add_fibre(*rec)
        stage["closure"] += time.time() - ts
        expanded.update(frontier)
        r += 1

    # ---- certification ----
    ts = time.time()
    dL = load_loop(L)
    idxL = cert_index(dL)
    wrong = unmapped = 0
    W_idx = set()
    for c in graphs:
        i = idxL.get(c)
        if i is None:
            unmapped += 1
            continue
        W_idx.add(i)
        if c in val and val[c] != Fraction(dL.coeffs[i]):
            wrong += 1
    undet = sum(1 for c in graphs if c not in val)
    from bootstrap_rules.highlights import highlight_orbits
    outside_nz = [i for i in range(len(dL))
                  if i not in W_idx and dL.coeffs[i] != 0]
    # Law R: never-generated nonzero graphs must be DT-less
    outside_nz = [i for i in outside_nz
                  if highlight_orbits(dL.fgraphs[i],
                                      "double_triangle")[1]]
    # compare with the artifact-based rehearsal (rule=nonzero):
    # TRUE system identity — multiset of (member set, auts, rhs)
    from pipeline_rehearsal import simulate
    _dL, _dlm1, afibres, aactive, _av, aW, _ar, _adt, _at0 = \
        simulate(L, "nonzero")
    from collections import Counter as _C
    art_sys = _C()
    for k in aactive:
        f = afibres[k]
        rhs = (Fraction(_dlm1.coeffs[f["rhs"]]) / f["img_aut"]
               if "rhs" in f else Fraction(0))
        art_sys[(frozenset(f["members"]),
                 tuple(sorted(f["auts"])), rhs)] += 1
    con_sys = _C()
    for d, (mem, auts, rhs) in fibres.items():
        con_sys[(frozenset(idxL[c] for c in mem),
                 tuple(sorted(auts)), Fraction(rhs))] += 1
    match_fibres = art_sys == con_sys
    match_W = W_idx == aW
    art = {"fibres_used": len(aactive), "determined": len(aW)}
    print(f"\nCONSTRUCTIVE RESULT: {len(fibres)} fibres, "
          f"{len(graphs)} graphs ({unmapped} unmapped), "
          f"{len(val)} determined ({wrong} wrong, {undet} undet); "
          f"never-generated nonzero (non-DT-less): {len(outside_nz)}; "
          f"vs artifact run: equation multiset "
          f"{'IDENTICAL' if match_fibres else 'DIFFERS'} "
          f"({art['fibres_used']} fibres), working set "
          f"{'IDENTICAL' if match_W else 'DIFFERS'} "
          f"({art['determined']}); wall {time.time()-t0:.0f}s")
    ok = (wrong == 0 and undet == 0 and unmapped == 0
          and not outside_nz and match_fibres and match_W)
    stage["certify"] = time.time() - ts
    n_members = sum(len(m) for m, _a, _r in fibres.values())
    print("CONSTRUCTIVE PIPELINE " + ("MATCHES ARTIFACT RUN — EXACT"
                                      if ok else "MISMATCH"))
    print(f"STAGE WALLS (s, {procs} procs): pull {stage['pull']:.0f} "
          f"({n_pull_fibres} fibres), closure {stage['closure']:.0f} "
          f"({len(fibres) - n_pull_fibres} fibres), solve "
          f"{stage['solve']:.0f} ({n_members} member slots), certify "
          f"{stage['certify']:.0f}; per-fibre gen rate "
          f"{(stage['pull'] + stage['closure']) * procs / len(fibres) * 1000:.1f} "
          f"core-ms/fibre")
    OUT.joinpath(f"constructive_L{L}.json").write_text(json.dumps({
        "loop": L, "engine": "nauty", "n_fibres": len(fibres),
        "n_graphs": len(graphs), "determined": len(val),
        "wrong": wrong, "undetermined": undet, "unmapped": unmapped,
        "never_generated_nonzero": len(outside_nz),
        "artifact_fibres": art["fibres_used"],
        "artifact_W": art["determined"],
        "stage_walls_s": {k: round(v, 1) for k, v in stage.items()},
        "n_pull_fibres": n_pull_fibres,
        "n_member_slots": n_members,
        "procs": procs,
        "match": ok, "wall_s": round(time.time() - t0, 1)}, indent=1))
    return ok


if __name__ == "__main__":
    L = int(sys.argv[1])
    procs = next((int(a.split("=")[1]) for a in sys.argv
                  if a.startswith("--procs=")), 1)
    sys.exit(0 if main(L, procs) else 1)
