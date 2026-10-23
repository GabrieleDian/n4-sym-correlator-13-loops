"""The pre-image of a split at one double triangle, as a graph (used by scripts/pipeline_prototype.py and
harness/residue.py).

split_graph(fg, u, v, wings, others, N, mv): the f-graph with the double triangle (u, v | wings) whose other
neighbours x of the merged vertex send mv[x] edges to v and N[x] - mv[x] to u.

(From a dissection probe of the cusp rule's fibres in the method's development; only the split is used here.)
"""


def _e(a, b):
    return (a, b) if a < b else (b, a)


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
