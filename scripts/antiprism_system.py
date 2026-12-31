"""The anti-prism's cusp equation in closed form (paper, section 8): its members, their predicted coefficients, their
f-graphs, and the decomposition of a member into anti-prisms.

The 2M-point anti-prism (loop order 2M - 4) has one double-triangle orbit, whose pinch is non-planar, so its cusp
equation is homogeneous. The members are the pairs (alpha, beta) of compositions of N = M - 2 into r positive parts,
r = 1..M-2. In arXiv:2503.15593 ("Local System for Anti-Prism Graphs") they are the face sizes p_k = alpha_k + 2 and
q_k = beta_k + 2. With A_k the left partial sums of alpha and B_k the right partial sums of beta, that paper proposes

    c(alpha, beta) = (-1)^(N + r) prod_k C(A_k - B_{k-1} - 1) C(B_k - A_k),

C(n) being the n-th Catalan number and C(n) = 0 for n < 0. The anti-prism is the r = 1 member, with coefficient
A_M = (-1)^(M-1) C(M - 3).
"""
from collections import Counter
from functools import lru_cache

from antiprism_probe import antiprism
from bootstrap_rules.graph import FGraph, check_weights
from bootstrap_rules.symmetry import graph_key


@lru_cache(maxsize=None)
def catalan(n):
    if n < 0:
        return 0
    c = 1
    for k in range(n):
        c = c * 2 * (2 * k + 1) // (k + 2)
    return c


def compositions(total, parts):
    """All tuples of `parts` positive integers summing to `total`."""
    if parts == 1:
        if total >= 1:
            yield (total,)
        return
    for first in range(1, total - parts + 2):
        for rest in compositions(total - first, parts - 1):
            yield (first,) + rest


def coeff(alpha, beta):
    """c(alpha, beta) from the closed formula; alpha, beta compositions of N."""
    r = len(alpha)
    assert len(beta) == r
    N = sum(alpha)
    A, acc = [], 0
    for a in alpha:
        acc += a
        A.append(acc)
    Bbar, acc = [], 0
    for b in reversed(beta):
        acc += b
        Bbar.append(acc)
    val = 1
    prev = 0
    for k in range(r):
        f1 = catalan(A[k] - prev - 1)
        if f1 == 0:
            return 0
        f2 = catalan(Bbar[k] - A[k])
        if f2 == 0:
            return 0
        val *= f1 * f2
        prev = Bbar[k]
    return val * (-1) ** ((N + r) % 2)


def members(M):
    """Yield (alpha, beta, c) over all sequences of the M-frame local system."""
    N = M - 2
    for r in range(1, N + 1):
        for alpha in compositions(N, r):
            for beta in compositions(N, r):
                yield alpha, beta, coeff(alpha, beta)


def A_of(p):
    """A_p = (-1)^(p-1) C(p-3), the conjectured coefficient of the 2p-point anti-prism."""
    return (-1) ** ((p - 1) % 2) * catalan(p - 3)


def fan_targets(comp):
    """t_k = A_k + 1 for k = 1..r-1, A = left partial sums of `comp`."""
    ts, acc = [], 0
    for a in comp[:-1]:
        acc += a
        ts.append(acc + 1)
    return ts


def apexes_and_fans(M, alpha, beta):
    """(a, b, inner, outer), 0-based: {a, b} is the shared edge of the highlighted double triangle, a on the even M-gon
    and b on the odd one; `inner` are the endpoints i_k of a's fan, `outer` the endpoints j_k of b's."""
    n = 2 * M
    a, b = 0, 1
    return a, b, [(a + 2 * t) % n for t in fan_targets(alpha)], [(b - 2 * t) % n for t in fan_targets(beta)]


def member_graph(M, alpha, beta):
    """The f-graph of the member (alpha, beta) on the vertices 1..2M: the anti-prism, the denominators (a, i_k) and
    (b, j_k), and the numerators (b, i_k) and (a, j_k)."""
    N = M - 2
    if len(alpha) != len(beta) or sum(alpha) != N or sum(beta) != N or min(alpha) < 1 or min(beta) < 1:
        raise ValueError(f"alpha, beta must be compositions of {N} with the same number of parts")
    n = 2 * M
    adj = {}
    for i in range(n):
        for d in (1, 2):
            u, v = i, (i + d) % n
            adj[(min(u, v) + 1, max(u, v) + 1)] = 1
    a, b, inner, outer = apexes_and_fans(M, alpha, beta)

    def put(u, v, m):
        e = (min(u, v) + 1, max(u, v) + 1)
        if e in adj:
            raise ValueError(f"edge collision at {e} (M={M}, {alpha}, {beta})")
        adj[e] = m

    for ik in inner:
        put(a, ik, +1)
        put(b, ik, -1)
    for jk in outer:
        put(b, jk, +1)
        put(a, jk, -1)
    fg = FGraph(n, adj)
    check_weights(fg)
    return fg


def cut_locus(fg):
    """The vertices (0-based) incident to a numerator edge, with
    their dashed degrees.  For r >= 3 the apex pair {a,b} is the unique pair of
    maximal dashed degree (r-1 against 1); at r = 2 four vertices tie."""
    ddeg = Counter()
    for (u, v), m in fg.adj.items():
        if m < 0:
            ddeg[u - 1] += 1
            ddeg[v - 1] += 1
    return set(ddeg), ddeg


def belt_arcs(M, cutset, a, b):
    """The arcs of the belt cycle between consecutive cuts, in cyclic order,
    rotated so that the degenerate hub arc (a -> b) comes first.  The cut set
    is completed with {a, b} because the r = 1 member has no numerator."""
    cs = sorted(set(cutset) | {a, b})
    out = [(cs[i], cs[(i + 1) % len(cs)]) for i in range(len(cs))]
    for hub in (a, b):
        for i, (s, t) in enumerate(out):
            if (s, t) == (hub, (hub + 1) % (2 * M)):
                return out[i:] + out[:i]
    return out          # offset hub: no degenerate a-b arc to rotate onto


def arc_len(M, s, t):
    """Number of belt EDGES in the arc s -> t (cyclically increasing)."""
    return (t - s) % (2 * M)


def segment_vertices(M, a, b, s, t):
    """The SEGMENT of the arc s -> t: the closed arc, extended by one belt
    vertex at each end, together with the apex pair {a, b}.  At the two
    hub-adjacent arcs the extension lands on a resp. b, so nothing is double
    counted -- which is why the two ends need no correction."""
    n = 2 * M
    span = arc_len(M, s, t) + 3
    return {(s - 1 + i) % n for i in range(min(span, n))} | {a, b}


def real_arcs(M, fg, a, b):
    """The 2r-1 non-degenerate arcs (the hub edge {a,b} itself is dropped)."""
    cutset, _ = cut_locus(fg)
    out = []
    for s, t in belt_arcs(M, cutset, a, b):
        if {s, t} == {a, b} and arc_len(M, s, t) == 1:
            continue
        out.append((s, t))
    return out


def contract_to_segment(M, fg, a, b, s, t):
    """Contract the complementary belt arc onto the apexes: every vertex
    outside the segment goes to a (its own M-gon) or b (the other one).
    Denominator edges only; self-loops dropped, parallel edges merged.

    Returns (segment vertex set, canonical certificate of the result)."""
    S = segment_vertices(M, a, b, s, t)
    img = lambda v: v if v in S else (a if v % 2 == a % 2 else b)
    edges = set()
    for (u, v), m in fg.adj.items():
        if m < 0:
            continue
        iu, iv = img(u - 1), img(v - 1)
        if iu != iv:
            edges.add(frozenset((iu, iv)))
    idx = {v: i + 1 for i, v in enumerate(sorted(S))}
    adj = {}
    for e in edges:
        u, v = sorted(idx[x] for x in e)
        adj[(u, v)] = 1
    return S, graph_key(FGraph(len(S), adj))[0]


@lru_cache(maxsize=None)
def antiprism_cert(ell):
    return graph_key(antiprism(ell))[0]
