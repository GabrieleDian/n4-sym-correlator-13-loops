"""Pinching operations: the cusp rule's P (diamond -> vee) and the triangle
rule's shrink operations T (triangle -> point) and E (edge -> point).

All three merge vertices and combine signed net multiplicities, so
numerator/denominator cancellation is automatic. Conformal weights are
asserted on every image: 4 everywhere for P; 4 everywhere except 6 on the
merged vertex for T and E.
"""

from .graph import FGraph, check_weights
from .symmetry import graph_key, highlighted_key_fast


class PinchImage:
    """Image of the cusp-rule pinch P: an (n-1)-vertex cusp-highlighted object.

    ``cert``/``aut`` are computed lazily on first access: classifying an
    image (double-pole / connectivity / planarity, e.g. the sideways
    generator's per-orbit sector test) needs only predicates, and paying a
    canonicalization per pinch is measurable at scale (943,939 pinch orbits
    at 9->8)."""

    __slots__ = ("fg", "apex", "wings", "double_pole", "_cert", "_aut")

    def __init__(self, fg, apex, wings):
        self.fg = fg
        self.apex = apex
        self.wings = wings
        self.double_pole = fg.has_double_pole()
        self._cert = None
        self._aut = None

    def _canonicalize(self):
        cusp_edges = [tuple(sorted((self.apex, w))) for w in self.wings]
        self._cert, self._aut = highlighted_key_fast(self.fg, cusp_edges)

    @property
    def cert(self):
        if self._cert is None:
            self._canonicalize()
        return self._cert

    @property
    def aut(self):
        if self._aut is None:
            self._canonicalize()
        return self._aut

    @property
    def is_fgraph(self):
        """True iff the image is a genuine simple f-graph (may be non-planar)."""
        return not self.double_pole

    @property
    def planar(self):
        """Planarity of the image's denominator graph (lazy: only unmatched
        images need it to justify a vanishing right-hand side)."""
        return self.fg.is_solid_planar()

    @property
    def connected(self):
        """Connectivity of the image's denominator graph (lazy, see planar).
        Disconnected images are products of lower-point objects and do not
        appear in the connected correlator: their coefficient is 0."""
        return self.fg.is_solid_connected()

    def plain_key(self):
        return graph_key(self.fg)


def pinch_double_triangle(fg, raw):
    """Apply P to the double-triangle highlight ``raw`` = (shared, wings).

    Shared edge {u, v} (paper's (2, n)), wings {w1, w2} (paper's {1, 3}).
    Realizes lim_{x_n -> x_2} x_{1n}^2 x_{2n}^2 x_{3n}^2 / x_{13}^2 applied to
    the highlighted graph: consume solid edges (u,v), (v,w1), (v,w2), merge v
    into u, and add one solid (w1, w2) (the new denominator, which may cancel
    an existing dashed edge or stack into a double pole). The choice of which
    shared-edge endpoint is merged does not affect the image.
    """
    shared, wings = raw
    u, v = sorted(shared)
    w1, w2 = sorted(wings)
    for e in [(u, v)] + [tuple(sorted((a, b))) for a in (u, v) for b in (w1, w2)]:
        if fg.adj.get(e, 0) != 1:
            raise ValueError(f"not a valid double-triangle highlight: edge {e}")

    adj = dict(fg.adj)
    del adj[(u, v)]
    for w in (w1, w2):
        e = tuple(sorted((v, w)))
        del adj[e]  # consumed by the x_{1n}^2 / x_{3n}^2 factors
    # Merge v into u.
    for e in [e for e in adj if v in e]:
        m = adj.pop(e)
        w = e[0] if e[1] == v else e[1]
        t = tuple(sorted((u, w)))
        adj[t] = adj.get(t, 0) + m
        if adj[t] == 0:
            del adj[t]
    # New denominator x_{w1 w2}^2.
    t = (w1, w2)
    adj[t] = adj.get(t, 0) + 1
    if adj[t] == 0:
        del adj[t]

    new_fg, relabel = _relabel_without(fg.n, adj, removed=v)
    check_weights(new_fg)
    return PinchImage(new_fg, relabel[u], (relabel[w1], relabel[w2]))


class ShrinkImage:
    """Image of a triangle-rule shrink: (n-k)-vertex multigraph, weight-6
    merged vertex, arbitrary solid multiplicities (double poles allowed)."""

    __slots__ = ("fg", "merged", "cert", "aut")

    def __init__(self, fg, merged):
        self.fg = fg
        self.merged = merged
        self.cert, self.aut = graph_key(fg)


def shrink_triangle(fg, tri):
    """T: delete the three solid edges of triangle ``tri`` and identify its
    vertices (lim x_2, x_5 -> x_1 of x_12^2 x_15^2 x_25^2 f)."""
    a, b, c = sorted(tri)
    for e in [(a, b), (a, c), (b, c)]:
        if fg.adj.get(e, 0) != 1:
            raise ValueError(f"not a solid triangle: edge {e}")
    adj = dict(fg.adj)
    for e in [(a, b), (a, c), (b, c)]:
        del adj[e]
    adj = _merge_into(adj, keep=a, gone=c)
    adj = _merge_into(adj, keep=a, gone=b)
    new_fg, relabel = _relabel_without(fg.n, adj, removed=(b, c))
    check_weights(new_fg, special=relabel[a])
    return ShrinkImage(new_fg, relabel[a])


def collapse_edge(fg, edge):
    """E: delete the solid edge and identify its endpoints
    (lim x_2 -> x_1 of x_12^2 f)."""
    a, b = sorted(edge)
    if fg.adj.get((a, b), 0) != 1:
        raise ValueError(f"not a simple solid edge: {(a, b)}")
    adj = dict(fg.adj)
    del adj[(a, b)]
    adj = _merge_into(adj, keep=a, gone=b)
    new_fg, relabel = _relabel_without(fg.n, adj, removed=(b,))
    check_weights(new_fg, special=relabel[a])
    return ShrinkImage(new_fg, relabel[a])


def _merge_into(adj, keep, gone):
    """Move all edges at ``gone`` onto ``keep``, summing net multiplicities."""
    out = dict(adj)
    for e in [e for e in out if gone in e]:
        m = out.pop(e)
        w = e[0] if e[1] == gone else e[1]
        if w == keep:
            raise ValueError(f"unexpected edge between merged vertices {keep},{gone}")
        t = tuple(sorted((keep, w)))
        out[t] = out.get(t, 0) + m
        if out[t] == 0:
            del out[t]
    return out


def _relabel_without(n, adj, removed):
    """Relabel vertices 1..n minus ``removed`` to 1..n-k, order-preserving.

    Returns (FGraph, relabel map old -> new).
    """
    if isinstance(removed, int):
        removed = (removed,)
    keep = [v for v in range(1, n + 1) if v not in removed]
    relabel = {old: new for new, old in enumerate(keep, start=1)}
    new_adj = {}
    for (i, j), m in adj.items():
        a, b = relabel[i], relabel[j]
        new_adj[(a, b) if a < b else (b, a)] = m
    return FGraph(len(keep), new_adj), relabel
