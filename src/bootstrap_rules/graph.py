"""FGraph: the f-graph data model (arXiv:2503.15593, arXiv:1609.00007).

An f-graph on n = L + 4 vertices is a rational function

    f = (prod of numerator factors x_ij^2) / (prod of denominator factors x_ij^2)

in fully cancelled form, so a vertex pair carries either denominator (solid)
or numerator (dashed) factors, never both. We therefore store one signed net
multiplicity per pair:

    adj[(i, j)] = +m  ->  solid edge of multiplicity m (denominator x_ij^{2m})
    adj[(i, j)] = -m  ->  dashed edge of multiplicity m (numerator  x_ij^{2m})

Dataset f-graphs always have simple solid edges (m = 1); higher solid
multiplicities (double poles) and merged dashed edges arise as images of the
pinching operations in ``bootstrap_rules.pinch``.

The conformal-weight invariant: an f-graph has weight 4 at every vertex,
i.e. sum of signed multiplicities incident to each vertex equals 4
(deg_solid - deg_dashed = 4 counting multiplicity). Images of the triangle
rule's shrink operations have weight 6 at the merged vertex instead.
"""

from .fgraphs import parse_dial, parse_numerator, parse_rotation


class FGraph:
    """Immutable-by-convention f-graph: vertex count + signed edge multiplicities.

    Vertices are 1..n. ``adj`` maps (i, j) with i < j to a non-zero signed net
    multiplicity. ``rot`` optionally holds the clockwise rotation system of the
    plane-embedded denominator graph (from the Dial encoding).
    """

    __slots__ = ("n", "adj", "rot", "_nbrs", "_weights")

    def __init__(self, n, adj, rot=None):
        self.n = n
        self.adj = adj
        self.rot = rot
        self._nbrs = None
        self._weights = None

    def __repr__(self):
        solid = sorted(e for e, m in self.adj.items() if m > 0)
        dashed = sorted(e for e, m in self.adj.items() if m < 0)
        return f"FGraph(n={self.n}, |solid|={len(solid)}, dashed={dashed})"

    def solid_edges(self):
        """Sorted (i, j) pairs with positive net multiplicity."""
        return sorted(e for e, m in self.adj.items() if m > 0)

    def dashed_edges(self):
        """{(i, j): multiplicity} of numerator edges."""
        return {e: -m for e, m in self.adj.items() if m < 0}

    def solid_neighbors(self):
        """List (index 0 unused) mapping vertex -> sorted list of solid
        neighbours. Cached (f-graphs are immutable by convention; WS-G)."""
        if self._nbrs is None:
            nbrs = [[] for _ in range(self.n + 1)]
            for (i, j), m in self.adj.items():
                if m > 0:
                    nbrs[i].append(j)
                    nbrs[j].append(i)
            for lst in nbrs:
                lst.sort()
            self._nbrs = nbrs
        return self._nbrs

    def weights(self):
        """Per-vertex conformal weight: sum of signed incident multiplicities.
        Cached (f-graphs are immutable by convention; WS-G) — it is consumed
        both by ``check_weights`` on every pinch/shrink image and as vertex
        colors on every canonicalization."""
        if self._weights is None:
            w = [0] * (self.n + 1)
            for (i, j), m in self.adj.items():
                w[i] += m
                w[j] += m
            self._weights = w[1:]
        return self._weights

    def has_double_pole(self):
        return any(m >= 2 for m in self.adj.values())

    def is_solid_planar(self):
        """Planarity of the denominator (solid) graph.

        The Euler bound E <= 3V - 6 convicts ~8 % of non-planar pinch images
        outright (WS-G); the rest go to the C Boyer-Myrvold test of the
        ``planarity`` package (~24x faster than networkx's pure-Python LR,
        verdict-identical on all pinch images at 8->7 and cross-checked in
        tests), falling back to networkx where the package is missing.
        """
        solid = [e for e, m in self.adj.items() if m > 0]
        if len(solid) < 9:
            return True  # K3,3 (9 edges) is the smallest non-planar graph
        if self.n >= 3 and len(solid) > 3 * self.n - 6:
            return False
        try:
            import planarity

            return planarity.is_planar(solid)
        except ImportError:
            pass
        import networkx as nx

        g = nx.Graph()
        g.add_nodes_from(range(1, self.n + 1))
        g.add_edges_from(solid)
        return nx.check_planarity(g, counterexample=False)[0]

    def is_solid_connected(self):
        """Connectivity of the denominator (solid) graph. Dataset f-graphs
        are always connected; pinch images can disconnect when the merge's
        dashed/solid cancellation deletes bridging denominator edges."""
        nbrs = self.solid_neighbors()
        seen = {1}
        stack = [1]
        while stack:
            for w in nbrs[stack.pop()]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        return len(seen) == self.n


def fgraph_from_row(dial, numerator, keep_rotation=False):
    """Build a validated FGraph from one dataset (Dial, numerator-entry) pair.

    Raises ValueError if a numerator pair coincides with a denominator edge
    (the dataset ships fully cancelled f-graphs) or if any vertex violates the
    conformal-weight-4 invariant.
    """
    solid = parse_dial(dial)
    dashed = parse_numerator(numerator)
    adj = {e: 1 for e in solid}
    n = max(max(e) for e in solid)
    for e, m in dashed.items():
        if e in adj:
            raise ValueError(f"numerator pair {e} coincides with a denominator edge")
        if max(e) > n:
            raise ValueError(f"numerator pair {e} outside vertex range 1..{n}")
        adj[e] = -m
    fg = FGraph(n, adj, rot=parse_rotation(dial) if keep_rotation else None)
    check_weights(fg)
    return fg


def check_weights(fg, expected=4, special=None, special_expected=6):
    """Assert the conformal-weight invariant; ``special`` marks a merged vertex."""
    for v, w in enumerate(fg.weights(), start=1):
        want = special_expected if v == special else expected
        if w != want:
            raise ValueError(
                f"conformal-weight violation at vertex {v}: got {w}, want {want} ({fg!r})"
            )
    return True
