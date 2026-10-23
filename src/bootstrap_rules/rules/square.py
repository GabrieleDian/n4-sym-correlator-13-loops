"""The square (rung) rule, implemented directly (arXiv:1609.00007 sec. 3.1).

An f-graph containing a "one-loop square" -- a vertex z of solid degree 4
whose neighbours u1 u2 u3 u4 form a solid 4-cycle -- has its coefficient
fixed by the (L-1)-loop image obtained by deleting z and multiplying by the
inverse one-loop box: two new denominator edges on the diagonals (u1, u3),
(u2, u4), which must cancel against numerator factors for the image to stay
planar. Coefficients are *equal*; a non-planar (or double-pole, or
disconnected) image forces c = 0.

The rule is the unique-pre-image special case of the cusp rule
(arXiv:2503.15593): the diamond highlight with shared edge (z, u2) and wings
{u1, u3} pinches to exactly this image. ``cross_check_with_cusp`` verifies
the correspondence equation-by-equation.
"""

from itertools import combinations

from ..graph import FGraph, check_weights
from ..symmetry import graph_key
from .cusp import Equation


class SquareMove:
    """One square-rule application: (source index, image FGraph, class)."""

    __slots__ = ("center", "cycle", "fg_image", "double_pole", "planar", "connected")

    def __init__(self, center, cycle, fg_image):
        self.center = center
        self.cycle = cycle
        self.fg_image = fg_image
        self.double_pole = fg_image.has_double_pole()
        self.planar = None if self.double_pole else fg_image.is_solid_planar()
        self.connected = fg_image.is_solid_connected()

    @property
    def image_is_fgraph(self):
        return not self.double_pole and self.planar and self.connected


def square_faces(fg):
    """All (z, (u1, u2, u3, u4)) with deg_solid(z) = 4, neighbours forming a
    solid 4-cycle u1-u2-u3-u4-u1 (up to symmetry of the cycle)."""
    nbrs = fg.solid_neighbors()
    out = []
    for z in range(1, fg.n + 1):
        if len(nbrs[z]) != 4 or any(fg.adj.get(tuple(sorted((z, w)))) != 1 for w in nbrs[z]):
            continue
        a, b, c, d = nbrs[z]

        def solid(x, y):
            return fg.adj.get((x, y) if x < y else (y, x), 0) == 1

        # three pairings of the four neighbours into opposite (diagonal) pairs
        for (p, q), (r, s) in (((a, c), (b, d)), ((a, b), (c, d)), ((a, d), (b, c))):
            # cycle p-r-q-s-p with diagonals (p,q), (r,s)
            if solid(p, r) and solid(r, q) and solid(q, s) and solid(s, p):
                out.append((z, (p, r, q, s)))
    return out


def apply_square(fg, z, cycle):
    """Delete z and add the two diagonal denominators (with cancellation)."""
    u1, u2, u3, u4 = cycle
    adj = {e: m for e, m in fg.adj.items() if z not in e}
    dropped = [e for e in fg.adj if z in e]
    if len(dropped) != 4:
        raise ValueError(f"center {z} is not degree-4-clean")
    for d1, d2 in ((u1, u3), (u2, u4)):
        t = (d1, d2) if d1 < d2 else (d2, d1)
        adj[t] = adj.get(t, 0) + 1
        if adj[t] == 0:
            del adj[t]
    keep = [v for v in range(1, fg.n + 1) if v != z]
    relabel = {old: new for new, old in enumerate(keep, start=1)}
    new_adj = {}
    for (i, j), m in adj.items():
        a, b = relabel[i], relabel[j]
        new_adj[(a, b) if a < b else (b, a)] = m
    img = FGraph(fg.n - 1, new_adj)
    check_weights(img)
    return SquareMove(z, cycle, img)


def square_moves(fg):
    """Inequivalent square-rule applications on fg, deduped by image cert.

    (Two square faces giving isomorphic images assert the same equality, so
    dedup by image is enough for equation generation.)
    """
    moves = {}
    for z, cycle in square_faces(fg):
        mv = apply_square(fg, z, cycle)
        cert, _ = graph_key(mv.fg_image)
        moves.setdefault(cert, mv)
    return moves


def cross_check_with_cusp(loop_L, cusp_eqs_by_digest, index_Lm1):
    """Verify the square rule is the unique-pre-image case of the cusp rule.

    For every square face (z, u1 u2 u3 u4) of every loop-L f-graph i, the
    diamond highlight with shared edge (z, u2) and wings {u1, u3} pinches to
    the square-rule image with a cusp highlight. The corresponding cusp
    equation must be exactly {i: 1} = rhs, with rhs equal to the dataset
    index of the square image (or 0 for a vanishing image).

    Returns (n_checked, mismatches).
    """
    from ..canonical import cert_digest
    from ..pinch import pinch_double_triangle

    n_checked = 0
    mismatches = []
    for i, fg in enumerate(loop_L.fgraphs):
        for z, (u1, u2, u3, u4) in square_faces(fg):
            mv = apply_square(fg, z, (u1, u2, u3, u4))
            img = pinch_double_triangle(
                fg, (frozenset((z, u2)), frozenset((u1, u3)))
            )
            # the pinch image (sans highlight) must be the square image
            if graph_key(img.fg)[0] != graph_key(mv.fg_image)[0]:
                mismatches.append((i, z, "image mismatch"))
                continue
            eq = cusp_eqs_by_digest.get(cert_digest(img.cert))
            if eq is None:
                mismatches.append((i, z, "no cusp equation for image"))
                continue
            expected_rhs = index_Lm1.get(graph_key(mv.fg_image)[0])
            ok = (
                dict(eq.lhs) == {i: 1}
                and eq.rhs == expected_rhs
            )
            if not ok:
                mismatches.append((i, z, f"cusp eq {dict(eq.lhs)} = {eq.rhs}, "
                                         f"square expects {{{i}: 1}} = {expected_rhs}"))
            n_checked += 1
    return n_checked, mismatches


def square_equations(loop_L, index_Lm1):
    """Direct square-rule equalities for every loop-L f-graph.

    index_Lm1: cert -> j map of the lower loop (datasets.cert_index).
    Returns a list of Equation(key=None, lhs={i: 1}, rhs=j-or-None).
    """
    from fractions import Fraction

    eqs = []
    for i, fg in enumerate(loop_L.fgraphs):
        for cert, mv in square_moves(fg).items():
            j = index_Lm1.get(cert)
            if j is not None:
                # dataset match first: covers the K5 image at L-1 = 1, which
                # is non-planar yet ships as f_1^(5)
                eqs.append(Equation(None, {i: Fraction(1)}, j))
            elif mv.image_is_fgraph:
                raise AssertionError(
                    f"square image of f-graph {i} is a connected planar "
                    "simple f-graph but is missing from the lower loop"
                )
            else:
                eqs.append(Equation(None, {i: Fraction(1)}, None))
    return eqs
