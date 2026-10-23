"""Symmetry factors |f|, |f^diamond|, |f^vee|, ... via canonical forms.

All symmetry factors are automorphism-group orders of (possibly highlighted)
f-graphs. Highlights are encoded as an extra tag on the edge color: the color
of pair e becomes (net_multiplicity, tag) with tag = 1 on highlighted edges.
A highlight's internal structure (shared edge of a double-triangle, apex of a
cusp, ...) is recoverable from the tagged edge set alone, so a single tag
suffices: automorphisms preserving the tagged set are exactly the highlight's
stabilizer in Aut(f), whose order is the paper's |f^{...}| symmetry factor.
"""

import os

from .canonical import canonical_form

# Engine selection (M-E2): "pure" is the reference pure-Python I-R labeler;
# "nauty" the gadget-encoded pynauty engine (engine_nauty.py). Certificate
# vocabularies differ between engines, so a whole generation run must use one
# engine end-to-end; switches are validated by the system-level gate (§6.2).
ENGINE = os.environ.get("BOOTSTRAP_RULES_ENGINE", "pure")


def set_engine(name):
    global ENGINE
    if name not in ("pure", "nauty"):
        raise ValueError(f"unknown canonicalization engine {name!r}")
    ENGINE = name


def graph_key(fg):
    """(canonical cert, |Aut|) of a plain f-graph."""
    if ENGINE == "nauty":
        from . import engine_nauty

        return engine_nauty.graph_key(fg, _weight_colors(fg))
    return canonical_form(fg.n, fg.adj, _weight_colors(fg))


def graph_key_auts(fg):
    """(cert, |Aut|, canon_pos, auts) of a plain f-graph — one I-R run that
    also witnesses the canonical relabeling and the full (tiny) Aut group."""
    if ENGINE == "nauty":
        from . import engine_nauty

        return engine_nauty.graph_key_auts(fg, _weight_colors(fg))
    return canonical_form(fg.n, fg.adj, _weight_colors(fg), want_auts=True)


def tagged_set_key(canon_pos, auts, highlight_edges):
    """Canonical form of a highlighted edge set, given the base graph's
    canonical data (WS-A: no second individualization-refinement run).

    Returns (min_tagged, orbit_size): ``min_tagged`` is the lexicographically
    minimal image of the (1-based) edge set under Aut, mapped through the
    canonical relabeling — label-independent, so
    ``(base cert, min_tagged)`` is a canonical form of the highlighted graph
    for a fixed engine; ``orbit_size`` is the size of the edge set's
    Aut-orbit, so the highlighted graph's |Aut| (the paper's symmetry factor
    |f^...|) is ``aut_order // orbit_size`` (orbit-stabilizer).
    """
    images = set()
    for sigma in auts:
        img = []
        for u, v in highlight_edges:
            a, b = canon_pos[sigma[u - 1]], canon_pos[sigma[v - 1]]
            img.append((a, b) if a < b else (b, a))
        img.sort()
        images.add(tuple(img))
    return min(images), len(images)


def highlighted_key_fast(fg, highlight_edges, base=None):
    """(cert, |Aut|) of a highlighted f-graph via one base-graph I-R run.

    Certificates are (base cert, minimal tagged edge set) pairs — a different
    (but equally canonical) vocabulary from :func:`highlighted_key`, which
    runs I-R on the tag-colored graph directly. ``base`` optionally supplies
    a precomputed ``graph_key_auts(fg)`` result.
    """
    cert, aut_order, canon_pos, auts = base if base else graph_key_auts(fg)
    min_tagged, orbit_size = tagged_set_key(canon_pos, auts, highlight_edges)
    assert aut_order % orbit_size == 0
    return (cert, min_tagged), aut_order // orbit_size


def highlighted_key(fg, highlight_edges, special_vertex=None):
    """(canonical cert, |Aut|) of an f-graph with a set of highlighted edges.

    highlight_edges: iterable of (i, j) pairs (i < j) that must be solid
    edges of fg. special_vertex: optionally distinguish one vertex (used for
    shrink images with a weight-6 merged vertex; redundant there but cheap).
    """
    hset = set(highlight_edges)
    missing = [e for e in hset if fg.adj.get(e, 0) <= 0]
    if missing:
        raise ValueError(f"highlight edges {missing} are not solid edges")
    edge_colors = {e: (m, 1 if e in hset else 0) for e, m in fg.adj.items()}
    vcols = _weight_colors(fg)
    if special_vertex is not None:
        vcols = tuple(
            (w, 1 if v == special_vertex else 0)
            for v, w in enumerate(vcols, start=1)
        )
    return canonical_form(fg.n, edge_colors, vcols)


def _weight_colors(fg):
    """Vertex colors = conformal weights (an Aut-invariant; helps refinement)."""
    return tuple(fg.weights())
