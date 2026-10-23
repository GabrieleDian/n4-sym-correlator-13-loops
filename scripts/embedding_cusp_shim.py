"""Thin re-export shim for the K1 embedding-kernel dispatch
(pipeline_prototype): the production embedding rule's pieces, plus a
faces-reusing covers() so 3-connectivity and the face structure are
computed once per image rather than once per cusp."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bootstrap_rules.embedding_cusp import (  # noqa: F401,E402
    embedding_unpinch, image_faces, image_is_3_connected,
    is_face_contained)


def covers_cheap(g, apex, wings, faces):
    """covers() with the 3-connectivity test hoisted by the caller and
    the face structure reused."""
    return not is_face_contained(g, apex, wings, faces=faces)


def computed_rotation(fg):
    """A clockwise rotation system for a planar solid graph via
    networkx check_planarity (K1 slice 2: member-side images carry no
    Dial rotation). For 3-connected graphs the embedding is unique up
    to reflection, and embedding_unpinch unions both flips, so either
    orientation is fine. Returns rot as list-of-neighbour-lists
    indexed by vertex-1, or None if tracing fails."""
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(1, fg.n + 1))
    G.add_edges_from(e for e, m in fg.adj.items() if m > 0)
    ok, emb = nx.check_planarity(G)
    if not ok:
        return None
    rot = []
    for v in range(1, fg.n + 1):
        nbrs = list(G.neighbors(v))
        if not nbrs:
            return None
        order = [nbrs[0]]
        first = nbrs[0]
        nxt = emb[v][first]["cw"]
        while nxt != first:
            order.append(nxt)
            nxt = emb[v][nxt]["cw"]
        rot.append(order)
    return rot
