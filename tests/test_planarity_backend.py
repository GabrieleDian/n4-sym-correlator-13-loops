"""Cross-check the C Boyer-Myrvold planarity backend against networkx's LR
algorithm on real pinch images (WS-G dropped networkx from the hot path;
both must agree verdict-for-verdict) plus the Kuratowski anchors."""

import pytest

from bootstrap_rules.datasets import load_loop
from bootstrap_rules.graph import FGraph
from bootstrap_rules.highlights import highlight_orbits
from bootstrap_rules.pinch import pinch_double_triangle


def nx_planar(fg):
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from(range(1, fg.n + 1))
    g.add_edges_from(e for e, m in fg.adj.items() if m > 0)
    return nx.check_planarity(g, counterexample=False)[0]


def test_kuratowski_anchors():
    k5 = FGraph(5, {(i, j): 1 for i in range(1, 6) for j in range(i + 1, 6)})
    assert not k5.is_solid_planar()
    k33 = FGraph(6, {(i, j): 1 for i in (1, 2, 3) for j in (4, 5, 6)})
    assert not k33.is_solid_planar()
    # planar wheel W6 (12 edges — past the < 9 edge shortcut)
    wheel = {(1, k): 1 for k in range(2, 8)}
    wheel.update({(k, k + 1): 1 for k in range(2, 7)})
    wheel[(2, 7)] = 1
    assert FGraph(7, wheel).is_solid_planar()


def test_backend_agreement_on_pinch_images_7_6():
    planarity = pytest.importorskip("planarity")  # noqa: F841
    seen = set()
    checked = 0
    for fg in load_loop(7).fgraphs:
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            img = pinch_double_triangle(fg, o.rep)
            if img.cert in seen or img.double_pole:
                continue
            seen.add(img.cert)
            assert img.fg.is_solid_planar() == nx_planar(img.fg)
            checked += 1
    assert checked > 1500
