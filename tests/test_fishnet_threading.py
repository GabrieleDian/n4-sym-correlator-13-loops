"""Polygon-framed fishnets by threading (scripts/fishnet_threading.py; arXiv:2503.15593, "The Generalized Catalan
Conjecture"): the construction reproduces the paper's own figures graph for graph (read back from their TikZ sources in
litterature/), and the conjecture holds on the published data at loops <= 9 (the rest of the check, to loop 13, is
scientific_log/fishnet_threading/notes.md)."""
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fishnet_threading import (A, Truth, base_counts, crossings, multisets,  # noqa: E402
                               paper_figure, pairwise_crossing_triples, realisations)

from bootstrap_rules.canonical import cert_digest  # noqa: E402
from bootstrap_rules.graph import FGraph, check_weights  # noqa: E402
from bootstrap_rules.symmetry import graph_key  # noqa: E402
from fishnet_threading import PAPER_FIGURES  # noqa: E402

needs_figures = pytest.mark.skipif(not PAPER_FIGURES.is_dir(),
                                   reason="the figures of arXiv:2503.15593: run scripts/fetch_external.sh")


def _digest(fg):
    return cert_digest(graph_key(fg)[0])


def _with(m, extra):
    mult = base_counts(m)
    for d in extra:
        mult[d] = mult.get(d, 0) + 1
    return mult


def test_signed_catalan():
    assert [A(p) for p in range(3, 10)] == [1, -1, 2, -5, 14, -42, 132]


# the paper's figures of polygon-framed fishnets, with the value its text or caption gives (Figs. 2-6); anti6 (m = 3)
# is the octahedron, which has no diagonals and is checked on the data below
PAPER = [
    ("anti8", 4, -1), ("anti10", 6, 2), ("anti12", 8, -5),
    ("m6th13", 10, 5), ("m6th13th46", 12, -5),
    ("m4ex1", 9, 1), ("m4ex2", 10, 1), ("m4ex3", 12, 1),
    ("m5ex1", 11, -2), ("m5ex2", 12, -2), ("m6ex1", 12, -4),
    ("m6ex2", 12, -5), ("m7ex1", 12, -10), ("m8ex1", 12, -42),
    ("18ptcoeff8", 14, 8), ("18ptcoeff25", 14, 25), ("18ptcoeff132", 14, 132),
    ("37loop_prediction", 37, 388080),
]


@pytest.mark.parametrize("name,loop,value", PAPER)
@needs_figures
def test_paper_figure_is_the_construction(name, loop, value):
    """The authors' drawing, read back as an f-graph, IS the fishnet that its frame and numerators specify: same
    certificate, one arrangement, the stated prediction."""
    fg, frame, extra = paper_figure(name)
    check_weights(fg)
    assert fg.n - 4 == loop
    m = len(frame)
    mult = _with(m, extra)
    assert not pairwise_crossing_triples(m, mult)
    r = realisations(m, mult, tries=8)
    assert list(r) == [_digest(fg)]
    assert next(iter(r.values()))["prediction"] == value


@needs_figures
def test_paper_wrong_numerator_figure():
    """Fig. 3's third graph: the denominator of m6th13th46 with numerators on two crossing long diagonals -- not a
    fishnet (the fishnet those numerators specify has 17 vertices, not 16)."""
    fg, frame, extra = paper_figure("m6wrongnum")
    ok, _, _ = paper_figure("m6th13th46")
    den = lambda g: FGraph(g.n, {e: v for e, v in g.adj.items() if v > 0})  # noqa: E731
    assert _digest(den(fg)) == _digest(den(ok)) and _digest(fg) != _digest(ok)
    r = realisations(6, _with(6, extra), tries=8)
    assert all(x["fg"].n == 17 for x in r.values())


@needs_figures
def test_octahedron_is_A3():
    """m = 3: the 6-point anti-prism, the 2-loop octahedron, the only triangle-framed fishnet; coefficient A_3 = 1."""
    fg, frame, extra = paper_figure("anti6")
    assert (fg.n, len(frame), extra) == (6, 3, [])
    assert Truth().coeff(fg)[0] == Fraction(A(3))


@pytest.mark.parametrize("m", [4, 5, 6, 7, 8])
def test_antiprism(m):
    r = realisations(m, base_counts(m), tries=8)
    assert len(r) == 1
    r = next(iter(r.values()))
    assert r["fg"].n == 2 * m
    assert r["tiles"] == [3] * (2 * m) + [m]
    assert r["prediction"] == A(m)
    assert not any(v < 0 for v in r["fg"].adj.values())


def test_rectangular_fishnets_are_square_framed():
    # m = 4: a x b threads give a*b crossings; (a-1)(b-1) squares
    r = next(iter(realisations(4, _with(4, [(0, 2)]), tries=8).values()))     # 3 x 2
    assert r["fg"].n - 4 == 6 and r["tiles"].count(4) == 2 and r["prediction"] == 1


def test_crossings_count():
    assert crossings(6, base_counts(6)) == 6
    assert crossings(4, base_counts(4)) == 4
    assert len(multisets(4, 12)) == 5               # 2x2; 3x2, 2x3; 4x2, 2x4 (the 3x3 has 9 crossings)


def test_pairwise_crossing_triples():
    # the anti-prism has none (neighbouring short diagonals share an endpoint); three long diagonals of the hexagon do
    assert pairwise_crossing_triples(6, base_counts(6)) == []
    assert pairwise_crossing_triples(6, _with(6, [(0, 3), (1, 4)])) == []
    assert pairwise_crossing_triples(6, _with(6, [(0, 3), (1, 4), (2, 5)])) == [((0, 3), (1, 4), (2, 5))]
    # none at loop <= 13, so the census there does not rest on sampling
    assert not any(pairwise_crossing_triples(m, mult) for m in range(4, 9) for mult in multisets(m, 17))


@pytest.mark.slow
def test_conjecture_on_published_data_to_loop_9():
    """Every multiset with m + crossings <= 13 (loop <= 9) has exactly one arrangement, the census is the 7 distinct
    f-graphs of evidence/fishnets13.json at loops 4-9, and every one has the predicted coefficient."""
    truth = Truth()
    seen = {}
    for m in range(4, 7):
        for mult in multisets(m, 13):
            r = realisations(m, mult, tries=8)
            assert len(r) == 1, (m, mult)
            for dg, x in r.items():
                c, _ = truth.coeff(x["fg"])
                assert c == Fraction(x["prediction"]), (m, mult, x["tiles"], c)
                seen[dg] = x["fg"].n - 4
    assert sorted(seen.values()) == [4, 6, 6, 8, 8, 8, 9]
