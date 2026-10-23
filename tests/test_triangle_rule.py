"""Triangle-rule tests anchored to arXiv:1609.00007 sec. 3.2.

Key anchors: the 7->6 system has exactly 433 graph-inequivalent images, and
contains the paper's sample identity c_a + 2 c_b + c_c = 2 c_d with shipped
values {+1, +1, -1 | +1} (eq. triangle_rule_example).
"""

from fractions import Fraction

import pytest

from bootstrap_rules.datasets import load_loop
from bootstrap_rules.graph import check_weights
from bootstrap_rules.pinch import collapse_edge, shrink_triangle
from bootstrap_rules.rules.triangle import (
    read_triangle_equations,
    triangle_equations,
    validate_triangle,
    write_triangle_equations,
)


@pytest.fixture(scope="module")
def loops():
    return {L: load_loop(L) for L in range(1, 7)}


def test_shrink_images_have_weight6_vertex(loops):
    fg = loops[4].fgraphs[0]
    from bootstrap_rules.highlights import raw_triangles, raw_edges

    tri = raw_triangles(fg)[0]
    img = shrink_triangle(fg, tri)
    assert img.fg.n == fg.n - 2
    assert sorted(img.fg.weights())[-1] == 6
    check_weights(img.fg, special=img.merged)

    e = raw_edges(fg)[0]
    img2 = collapse_edge(fg, e)
    assert img2.fg.n == fg.n - 1
    check_weights(img2.fg, special=img2.merged)


@pytest.mark.parametrize("L", [2, 3, 4, 5, 6])
def test_triangle_substitution(L, loops):
    eqs = triangle_equations(loops[L], loops[L - 1])
    _, failures = validate_triangle(eqs, loops[L].coeffs, loops[L - 1].coeffs)
    assert not failures


@pytest.mark.slow
def test_7_to_6_433_images_and_anchor_identity():
    d7, d6 = load_loop(7), load_loop(6)
    eqs = triangle_equations(d7, d6)
    assert len(eqs) == 433  # paper: 433 graph-inequivalent images of T(F^(7))
    _, failures = validate_triangle(eqs, d7.coeffs, d6.coeffs)
    assert not failures
    # the sample identity: lhs coefficients {1, 1, 2}, rhs {2}, shipped
    # values {+1, +1, -1} = 2 * (+1). The paper's exemplar cannot be singled
    # out without its graph labels; the system contains exactly 5 equations
    # of this shape and value pattern (regression-pinned), one of which is
    # the paper's.
    hits = [
        eq for eq in eqs
        if sorted(eq.lhs.values()) == [1, 1, 2]
        and list(eq.rhs.values()) == [Fraction(2)]
        and sorted(d7.coeffs[i] for i in eq.lhs) == [-1, 1, 1]
        and [d6.coeffs[j] for j in eq.rhs] == [1]
    ]
    assert len(hits) == 5


def test_triangle_equation_roundtrip(tmp_path, loops):
    eqs = triangle_equations(loops[5], loops[4])
    path = tmp_path / "tri.parquet"
    write_triangle_equations(eqs, path)
    back = read_triangle_equations(path)
    assert len(back) == len(eqs)
    for a, b in zip(eqs, back):
        assert a.key == b.key and a.lhs == b.lhs and a.rhs == b.rhs


def test_all_triangle_coefficients_are_fractions(loops):
    for eq in triangle_equations(loops[6], loops[5]):
        assert all(isinstance(c, Fraction) for c in eq.lhs.values())
        assert all(isinstance(c, Fraction) for c in eq.rhs.values())
