"""Square (rung) rule tests: direct detection, validation against shipped
coefficients, and the correspondence with the cusp rule
(arXiv:2503.15593: the square rule as the unique-pre-image case).
"""

from fractions import Fraction

import pytest

from bootstrap_rules.datasets import cert_index, load_loop
from bootstrap_rules.rules.cusp import cusp_equations, validate_substitution
from bootstrap_rules.rules.square import (
    cross_check_with_cusp,
    square_equations,
    square_faces,
)


@pytest.fixture(scope="module")
def loops():
    return {L: load_loop(L) for L in range(1, 7)}


def test_loop2_square_gives_k5_equality(loops):
    """K6-minus-matching has square faces; the image is K5 = f_1^(5) (dataset
    match despite non-planarity), asserting c_1^(2) = c_1^(1)."""
    idx = cert_index(loops[1])
    eqs = square_equations(loops[2], idx)
    assert len(eqs) == 1
    assert eqs[0].lhs == {0: Fraction(1)} and eqs[0].rhs == 0


@pytest.mark.parametrize("L", [2, 3, 4, 5, 6])
def test_square_substitution(L, loops):
    idx = cert_index(loops[L - 1])
    eqs = square_equations(loops[L], idx)
    _, failures = validate_substitution(eqs, loops[L].coeffs, loops[L - 1].coeffs)
    assert not failures


@pytest.mark.parametrize("L", [4, 5, 6])
def test_direct_squares_subset_of_cusp_equalities(L, loops):
    """Every direct square equality appears among the single-term
    coefficient-1 cusp equations (no degenerate cases below loop 7)."""
    idx = cert_index(loops[L - 1])
    direct = {(next(iter(e.lhs)), e.rhs) for e in square_equations(loops[L], idx)}
    cusp = cusp_equations(loops[L], loops[L - 1])
    via_cusp = {
        (next(iter(e.lhs)), e.rhs)
        for e in cusp
        if len(e.lhs) == 1 and next(iter(e.lhs.values())) == Fraction(1)
    }
    assert direct <= via_cusp


def test_cross_check_face_level(loops):
    """Face-level correspondence: each square face's diamond highlight
    pinches to the square image; the cusp equation is the exact equality
    (loops <= 6 have no degenerate faces)."""
    for L in (4, 5, 6):
        idx = cert_index(loops[L - 1])
        cusp = cusp_equations(loops[L], loops[L - 1])
        by_digest = {e.key: e for e in cusp}
        n, mismatches = cross_check_with_cusp(loops[L], by_digest, idx)
        assert n > 0 and not mismatches


@pytest.mark.slow
def test_degenerate_face_loop7():
    """First degenerate square face: f-graph 125 at 7->6. Its diamond
    highlight has |f^vee|/|f^diamond| = 2, so the cusp equation is
    2 c_125 = c_7 while the square rule says c_125 = c_7 -- jointly forcing
    both to zero, as the shipped values confirm."""
    d7, d6 = load_loop(7), load_loop(6)
    idx = cert_index(d6)
    cusp = cusp_equations(d7, d6)
    by_digest = {e.key: e for e in cusp}
    _, mismatches = cross_check_with_cusp(d7, by_digest, idx)
    assert [(m[0], m[1]) for m in mismatches] == [(125, 11)]
    assert d7.coeffs[125] == 0 and d6.coeffs[7] == 0


def test_square_faces_structure(loops):
    """Every detected square face is a degree-4 vertex with a solid 4-cycle."""
    fg = loops[6].fgraphs[0]
    for z, (u1, u2, u3, u4) in square_faces(fg):
        nbrs = fg.solid_neighbors()
        assert sorted((u1, u2, u3, u4)) == nbrs[z]
        for a, b in ((u1, u2), (u2, u3), (u3, u4), (u4, u1)):
            assert fg.adj.get((a, b) if a < b else (b, a)) == 1
