"""Cusp-rule system tests: the 7->6 (loops 3->2) equation of the paper and
exact substitution of shipped coefficients on every loop pair.
"""

from fractions import Fraction

import pytest

from bootstrap_rules.datasets import load_loop
from bootstrap_rules.equations import dedup, read_equations, write_equations
from bootstrap_rules.rules.cusp import cusp_equations, validate_substitution


@pytest.fixture(scope="module")
def loops():
    return {L: load_loop(L) for L in range(1, 7)}


def test_2_to_1_k5_image_matches(loops):
    """The 6->5 pinch lands on K5 = f_1^(5), which is non-planar yet ships in
    the dataset; the 2->1 system must match it (not zero it out)."""
    eqs = cusp_equations(loops[2], loops[1])
    assert len(eqs) == 1
    assert eqs[0].lhs == {0: Fraction(1)}
    assert eqs[0].rhs == 0


def test_equation_order_deterministic(loops):
    """Equations are sorted by image digest. The digest is a blake2b content
    hash, so the order is PYTHONHASHSEED-independent by construction; this
    test only exercises same-process stability plus sortedness (cross-seed
    determinism was verified manually under PYTHONHASHSEED=1 and 2)."""
    a = cusp_equations(loops[5], loops[4])
    b = cusp_equations(loops[5], loops[4])
    assert [e.key for e in a] == [e.key for e in b]
    assert [e.key for e in a] == sorted(e.key for e in a)


def test_3_to_2_single_equation(loops):
    eqs = cusp_equations(loops[3], loops[2])
    # two cusp-highlight images, both carrying c_1^(7) = c_1^(6)
    assert len(eqs) == 2
    for eq in eqs:
        assert eq.lhs == {0: Fraction(1)}
        assert eq.rhs == 0
    assert len(dedup(eqs)) == 1  # the paper's single equation c_1 = b_1


@pytest.mark.parametrize("L", [3, 4, 5, 6])
def test_substitution_small_loops(L, loops):
    eqs = cusp_equations(loops[L], loops[L - 1])
    n_ok, failures = validate_substitution(
        eqs, loops[L].coeffs, loops[L - 1].coeffs
    )
    assert not failures


@pytest.mark.slow
@pytest.mark.parametrize("L", [7, 8])
def test_substitution_medium_loops(L):
    dL, dLm1 = load_loop(L), load_loop(L - 1)
    eqs = cusp_equations(dL, dLm1)
    _, failures = validate_substitution(eqs, dL.coeffs, dLm1.coeffs)
    assert not failures


def test_equation_roundtrip(tmp_path, loops):
    eqs = cusp_equations(loops[5], loops[4])
    path = tmp_path / "eqs.parquet"
    write_equations(eqs, 5, path)
    back = read_equations(path)
    assert len(back) == len(eqs)
    assert [e.key for e in back] == [e.key for e in eqs]
    assert [e.normalized() for e in back] == [e.normalized() for e in eqs]


def test_all_coefficients_are_fractions(loops):
    eqs = cusp_equations(loops[6], loops[5])
    for eq in eqs:
        for c in eq.lhs.values():
            assert isinstance(c, Fraction)
