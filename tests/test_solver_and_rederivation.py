"""Exact solver unit tests + end-to-end re-derivation on small loops."""

from fractions import Fraction

import pytest

from bootstrap_rules.datasets import load_loop
from bootstrap_rules.experiments import rederive_anchored, rederive_joint
from bootstrap_rules.rules.cusp import cusp_equations
from bootstrap_rules.rules.triangle import triangle_equations
from bootstrap_rules.solve import solve_sparse

F = Fraction


def test_solve_unique():
    # x = 2; x + y = 5; y + z = 7  ->  x=2, y=3, z=4
    rows = [
        ({"x": F(1)}, F(2)),
        ({"x": F(1), "y": F(1)}, F(5)),
        ({"y": F(1), "z": F(1)}, F(7)),
    ]
    res = solve_sparse(rows)
    assert res.assignments == {"x": F(2), "y": F(3), "z": F(4)}
    assert not res.free_vars and res.consistent


def test_solve_requires_elimination():
    # no singletons: x+y=3, x-y=1  ->  x=2, y=1
    rows = [
        ({"x": F(1), "y": F(1)}, F(3)),
        ({"x": F(1), "y": F(-1)}, F(1)),
    ]
    res = solve_sparse(rows)
    assert res.assignments == {"x": F(2), "y": F(1)}


def test_solve_underdetermined():
    rows = [({"x": F(1), "y": F(1)}, F(3))]
    res = solve_sparse(rows, variables=["x", "y", "z"])
    assert not res.assignments
    assert res.free_vars == {"x", "y", "z"}
    assert res.consistent


def test_solve_inconsistent():
    rows = [
        ({"x": F(1)}, F(1)),
        ({"x": F(1)}, F(2)),
    ]
    res = solve_sparse(rows)
    assert not res.consistent


def test_solve_dedup_and_zero_rows():
    rows = [
        ({"x": F(2)}, F(4)),
        ({"x": F(1)}, F(2)),  # same after normalization
        ({}, F(0)),  # trivially satisfied
    ]
    res = solve_sparse(rows)
    assert res.assignments == {"x": F(2)} and res.consistent


def test_solve_backsubstitution_through_free_parameters():
    """A variable can be uniquely determined even though the pivot rows it
    chains through involve free parameters (review review finding):
    subtracting the two rows gives a = 0 while b, c stay free."""
    rows = [
        ({"a": F(-2), "b": F(3), "c": F(2)}, F(1)),
        ({"a": F(-1), "b": F(3), "c": F(2)}, F(1)),
    ]
    res = solve_sparse(rows, variables=["a", "b", "c"])
    assert res.assignments == {"a": F(0)}
    assert res.free_vars == {"b", "c"}


def test_solve_inconsistent_flags_assignments_invalid():
    res = solve_sparse([({"x": F(1)}, F(1)), ({"x": F(1)}, F(2))])
    assert not res.consistent  # assignments are meaningless in this state


def test_solve_homogeneous_chain_with_anchor():
    # a = b = c up to scale; anchoring a fixes all
    rows = [
        ({"a": F(1), "b": F(-1)}, F(0)),
        ({"b": F(1), "c": F(-1)}, F(0)),
        ({"a": F(1)}, F(7)),
    ]
    res = solve_sparse(rows)
    assert res.assignments == {"a": F(7), "b": F(7), "c": F(7)}


@pytest.fixture(scope="module")
def small_systems():
    data = {L: load_loop(L) for L in (5, 6, 7)}
    systems = {}
    for L in (6, 7):
        systems[L] = (
            cusp_equations(data[L], data[L - 1]),
            triangle_equations(data[L], data[L - 1]),
        )
    return data, systems


@pytest.mark.parametrize("L", [6, 7])
def test_rederive_anchored_small(L, small_systems):
    data, systems = small_systems
    rep = rederive_anchored(L, data=data, equations=systems[L])
    assert rep["determined"] == rep["unknowns"]
    assert rep["mismatches"] == 0 and rep["inconsistent"] == 0


@pytest.mark.parametrize("L", [6, 7])
def test_rederive_joint_small(L, small_systems):
    data, systems = small_systems
    rep = rederive_joint(L, data=data, equations=systems[L])
    assert rep["rank_deficit_is_one"]
    assert rep["mismatches"] == 0


@pytest.mark.slow
def test_loop8_invisible_antiprism_closed_by_triangle():
    """Cusp-only at 8->7 leaves exactly the anti-prism (f-graph 0, the
    cuboctahedron, no double-triangles) undetermined; the triangle rule
    closes it."""
    data = {7: load_loop(7), 8: load_loop(8)}
    cusp = cusp_equations(data[8], data[7])
    tri = triangle_equations(data[8], data[7])
    rep = rederive_anchored(8, data=data, equations=(cusp, []))
    assert rep["undetermined_vars"] == [0]
    assert rep["mismatches"] == 0
    rep2 = rederive_anchored(8, data=data, equations=(cusp, tri))
    assert rep2["determined"] == 2707 and rep2["mismatches"] == 0
