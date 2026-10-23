"""M-E4 cascade solver: exact re-derivation from sharded stores, plus the
residual-eliminator path on a system propagation alone cannot finish."""

from fractions import Fraction

import numpy as np

from bootstrap_rules.cascade_solver import (
    LoadedSystem,
    append_anchor,
    cascade,
    load_store_arrays,
    solve_residual,
)
from bootstrap_rules.datasets import load_loop
from bootstrap_rules.outofcore import generate_pair


def _stores(tmp_path, L):
    dirs = []
    for rule in ("cusp", "triangle"):
        out = tmp_path / f"{rule}_{L}"
        generate_pair(rule, L, tmp_path / "spills", out, processes=2,
                      target_fgraphs=20, progress=False)
        dirs.append((rule, out))
    return dirs


def test_anchored_and_joint_rederive_6_5(tmp_path):
    L = 6
    stores = _stores(tmp_path, L)
    coeffs_L = load_loop(L).coeffs
    coeffs_Lm1 = load_loop(L - 1).coeffs
    n = len(coeffs_L)

    sys_a = load_store_arrays(stores, coeffs_Lm1, n, joint=False)
    assignments, conflicts, residual = cascade(sys_a)
    assert not conflicts and not residual
    assert len(assignments) == n
    assert all(assignments[i] == coeffs_L[i] for i in range(n))

    sys_j = load_store_arrays(stores, coeffs_Lm1, n, joint=True)
    j_ref = next(j for j, c in enumerate(coeffs_Lm1) if c != 0)
    append_anchor(sys_j, n + j_ref, coeffs_Lm1[j_ref])
    assignments, conflicts, residual = cascade(sys_j)
    assert not conflicts and not residual
    shipped = list(coeffs_L) + list(coeffs_Lm1)
    assert len(assignments) == len(shipped)  # rank deficit exactly 1
    assert all(assignments[v] == shipped[v] for v in assignments)


def test_report_rejects_inconsistent_residual():
    """review round-2 finding: a residual system can assign every variable a
    value AND be contradictory; the certificate must then fail."""
    import sys as _sys
    from pathlib import Path

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from rederive_ooc import report

    from bootstrap_rules.solve import solve_sparse

    # x + y = 1, x + y = 2, x - y = 0: contradiction with all vars assigned
    res = solve_sparse([
        ({0: Fraction(1), 1: Fraction(1)}, Fraction(1)),
        ({0: Fraction(1), 1: Fraction(1)}, Fraction(2)),
        ({0: Fraction(1), 1: Fraction(-1)}, Fraction(0)),
    ])
    assert res.inconsistent
    shipped = {v: res.assignments.get(v, Fraction(0)) for v in (0, 1)}
    assert report("test", res.assignments, [], res, shipped, 2) is False


def test_residual_eliminator_path():
    """x + y = 3, x - y = 1: no singleton, cascade must hand the whole
    system to the exact eliminator, which determines x = 2, y = 1."""
    sys_r = LoadedSystem(
        terms_var=np.array([0, 1, 0, 1], dtype=np.int64),
        terms_num=np.array([1, 1, 1, -1], dtype=np.int64),
        terms_den=np.array([1, 1, 1, 1], dtype=np.int64),
        eq_start=np.array([0, 2, 4], dtype=np.int64),
        const_num=[3, 1],
        const_den=[1, 1],
        n_vars=2,
    )
    assignments, conflicts, residual = cascade(sys_r)
    assert not conflicts and not assignments and residual == [0, 1]
    merged, res = solve_residual(sys_r, assignments, residual)
    assert res.consistent and not res.free_vars
    assert merged == {0: Fraction(2), 1: Fraction(1)}
