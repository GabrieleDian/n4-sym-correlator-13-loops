"""Phase 4 re-derivation experiments: solve the bootstrap systems exactly
and diff against the shipped coefficients.

Modes (PROJECT_PLAN.md Phase 4):
  (a) anchored -- c^(L-1) fixed to its known values; solve for c^(L).
  (b) joint    -- both loops unknown; all rule equations are homogeneous in
      (c^(L), c^(L-1)), so at best everything is determined up to one global
      scale. We therefore anchor a single reference variable (a lower-loop
      graph with nonzero shipped coefficient); if the solver then determines
      *every* variable uniquely and consistently, the homogeneous system has
      rank deficit exactly 1.
"""

from fractions import Fraction
from pathlib import Path

from .datasets import load_loop
from .equations import read_equations
from .rules.triangle import read_triangle_equations
from .solve import solve_sparse

EQ_DIR = Path(__file__).resolve().parents[2] / "data" / "equations"


def _cusp_rows_anchored(eqs, coeffs_Lm1):
    for eq in eqs:
        const = coeffs_Lm1[eq.rhs] if eq.rhs is not None else Fraction(0)
        yield dict(eq.lhs), const


def _triangle_rows_anchored(eqs, coeffs_Lm1):
    for eq in eqs:
        const = sum((c * coeffs_Lm1[j] for j, c in eq.rhs.items()), Fraction(0))
        yield dict(eq.lhs), const


def _cusp_rows_joint(eqs):
    for eq in eqs:
        terms = {("L", i): c for i, c in eq.lhs.items()}
        if eq.rhs is not None:
            terms[("M", eq.rhs)] = terms.get(("M", eq.rhs), Fraction(0)) - 1
        yield terms, Fraction(0)


def _triangle_rows_joint(eqs):
    for eq in eqs:
        terms = {("L", i): c for i, c in eq.lhs.items()}
        for j, c in eq.rhs.items():
            terms[("M", j)] = terms.get(("M", j), Fraction(0)) - c
        yield terms, Fraction(0)


def load_pair_equations(L, use_triangle=False, eq_dir=EQ_DIR):
    cusp = read_equations(Path(eq_dir) / f"cusp_{L}_{L - 1}.parquet")
    tri = (
        read_triangle_equations(Path(eq_dir) / f"triangle_{L}_{L - 1}.parquet")
        if use_triangle
        else []
    )
    return cusp, tri


def rederive_anchored(L, use_triangle=False, eq_dir=EQ_DIR, data=None,
                      equations=None):
    """Mode (a). Returns a report dict. ``equations`` optionally supplies
    (cusp_eqs, triangle_eqs) directly instead of reading the stores."""
    dL = data[L] if data else load_loop(L)
    dLm1 = data[L - 1] if data else load_loop(L - 1)
    cusp, tri = equations if equations else load_pair_equations(L, use_triangle, eq_dir)

    rows = list(_cusp_rows_anchored(cusp, dLm1.coeffs))
    rows.extend(_triangle_rows_anchored(tri, dLm1.coeffs))
    res = solve_sparse(rows, variables=range(len(dL)))

    mismatches = [
        (i, v, dL.coeffs[i])
        for i, v in res.assignments.items()
        if v != dL.coeffs[i]
    ]
    return {
        "mode": "anchored",
        "pair": (L, L - 1),
        "valid": res.consistent,  # determined/mismatch counts meaningless otherwise
        "equations": len(rows),
        "unknowns": len(dL),
        "determined": len(res.assignments),
        "undetermined": len(res.free_vars),
        "undetermined_vars": sorted(res.free_vars) if len(res.free_vars) < 50 else None,
        "mismatches": len(mismatches),
        "mismatch_sample": mismatches[:10],
        "inconsistent": len(res.inconsistent),
    }


def rederive_joint(L, use_triangle=False, eq_dir=EQ_DIR, data=None,
                   equations=None):
    """Mode (b): both loops unknown + one reference anchor. Returns report."""
    dL = data[L] if data else load_loop(L)
    dLm1 = data[L - 1] if data else load_loop(L - 1)
    cusp, tri = equations if equations else load_pair_equations(L, use_triangle, eq_dir)

    rows = list(_cusp_rows_joint(cusp))
    rows.extend(_triangle_rows_joint(tri))
    # anchor: first lower-loop graph with nonzero shipped coefficient
    j_ref = next(j for j, c in enumerate(dLm1.coeffs) if c != 0)
    rows.append(({("M", j_ref): Fraction(1)}, dLm1.coeffs[j_ref]))

    variables = [("L", i) for i in range(len(dL))] + [("M", j) for j in range(len(dLm1))]
    res = solve_sparse(rows, variables=variables)

    shipped = {("L", i): c for i, c in enumerate(dL.coeffs)}
    shipped.update({("M", j): c for j, c in enumerate(dLm1.coeffs)})
    mismatches = [
        (v, val, shipped[v]) for v, val in res.assignments.items()
        if val != shipped[v]
    ]
    return {
        "mode": "joint",
        "pair": (L, L - 1),
        "valid": res.consistent,
        "equations": len(rows),
        "unknowns": len(variables),
        "determined": len(res.assignments),
        "undetermined": len(res.free_vars),
        "undetermined_vars": sorted(res.free_vars) if len(res.free_vars) < 50 else None,
        "rank_deficit_is_one": not res.free_vars and not res.inconsistent,
        "mismatches": len(mismatches),
        "mismatch_sample": mismatches[:10],
        "inconsistent": len(res.inconsistent),
    }
