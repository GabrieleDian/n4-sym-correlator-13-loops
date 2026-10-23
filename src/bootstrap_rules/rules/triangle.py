"""The triangle rule: T(F^(L)) = 2 E(F^(L-1))  (arXiv:1609.00007 sec. 3.2,
one-loop derivation in arXiv:2410.09859 App. A; see docs/triangle_rule.md).

Per inequivalent shrunk image M (a multigraph on L+2 vertices with one
weight-6 merged vertex):

    sum_{(i,mu): T = M} (|M|/|f^tri_{i,mu}|) c_i^(L)
        = 2 sum_{(j,beta): E = M} (|M|/|f^edge_{j,beta}|) c_j^(L-1).

Unlike the cusp rule, images with double poles are kept (both sides live in
the same multigraph space) and there is no dataset matching or planarity
classification; empty sums on either side are legitimate equations.
"""

from fractions import Fraction

from ..canonical import cert_digest
from ..highlights import highlight_orbits
from ..pinch import collapse_edge, shrink_triangle


class TriangleEquation:
    """sum lhs c^(L) = sum rhs c^(L-1), coefficients exact Fractions."""

    __slots__ = ("key", "lhs", "rhs")

    def __init__(self, key, lhs, rhs):
        self.key = key
        self.lhs = lhs  # {i: Fraction}
        self.rhs = rhs  # {j: Fraction}

    def residual(self, coeffs_L, coeffs_Lm1):
        acc = sum((c * coeffs_L[i] for i, c in self.lhs.items()), Fraction(0))
        acc -= sum((c * coeffs_Lm1[j] for j, c in self.rhs.items()), Fraction(0))
        return acc


def _shrink_terms(loop_data, kind, shrink_fn, progress=None):
    """Accumulate {image_digest: {index: sum of |M|/|f^highlight|}}."""
    from .cusp import _iter_with_row_raws

    terms = {}
    for i, fg, raws in _iter_with_row_raws(loop_data, kind):
        _, orbits = highlight_orbits(fg, kind, raws=raws)
        for o in orbits:
            img = shrink_fn(fg, o.rep)
            d = cert_digest(img.cert)
            bucket = terms.setdefault(d, {})
            bucket[i] = bucket.get(i, Fraction(0)) + Fraction(img.aut, o.sym)
        if progress and (i + 1) % progress == 0:
            print(f"  {kind} shrinks: {i + 1}/{len(loop_data)} graphs", flush=True)
    return terms


def triangle_equations(loop_L, loop_Lm1, progress=None):
    """Generate the full L -> L-1 triangle-rule system, sorted by image."""
    lhs_terms = _shrink_terms(loop_L, "triangle", shrink_triangle, progress=progress)
    rhs_terms = _shrink_terms(loop_Lm1, "edge", collapse_edge, progress=progress)
    equations = []
    for d in sorted(set(lhs_terms) | set(rhs_terms)):
        equations.append(TriangleEquation(
            d,
            lhs_terms.get(d, {}),
            {j: 2 * c for j, c in rhs_terms.get(d, {}).items()},
        ))
    return equations


def validate_triangle(equations, coeffs_L, coeffs_Lm1):
    failures = []
    for eq in equations:
        r = eq.residual(coeffs_L, coeffs_Lm1)
        if r != 0:
            failures.append((eq, r))
    return len(equations) - len(failures), failures


def write_triangle_equations(equations, path):
    """Store a triangle system as parquet (one row per term; rhs terms carry
    their own rational coefficients, unlike the cusp store)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pathlib import Path

    eqids, digests, sides, idxs, nums, dens = [], [], [], [], [], []
    for e, eq in enumerate(equations):
        digest = eq.key.hex()
        for side, terms in (("lhs", eq.lhs), ("rhs", eq.rhs)):
            for i, c in sorted(terms.items()):
                eqids.append(e)
                digests.append(digest)
                sides.append(side)
                idxs.append(i)
                nums.append(c.numerator)
                dens.append(c.denominator)
    table = pa.table({
        "equation": pa.array(eqids, pa.int64()),
        "image_digest": pa.array(digests, pa.string()),
        "side": pa.array(sides, pa.string()),
        "index": pa.array(idxs, pa.int64()),
        "num": pa.array(nums, pa.int64()),
        "den": pa.array(dens, pa.int64()),
    })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def read_triangle_equations(path):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    eqs = {}
    for e, digest, side, idx, num, den in zip(
        table.column("equation").to_pylist(),
        table.column("image_digest").to_pylist(),
        table.column("side").to_pylist(),
        table.column("index").to_pylist(),
        table.column("num").to_pylist(),
        table.column("den").to_pylist(),
    ):
        eq = eqs.setdefault(e, TriangleEquation(bytes.fromhex(digest), {}, {}))
        getattr(eq, side)[idx] = Fraction(num, den)
    return [eqs[e] for e in sorted(eqs)]
