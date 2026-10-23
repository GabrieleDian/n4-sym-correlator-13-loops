"""Sparse rational bootstrap equations and their storage.

An equation from an L -> L-1 rule system, keyed by the canonical cert of the
common image object, has the form

    sum_i  coeff_i * c_i^(L)  =  rhs,

with rhs either c_j^(L-1) (index j) or identically 0 (non-planar / double-pole
image, or a cusp highlight with no pre-image). All coefficients are exact
``Fraction``s.
"""

from fractions import Fraction
from pathlib import Path


class Equation:
    __slots__ = ("key", "lhs", "rhs")

    def __init__(self, key, lhs, rhs):
        self.key = key  # image cert digest (bytes)
        self.lhs = lhs  # {i: Fraction} on c^(L)
        self.rhs = rhs  # int j (c^(L-1) index) or None (== 0)

    def residual(self, coeffs_L, coeffs_Lm1):
        """Exact residual when both loops' coefficients are substituted."""
        acc = sum((c * coeffs_L[i] for i, c in self.lhs.items()), Fraction(0))
        if self.rhs is not None:
            acc -= coeffs_Lm1[self.rhs]
        return acc

    def normalized(self):
        """Canonical hashable form (for dedup): sorted LHS terms scaled so the
        lowest-index coefficient is 1, plus the RHS index."""
        if not self.lhs:
            return ((), self.rhs)
        items = sorted(self.lhs.items())
        scale = items[0][1]
        return (tuple((i, c / scale) for i, c in items), self.rhs,
                Fraction(1) / scale if self.rhs is not None else None)


def dedup(equations):
    seen = set()
    out = []
    for eq in equations:
        k = eq.normalized()
        if k not in seen:
            seen.add(k)
            out.append(eq)
    return out


def write_equations(equations, loop, path):
    """Store an L -> L-1 equation system as parquet (one row per term)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    keys, digests, sides, idxs, nums, dens = [], [], [], [], [], []
    for e, eq in enumerate(equations):
        digest = eq.key.hex() if isinstance(eq.key, bytes) else (eq.key or "")
        for i, c in sorted(eq.lhs.items()):
            keys.append(e)
            digests.append(digest)
            sides.append("lhs")
            idxs.append(i)
            nums.append(c.numerator)
            dens.append(c.denominator)
        if eq.rhs is not None:
            keys.append(e)
            digests.append(digest)
            sides.append("rhs")
            idxs.append(eq.rhs)
            nums.append(1)
            dens.append(1)
    table = pa.table({
        "equation": pa.array(keys, pa.int64()),
        "image_digest": pa.array(digests, pa.string()),
        "side": pa.array(sides, pa.string()),
        "index": pa.array(idxs, pa.int64()),
        "num": pa.array(nums, pa.int64()),
        "den": pa.array(dens, pa.int64()),
    })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def read_equations(path):
    """Inverse of write_equations. Returns list of Equation (keys dropped)."""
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
        eq = eqs.setdefault(e, Equation(bytes.fromhex(digest) if digest else None, {}, None))
        if side == "lhs":
            eq.lhs[idx] = Fraction(num, den)
        else:
            eq.rhs = idx
    return [eqs[e] for e in sorted(eqs)]
