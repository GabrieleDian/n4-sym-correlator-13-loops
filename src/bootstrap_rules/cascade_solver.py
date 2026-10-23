"""WS-E layers 1+fallback: exact cascade solver over sharded stores.

M-E0 calibration showed the anchored 10->9 cusp system is solved *entirely*
by propagation (no elimination, zero residual). This solver scales that
design to L = 11/12: equation systems are loaded from sharded stores into
flat numpy-backed arrays (~26 B/term instead of ~930 B/eq of dicts), the
cascade propagates assignments to a fixpoint with exact Fraction arithmetic
at assignment time only, and whatever residual survives (measured: 0 at
10->9 for the full cascade) goes to the existing exact Fraction eliminator
``solve.solve_sparse``.

Certification (PLAN.md §5 WS-E): the caller gets exact assignments, an
explicit free-variable set, and conflict counts; ``scripts/rederive_ooc.py``
adds the substitution gate and the diff against shipped coefficients.

Anchored mode: lower-loop coefficients known; a cusp equation's constant is
c_j^(L-1) (or 0), a triangle equation's constant is its rhs terms contracted
with the known coefficients. Joint mode: both loops unknown — lower-loop
variables are encoded as ``n_unknowns_L + j`` and equations are homogeneous;
the caller supplies one reference anchor.
"""

from fractions import Fraction
from pathlib import Path


class LoadedSystem:
    """Flat exact system: sum_k coef[k] * var[k] = const[e] per equation."""

    __slots__ = ("terms_var", "terms_num", "terms_den", "eq_start",
                 "const_num", "const_den", "n_vars")

    def __init__(self, terms_var, terms_num, terms_den, eq_start,
                 const_num, const_den, n_vars):
        self.terms_var = terms_var
        self.terms_num = terms_num
        self.terms_den = terms_den
        self.eq_start = eq_start
        self.const_num = const_num
        self.const_den = const_den
        self.n_vars = n_vars

    def n_equations(self):
        return len(self.eq_start) - 1


def load_store_arrays(store_dirs, coeffs_lm1, n_vars, joint=False):
    """Load sharded stores (cusp and/or triangle) into one LoadedSystem.

    store_dirs: list of (rule, store_dir). Store invariants used here (both
    guaranteed by ``_StoreWriter`` and by ``equations.write_equations``):
    equation ids are consecutive from 0 per store, ascending in file order,
    and a given equation's rows (LHS terms then RHS rows) are contiguous.

    In anchored mode RHS rows are folded into exact constants using
    ``coeffs_lm1``; in joint mode RHS rows become terms on variables
    ``n_vars + j`` with negated coefficients and all constants are 0.
    Vectorized: only RHS rows (a few % at scale) touch Python-level loops.
    """
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from .outofcore import store_shards

    tv, tn, td, te = [], [], [], []  # per-batch numpy term chunks
    consts = []                       # per-store {eq: Fraction}
    n_eq_store = []
    eq_base = 0

    for s_idx, (rule, store_dir) in enumerate(store_dirs):
        cmap = {}
        max_eq = -1
        for path in store_shards(store_dir):
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=1 << 18):
                eqs = batch.column("equation").to_numpy()
                is_lhs = pc.equal(batch.column("side"), "lhs").to_numpy(
                    zero_copy_only=False)
                idxs = batch.column("index").to_numpy()
                nums = batch.column("num").to_numpy()
                dens = batch.column("den").to_numpy()
                if len(eqs):
                    max_eq = max(max_eq, int(eqs[-1]))
                if joint:
                    tv.append(np.where(is_lhs, idxs, idxs + n_vars))
                    tn.append(np.where(is_lhs, nums, -nums))
                    td.append(dens.copy())
                    te.append(eqs + eq_base)
                else:
                    tv.append(idxs[is_lhs])
                    tn.append(nums[is_lhs])
                    td.append(dens[is_lhs])
                    te.append(eqs[is_lhs] + eq_base)
                    rhs = np.nonzero(~is_lhs)[0]
                    for k in rhs:
                        c = Fraction(int(nums[k]), int(dens[k])) \
                            * coeffs_lm1[int(idxs[k])]
                        if c:
                            e = int(eqs[k])
                            cmap[e] = cmap.get(e, Fraction(0)) + c
        consts.append(cmap)
        n_eq_store.append(max_eq + 1)
        eq_base += max_eq + 1

    n_eq = eq_base
    terms_eq = np.concatenate(te) if te else np.zeros(0, dtype=np.int64)
    counts = np.bincount(terms_eq, minlength=n_eq)
    eq_start = np.zeros(n_eq + 1, dtype=np.int64)
    np.cumsum(counts, out=eq_start[1:])
    # rows are already grouped by ascending equation id in file order, so the
    # concatenated term chunks align with eq_start without any re-sort;
    # verify the invariant cheaply.
    if len(terms_eq) and np.any(np.diff(terms_eq) < 0):
        raise AssertionError("store rows not grouped by ascending equation id")

    const_num = [0] * n_eq
    const_den = [1] * n_eq
    base = 0
    for s_idx, cmap in enumerate(consts):
        for e, c in cmap.items():
            const_num[base + e] = c.numerator
            const_den[base + e] = c.denominator
        base += n_eq_store[s_idx]

    total_vars = n_vars + (len(coeffs_lm1) if joint else 0)
    return LoadedSystem(
        np.concatenate(tv) if tv else np.zeros(0, dtype=np.int64),
        np.concatenate(tn) if tn else np.zeros(0, dtype=np.int64),
        np.concatenate(td) if td else np.zeros(0, dtype=np.int64),
        eq_start,
        const_num, const_den, total_vars,
    )


def append_anchor(sys, var, value):
    """Append one singleton equation ``var = value`` (joint-mode anchor)."""
    import numpy as np

    sys.terms_var = np.append(sys.terms_var, np.int64(var))
    sys.terms_num = np.append(sys.terms_num, np.int64(1))
    sys.terms_den = np.append(sys.terms_den, np.int64(1))
    sys.eq_start = np.append(sys.eq_start, sys.eq_start[-1] + 1)
    sys.const_num.append(value.numerator)
    sys.const_den.append(value.denominator)


def cascade(sys):
    """Propagate to fixpoint: any equation reduced to one unknown assigns it.

    Returns (assignments dict {var: Fraction}, conflicts list, residual eq
    ids). Exact throughout; per-equation partial sums are kept as Fractions
    only where nonzero.
    """
    import numpy as np

    n_eq = sys.n_equations()
    terms_var = sys.terms_var
    terms_num = sys.terms_num
    terms_den = sys.terms_den
    eq_start = sys.eq_start
    remaining = np.diff(eq_start).astype(np.int64)

    # occurrence index (CSR): var -> term positions
    order = np.argsort(terms_var, kind="stable")
    occ_var_start = np.zeros(sys.n_vars + 1, dtype=np.int64)
    counts = np.bincount(terms_var, minlength=sys.n_vars)
    np.cumsum(counts, out=occ_var_start[1:])
    # term position -> equation id
    term_eq = np.repeat(np.arange(n_eq, dtype=np.int64),
                        np.diff(eq_start).astype(np.int64))

    assignments = {}
    known = {}  # eq -> accumulated Fraction of assigned terms
    conflicts = []
    queue = [int(e) for e in np.nonzero(remaining <= 1)[0]]

    def const_of(e):
        num, den = sys.const_num[e], sys.const_den[e]
        base = Fraction(num, den) if num else Fraction(0)
        k = known.get(e)
        return base - k if k is not None else base

    while queue:
        e = queue.pop()
        r = remaining[e]
        if r < 0:
            continue
        if r == 0:
            if const_of(e) != 0:
                conflicts.append(e)
            remaining[e] = -1
            continue
        if r != 1:
            continue
        lo, hi = eq_start[e], eq_start[e + 1]
        var = coef = None
        for k in range(lo, hi):
            v = int(terms_var[k])
            if v not in assignments:
                var = v
                coef = Fraction(int(terms_num[k]), int(terms_den[k]))
                break
        if var is None:  # duplicate queue entry raced; treat as length-0
            if const_of(e) != 0:
                conflicts.append(e)
            remaining[e] = -1
            continue
        value = const_of(e) / coef
        remaining[e] = -1
        assignments[var] = value
        lo2, hi2 = occ_var_start[var], occ_var_start[var + 1]
        for p in order[lo2:hi2]:
            e2 = int(term_eq[p])
            if remaining[e2] <= 0:
                continue
            if value != 0:
                add = Fraction(int(terms_num[p]), int(terms_den[p])) * value
                prev = known.get(e2)
                known[e2] = add if prev is None else prev + add
            remaining[e2] -= 1
            if remaining[e2] <= 1:
                queue.append(e2)

    residual = [int(e) for e in np.nonzero(remaining >= 2)[0]]
    return assignments, conflicts, residual


def solve_residual(sys, assignments, residual, progress=None):
    """Feed the residual to the exact Fraction eliminator, after an
    integer-normalized dedup pass.

    The joint 11->10 cascade leaves ~37 M residual equations over ~2.2 M
    unknowns (~17 eq/unknown, massively duplicated); handing them raw to
    ``solve_sparse`` is what timed out the first M-E4 joint run. Rows are
    normalized to a primitive integer signature (clear denominators, divide
    by content, fix leading sign) and deduplicated on compact tuples before
    the eliminator sees anything.
    """
    from math import gcd

    from .solve import solve_sparse

    seen = set()
    rows = []
    for n_done, e in enumerate(residual):
        lo, hi = sys.eq_start[e], sys.eq_start[e + 1]
        terms = {}
        const = Fraction(sys.const_num[e], sys.const_den[e])
        for k in range(lo, hi):
            v = int(sys.terms_var[k])
            c = Fraction(int(sys.terms_num[k]), int(sys.terms_den[k]))
            if v in assignments:
                if c and assignments[v]:
                    const -= c * assignments[v]
            else:
                terms[v] = terms.get(v, Fraction(0)) + c
        terms = {v: c for v, c in terms.items() if c}
        if not terms:
            if const != 0:
                rows.append(({}, const))  # surfaced as inconsistent
            continue
        # primitive integer signature: multiply by lcm of denominators,
        # divide by gcd of numerators, first coefficient positive
        items = sorted(terms.items())
        den_lcm = const.denominator
        for _, c in items:
            den_lcm = den_lcm * c.denominator // gcd(den_lcm, c.denominator)
        ints = [c.numerator * (den_lcm // c.denominator) for _, c in items]
        cint = const.numerator * (den_lcm // const.denominator)
        g = abs(cint)
        for x in ints:
            g = gcd(g, x)
        g = g or 1
        if ints[0] < 0:
            g = -g
        key = (tuple((v, x // g) for (v, _), x in zip(items, ints)),
               cint // g)
        if key in seen:
            continue
        seen.add(key)
        rows.append((terms, const))
        if progress and (n_done + 1) % progress == 0:
            print(f"  residual dedup: {n_done + 1}/{len(residual)}, "
                  f"{len(rows)} unique", flush=True)
    if progress:
        print(f"  residual: {len(rows)} unique rows of {len(residual)}",
              flush=True)
    del seen
    res = solve_sparse(rows)
    overlap = set(res.assignments) & set(assignments)
    bad = [v for v in overlap if res.assignments[v] != assignments[v]]
    if bad:
        raise AssertionError(f"residual solve contradicts cascade on {bad[:5]}")
    merged = dict(assignments)
    merged.update(res.assignments)
    return merged, res
