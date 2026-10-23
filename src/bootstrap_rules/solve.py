"""Exact sparse linear solver for the bootstrap systems.

Rows are (terms, const) with ``terms = {var: Fraction}`` meaning
``sum coef * var = const``; vars are arbitrary hashables. All arithmetic is
``fractions.Fraction`` — no floats anywhere.

Strategy (the systems are extremely sparse — most rows have 1-3 terms):

1. normalize + dedup rows;
2. singleton propagation: rows with one unknown assign it; substitutions can
   cascade (an occurrence index makes this linear-ish);
3. residual elimination: repeatedly take the shortest unresolved row, pivot
   on its variable with the fewest occurrences, eliminate that variable from
   every other row (Markowitz-flavoured), then re-run propagation.

The result reports exact assignments, undetermined variables, and any
inconsistent rows (0 = nonzero after full substitution). When the system is
inconsistent, assignments are the values forced along the way and have no
solution meaning — check ``SolveResult.consistent`` before using them.
"""

from fractions import Fraction


class SolveResult:
    __slots__ = ("assignments", "free_vars", "inconsistent")

    def __init__(self, assignments, free_vars, inconsistent):
        self.assignments = assignments  # {var: Fraction}
        self.free_vars = free_vars  # set of vars never determined
        self.inconsistent = inconsistent  # list of (terms, const) residues

    @property
    def consistent(self):
        return not self.inconsistent


def solve_sparse(rows, variables=None):
    """Solve ``sum coef*var = const`` rows exactly.

    rows: iterable of ({var: Fraction}, Fraction).
    variables: optional iterable of all variables of interest (so that
        variables appearing in no row are reported as free).
    """
    # --- internal state ---------------------------------------------------
    live = {}  # row_id -> (terms dict, const)
    occ = {}  # var -> set of row_ids
    assignments = {}
    inconsistent = []
    queue = []  # row_ids that may be singletons/empty
    seen = set()  # dedup of normalized rows
    next_id = 0

    def normalize(terms, const):
        items = sorted(terms.items(), key=lambda kv: repr(kv[0]))
        scale = items[0][1]
        return (tuple((v, c / scale) for v, c in items), const / scale)

    def add_row(terms, const):
        nonlocal next_id
        terms = {v: c for v, c in terms.items() if c != 0}
        # substitute already-known variables immediately
        for v in [v for v in terms if v in assignments]:
            const -= terms.pop(v) * assignments[v]
        if not terms:
            if const != 0:
                inconsistent.append(({}, const))
            return
        key = normalize(terms, const)
        if key in seen:
            return
        seen.add(key)
        rid = next_id
        next_id += 1
        live[rid] = (terms, const)
        for v in terms:
            occ.setdefault(v, set()).add(rid)
        if len(terms) == 1:
            queue.append(rid)

    def assign(var, value):
        assignments[var] = value
        for rid in list(occ.pop(var, ())):
            terms, const = live[rid]
            const -= terms.pop(var) * value
            live[rid] = (terms, const)
            if len(terms) <= 1:
                queue.append(rid)

    def propagate():
        while queue:
            rid = queue.pop()
            if rid not in live:
                continue
            terms, const = live[rid]
            if len(terms) > 1:
                continue
            del live[rid]
            if not terms:
                if const != 0:
                    inconsistent.append((terms, const))
                continue
            (var, coef), = terms.items()
            occ.get(var, set()).discard(rid)
            value = const / coef
            if var in assignments:
                if assignments[var] != value:
                    inconsistent.append(({var: coef}, const))
                continue
            assign(var, value)

    # --- load -------------------------------------------------------------
    for terms, const in rows:
        add_row(dict(terms), Fraction(const))
    propagate()

    # --- residual elimination ----------------------------------------------
    _back_rows = []  # (pivot, terms, const) in elimination order
    while live:
        rid = min(live, key=lambda r: (len(live[r][0]), r))
        terms, const = live[rid]
        del live[rid]
        for v in terms:
            occ.get(v, set()).discard(rid)
        # pivot: variable with fewest other occurrences
        pivot = min(terms, key=lambda v: (len(occ.get(v, ())), repr(v)))
        pcoef = terms[pivot]
        others = list(occ.get(pivot, ()))
        for oid in others:
            oterms, oconst = live.pop(oid)
            for v in oterms:
                occ.get(v, set()).discard(oid)
            factor = oterms[pivot] / pcoef
            new_terms = dict(oterms)
            del new_terms[pivot]
            for v, c in terms.items():
                if v == pivot:
                    continue
                nc = new_terms.get(v, Fraction(0)) - factor * c
                if nc == 0:
                    new_terms.pop(v, None)
                else:
                    new_terms[v] = nc
            add_row(new_terms, oconst - factor * const)
        # keep the pivot row for back-substitution
        _back_rows.append((pivot, terms, const))
        propagate()

    # --- back-substitution over eliminated pivot rows ----------------------
    # Pivot rows may chain through later pivots, so substitute *affine
    # expressions* over the remaining free variables, not just concrete
    # values: expr[v] = (const, {free_var: coef}). A pivot whose expression
    # has an empty variable part is determined even though intermediate
    # pivots depend on free parameters.
    expr = {}

    def as_expr(v):
        if v in assignments:
            return assignments[v], {}
        return expr.get(v, (Fraction(0), {v: Fraction(1)}))

    for pivot, terms, const in reversed(_back_rows):
        if pivot in assignments:
            continue
        acc_c = const
        acc_v = {}
        for v, c in terms.items():
            if v == pivot:
                continue
            vc, vv = as_expr(v)
            acc_c -= c * vc
            for w, wc in vv.items():
                nc = acc_v.get(w, Fraction(0)) - c * wc
                if nc == 0:
                    acc_v.pop(w, None)
                else:
                    acc_v[w] = nc
        pcoef = terms[pivot]
        acc_c /= pcoef
        acc_v = {w: wc / pcoef for w, wc in acc_v.items()}
        if acc_v:
            expr[pivot] = (acc_c, acc_v)
        else:
            assignments[pivot] = acc_c

    all_vars = set(occ) | set(assignments)
    if variables is not None:
        all_vars |= set(variables)
    free_vars = {v for v in all_vars if v not in assignments}
    return SolveResult(assignments, free_vars, inconsistent)
