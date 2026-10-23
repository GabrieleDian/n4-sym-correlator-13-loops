"""The cusp (double-triangle) rule: bootstrap equations for a loop pair.

For every inequivalent cusp-highlighted image f^vee (eq. (pinchRule) of
arXiv:2410.09859):

    sum_{f^diamond : P(f^diamond) = f^vee}  (|f^vee| / |f^diamond|) c_i^(L)
        =  c_j^(L-1)   if f^vee is a cusp highlight of the dataset f-graph j,
        =  0           if the image has a double pole, is non-planar, or is
                       disconnected (a product of lower-point objects, absent
                       from the connected-correlator basis) — and also when a
                       dataset cusp highlight has no pre-image at all (empty
                       LHS).

Note the L-1 = 1 special case: the unique n=5 f-graph is K5, non-planar yet
in the dataset, so at that level non-planarity never excuses an unmatched
image.
"""

from fractions import Fraction

from ..canonical import cert_digest
from ..equations import Equation
from ..highlights import RAW_FNS, highlight_orbits
from ..pinch import pinch_double_triangle


def _iter_with_row_raws(loop_data, kind):
    """Yield (i, fg, raws) with raw highlights computed once per dataset row
    (they depend only on the row's shared solid skeleton; B8)."""
    raw_fn = RAW_FNS[kind]
    last_row = None
    raws = None
    for i, fg in enumerate(loop_data.fgraphs):
        row = loop_data.row_of[i][0]
        if row != last_row:
            last_row = row
            raws = raw_fn(fg)
        yield i, fg, raws


def rhs_cusp_index(loop_data, progress=None):
    """Enumerate all cusp highlights of a loop's f-graphs.

    Returns {cert_digest: (j, |f^vee|)} over inequivalent (j, alpha).
    """
    rhs = {}
    for j, fg, raws in _iter_with_row_raws(loop_data, "cusp"):
        _, orbits = highlight_orbits(fg, "cusp", raws=raws)
        for o in orbits:
            d = cert_digest(o.cert)
            if d in rhs:
                raise AssertionError(
                    f"cusp-highlight cert collision: f-graphs {rhs[d][0]} and {j}"
                )
            rhs[d] = (j, o.sym)
        if progress and (j + 1) % progress == 0:
            print(f"  rhs cusps: {j + 1}/{len(loop_data)} graphs", flush=True)
    return rhs


def cusp_equations(loop_L, loop_Lm1, progress=None, strict=True):
    """Generate the full L -> L-1 cusp-rule system.

    Consistency checks (strict): a matched image must not have a double pole,
    and its |f^vee| must agree between the pinched image and the dataset-side
    highlight orbit; an unmatched image must have a double pole, be
    disconnected, or be non-planar (non-planarity not accepted at L-1 = 1,
    where K5 ships in the dataset).

    Memory note: the RHS index is built first, so every pinched image is
    classified eagerly (once per unique image cert) and immediately
    discarded — only the sparse term dictionaries are held, which is what
    makes the 10->9 run (~900k graphs, tens of millions of pinches) fit in
    memory.
    """
    rhs = rhs_cusp_index(loop_Lm1, progress=progress)
    lhs = {}
    checked = set()  # image digests already strict-classified
    for i, fg, raws in _iter_with_row_raws(loop_L, "double_triangle"):
        _, orbits = highlight_orbits(fg, "double_triangle", raws=raws)
        for o in orbits:
            img = pinch_double_triangle(fg, o.rep)
            d = cert_digest(img.cert)
            terms = lhs.setdefault(d, {})
            terms[i] = terms.get(i, Fraction(0)) + Fraction(img.aut, o.sym)
            if strict and d not in checked:
                checked.add(d)
                if d in rhs:
                    _, sym_rhs = rhs[d]
                    if img.double_pole:
                        raise AssertionError(
                            "double-pole image matched a dataset cusp"
                        )
                    if img.aut != sym_rhs:
                        raise AssertionError(
                            f"|f^vee| mismatch: image {img.aut} vs dataset {sym_rhs}"
                        )
                # An unmatched image may only be zeroed if it is a double
                # pole, disconnected, or non-planar. Non-planarity is no
                # excuse at loop_Lm1 == 1: the unique n=5 f-graph is K5,
                # which is non-planar yet ships in the dataset
                # (arXiv:1609.00007 fn. 14), so *any* unmatched simple
                # connected image is an error there.
                elif not img.double_pole and img.connected and (
                    img.planar or loop_Lm1.loop == 1
                ):
                    raise AssertionError(
                        "simple connected image not found in the lower-loop "
                        f"dataset (loop {loop_Lm1.loop}); dataset incomplete "
                        "or pinch wrong"
                    )
        if progress and (i + 1) % progress == 0:
            print(f"  lhs pinches: {i + 1}/{len(loop_L)} graphs", flush=True)

    equations = []
    for d in sorted(set(rhs) | set(lhs)):
        terms = lhs.get(d, {})
        if d in rhs:
            equations.append(Equation(d, terms, rhs[d][0]))
        else:
            equations.append(Equation(d, terms, None))
    return equations


def validate_substitution(equations, coeffs_L, coeffs_Lm1):
    """Substitute shipped coefficients; return (n_ok, failures)."""
    failures = []
    for eq in equations:
        r = eq.residual(coeffs_L, coeffs_Lm1)
        if r != 0:
            failures.append((eq, r))
    return len(equations) - len(failures), failures
