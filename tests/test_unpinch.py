"""WS-F validation: local (pull-model) equations must agree exactly with the
push-generated cusp system — every pre-image found exactly once, with the
same rational coefficient, for every cusp highlight of the lower loop."""

import pytest

from bootstrap_rules.canonical import cert_digest
from bootstrap_rules.datasets import cert_index, load_loop
from bootstrap_rules.highlights import highlight_orbits
from bootstrap_rules.rules.cusp import cusp_equations
from bootstrap_rules.unpinch import local_cusp_equation


def _validate_pair(L):
    dL, dLm1 = load_loop(L), load_loop(L - 1)
    push = {eq.key: eq for eq in cusp_equations(dL, dLm1)}
    idx = cert_index(dL)
    n_checked = 0
    for j, g in enumerate(dLm1.fgraphs):
        _, orbits = highlight_orbits(g, "cusp")
        for o in orbits:
            apex, wings = o.rep
            terms, target_cert = local_cusp_equation(
                g, apex, tuple(sorted(wings)), cert_index_L=idx)
            eq = push[cert_digest(target_cert)]
            assert eq.rhs == j
            assert terms == eq.lhs, (
                f"loop {L}: image {j} cusp {o.rep}: local {terms} "
                f"!= push {dict(eq.lhs)}")
            n_checked += 1
    return n_checked


# the checked counts equal the number of dataset cusp highlights of the
# lower loop (M-E0 image-mix table: 20 at 5->4, 121 at 6->5, 1121 at 7->6)
@pytest.mark.parametrize("L,n_expected", [(5, 20), (6, 121)])
def test_unpinch_matches_push(L, n_expected):
    assert _validate_pair(L) == n_expected


@pytest.mark.slow
def test_unpinch_matches_push_7_6():
    assert _validate_pair(7) == 1121
