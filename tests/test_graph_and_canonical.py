"""FGraph model + canonical labeler tests.

Anchors: |Aut| = 120 (n=5, K5), 48 (n=6, arXiv:2410.09859 sec. 3),
20 (n=7, arXiv:2503.15593 sec. 2 example).
"""

import random

import pytest

from bootstrap_rules import symmetry
from bootstrap_rules.canonical import canonical_form
from bootstrap_rules.datasets import load_loop
from bootstrap_rules.graph import FGraph, check_weights, fgraph_from_row
from bootstrap_rules.symmetry import graph_key

# The engine matters here in a way it does not in most test files: `graph_key`
# DISPATCHES on BOOTSTRAP_RULES_ENGINE while `canonical_form` is always the
# pure reference labeler, and the two engines' certificate vocabularies differ
# by design (`symmetry.py`: "a whole generation run must use one engine
# end-to-end"). nauty's cert is `(n_gadget, edges-as-pairs, colors)` over the
# gadget graph; pure's is `(n, colors, (a, b, net-multiplicity) triples)` over
# the f-graph itself. Comparing one against the other is meaningless, and two
# tests here used to do exactly that — they passed only because the default
# engine makes `graph_key` and `canonical_form` the same function. Under
# `BOOTSTRAP_RULES_ENGINE=nauty`, which is the campaign default, they failed.
# Same fixture idiom as `test_wsa_highlight_certs.py`.
ENGINES = ["pure"]
try:
    import pynauty  # noqa: F401

    ENGINES.append("nauty")
except ImportError:
    pass


@pytest.fixture(params=ENGINES)
def engine(request):
    """Run the anchor under every available engine: the campaign engine
    (nauty) must satisfy the same invariants as the reference labeler."""
    old = symmetry.ENGINE
    symmetry.set_engine(request.param)
    yield request.param
    symmetry.set_engine(old)


@pytest.mark.parametrize("loop,aut", [(1, 120), (2, 48), (3, 20)])
def test_aut_anchors(loop, aut, engine):
    ld = load_loop(loop)
    assert len(ld) == 1
    assert graph_key(ld.fgraphs[0])[1] == aut


def test_loop2_is_k6_minus_perfect_matching():
    fg = load_loop(2).fgraphs[0]
    assert fg.n == 6
    assert len(fg.solid_edges()) == 12  # 15 - 3
    assert not fg.dashed_edges()
    assert all(w == 4 for w in fg.weights())


def test_weights_validated_loops_1_to_7():
    for loop in range(1, 8):
        for fg in load_loop(loop).fgraphs:
            check_weights(fg)  # raises on violation


def test_canonical_relabeling_invariance(engine):
    """Canonicalization is label-independent — for the engine in use.

    Both sides go through `graph_key`, so this tests whichever engine is
    active. It used to canonicalize the original with `graph_key` and the
    relabeled copy with `canonical_form`, which compares two different
    certificate vocabularies as soon as the engine is not the default.
    """
    rng = random.Random(20260711)
    for loop in (4, 5, 6):
        for fg in load_loop(loop).fgraphs:
            cert, aut = graph_key(fg)
            perm = list(range(1, fg.n + 1))
            rng.shuffle(perm)
            relabeled = {}
            for (i, j), m in fg.adj.items():
                a, b = perm[i - 1], perm[j - 1]
                relabeled[(a, b) if a < b else (b, a)] = m
            cert2, aut2 = graph_key(FGraph(fg.n, relabeled))
            assert cert == cert2 and aut == aut2


def test_canonical_round_trip():
    """M0 round-trip: rebuild a graph from its certificate's canonical edge
    list and re-canonicalize — the certificate must be reproduced exactly.

    This one is about the REFERENCE labeler specifically, and stays on
    `canonical_form` on both sides whatever the ambient engine is: inverting a
    certificate needs the pure vocabulary, where an edge is `(a, b, net)`.
    nauty's certificate is over the gadget graph and its edges are bare pairs
    — there is no f-graph to rebuild from it, which is why unpacking it as
    triples raised `ValueError: not enough values to unpack`.
    """
    for loop in (4, 5, 6):
        for fg in load_loop(loop).fgraphs:
            cert, aut = canonical_form(fg.n, fg.adj, tuple(fg.weights()))
            n, vcols, edges = cert
            rebuilt = {(a + 1, b + 1): m for a, b, m in edges}
            weights = [0] * n
            for (i, j), m in rebuilt.items():
                weights[i - 1] += m
                weights[j - 1] += m
            cert2, aut2 = canonical_form(n, rebuilt, tuple(weights))
            assert cert2 == cert and aut2 == aut


def test_certs_distinct_loop7(engine):
    certs = {graph_key(fg)[0] for fg in load_loop(7).fgraphs}
    assert len(certs) == 220  # 220 distinct 7-loop f-graphs (paper Table 1)


def test_fgraph_rejects_numerator_on_denominator_edge():
    with pytest.raises(ValueError):
        # triangle denominator with a numerator factor on edge (a,b)
        fgraph_from_row("bc,ac,ab", "a,b")
