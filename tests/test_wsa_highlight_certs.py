"""WS-A anchors: Aut-group witnesses and group-action highlight certificates.

The efficiency project replaced per-raw-highlight canonicalization with one
I-R run per graph plus a group action (PLAN.md WS-A). These tests pin down:
- the witnessed Aut group is a genuine automorphism group of the right order
  (anchors |Aut| = 120/48/20 as in the Phase-0 suite);
- highlighted certificates are relabeling-invariant;
- symmetry factors agree with the direct tagged-graph I-R (check=True) for
  every highlight kind on small loops.
"""

import random

import pytest

from bootstrap_rules import symmetry
from bootstrap_rules.datasets import load_loop
from bootstrap_rules.graph import FGraph
from bootstrap_rules.highlights import highlight_orbits
from bootstrap_rules.symmetry import graph_key_auts

ENGINES = ["pure"]
try:
    import pynauty  # noqa: F401

    ENGINES.append("nauty")
except ImportError:
    pass


@pytest.fixture(params=ENGINES)
def engine(request):
    """Run each anchor under every available canonicalization engine —
    the campaign engine (nauty) must satisfy the same invariants as the
    reference pure-Python labeler."""
    old = symmetry.ENGINE
    symmetry.set_engine(request.param)
    yield request.param
    symmetry.set_engine(old)


@pytest.mark.parametrize("loop,aut", [(1, 120), (2, 48), (3, 20)])
def test_aut_group_witness(loop, aut, engine):
    fg = load_loop(loop).fgraphs[0]
    _, aut_order, canon_pos, auts = graph_key_auts(fg)
    assert aut_order == aut
    assert len(auts) == aut and len(set(auts)) == aut
    identity = tuple(range(fg.n))
    assert identity in auts
    for sigma in auts:
        # sigma preserves signed net multiplicities (0-based tuples)
        mapped = {}
        for (i, j), m in fg.adj.items():
            a, b = sigma[i - 1] + 1, sigma[j - 1] + 1
            mapped[(a, b) if a < b else (b, a)] = m
        assert mapped == fg.adj
    # closure: the witnessed set is a group
    aset = set(auts)
    for s in list(aset)[:20]:
        for t in list(aset)[:20]:
            assert tuple(s[t[v]] for v in range(fg.n)) in aset


def test_symmetry_factors_match_direct_tagged_ir(engine):
    """check=True re-derives every orbit's |f^...| via a full pure-Python
    I-R on the tag-colored graph and asserts agreement with the group-action
    factor — under the nauty engine this is also a cross-engine check."""
    for loop in (2, 3, 4, 5):
        for fg in load_loop(loop).fgraphs:
            for kind in ("cusp", "double_triangle", "triangle", "edge"):
                highlight_orbits(fg, kind, check=True)


def test_highlighted_certs_relabeling_invariant(engine):
    rng = random.Random(20260712)
    for loop in (4, 5):
        for fg in load_loop(loop).fgraphs:
            for kind in ("cusp", "double_triangle"):
                _, orbits = highlight_orbits(fg, kind)
                ref = sorted(o.cert for o in orbits)
                perm = list(range(1, fg.n + 1))
                rng.shuffle(perm)
                relabeled = {}
                for (i, j), m in fg.adj.items():
                    a, b = perm[i - 1], perm[j - 1]
                    relabeled[(a, b) if a < b else (b, a)] = m
                fg2 = FGraph(fg.n, relabeled)
                _, orbits2 = highlight_orbits(fg2, kind)
                assert sorted(o.cert for o in orbits2) == ref
                assert sorted((o.size, o.sym) for o in orbits2) == \
                    sorted((o.size, o.sym) for o in orbits)
