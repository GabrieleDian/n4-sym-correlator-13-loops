"""Embedding inverse cusp rule (verticalcusprule port): on its covered domain
(3-connected dataset image, non-face-contained cusp) it must reproduce the
validated unpinch/push equation exactly — same pre-image terms, same rational
coefficients — while generating only planar candidates by construction.

Also guards the two documented exclusions: face-contained cusps are redundant
(covered separately by ``scripts/verify_fc_redundancy.py``) and non-3-connected
images are coefficient 0 through the tested range."""

import pytest

from bootstrap_rules import symmetry
from bootstrap_rules.datasets import cert_index, load_loop
from bootstrap_rules.embedding_cusp import (
    _split_candidates,
    covers,
    embedding_cusp_equation,
    embedding_unpinch,
    image_faces,
    image_is_3_connected,
    is_face_contained,
    validate_pair_embedding,
)
from bootstrap_rules.highlights import highlight_orbits
from bootstrap_rules.pinch import pinch_double_triangle
from bootstrap_rules.symmetry import graph_key, highlighted_key_fast


ENGINES = ["pure"]
try:
    import pynauty  # noqa: F401

    ENGINES.append("nauty")
except ImportError:
    pass


@pytest.fixture(params=ENGINES)
def engine(request):
    """Run the perf-invariant checks under every canonicalization engine — the
    cert-reuse and guard invariants are engine-sensitive, so the campaign engine
    (nauty) must satisfy them too, not just the reference pure labeler."""
    old = symmetry.ENGINE
    symmetry.set_engine(request.param)
    yield request.param
    symmetry.set_engine(old)


def _covered_cusps(L):
    """Yield (image, apex, sorted-wings) for every covered cusp at pair L->L-1."""
    dLm1 = load_loop(L - 1, keep_rotation=True)
    for g in dLm1.fgraphs:
        _, orbits = highlight_orbits(g, "cusp")
        for o in orbits:
            apex, w = o.rep[0], tuple(sorted(o.rep[1]))
            if covers(g, apex, w):
                yield g, apex, w


@pytest.mark.parametrize("L", [5, 6])
def test_embedding_matches_push_fast(L):
    st = validate_pair_embedding(L)
    assert st["n_failures"] == 0, st["failures"]
    assert st["covered_cusps"] > 0
    assert st["non3conn_nonzero_coeff"] == 0


@pytest.mark.slow
def test_embedding_matches_push_7_6():
    st = validate_pair_embedding(7)
    assert st["n_failures"] == 0, st["failures"]
    assert st["covered_cusps"] == 590
    assert st["non3conn_nonzero_coeff"] == 0


def test_embedding_candidates_are_planar_and_connected():
    """Every candidate the split emits is a valid planar, connected f-graph."""
    dLm1 = load_loop(5, keep_rotation=True)
    seen = 0
    for g in dLm1.fgraphs:
        _, orbits = highlight_orbits(g, "cusp")
        for o in orbits:
            apex, wings = o.rep
            if not covers(g, apex, tuple(sorted(wings))):
                continue
            for cand, _cert, coeff in embedding_unpinch(
                    g, apex, tuple(sorted(wings))):
                assert cand.is_solid_planar()
                assert cand.is_solid_connected()
                assert coeff > 0
                seen += 1
    assert seen > 0


def test_covers_matches_components():
    """covers == 3-connected image AND not face-contained (consistency)."""
    dLm1 = load_loop(6, keep_rotation=True)
    for g in dLm1.fgraphs:
        three = image_is_3_connected(g)
        _, orbits = highlight_orbits(g, "cusp")
        for o in orbits:
            apex, w = o.rep[0], tuple(sorted(o.rep[1]))
            assert covers(g, apex, w) == (
                three and not is_face_contained(g, apex, w))


def test_embedding_equation_keys_are_dataset_indices():
    """With a cert index, equation terms are keyed by valid loop-L indices."""
    dL = load_loop(5)
    dLm1 = load_loop(4, keep_rotation=True)
    idx = cert_index(dL)
    for g in dLm1.fgraphs:
        _, orbits = highlight_orbits(g, "cusp")
        for o in orbits:
            apex, w = o.rep[0], tuple(sorted(o.rep[1]))
            if not covers(g, apex, w):
                continue
            terms, _ = embedding_cusp_equation(g, apex, w, cert_index_L=idx)
            assert all(0 <= k < len(dL) for k in terms)


# --- perf-optimization invariants (each must stay exact) ---------------------

def test_faces_cache_matches_uncached(engine):
    """Passing a precomputed ``faces=`` must not change the equation vs the
    per-call recompute (face tracing depends only on solid edges + rotation)."""
    dL = load_loop(5)
    idx = cert_index(dL)
    checked = 0
    for g, apex, w in _covered_cusps(5):
        uncached = embedding_cusp_equation(g, apex, w, cert_index_L=idx)
        cached = embedding_cusp_equation(g, apex, w, cert_index_L=idx,
                                         faces=image_faces(g))
        assert cached == uncached
        checked += 1
    assert checked > 0


def test_preimage_cert_equals_graph_key(engine):
    """The reused pre-image cert ``dt_cert[0]`` equals ``graph_key(cand)[0]`` —
    the invariant that lets ``embedding_cusp_equation`` skip a canonicalization."""
    checked = 0
    for g, apex, w in _covered_cusps(5):
        for cand, dt_cert, _coeff in embedding_unpinch(g, apex, w):
            assert dt_cert[0] == graph_key(cand)[0]
            checked += 1
    assert checked > 0


def test_pinch_back_guard_never_fires(engine):
    """The removed pinch-back guard is redundant: every candidate the split
    emits (over both flips, before dedup) pinches back to the image."""
    checked = 0
    for g, apex, w in _covered_cusps(5):
        faces = image_faces(g)
        cusp_edges = [tuple(sorted((apex, x))) for x in w]
        target_cert, _ = highlighted_key_fast(g, cusp_edges)
        for flip in (False, True):
            for cand in _split_candidates(g, apex, w, flip, faces=faces):
                new = cand.n
                dt_raw = (frozenset((apex, new)), frozenset(w))
                assert pinch_double_triangle(cand, dt_raw).cert == target_cert
                checked += 1
    assert checked > 0
