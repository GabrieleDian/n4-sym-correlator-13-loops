"""The triangle-rule pull model: `unshrink_triangle` / `uncollapse_edge`.

The property that matters is COMPLETENESS -- an under-generating inverse
emits a well-formed equation silently missing terms, and every
self-consistency check downstream still passes. So the tests here compare
against `rules/triangle.py`'s push, which is complete by construction,
rather than against stored expectations.

`scripts/gate_unshrink.py` runs the same comparison exhaustively at
6->5, 7->6 and 8->7 (39,000+ terms); this is the fast subset that belongs
in the suite.
"""
from fractions import Fraction
from itertools import combinations, product

import pytest

from bootstrap_rules.canonical import cert_digest
from bootstrap_rules.datasets import load_loop
from bootstrap_rules.highlights import highlight_orbits
from bootstrap_rules.pinch import collapse_edge, shrink_triangle
from bootstrap_rules.symmetry import graph_key
from bootstrap_rules.unshrink import _splits, uncollapse_edge, unshrink_triangle


@pytest.mark.parametrize("parts", [2, 3])
@pytest.mark.parametrize("m", [-3, -2, -1, 0, 1, 2, 3])
def test_splits_is_exactly_the_capped_compositions(m, parts):
    """Every ordered tuple summing to m with each entry <= 1, and no other.

    The lower bound m - (parts - 1) is what makes the search finite; this
    checks it does not also make it incomplete, against a brute-force
    enumeration over a deliberately wider window.
    """
    got = set(_splits(m, parts))
    lo = m - parts - 3           # deliberately wider than the claimed bound
    want = {t for t in product(range(lo, 2), repeat=parts) if sum(t) == m}
    assert got == want


def _push_terms(loop, kind, shrink_fn):
    """{image cert: ({pre-image digest: term}, fg, merged, aut)}."""
    out = {}
    for fg in load_loop(loop).fgraphs:
        d = cert_digest(graph_key(fg)[0])
        for o in highlight_orbits(fg, kind)[1]:
            img = shrink_fn(fg, o.rep)
            bucket, _, _, _ = out.setdefault(
                img.cert, ({}, img.fg, img.merged, img.aut))
            bucket[d] = bucket.get(d, Fraction(0)) + Fraction(img.aut, o.sym)
    return out


def _pull_terms(fn, img_fg, merged, aut, cert):
    out = {}
    for cand, _raw, _hcert, coeff in fn(img_fg, merged,
                                        image_cert=cert, image_aut=aut):
        d = cert_digest(graph_key(cand)[0])
        out[d] = out.get(d, Fraction(0)) + coeff
    return out


@pytest.mark.parametrize("loop,kind,shrink_fn,unshrink_fn", [
    (6, "triangle", shrink_triangle, unshrink_triangle),
    (6, "edge", collapse_edge, uncollapse_edge),
    (5, "edge", collapse_edge, uncollapse_edge),
])
def test_pull_reproduces_push_on_every_image(loop, kind, shrink_fn, unshrink_fn):
    """Every image of the loop-L dataset: the pull's term map, restricted to
    dataset graphs, must equal the push's exactly.

    Also asserts the pull produces NO pre-image outside the dataset: the
    surgery's filters (weight 4, simple solid, planar, connected, forward
    shrink certificate) are supposed to characterise dataset f-graphs, and
    over-generation is as much a defect as under-generation.
    """
    push = _push_terms(loop, kind, shrink_fn)
    in_dataset = {cert_digest(graph_key(fg)[0]) for fg in load_loop(loop).fgraphs}
    assert push, "no images generated -- the test would be vacuous"

    for cert, (want, img_fg, merged, aut) in push.items():
        got = _pull_terms(unshrink_fn, img_fg, merged, aut, cert)
        assert not (set(got) - in_dataset), \
            f"pull produced a pre-image outside the loop-{loop} dataset"
        assert got == want


def test_pull_would_fail_if_a_term_were_dropped():
    """The comparison above is not vacuous: removing one pre-image from the
    pull's output must make it disagree with the push."""
    push = _push_terms(6, "triangle", shrink_triangle)
    cert, (want, img_fg, merged, aut) = next(
        (c, v) for c, v in push.items() if len(v[0]) > 1)
    got = _pull_terms(unshrink_triangle, img_fg, merged, aut, cert)
    assert got == want
    got.pop(next(iter(got)))
    assert got != want


def test_forward_shrink_recovers_the_image():
    """Every pre-image the pull returns must shrink back onto its image at
    the orbit the surgery created -- the decisive filter, restated as a
    test so a change to it cannot pass silently."""
    for fg in load_loop(6).fgraphs[:12]:
        for o in highlight_orbits(fg, "triangle")[1]:
            img = shrink_triangle(fg, o.rep)
            for cand, raw, _c, _co in unshrink_triangle(img.fg, img.merged):
                assert shrink_triangle(cand, raw).cert == img.cert
                assert cand.n == img.fg.n + 2
                assert not cand.has_double_pole()
                assert cand.is_solid_planar() and cand.is_solid_connected()


def test_uncollapse_edge_recovers_the_image():
    for fg in load_loop(6).fgraphs[:12]:
        for o in highlight_orbits(fg, "edge")[1]:
            img = collapse_edge(fg, o.rep)
            for cand, raw, _c, _co in uncollapse_edge(img.fg, img.merged):
                assert collapse_edge(cand, raw).cert == img.cert
                assert cand.n == img.fg.n + 1


def test_gate_switches_do_not_change_the_answer():
    """`neg_slack` / `symmetry` are gate-only switches (M-4D''): relaxing
    the planarity budget or disabling the corner-permutation break must
    leave the term map identical."""
    push = _push_terms(6, "triangle", shrink_triangle)
    for cert, (want, img_fg, merged, aut) in list(push.items())[:15]:
        base = _pull_terms(unshrink_triangle, img_fg, merged, aut, cert)
        for kw in ({"symmetry": False}, {"neg_slack": 3}):
            alt = {}
            for cand, _r, _h, coeff in unshrink_triangle(
                    img_fg, merged, image_cert=cert, image_aut=aut, **kw):
                d = cert_digest(graph_key(cand)[0])
                alt[d] = alt.get(d, Fraction(0)) + coeff
            assert alt == base, f"{kw} changed the answer"
