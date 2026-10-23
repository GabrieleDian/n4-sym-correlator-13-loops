"""Sideways embedding kernel (W-1, ``scientific_log/walk_kernel/PLAN.md``):
the chord-removal H0 split reproduces the proven class-walk fibre exactly on
its covered domain (non-planar image, 3-connected H0). Exhaustive gates live
in ``scripts/validate_sideways_embed.py`` (0 mismatches at 6->5 .. 9->8);
this pins the 6->5 pair across engines plus the domain guards."""

import pytest

from bootstrap_rules import symmetry
from bootstrap_rules.datasets import load_loop
from bootstrap_rules.highlights import highlight_orbits
from bootstrap_rules.pinch import pinch_double_triangle
from bootstrap_rules.sideways_embed import (chord_reduced, fiber_from_image,
                                            sideways_fiber_embed)
from bootstrap_rules.sideways_gen import sideways_fiber_classes

ENGINES = ["pure"]
try:
    import pynauty  # noqa: F401

    ENGINES.append("nauty")
except ImportError:
    pass


@pytest.fixture(params=ENGINES)
def engine(request):
    old = symmetry.ENGINE
    symmetry.set_engine(request.param)
    yield request.param
    symmetry.set_engine(old)


def _sideways_orbits(L):
    dL = load_loop(L)
    for fg in dL.fgraphs:
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            img = pinch_double_triangle(fg, o.rep)
            if img.double_pole or not img.connected or img.planar:
                continue
            shared, wings = o.rep
            u, v = sorted(shared)
            yield fg, u, v, tuple(sorted(wings)), img


def test_embed_matches_class_walk_loop6(engine):
    covered = fallback = 0
    for fg, u, v, w, _img in _sideways_orbits(6):
        emb = sideways_fiber_embed(fg, u, v, w)
        if emb is None:
            fallback += 1
            continue
        assert emb == sideways_fiber_classes(fg, u, v, w)
        covered += 1
    assert covered == 118 and fallback == 3  # gate-run census, 6->5


def test_planar_image_rejected():
    dL = load_loop(6)
    for fg in dL.fgraphs:
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            img = pinch_double_triangle(fg, o.rep)
            if not (img.double_pole or not img.connected or img.planar):
                continue
            if img.double_pole or not img.connected:
                continue
            with pytest.raises(ValueError):
                fiber_from_image(img.fg, img.apex, tuple(sorted(img.wings)))
            return
    pytest.skip("no planar image found at loop 6")


def test_fc_embed_matches_class_walk_loop6(engine):
    """W-4b: the H0 split with planar_ok=True reproduces the class-walk on
    FACE-CONTAINED cusps of planar 3-connected images (the sector covers()
    excludes — the (w1, w2) pinch chord seals the wing-path face there).
    Exhaustive gates: scripts/validate_fc_embed.py, 0 mismatches at
    6->5 .. 8->7 exhaustive + 9->8/10->9 sampled."""
    from bootstrap_rules.embedding_cusp import (image_is_3_connected,
                                                is_face_contained)
    from bootstrap_rules.sideways_embed import solid_rotation

    covered = fallback = 0
    dL = load_loop(6)
    for fg in dL.fgraphs:
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            img = pinch_double_triangle(fg, o.rep)
            if img.double_pole or not img.connected or not img.planar:
                continue
            if not image_is_3_connected(img.fg):
                continue
            img.fg.rot = solid_rotation(img.fg)
            w = tuple(sorted(img.wings))
            if not is_face_contained(img.fg, img.apex, w):
                continue
            got = fiber_from_image(img.fg, img.apex, w, planar_ok=True)
            if got is None:
                fallback += 1
                continue
            shared, wings = o.rep
            u, v = sorted(shared)
            assert got == sideways_fiber_classes(fg, u, v,
                                                 tuple(sorted(wings)))
            covered += 1
    assert covered > 0 and fallback == 0


def test_fc_embed_rejects_chordless_cusp():
    """planar_ok=True is for face-contained cusps ONLY (caller
    discipline): a NON-face-contained planar cusp generally has no
    (w1, w2) chord at all, and the kernel refuses it loudly (P1
    ValueError) instead of mis-serving the fibre. Pins the loop-6
    graph-5 orbit-5 case from the 2026-08-04 review review."""
    from bootstrap_rules.embedding_cusp import is_face_contained
    from bootstrap_rules.sideways_embed import solid_rotation

    fg = load_loop(6).fgraphs[5]
    o = highlight_orbits(fg, "double_triangle")[1][5]
    img = pinch_double_triangle(fg, o.rep)
    w = tuple(sorted(img.wings))
    assert img.planar
    img.fg.rot = solid_rotation(img.fg)
    assert not is_face_contained(img.fg, img.apex, w)
    assert img.fg.adj.get(w, 0) == 0     # no chord -> P1 must fire
    with pytest.raises(ValueError, match="P1 violation"):
        fiber_from_image(img.fg, img.apex, w, planar_ok=True)


def test_fc_embed_fallback_none_on_kappa2_h0(engine):
    """The fallback contract: a face-contained cusp whose H0 is not
    3-connected returns None (caller falls back to the class-walk), and
    the walk fibre there is NON-empty — None must never be read as an
    empty fibre. Pins the loop-7 image-18 cusp (2,{6,8}) case from the
    2026-08-04 review review (15 walk classes)."""
    from bootstrap_rules.embedding_cusp import (image_is_3_connected,
                                                is_face_contained)
    from bootstrap_rules.graph import FGraph

    G = load_loop(7, keep_rotation=True).fgraphs[18]
    a, w1, w2 = 2, 6, 8
    assert image_is_3_connected(G) and is_face_contained(G, a, (w1, w2))
    assert fiber_from_image(G, a, (w1, w2), planar_ok=True) is None
    # pre-image frame (constructive_pipeline.pull_template inlined:
    # apex split u=a, v=n+1, one unit of v-share on the first A-port)
    n = G.n + 1
    v = n
    adj = dict(G.adj)
    key = (w1, w2)
    m = adj.get(key, 0) - 1
    if m == 0:
        adj.pop(key, None)
    else:
        adj[key] = m
    xstar = next(x for x in range(1, G.n + 1)
                 if x not in (a, w1, w2) and G.adj.get(
                     (a, x) if a < x else (x, a), 0) == 1)
    adj.pop((a, xstar) if a < xstar else (xstar, a))
    adj[(xstar, v) if xstar < v else (v, xstar)] = 1
    for e in ((a, v), (w1, v), (w2, v)):
        adj[(min(e), max(e))] = 1
    fg = FGraph(n, adj)
    walk = sideways_fiber_classes(fg, a, v, (w1, w2))
    assert len(walk) == 15


def test_chord_guard_is_p1():
    # every sideways image must carry chord net exactly +1 (P1); the reduced
    # H0 must be planar (contraction-minor law)
    for _fg, _u, _v, w, img in _sideways_orbits(6):
        h0 = chord_reduced(img.fg, img.wings)
        assert h0.adj.get(tuple(sorted(img.wings)), 0) == 0
        assert h0.is_solid_planar()
