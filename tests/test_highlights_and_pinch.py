"""Highlight enumeration and pinch tests anchored to arXiv:2410.09859 sec. 3:

- V_1^(6) = 2 cusp highlights with |f^vee(6)| in {2, 4};
- D_1^(6) = 1 double-triangle highlight with |f^diamond(6)| = 4;
- P(f^diamond(6)) = f^vee(5) (the K5 f-graph, non-planar);
- eqs. (pinch761), (pinch762): the two diamond orbits of f_1^(7) pinch onto
  the two cusp highlights of f_1^(6), both with unit equation coefficient.
"""

import pytest

from bootstrap_rules.datasets import cert_index, load_loop
from bootstrap_rules.graph import check_weights
from bootstrap_rules.highlights import highlight_orbits
from bootstrap_rules.pinch import pinch_double_triangle


def test_n6_cusp_orbits():
    fg = load_loop(2).fgraphs[0]
    aut, orbits = highlight_orbits(fg, "cusp", check=True)
    assert aut == 48
    assert sorted(o.sym for o in orbits) == [2, 4]
    # 36 raw cusps split into orbits of sizes 48/2 and 48/4
    assert sorted(o.size for o in orbits) == [12, 24]


def test_n6_double_triangle_orbit():
    fg = load_loop(2).fgraphs[0]
    _, orbits = highlight_orbits(fg, "double_triangle", check=True)
    assert len(orbits) == 1
    assert orbits[0].sym == 4
    assert orbits[0].size == 12


def test_pinch_6_to_5_gives_k5():
    fg = load_loop(2).fgraphs[0]
    _, orbits = highlight_orbits(fg, "double_triangle")
    img = pinch_double_triangle(fg, orbits[0].rep)
    assert img.fg.n == 5
    assert len(img.fg.solid_edges()) == 10  # K5
    assert not img.double_pole
    assert not img.planar  # K5 is non-planar yet ships as f_1^(5)
    assert img.aut == 4  # |f^vee(5)_{1,1}| (stabilizer of a cusp in S5)
    idx = cert_index(load_loop(1))
    assert img.plain_key()[0] in idx


def test_pinch_761_762():
    fg7 = load_loop(3).fgraphs[0]
    fg6 = load_loop(2).fgraphs[0]
    aut7, dts = highlight_orbits(fg7, "double_triangle", check=True)
    assert aut7 == 20
    assert sorted(o.sym for o in dts) == [2, 4]
    _, cusps6 = highlight_orbits(fg6, "cusp")
    cusp_certs = {o.cert: o.sym for o in cusps6}
    for o in dts:
        img = pinch_double_triangle(fg7, o.rep)
        check_weights(img.fg)
        assert img.cert in cusp_certs  # image is a cusp highlight of f_1^(6)
        assert img.aut == cusp_certs[img.cert]
        # both eqs reduce to c_1^(7) = c_1^(6): coefficient |f^vee|/|f^diamond| = 1
        assert img.aut == o.sym


def test_no_double_pole_images_below_loop8():
    """Verified fact of the planar dataset: pinch images with double poles
    first appear at loop 8 (the paper's n=7 double-pole example uses
    non-planar f-graphs, which the planar dataset does not contain)."""
    for loop in (5, 6, 7):
        for fg in load_loop(loop).fgraphs:
            _, orbits = highlight_orbits(fg, "double_triangle")
            for o in orbits:
                assert not pinch_double_triangle(fg, o.rep).double_pole


@pytest.mark.slow
def test_invisibility_census_loops_9_to_11():
    """Loops 9-10 have no f-graphs without double-triangles; loop 11 has
    exactly one - the chopped prism (row 1, single trivial-numerator
    f-graph, coefficient 'B' = -2), matching arXiv:2503.15593."""
    from bootstrap_rules.datasets import iter_rows
    from bootstrap_rules.fgraphs import parse_dial

    def invisible(dial):
        nbrs = {}
        for u, v in parse_dial(dial):
            nbrs.setdefault(u, set()).add(v)
            nbrs.setdefault(v, set()).add(u)
        return not any(
            len(nbrs[u] & nbrs[v]) >= 2 for u in nbrs for v in nbrs[u] if u < v
        )

    for loop, expected in ((9, []), (10, []), (11, [(1, "B")])):
        found = [
            (r, coeff)
            for r, (dial, coeff, _) in enumerate(iter_rows(loop))
            if invisible(dial)
        ]
        assert found == expected


@pytest.mark.slow
def test_double_pole_images_at_loop8():
    """Loop 8 produces exactly 6 double-pole preimage orbits, landing on
    exactly 3 distinct double-pole images (f_0^vee objects, each hit twice);
    they are multigraphs with a solid multiplicity >= 2."""
    n_dp = 0
    image_certs = set()
    for fg in load_loop(8).fgraphs:
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            img = pinch_double_triangle(fg, o.rep)
            if img.double_pole:
                n_dp += 1
                image_certs.add(img.cert)
                assert max(img.fg.adj.values()) >= 2
    assert n_dp == 6
    assert len(image_certs) == 3
