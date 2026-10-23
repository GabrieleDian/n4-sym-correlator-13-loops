"""Exchange-move sideways generator: from a single dataset pre-image seed it
reconstructs the full pinch fibre of a sideways (non-dataset) image, WITHOUT
building the image, and matches ``unpinch`` term-for-term.

Correctness proof: ``scientific_log/inverse_cusp_rule/sideways_generator.md`` §5
(split-lattice connectivity + pinch-invariance). Exhaustive validation lives in
``scripts/validate_sideways_gen.py``; this pins small pairs across engines."""

from fractions import Fraction

import pytest

from bootstrap_rules import symmetry
from bootstrap_rules.canonical import cert_digest
from bootstrap_rules.datasets import cert_index, load_loop
from bootstrap_rules.highlights import highlight_orbits
from bootstrap_rules.pinch import pinch_double_triangle
from bootstrap_rules.sideways_gen import sideways_fiber
from bootstrap_rules.symmetry import highlighted_key_fast
from bootstrap_rules.unpinch import unpinch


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


def _dataset_cusp_certs(dLm1):
    certs = set()
    for g in dLm1.fgraphs:
        _, orbits = highlight_orbits(g, "cusp")
        for o in orbits:
            certs.add(cert_digest(o.cert))
    return certs


def _check_pair(L, full_lattice=False):
    """Generator == unpinch (coeff up to the common |f^vee|) + substitution=0,
    over every sideways image of the pair. Returns (#sideways_images, #ok)."""
    dL, dLm1 = load_loop(L, keep_rotation=True), load_loop(L - 1)
    idx = cert_index(dL)
    dataset = _dataset_cusp_certs(dLm1)
    seen = set()
    n_img = n_ok = 0
    for fg in dL.fgraphs:
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            img = pinch_double_triangle(fg, o.rep)
            d = cert_digest(img.cert)
            if d in dataset or d in seen:
                continue
            # sideways iff not a dataset f-graph
            is_sideways = img.double_pole or not img.connected or (
                not img.planar and dLm1.loop != 1)
            if not is_sideways:
                continue
            seen.add(d)
            n_img += 1
            shared, wings = o.rep
            u, v = sorted(shared)
            w1, w2 = sorted(wings)

            gen = sideways_fiber(fg, u, v, (w1, w2), full_lattice=full_lattice)
            gen_coeff = {cert_digest(c): Fraction(1, a) for c, a in gen.items()}

            ref = unpinch(img.fg, img.apex, img.wings)
            ref_coeff = {cert_digest(dc): co for (_c, _r, dc, co) in ref}
            target_aut = highlighted_key_fast(
                img.fg, [(min(img.apex, w), max(img.apex, w))
                         for w in img.wings])[1]

            assert set(gen_coeff) == set(ref_coeff), f"L={L}: term set differs"
            for k in gen_coeff:
                assert gen_coeff[k] * target_aut == ref_coeff[k], (
                    f"L={L}: coeff differs on {k.hex()[:8]}")
            total = sum((Fraction(1, a) * dL.coeffs[idx[c[0]]]
                         for c, a in gen.items()), Fraction(0))
            assert total == 0, f"L={L}: shipped coeffs violate equation ({total})"
            n_ok += 1
    return n_img, n_ok


# sideways (non-planar) image counts: 66 at 6->5, 909 at 7->6
@pytest.mark.parametrize("L,n_expected", [(6, 66)])
def test_sideways_gen_matches_unpinch(engine, L, n_expected):
    n_img, n_ok = _check_pair(L)
    assert n_img == n_expected
    assert n_ok == n_img


def test_full_lattice_mode_agrees(engine):
    # the proof-guaranteed traversal (through non-planar intermediates) must
    # give the identical fibre as the fast planar-only traversal.
    assert _check_pair(6, full_lattice=True) == _check_pair(6)


def test_class_walk_matches_full_lattice(engine):
    """The window-pruned class-walk (M-G1) == the full-lattice BFS,
    fibre-for-fibre over EVERY fibre of 6->5 — all sectors (nonplanar /
    disconnected / double-pole / dataset image). Exhaustive 7->6 + 8->7 and
    the 22 §5f counterexample fibres: scripts/validate_class_walk.py."""
    from bootstrap_rules.sideways_gen import sideways_fiber_classes

    dL = load_loop(6, keep_rotation=True)
    seen = set()
    n = 0
    for fg in dL.fgraphs:
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            if o.cert in seen:
                continue
            shared, wings = o.rep
            u, v = sorted(shared)
            w = tuple(sorted(wings))
            ref = sideways_fiber(fg, u, v, w, full_lattice=True)
            seen.update(ref)
            assert sideways_fiber_classes(fg, u, v, w) == ref
            n += 1
    assert n == 187  # 66 sideways + 121 dataset fibres at 6->5


@pytest.mark.slow
def test_class_walk_special_sectors_8_7():
    """Pinned sector coverage for the class-walk (review finding): the lone
    8->7 disconnected-image fibre and the 3 double-pole fibres — the two
    sectors absent from 6->5 — must match the full-lattice BFS exactly."""
    from bootstrap_rules.sideways_gen import sideways_fiber_classes

    dL = load_loop(8, keep_rotation=True)
    seen = set()
    hit = {"disconnected": 0, "double_pole": 0}
    for fg in dL.fgraphs:
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            img = pinch_double_triangle(fg, o.rep)
            sector = ("double_pole" if img.double_pole else
                      "disconnected" if not img.connected else None)
            if sector is None:
                continue
            d = cert_digest(img.cert)
            if d in seen:
                continue
            seen.add(d)
            shared, wings = o.rep
            u, v = sorted(shared)
            w = tuple(sorted(wings))
            ref = sideways_fiber(fg, u, v, w, full_lattice=True)
            assert sideways_fiber_classes(fg, u, v, w) == ref
            hit[sector] += 1
    assert hit == {"disconnected": 1, "double_pole": 3}


@pytest.mark.slow
def test_class_walk_split_fibre_9_8():
    """Pinned §5f counterexample coverage: the first of the 22 split fibres
    at 9->8 (image digest 0e9c2eb1..., seed graph 7444, mu_a=3, 8 certs in
    2 tau-orbit components) — the hard-reachability shape the fast BFS
    cannot traverse — must match the full-lattice BFS exactly. Digests are
    nauty-engine-specific, so the test pins the engine."""
    from bootstrap_rules import symmetry
    from bootstrap_rules.sideways_gen import sideways_fiber_classes

    if symmetry.ENGINE != "nauty":
        pytest.skip("evidence digests are nauty-specific")
    dL = load_loop(9, keep_rotation=True)
    fg = dL.fgraphs[7444]
    _, orbits = highlight_orbits(fg, "double_triangle")
    found = False
    for o in orbits:
        img = pinch_double_triangle(fg, o.rep)
        if cert_digest(img.cert).hex() != "0e9c2eb11c1f7cd7b224606e051920c3":
            continue
        found = True
        shared, wings = o.rep
        u, v = sorted(shared)
        w = tuple(sorted(wings))
        ref = sideways_fiber(fg, u, v, w, full_lattice=True)
        assert len(ref) == 8
        assert sideways_fiber_classes(fg, u, v, w) == ref
    assert found


def test_classes_mode_matches_auto(engine):
    """generate_sideways_system(full_lattice="classes") emits the identical
    equation system as the proof-backed "auto" default."""
    from bootstrap_rules.sideways_gen import generate_sideways_system

    dL, dLm1 = load_loop(6, keep_rotation=True), load_loop(5)
    idx = cert_index(dL)
    auto = generate_sideways_system(dL, dLm1, cert_index_L=idx)
    cls = generate_sideways_system(dL, dLm1, cert_index_L=idx,
                                   full_lattice="classes")
    key = lambda eqs: sorted(tuple(sorted(e.items())) for e in eqs)
    assert key(auto) == key(cls) and len(auto) == 66


@pytest.mark.slow
def test_sideways_gen_matches_unpinch_7_6():
    n_img, n_ok = _check_pair(7)
    assert n_img == 909
    assert n_ok == 909


def _norm_eq(d):
    """Equation up to overall scale: divide by the first coefficient."""
    items = sorted(d.items())
    c0 = items[0][1]
    return tuple((k, v / c0) for k, v in items)


def _system_matches_push(L):
    from collections import Counter

    from bootstrap_rules.rules.cusp import cusp_equations
    from bootstrap_rules.sideways_gen import generate_sideways_system

    dL, dLm1 = load_loop(L, keep_rotation=True), load_loop(L - 1)
    idx = cert_index(dL)
    push = [eq for eq in cusp_equations(dL, dLm1) if eq.rhs is None]
    gen = generate_sideways_system(dL, dLm1, cert_index_L=idx)
    gen_ms = Counter(_norm_eq(e) for e in gen)
    push_ms = Counter(_norm_eq(dict(eq.lhs)) for eq in push)
    return gen_ms == push_ms, len(gen), len(push)


def test_sideways_system_matches_push(engine):
    """The union-find system generator reproduces the whole push sideways system
    (as a multiset of scale-normalized equations) — no image ever canonicalized."""
    match, ngen, npush = _system_matches_push(6)
    assert ngen == npush == 66
    assert match


@pytest.mark.slow
def test_sideways_system_matches_push_7_6():
    match, ngen, npush = _system_matches_push(7)
    assert ngen == npush == 909
    assert match


def test_auto_dispatch_scope():
    """`auto` takes the fast path exactly on the balanced-theorem's scope:
    connected image AND no apex double pole AND no apex numerator. The
    connectivity clause matters — the lone 8->7 disconnected sideways image
    is balanced and must take the full lattice (review finding, 2026-07-26)."""
    from types import SimpleNamespace

    from bootstrap_rules.graph import FGraph
    from bootstrap_rules.sideways_gen import proven_fast

    def img(adj, connected=True, double_pole=False):
        return SimpleNamespace(fg=FGraph(6, adj), apex=1,
                               connected=connected, double_pole=double_pole)

    balanced_adj = {(1, 2): 1, (1, 3): 1, (2, 3): 1}
    unbalanced_adj = {(1, 2): 1, (1, 3): -2, (2, 3): 1}
    assert proven_fast(img(balanced_adj))
    assert not proven_fast(img(unbalanced_adj))
    assert not proven_fast(img(balanced_adj, connected=False))
    assert not proven_fast(img(balanced_adj, double_pole=True))


def test_seed_cert_reuse(engine):
    """generate_sideways_system reuses ``o.cert`` as the fibre seed cert
    (skipping a second canonicalization) — pin that ``o.cert`` is
    value-identical to ``highlighted_key_fast(fg, dt_edges)[0]``, i.e. to
    the keys ``sideways_fiber`` emits into ``seen``."""
    from bootstrap_rules.sideways_gen import _dt_edges

    dL = load_loop(6, keep_rotation=True)
    checked = 0
    for fg in dL.fgraphs:
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            (u, v), (w1, w2) = sorted(o.rep[0]), sorted(o.rep[1])
            assert o.cert == highlighted_key_fast(
                fg, _dt_edges(u, v, w1, w2))[0]
            checked += 1
    assert checked > 50


def test_subset_mode(engine):
    """``full_lattice="subset"`` emits exactly the proven_fast fibres.

    Compared as EXACT term-dicts against an independently built reference
    (one equation per proven_fast fibre, own dedup walk) — normalized
    equations collide across proven and unproven fibres (review, 2026-07-27),
    so sub-multiset + count alone could miss a wrong-fibre regression."""
    from collections import Counter

    from bootstrap_rules.sideways_gen import (
        generate_sideways_system, proven_fast,
    )

    dL, dLm1 = load_loop(6, keep_rotation=True), load_loop(5)
    idx = cert_index(dL)
    auto = generate_sideways_system(dL, dLm1, cert_index_L=idx)
    sub = generate_sideways_system(dL, dLm1, cert_index_L=idx,
                                   full_lattice="subset")
    auto_ms = Counter(_norm_eq(e) for e in auto)
    sub_ms = Counter(_norm_eq(e) for e in sub)
    assert sub_ms <= auto_ms          # sub-multiset of the full system

    # independent reference: one exact equation per proven_fast fibre
    # (fast BFS there, dedup by fibre certs — unproven fibres full-lattice
    # BFS'd only to mark their certs seen, exactly like auto)
    seen = set()
    expected = Counter()
    for fg in dL.fgraphs:
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            img = pinch_double_triangle(fg, o.rep)
            sideways = img.double_pole or not img.connected or not img.planar
            if not sideways or o.cert in seen:
                continue
            pf = proven_fast(img)
            fibre = sideways_fiber(fg, sorted(o.rep[0])[0],
                                   sorted(o.rep[0])[1],
                                   tuple(sorted(o.rep[1])),
                                   full_lattice=not pf)
            seen.update(fibre)
            if pf:
                terms = {}
                for cert, aut in fibre.items():
                    k = idx[cert[0]]
                    terms[k] = terms.get(k, Fraction(0)) + Fraction(1, aut)
                expected[tuple(sorted(terms.items()))] += 1
    got = Counter(tuple(sorted(e.items())) for e in sub)
    assert got == expected            # fibre-exact, not just count/normalized
    assert 0 < len(sub) < len(auto)


def test_dataset_system_matches_push(engine):
    """`generate_dataset_system(full_lattice=True)` reproduces the push
    dataset-sector equations EXACTLY (same key, same lhs dict, same rhs) for
    every non-empty matched equation at 6->5; `"subset"` is the proven_fast
    restriction of the same system."""
    from bootstrap_rules.rules.cusp import cusp_equations
    from bootstrap_rules.sideways_gen import generate_dataset_system

    dL, dLm1 = load_loop(6, keep_rotation=True), load_loop(5)
    idx = cert_index(dL)
    push = {eq.key: eq for eq in cusp_equations(dL, dLm1)
            if eq.rhs is not None and eq.lhs}
    gen = generate_dataset_system(dL, dLm1, cert_index_L=idx,
                                  full_lattice=True)
    assert len(gen) == len(push)
    for eq in gen:
        ref = push[eq.key]
        assert eq.lhs == ref.lhs and eq.rhs == ref.rhs

    sub = generate_dataset_system(dL, dLm1, cert_index_L=idx)
    sub_keys = {eq.key for eq in sub}
    assert sub_keys <= set(push)
    for eq in sub:
        ref = push[eq.key]
        assert eq.lhs == ref.lhs and eq.rhs == ref.rhs
    assert 0 < len(sub) < len(gen)

    # substitution: every generated equation must hold exactly
    for eq in gen:
        assert eq.residual(dL.coeffs, dLm1.coeffs) == 0


def test_dataset_system_guards_and_k5(engine):
    """(a) `full_lattice=False`/`"auto"` must raise — the fast BFS silently
    splits unbalanced dataset fibres (the 7->6 mu_a=2 counterexample would
    emit 1,122 equations instead of 1,121; review measured). (b) 2->1
    exercises the L-1 == 1 clause (K5 is non-planar yet in the dataset):
    exact push equality there too."""
    from bootstrap_rules.rules.cusp import cusp_equations
    from bootstrap_rules.sideways_gen import generate_dataset_system

    dL, dLm1 = load_loop(2, keep_rotation=True), load_loop(1)
    idx = cert_index(dL)
    for bad in (False, "auto", 1, 1.0):   # 1/1.0 == True but are not True
        with pytest.raises(ValueError):
            generate_dataset_system(dL, dLm1, cert_index_L=idx,
                                    full_lattice=bad)
    push = {eq.key: eq for eq in cusp_equations(dL, dLm1)
            if eq.rhs is not None and eq.lhs}
    gen = generate_dataset_system(dL, dLm1, cert_index_L=idx,
                                  full_lattice=True)
    assert len(gen) == len(push) > 0
    for eq in gen:
        assert eq.lhs == push[eq.key].lhs and eq.rhs == push[eq.key].rhs


def test_dataset_subset_exact(engine):
    """Subset mode emits EXACTLY the proven_fast dataset fibres — compared
    as exact (key, lhs, rhs) triples against an independent per-fibre
    reference walk (mirrors the sideways `test_subset_mode` strengthening:
    correctness-per-emitted-equation alone would miss silently dropped
    fibres)."""
    from collections import Counter

    from bootstrap_rules.canonical import cert_digest as cdig
    from bootstrap_rules.rules.cusp import rhs_cusp_index
    from bootstrap_rules.sideways_gen import (
        generate_dataset_system, proven_fast,
    )

    dL, dLm1 = load_loop(6, keep_rotation=True), load_loop(5)
    idx = cert_index(dL)
    sub = generate_dataset_system(dL, dLm1, cert_index_L=idx)
    got = Counter((eq.key, tuple(sorted(eq.lhs.items())), eq.rhs)
                  for eq in sub)

    rhs = rhs_cusp_index(dLm1)
    seen = set()
    expected = Counter()
    for fg in dL.fgraphs:
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            img = pinch_double_triangle(fg, o.rep)
            if (img.double_pole or not img.connected or not img.planar
                    or not proven_fast(img) or o.cert in seen):
                continue
            fibre = sideways_fiber(fg, sorted(o.rep[0])[0],
                                   sorted(o.rep[0])[1],
                                   tuple(sorted(o.rep[1])))
            seen.update(fibre)
            lhs = {}
            for cert, aut in fibre.items():
                k = idx[cert[0]]
                lhs[k] = lhs.get(k, Fraction(0)) + Fraction(img.aut, aut)
            d = cdig(img.cert)
            expected[(d, tuple(sorted(lhs.items())), rhs[d][0])] += 1
    assert got == expected and len(got) > 0
