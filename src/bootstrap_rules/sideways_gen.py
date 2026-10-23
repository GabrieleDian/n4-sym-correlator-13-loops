"""Sideways cusp equations by u/v exchange moves — the planar-side generator.

A sideways equation is the vanishing right-hand side of a cusp equation whose
image is not a dataset f-graph (non-planar / disconnected / double pole). Its
left-hand side is the pinch fibre of that image: all loop-L pre-images.

This module generates that fibre **without ever building or canonicalizing the
non-planar image**, by moving directly between pre-images. Given a pre-image
``fg`` carrying a double triangle ``(u, v | w1, w2)`` (spine ``(u,v)``, both
solid-adjacent to the wings), the **elementary exchange move**

    M(x<-y):  net(u,x) -= 1, net(v,x) += 1,  net(u,y) += 1, net(v,y) -= 1

transfers one unit of "v-ownership" from vertex ``y`` to ``x``. It preserves the
pinch image (``net(u,·)+net(v,·)`` is unchanged) and every conformal weight, and
keeps the double triangle intact (``x, y`` range over vertices other than
``u, v, w1, w2``). A move is legal iff the two *increasing* edges stay simple
solid (``net(v,x)+1 <= 1`` and ``net(u,y)+1 <= 1``); numerator multiplicities
are unbounded below, so the decreasing edges never obstruct.

Correctness (proof in ``scientific_log/inverse_cusp_rule/sideways_generator.md``
§5): the split-lattice ``P`` of all pre-images is connected under ``M`` (a
1-margin transportation polytope), and every element of ``P`` pinches back to the
same image (Lemma 0), so BFS from any single seed, emitting the pre-images that
pass the emission predicate ``E`` (solid-planar **and** connected — the second
clause is load-bearing only for the rare disconnected-image sector, and is
harmless otherwise since every pre-image of a connected image is connected),
reconstructs the whole equation. Exhaustively validated ``== unpinch`` at 7->6
and 8->7, sampled at 9->8.

The traversal here stays inside the emission set (planar+connected graphs only)
— the fast mode; ``full_lattice=True`` traverses the whole ``P`` (through
non-planar / disconnected intermediates) for the proof-guaranteed mode. Fast
mode's completeness is a *certificate-level* property: the label-level planar
move graph is often two tau-twin components carrying identical certs (tau =
the u<->v share swap), and BFS from any seed emits every cert provided the
tau-quotient of the move graph is connected — **proven for balanced fibres**
(no apex numerator; the shrink-normalization theorem) but **FALSE in
general**: the first full 9->8 run (benchmarks.md, 2026-07-27) found 22
sideways fibres whose tau-quotient is disconnected, all with apex numerator
multiplicity mu_a >= 3, each splitting into two cert-level components (the
prior lone failure was a 7->6 *dataset* image at mu_a = 2). See
``sideways_generator.md`` §5d/§5e and the paper's §5. All 22 lie outside
``proven_fast`` scope and the full lattice reproduces unpinch on each
(``scripts/diagnose_fast_splits.py``), so ``generate_sideways_system``'s
default ``full_lattice="auto"`` — fast mode exactly where proven, full
lattice elsewhere — stays exact: verified equation-identical to the
push+unpinch path at 6->5/7->6/8->7 whole-pair and at 9->8 on every
affected fibre. Forcing ``full_lattice=False`` is now known-incomplete at
9->8; its <= 8->7 exhaustive certification stands.
"""

from fractions import Fraction

from .graph import FGraph
from .symmetry import highlighted_key_fast

try:                                    # optional: enables the witness cache
    import planarity as _planarity      # (graph.py keeps the same soft dep)
except ImportError:                     # pragma: no cover - exercised by CI only
    _planarity = None


def _e(a, b):
    return (a, b) if a < b else (b, a)


def _dt_edges(u, v, w1, w2):
    return [_e(a, b) for a in (u, v) for b in (w1, w2)] + [_e(u, v)]


def _apply_move(adj, u, v, x, y):
    """Adjacency after M(x<-y), or None if it breaks a simple-solid bound."""
    exx, evx = _e(u, x), _e(v, x)
    euy, evy = _e(u, y), _e(v, y)
    if adj.get(evx, 0) + 1 > 1 or adj.get(euy, 0) + 1 > 1:
        return None
    new = dict(adj)
    for key, d in ((exx, -1), (evx, +1), (euy, +1), (evy, -1)):
        m = new.get(key, 0) + d
        if m == 0:
            new.pop(key, None)
        else:
            new[key] = m
    return new


def sideways_fiber(fg, u, v, wings, full_lattice=False):
    """The pinch fibre through pre-image ``fg`` at double triangle (u,v|w1,w2).

    Returns ``{dt_cert: dt_aut}`` — one entry per inequivalent pre-image orbit,
    keyed by its double-triangle-highlighted certificate, valued by that orbit's
    |Aut|. The sideways cusp equation is ``sum_i c_i / dt_aut_i = 0`` (the common
    image factor |f^vee| is dropped; it does not affect the relation).

    ``fg`` must be a valid weight-4 pre-image whose ``(u,v),(u,w1),(u,w2),
    (v,w1),(v,w2)`` are simple solid edges. Never constructs the image.
    """
    w1, w2 = sorted(wings)
    for e in _dt_edges(u, v, w1, w2):
        if fg.adj.get(e, 0) != 1:
            raise ValueError(f"not a valid double triangle: edge {e} != 1")
    n = fg.n
    others = [x for x in range(1, n + 1) if x not in (u, v, w1, w2)]

    def frozen(adj):
        return frozenset(adj.items())

    dt_edges = _dt_edges(u, v, w1, w2)
    start = dict(fg.adj)
    seen = {frozen(start)}
    stack = [start]
    terms = {}
    while stack:
        adj = stack.pop()
        cand = FGraph(n, adj)
        emit = cand.is_solid_planar() and cand.is_solid_connected()
        if emit:
            cert, aut = highlighted_key_fast(cand, dt_edges)
            terms.setdefault(cert, aut)
        # traverse: full lattice steps through any valid split; fast mode stays
        # inside the emission set (planar+connected).
        if not (emit or full_lattice):
            continue
        # No per-candidate weight or double-pole checks: an exchange move
        # changes only the four edges (u,x),(v,x),(u,y),(v,y) by (-1,+1,+1,-1),
        # so every incident weight sum is exactly preserved, and the
        # _apply_move guard forbids either incremented edge exceeding
        # multiplicity 1 (the decremented ones only go down) — starting from
        # a valid simple-solid weight-4 pre-image, no candidate can ever be
        # weight-invalid or double-poled. (Was checked defensively before;
        # removal validated by the == push/unpinch gates.)
        for x in others:
            for y in others:
                if x == y:
                    continue
                nxt = _apply_move(adj, u, v, x, y)
                if nxt is None:
                    continue
                fnxt = frozen(nxt)
                if fnxt in seen:
                    continue
                seen.add(fnxt)
                stack.append(nxt)
    return terms


def sideways_fiber_classes(fg, u, v, wings, class_filter=None, prune=True,
                           order="nfirst"):
    """The pinch fibre at (u,v|w1,w2) by direct class enumeration — the
    window-pruned replacement for the full-lattice BFS (M-G1 lever 1,
    ``scientific_log/graph_of_graphs/PLAN.md``).

    Correctness needs no reachability argument at all: by Lemma 0
    (``sideways_generator.md`` §5, fibre = P) the fibre is the *entire*
    split lattice ``P = {mv : N_x - 1 <= mv_x <= 1, sum mv_x = 1}``, so
    enumerating P directly is complete unconditionally — in every sector
    (non-planar / disconnected / double-pole / dataset image, balanced or
    not). The full-lattice BFS is just one (slow) way to enumerate P; this
    is a faster one:

    1. Partition P by **solid class** — the per-port side pattern
       (``mv_x = 1`` -> solid ``(v,x)``; ``mu_x = N_x - mv_x = 1`` -> solid
       ``(u,x)``; else neither, needing ``N_x <= 0``). Realized classes are
       exactly those passing the **realizability window**
       ``p(C) >= 1 and p(C) + sum_{free} N_x <= 1`` with
       ``p(C) = #v-sides + sum_{u-sides}(N_x - 1)`` (certified on 14M class
       variants, §5d) — enumerated by a window-pruned DFS over ports, pure
       arithmetic, no graph operations.
    2. The emission predicate (solid-planar AND solid-connected) depends
       only on the class's solid graph — **one** planarity + connectivity
       test per realized class instead of one per lattice point.
    3. Splits (numerator distributions over the free ports, sum
       ``1 - p(C)``) are enumerated only inside emitting classes, each
       canonicalized exactly as the BFS would.

    A port with ``N_x = 2`` (double-pole image) is forced solid to both
    ``u`` and ``v`` (``mv_x = mu_x = 1``), contributing 1 to ``p``.

    ``prune`` (F-1, ``scientific_log/fibre_fine_structure/``; default on)
    moves the planarity test from step 2 into step 1. Each port's side only
    ADDS solid edges ('n' none, 'u'/'v' one, 'b' two), so along the DFS
    ``solid(prefix)`` is a subgraph of ``solid(every completion)``; planarity
    is closed under edge deletion, hence **a non-planar prefix has no planar
    completion** and its whole subtree is cut. This is exact in every sector
    — it assumes no arc model, no plane embedding and no connectivity
    hypothesis, unlike the W-5b ``class_filter`` restriction, which is
    complete only at ``kappa(H0) >= 3``. Two exact amplifiers ride along: a
    per-fibre Kuratowski **witness cache** (a cached forbidden subgraph
    contained in a later prefix settles it with no engine call) and the Euler
    bound ``E > 3n - 6``. Connectivity is *up*-closed under edge addition, so
    it cannot be pruned this way and stays a leaf test — sound, because the
    leaf's solid graph is exactly the set the last edge-adding node
    certified planar (and the root is tested once, for the all-'n' class).
    ``prune=False`` restores the pre-F-1 kernel verbatim, for cross-checks.

    ``order`` is the port order the DFS descends in. Every order enumerates
    the same classes; only the depth at which an obstruction surfaces
    changes, so this is free.

    ``"nfirst"`` — ports the image sees (high ``N_x``) first — is the
    default since 2026-08-06 (F-7). It **dominates the old ``"data"``
    default in all eight measured cells** (populations {general, kappa<3} x
    pairs 7->6 .. 10->9), by 1.12-1.29x, and it is the only order with an
    established mechanism: ``N_x >= 2`` is a forced single-option port
    adding TWO solid edges, ``N_x == 1`` a binary choice adding one,
    ``N_x <= 0`` a ternary one that may add none — so descending ``N_x`` is
    most-constrained-first, and it front-loads edge additions before the
    tree fans out, which is what the monotone prune needs. ``"data"`` is the
    dataset's vertex order and is measurably close to the WORST order
    (Kendall tau +0.80 against ``"degdesc"``: the dataset numbering is
    approximately descending solid degree —
    ``scripts/probe_port_order_mechanism.py``).

    ``"data"`` is kept and is what **every measurement logged before
    2026-08-06 was taken in**; pass it explicitly to reproduce those. On the
    kappa<3 sector ``"rev"``/``"degasc"`` edge out ``"nfirst"`` by <= 6 %.
    The order is not a correctness risk: ``scripts/validate_class_walk.py``
    and ``scripts/probe_monotone_prune.py --orders`` gate all five against
    the proven full-lattice BFS with zero mismatches.

    ``class_filter`` (W-5, default None = no change) is an optional
    ``f(others, sides, i) -> bool`` consulted after each port's side is
    chosen, with ``sides[0..i]`` set and the rest ``None``; returning False
    prunes that whole subtree. Called per DFS node rather than per leaf so a
    restriction can cut the enumeration itself, not merely its output. It exists to test whether restricting
    the class enumeration to the solid classes a plane embedding predicts is
    **complete** — returning False for a class that the walk would have
    emitted makes the result a strict subset, which is exactly what the gate
    in ``scripts/probe_arc_restricted.py`` measures. Production callers pass
    nothing and get the proven full enumeration.

    Returns ``{dt_cert: dt_aut}``, identical to
    ``sideways_fiber(fg, u, v, wings, full_lattice=True)`` (gated
    fibre-for-fibre by ``scripts/validate_class_walk.py``).
    """
    w1, w2 = sorted(wings)
    dt_edges = _dt_edges(u, v, w1, w2)
    for e in dt_edges:
        if fg.adj.get(e, 0) != 1:
            raise ValueError(f"not a valid double triangle: edge {e} != 1")
    n = fg.n
    others = [x for x in range(1, n + 1) if x not in (u, v, w1, w2)]
    # split-invariant part: everything not incident to u or v, + the 5 DT
    # edges (the (w1,w2) net stays whatever the pre-image carries)
    fixed = {e: m for e, m in fg.adj.items() if u not in e and v not in e}
    for e in dt_edges:
        fixed[e] = 1
    fixed_solid = [e for e, m in fixed.items() if m > 0]
    N = {x: fg.adj.get(_e(u, x), 0) + fg.adj.get(_e(v, x), 0)
         for x in others}
    if order != "data":
        deg = dict.fromkeys(others, 0)
        for a, b in fixed_solid:
            if a in deg:
                deg[a] += 1
            if b in deg:
                deg[b] += 1
        if order == "degasc":               # sorts are total (tie-broken by
            others.sort(key=lambda x: (deg[x], x))       # vertex) so a run is
        elif order == "degdesc":                         # reproducible
            others.sort(key=lambda x: (-deg[x], x))
        elif order == "nfirst":             # ports the image sees, first
            others.sort(key=lambda x: (-N[x], -deg[x], x))
        elif order == "rev":
            others.reverse()
        else:
            raise ValueError(f"unknown port order {order!r}")

    # per-port side options: (side, dp, dfree) with dp the contribution to
    # p(C) and dfree the free-port minimum (N_x for side 'n', else 0), and
    # the solid edges that side contributes (empty for 'n' — this is what
    # makes the prefix solid graph monotone along the DFS)
    opts = []
    edges_of = []
    for x in others:
        Nx = N[x]
        if Nx >= 2:
            opts.append([('b', 1, 0)])          # mv = mu = 1 forced
            edges_of.append({'b': (_e(u, x), _e(v, x))})
        elif Nx == 1:
            opts.append([('v', 1, 0), ('u', 0, 0)])
            edges_of.append({'v': (_e(v, x),), 'u': (_e(u, x),)})
        else:
            opts.append([('v', 1, 0), ('u', Nx - 1, 0), ('n', 0, Nx)])
            edges_of.append({'v': (_e(v, x),), 'u': (_e(u, x),), 'n': ()})
    # suffix bounds for the window pruning
    k = len(others)
    max_p_suf = [0] * (k + 1)
    min_pf_suf = [0] * (k + 1)
    for i in range(k - 1, -1, -1):
        max_p_suf[i] = max_p_suf[i + 1] + max(o[1] for o in opts[i])
        min_pf_suf[i] = min_pf_suf[i + 1] + min(o[1] + o[2] for o in opts[i])

    terms = {}
    sides = [None] * k

    def build_and_emit(mv):
        adj = dict(fixed)
        for x in others:
            mvx = mv[x]
            mux = N[x] - mvx
            if mux:
                adj[_e(u, x)] = mux
            if mvx:
                adj[_e(v, x)] = mvx
        cand = FGraph(n, adj)
        cert, aut = highlighted_key_fast(cand, dt_edges)
        terms.setdefault(cert, aut)

    def emit_class(p):
        # emission test once per class, on the class's solid graph
        solid = list(fixed_solid)
        mv_side = {}
        free = []
        for i, x in enumerate(others):
            s = sides[i]
            if s == 'v':
                solid.append(_e(v, x))
                mv_side[x] = 1
            elif s == 'u':
                solid.append(_e(u, x))
                mv_side[x] = N[x] - 1
            elif s == 'b':
                solid.append(_e(u, x))
                solid.append(_e(v, x))
                mv_side[x] = 1
            else:
                free.append(x)
        sk = FGraph(n, {e: 1 for e in solid})
        if prune:
            # planarity already certified by the last edge-adding DFS node
            if not sk.is_solid_connected():
                return
        elif not (sk.is_solid_planar() and sk.is_solid_connected()):
            return
        # enumerate the class's splits: mv_x in [N_x, 0] on the free ports,
        # summing to 1 - p (all realized: the window guarantees the range)
        target = 1 - p
        if not free:
            build_and_emit(mv_side)
            return
        lo_suf = [0] * (len(free) + 1)
        for i in range(len(free) - 1, -1, -1):
            lo_suf[i] = lo_suf[i + 1] + N[free[i]]

        def rec(i, rem):
            if i == len(free):
                build_and_emit(mv_side)
                return
            x = free[i]
            # rem must stay reachable: lo_suf[i+1] <= rem - mv <= 0
            lo = max(N[x], rem)
            hi = min(0, rem - lo_suf[i + 1])
            for mvx in range(lo, hi + 1):
                mv_side[x] = mvx
                rec(i + 1, rem - mvx)
            mv_side.pop(x, None)

        rec(0, target)

    witnesses = []                      # Kuratowski edge sets seen this fibre
    euler_cap = 3 * n - 6

    def prefix_nonplanar(edge_set, edge_list):
        """Monotone prefix test. A cached witness contained in this prefix, or
        the Euler bound, settles non-planarity without an engine call."""
        for w in witnesses:
            if w <= edge_set:
                return True
        if len(edge_list) > euler_cap:
            return True
        if _planarity is None:          # no witnesses available, still exact
            return not FGraph(n, {e: 1 for e in edge_list}).is_solid_planar()
        if _planarity.is_planar(edge_list):
            return False
        witnesses.append(frozenset(
            _e(a, b) for a, b in _planarity.kuratowski_edges(edge_list)))
        return True

    def dfs(i, p, freeN, solid, sset):
        if i == k:
            if p >= 1 and p + freeN <= 1:
                emit_class(p)
            return
        if p + max_p_suf[i] < 1:
            return
        if p + freeN + min_pf_suf[i] > 1:
            return
        for s, dp, df in opts[i]:
            sides[i] = s
            if class_filter is not None and not class_filter(others, sides, i):
                continue
            nsolid, nset = solid, sset
            if prune:
                new = edges_of[i][s]
                if new:
                    nsolid = solid + list(new)
                    nset = sset.union(new)
                    if prefix_nonplanar(nset, nsolid):
                        continue
            dfs(i + 1, p + dp, freeN + df, nsolid, nset)
        sides[i] = None

    if prune and prefix_nonplanar(frozenset(fixed_solid), fixed_solid):
        return terms                    # covers the all-'n' class, which adds
        # no edge and so would never be certified by a deeper node
    dfs(0, 0, 0, fixed_solid, frozenset(fixed_solid))
    return terms


def sideways_equation(fg, u, v, wings, cert_index_L=None, full_lattice=False):
    """The sideways equation as ``{key: coeff}`` with ``sum coeff*c = 0``.

    ``coeff = 1/dt_aut`` (rational, common |f^vee| dropped). ``key`` is the
    pre-image plain cert (``dt_cert[0]``) or its dataset index when
    ``cert_index_L`` is supplied — matching ``unpinch.local_cusp_equation``'s
    key contract for the left-hand side.
    """
    terms = {}
    for cert, aut in sideways_fiber(fg, u, v, wings,
                                    full_lattice=full_lattice).items():
        key = cert_index_L[cert[0]] if cert_index_L is not None else cert[0]
        terms[key] = terms.get(key, Fraction(0)) + Fraction(1, aut)
    return terms


def proven_fast(img):
    """True iff the fast (planar-only) BFS is *proven* complete for this
    image's fibre: connected image and balanced apex (no double pole, no
    apex numerator) — exactly the balanced-sector theorem's scope."""
    if img.double_pole or not img.connected:
        return False
    a = img.apex
    return all(m > 0 for e, m in img.fg.adj.items() if a in e)


def generate_sideways_system(dL, dLm1, cert_index_L=None, full_lattice="auto",
                             progress=None):
    """All sideways cusp equations of the pair L -> L-1, by exchange-move
    components — **without canonicalizing a single (non-planar) image**.

    Union-find view: each seed is a (dataset pre-image, double triangle); two
    seeds share an equation iff exchange-connected, so a BFS fibre IS one
    connected component. We walk the loop-L dataset's double triangles, skip
    seeds already inside a discovered fibre (deduped by the double-triangle
    cert), and for each new fibre classify the component's image by pinching a
    single representative and running three cheap predicates (planarity /
    connectivity / double-pole — **no canonical form**). Non-dataset (dataset
    image) components are skipped before any fibre BFS. Sideways components
    are emitted as ``sum_i c_i/aut_i = 0``.

    ``full_lattice``: ``"auto"`` (default) runs the fast planar-only BFS
    exactly where it is *proven* complete — ``proven_fast``: connected image
    with balanced apex (no apex numerator, no apex double pole; the
    balanced-sector theorem, paper §5) — and the unconditionally-proven
    full-lattice BFS everywhere else (unbalanced or disconnected image). This
    makes the generator proof-backed with no conjecture dependence: every
    known fast-mode incompleteness (a 7->6 *dataset* fibre at mu_a = 2, and
    the 22 sideways fibres at 9->8 with mu_a >= 3 — see the module
    docstring) lives precisely in the unbalanced sector. ``"classes"`` is
    ``auto`` with the window-pruned class-walk
    (:func:`sideways_fiber_classes`) instead of the full-lattice BFS on the
    non-``proven_fast`` fibres — equally proof-backed (Lemma 0 alone) and
    ~10x cheaper there; gated fibre-for-fibre == full lattice by
    ``scripts/validate_class_walk.py`` (exhaustive 6->5/7->6/8->7, 9->8
    sampled + the 22 §5f fibres). ``True``/``False``
    force one mode for all fibres (``False`` = fast mode everywhere —
    **known incomplete at 9->8**, use only for benchmarking).
    ``"subset"`` emits ONLY the proven_fast fibres (fast BFS there, nothing
    else): every emitted equation is proof-backed and no full-lattice walk
    ever runs — the deliberate under-generation mode for over-determined
    systems where the unproven sector's equations are not wanted (at 9->8
    that sector's fibres all lie in the shipped-coefficient-zero class,
    §5g). The equations emitted are exactly ``auto``'s proven_fast subset.

    Returns a list of equations, each ``{key: coeff}`` (``key`` = pre-image
    plain cert or dataset index if ``cert_index_L`` given; ``coeff = 1/aut``).
    The one image-side canonicalization the caller may still want — deciding a
    component is *dataset* vs *sideways* — is done here with predicate tests
    only; a dataset lookup (needing the image cert) is deliberately avoided,
    so a *planar connected simple* image is reported via ``dataset_like`` for
    the caller to resolve, and only genuinely zero images become equations.
    """
    from .highlights import highlight_orbits
    from .pinch import pinch_double_triangle

    seen = set()
    equations = []
    for i, fg in enumerate(dL.fgraphs):
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            shared, wings = o.rep
            u, v = sorted(shared)
            w1, w2 = sorted(wings)
            # classify the image first: dataset DTs are skipped before any
            # canonicalization (the image cert is lazy in PinchImage, so a
            # pinch costs predicates only)
            img = pinch_double_triangle(fg, o.rep)
            sideways = img.double_pole or not img.connected or (
                not img.planar and dLm1.loop != 1)
            if not sideways:
                continue                            # dataset image -> not here
            pf = proven_fast(img)
            classes = False
            if full_lattice == "subset":
                if not pf:
                    continue                        # unproven sector skipped
                fl = False
            elif full_lattice == "auto":
                fl = not pf
            elif full_lattice == "classes":
                fl = False
                classes = not pf
            else:
                fl = full_lattice
            # the orbit's cert IS the seed's highlighted cert — reuse it
            # instead of a second full canonicalization of fg
            seed_cert = o.cert
            if seed_cert in seen:
                continue
            if classes:
                fibre = sideways_fiber_classes(fg, u, v, (w1, w2))
            else:
                fibre = sideways_fiber(fg, u, v, (w1, w2), full_lattice=fl)
            seen.update(fibre)                      # mark whole component done
            terms = {}
            for cert, aut in fibre.items():
                key = (cert_index_L[cert[0]] if cert_index_L is not None
                       else cert[0])
                terms[key] = terms.get(key, Fraction(0)) + Fraction(1, aut)
            equations.append(terms)
        if progress and (i + 1) % progress == 0:
            print(f"  sideways-gen: {i + 1}/{len(dL)} graphs, "
                  f"{len(equations)} equations", flush=True)
    return equations


def generate_dataset_system(dL, dLm1, cert_index_L=None, full_lattice="subset",
                            progress=None):
    """DATASET-sector cusp equations by exchange fibres — the image-agnostic
    unification (``sideways_generator.md`` §6 / paper §6) turned into a
    generator: the same fibre BFS as ``generate_sideways_system``, but for
    components whose image is a dataset f-graph, emitting genuine
    :class:`~bootstrap_rules.equations.Equation` objects in the push
    convention  ``sum_i (|f^vee|/|f^diamond_i|) c^(L)_i = c^(L-1)_j``:
    one equation per (image, cusp-orbit) fibre, ``lhs[key] += img.aut/dt_aut``
    (``key`` = loop-L index via ``cert_index_L``, else plain cert), ``rhs`` =
    the loop-(L-1) dataset index resolved through ``rhs_cusp_index`` by the
    image's cusp-highlighted cert (also cross-checking ``|f^vee|``).

    ``full_lattice="subset"`` (default) emits only ``proven_fast`` fibres via
    the fast planar-only BFS — theorem-backed (the balanced-sector theorem
    covers dataset fibres; the lone known dataset failure, the 7->6
    mu_a = 2 fibre, is unbalanced). ``True`` emits EVERY dataset fibre via
    the unconditionally-proven full lattice (validation-grade; the fast BFS
    must NOT be used for unbalanced dataset fibres).

    Scope note: only non-empty equations are reachable from the loop-L side —
    dataset cusps with no pre-image at all (empty LHS, forcing c_j = 0) are
    not emitted; the push/embedding paths carry those.
    """
    from .canonical import cert_digest
    from .equations import Equation
    from .highlights import highlight_orbits
    from .pinch import pinch_double_triangle
    from .rules.cusp import rhs_cusp_index

    if not (full_lattice == "subset" or full_lattice is True):
        # False would silently split unbalanced dataset fibres (the known
        # 7->6 mu_a=2 counterexample: 1,122 equations instead of 1,121,
        # one fibre emitted as two partial ones — review measured), and
        # "auto" would be full-lattice everywhere here anyway.
        raise ValueError(
            'full_lattice must be "subset" or True in the dataset sector '
            f"(got {full_lattice!r}): the fast BFS is incomplete on "
            "unbalanced dataset fibres")
    rhs = rhs_cusp_index(dLm1)
    seen = set()
    equations = []
    for i, fg in enumerate(dL.fgraphs):
        _, orbits = highlight_orbits(fg, "double_triangle")
        for o in orbits:
            shared, wings = o.rep
            u, v = sorted(shared)
            w1, w2 = sorted(wings)
            img = pinch_double_triangle(fg, o.rep)
            sideways = img.double_pole or not img.connected or (
                not img.planar and dLm1.loop != 1)
            if sideways:
                continue                            # zero sector -> not here
            if full_lattice == "subset":
                if not proven_fast(img):
                    continue
                fl = False
            else:
                fl = full_lattice
            if o.cert in seen:
                continue
            d = cert_digest(img.cert)               # lazy cert: paid once per
            j, sym_rhs = rhs[d]                     # emitted fibre, for the RHS
            if img.aut != sym_rhs:
                raise AssertionError(
                    f"|f^vee| mismatch: image {img.aut} vs dataset {sym_rhs}")
            fibre = sideways_fiber(fg, u, v, (w1, w2), full_lattice=fl)
            seen.update(fibre)
            terms = {}
            for cert, aut in fibre.items():
                key = (cert_index_L[cert[0]] if cert_index_L is not None
                       else cert[0])
                terms[key] = terms.get(key, Fraction(0)) + Fraction(img.aut,
                                                                    aut)
            equations.append(Equation(d, terms, j))
        if progress and (i + 1) % progress == 0:
            print(f"  dataset-gen: {i + 1}/{len(dL)} graphs, "
                  f"{len(equations)} equations", flush=True)
    return equations
