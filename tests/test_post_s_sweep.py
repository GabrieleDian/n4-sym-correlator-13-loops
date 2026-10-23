"""The after-S closure sweep's selection logic (M-4H).

`scientific_log/missing_four/` measured the SHAPE of the four nonzero
graphs `P(12)` missed: Phase D's sweeps drive on graphs that are already
nonzero-VALUED, a seed has no value until propagation gives it one, and a
seed first valued in Phase S is therefore never driven on. Whether that is
what actually happened at L = 12, as opposed to a sweep defect, is NOT
established -- valuation times are unmeasured (M-4G). The after-S sweep closes
that gap by opening every unopened fibre of every currently-nonzero graph,
to fixpoint.

WHY THESE TESTS EXIST AND WHAT THEY DO NOT COVER. No configuration tried
so far exercises the stage's non-empty branch: Phase D breaks only on a
DRY round (`new_nz == 0 and new_unknown == 0`), so at the end of Phase D
every nonzero graph has already been driven on, and at L <= 11 Phase S is
MEASURED to leave nothing behind either (`--diag-unswept` = 0 at 8, 9, 10
and 11; four shas identical with the flag on and off). That is a
measurement, NOT a construction guarantee -- there is no `L >= 12` guard,
and forcing a late nonzero seed (e.g. via `--inject-values`) may well make
it productive lower down; `post_s_closure/PLAN.md` M-P0 tries exactly
that. The first order where it is EXPECTED to work is L = 12, where the
population is provably >= 31 but a run costs ~2,000 core-h.

These tests therefore cover the SELECTION logic only. The orchestration
-- the outer alternation, termination-after-elimination, the pool
configuration, phase tags, crash/replay -- is NOT covered here and is
`post_s_closure/` M-P2 (review round 4, finding 5).

So the novel logic --- deciding WHAT to open --- is factored into
`unopened_pairs` and tested here directly. The rest of the stage is
`survey` / `open_keys` / `solve` / determination rounds, all shared with
Phase D and Phase S and gated by those phases' own four-sha runs.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# ONE module instance across every test file that imports this script.
# Re-`exec_module`ing it per file leaves `sys.modules["pipeline_prototype"]`
# pointing at the LAST copy while each file holds an earlier one, and the
# first in-process `main()` that forks a Pool then dies with
# "Can't pickle <function _pull_job>: it's not the same object as
# pipeline_prototype._pull_job" -- found by the mutation test for
# test_post_s_integration.py, which failed for that reason instead of the
# one under test.
pp = sys.modules.get("pipeline_prototype")
if pp is None:
    _spec = importlib.util.spec_from_file_location(
        "pipeline_prototype", ROOT / "scripts" / "pipeline_prototype.py")
    pp = importlib.util.module_from_spec(_spec)
    sys.modules["pipeline_prototype"] = pp
    _spec.loader.exec_module(pp)

DIG = pp.DIG


def key(n):
    """A 16-byte fibre key, distinct per n."""
    return n.to_bytes(DIG, "big")


def blob(*specs):
    """A survey blob: (key index, u, v, w1, w2) per orbit, as iter_orbits
    unpacks it."""
    out = b""
    for k, u, v, w1, w2 in specs:
        out += key(k) + bytes((u, v, w1, w2))
    return out


def test_empty_when_every_fibre_is_open():
    """The measured situation at L = 8..11: nothing left to do."""
    surveys = {b"A": blob((1, 1, 2, 3, 4), (2, 5, 6, 7, 8))}
    opened = {key(1), key(2)}
    assert pp.unopened_pairs([b"A"], surveys, opened) == []


def test_selects_exactly_the_unopened_orbits():
    surveys = {b"A": blob((1, 1, 2, 3, 4), (2, 5, 6, 7, 8), (3, 9, 10, 11, 12))}
    got = pp.unopened_pairs([b"A"], surveys, {key(2)})
    assert [k for k, _d, _s in got] == [key(1), key(3)]
    assert [d for _k, d, _s in got] == [b"A", b"A"]
    assert got[0][2] == (1, 2, (3, 4))       # the dtspec iter_orbits yields


def test_no_drivers_and_no_orbits_are_both_empty():
    assert pp.unopened_pairs([], {}, set()) == []
    assert pp.unopened_pairs([b"A"], {b"A": b""}, set()) == []


def test_output_is_sorted_by_key_regardless_of_driver_order():
    """Load-bearing: `open_keys` dedups by key, so which owner supplies a
    shared key -- and hence the stored spec's labeling -- must not depend
    on the order the drivers happen to arrive in."""
    surveys = {b"A": blob((3, 1, 1, 1, 1)), b"B": blob((1, 2, 2, 2, 2)),
               b"C": blob((2, 3, 3, 3, 3))}
    a = pp.unopened_pairs([b"A", b"B", b"C"], surveys, set())
    b = pp.unopened_pairs([b"C", b"A", b"B"], surveys, set())
    assert a == b
    assert [k for k, _d, _s in a] == [key(1), key(2), key(3)]


def test_a_shared_key_is_offered_by_the_smallest_owner_first():
    """Two drivers can sit in the same fibre -- exactly the four's
    situation, where target and partner share every fibre. The tuple sort
    makes the winner deterministic once `open_keys` dedups."""
    surveys = {b"A": blob((7, 1, 1, 1, 1)), b"B": blob((7, 2, 2, 2, 2))}
    got = pp.unopened_pairs([b"B", b"A"], surveys, set())
    assert [d for _k, d, _s in got] == [b"A", b"B"]


def test_the_four_s_shape_is_recovered():
    """The measured L = 12 shape: a nonzero PARTNER holds an unopened
    fibre, and that fibre is the one carrying the never-discovered target.
    A sweep driven on the partner is what delivers it.

    Fibre 9 is shared by partner and (undiscovered) target; the partner's
    other fibres are already open. Driving on the partner must offer
    exactly fibre 9.
    """
    partner = b"partner"
    surveys = {partner: blob((8, 1, 2, 3, 4),      # already opened
                             (9, 5, 6, 7, 8))}     # holds the target
    opened = {key(8)}
    got = pp.unopened_pairs([partner], surveys, opened)
    assert len(got) == 1 and got[0][0] == key(9) and got[0][1] == partner


def test_only_the_given_drivers_are_offered():
    """`unopened_pairs` offers the fibres of the drivers it is HANDED and
    no others -- it does no filtering of its own.

    review round 4 was right that the previous version of this test claimed
    to check zero-filtering while doing the filtering by hand in the
    fixture. The filtering lives at the CALL SITE (`nonzero_digests()`),
    so what is testable here is only that a survey present in the dict but
    absent from `drivers` contributes nothing.
    """
    surveys = {b"nz": blob((1, 1, 1, 1, 1)), b"zero": blob((2, 2, 2, 2, 2))}
    assert [k for k, _d, _s in pp.unopened_pairs([b"nz"], surveys, set())] \
        == [key(1)]
    assert [k for k, _d, _s in pp.unopened_pairs([b"zero"], surveys, set())] \
        == [key(2)]
    both = pp.unopened_pairs([b"nz", b"zero"], surveys, set())
    assert [k for k, _d, _s in both] == [key(1), key(2)]


def test_the_driver_predicate_excludes_zero_valued_graphs():
    """The limitation the L = 9 --r0-budget=1 probe exposed: Phase P drives
    on the nonzero predicate, so a graph reachable only through a
    ZERO-valued co-member is never offered, and the after-S sweep does not
    claim otherwise.

    review round 5: a hand-built driver list tests nothing. review round 7
    (finding 3): a MIRROR of the predicate pinned to the source text tests
    the text, not the behaviour -- the selection body is now the
    module-level `nonzero_driver_digests`, called here DIRECTLY, and the
    mirror plus its pin are gone. What this still does not cover: the
    writers of `status`/`val` (e.g. `_oracle`'s `str(Fraction)` rendering,
    which the string comparison rests on) -- those are exercised only by
    the four-sha gate runs."""
    from fractions import Fraction
    status = {b"inh_nz": ("inherit", "1/2"), b"inh_z": ("inherit", "0"),
              b"seed_nz": ("unknown",), b"seed_z": ("unknown",),
              b"seed_undet": ("unknown",), b"oracle_z": ("zero",)}
    val = {b"seed_nz": Fraction(1, 4), b"seed_z": Fraction(0)}
    drivers = pp.nonzero_driver_digests(status, val)
    assert set(drivers) == {b"inh_nz", b"seed_nz"}
    for excluded in (b"inh_z", b"seed_z", b"seed_undet", b"oracle_z"):
        assert excluded not in drivers

    # explicit key per graph -- relying on dict order to number them is how
    # the first version of this assertion got its own arithmetic wrong
    fibre = {b"inh_nz": 1, b"inh_z": 2, b"seed_nz": 3, b"seed_z": 4,
             b"seed_undet": 5, b"oracle_z": 6}
    surveys = {d: blob((n, 1, 1, 1, 1)) for d, n in fibre.items()}
    offered = {k for k, _d, _s in pp.unopened_pairs(drivers, surveys, set())}
    assert offered == {key(fibre[b"inh_nz"]), key(fibre[b"seed_nz"])}
    assert key(fibre[b"seed_z"]) not in offered      # the r0-budget lesson


def test_production_wrapper_delegates_to_the_tested_function():
    """`main`'s `nonzero_digests` closure must CALL `nonzero_driver_digests`
    rather than carry its own copy of the selection body -- otherwise the
    round-7 refactor silently regresses to the mirror situation."""
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    body = src[src.index("    def nonzero_digests():"):]
    body = body[:body.index("    def n_unknown_status():")]
    assert "nonzero_driver_digests(status, val)" in body
    # and no second copy of the selection logic in the wrapper
    assert 'st[1] != "0"' not in body


@pytest.mark.parametrize("n_open", [0, 1, 2, 3])
def test_count_is_exactly_the_complement(n_open):
    surveys = {b"A": blob(*[(i, 1, 2, 3, 4) for i in range(1, 4)])}
    opened = {key(i) for i in range(1, n_open + 1)}
    assert len(pp.unopened_pairs([b"A"], surveys, opened)) == 3 - n_open
