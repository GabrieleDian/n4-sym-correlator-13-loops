"""The after-S closure sweep's ORCHESTRATION (M-P2, `post_s_closure/`).

`tests/test_post_s_sweep.py` covers the stage's SELECTION logic
(`unopened_pairs`, `nonzero_driver_digests`). review round 4 (finding 5)
named what that leaves untested and why it matters: the outer alternation,
the nested determination rounds, termination after elimination, the phase
tags, the round-boundary save and crash/replay are all new code that no
run below L = 12 was thought to reach.

M-P0 changed the second half of that sentence -- `--sweep-sample=10000` at
L = 9 makes Phase D exit with 10,256 of 10,265 nonzero graphs holding an
unopened fibre, and the stage then runs two productive rounds and
certifies EXACT, where the same configuration without `--post-s-sweep`
FAILS with 191 missing nonzero graphs. These tests are the fast,
deterministic complement to that 100-second run: `run_post_s_sweep` is
driven here over a toy state model through the same `PostSOps` seam
production uses, so the control flow under test is literally the shipped
one.

WHAT IS REAL HERE AND WHAT IS A MODEL. The control flow
(`pp.run_post_s_sweep`) and the selection functions (`pp.unopened_pairs`,
`pp.budget_pairs`) are the production objects. `open`, `solve`,
`eliminate` and the state they act on are a model: opening a fibre
delivers graphs and queues valuations, and `solve` applies them
write-once. What that CANNOT test, and what only a real run covers: the
worker pool's `known` snapshot, `absorb`'s registry/W-4 branches, the
record stream, and the exactness of the arithmetic. Those are the
four-sha gate's job.
"""
import copy
import importlib.util
import sys
from fractions import Fraction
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
    return n.to_bytes(DIG, "big")


def blob(*keys):
    """A survey blob over the given fibre-key indices (the dtspec bytes
    are irrelevant here and are made distinct per orbit)."""
    return b"".join(key(k) + bytes((k % 251, 1, 2, 3)) for k in keys)


class World:
    """A miniature run state: graphs with orbit lists, an opened-key set,
    statuses and values, and fibres that deliver graphs and queue
    valuations when opened.

    `orbits`  : {digest: [fibre key index, ...]}
    `delivers`: {fibre key index: [(digest, status tuple), ...]}
    `gives`   : {fibre key index: {digest: Fraction}} -- applied by solve()
    """

    def __init__(self, orbits, status, val, opened=(), delivers=None,
                 gives=None, budget=1):
        self.orbits = dict(orbits)
        self.surveys = {}
        self.status = dict(status)
        self.val = dict(val)
        self.opened = set(key(k) for k in opened)
        self.delivers = {key(k): v for k, v in (delivers or {}).items()}
        self.gives = {key(k): v for k, v in (gives or {}).items()}
        self.budget = budget
        self.queue = []                 # valuations awaiting solve()
        # instrumentation
        self.surveyed = []              # per survey() call
        self.opened_order = []          # (bucket, [keys]) per open_keys()
        self.owners = {}                # key -> the owner that supplied it
        self.phases = []
        self.saves = []
        self.eliminations = 0
        # M-P4b: the frontier starts as the full nonzero set, because in
        # this toy world -- as under `--sweep-sample` (DESIGN.md §3 case
        # C) -- the initial nonzero graphs are NOT closed.
        self.frontier = set(pp.nonzero_driver_digests(self.status,
                                                      self.val))
        self.verified = []
        self.wall = 0.0
        self.log_lines = []

    # ---- the state the production callbacks read -------------------------
    def nonzero(self):
        return pp.nonzero_driver_digests(self.status, self.val)

    def undetermined(self):
        return sorted(d for d, st in self.status.items()
                      if st[0] == "unknown" and d not in self.val)

    def _survey(self, digests):
        self.surveyed.append(list(digests))
        for d in digests:
            if d not in self.surveys:
                self.surveys[d] = blob(*self.orbits[d])

    def _open(self, pairs, bucket):
        """Dedup by key, first triple in sorted order wins -- production's
        `open_keys` rule, and the reason `unopened_pairs` sorts."""
        seen = []
        for k, owner, _spec in pairs:
            if k in self.opened or k in seen:
                continue
            seen.append(k)
            self.owners[k] = owner
            self.opened.add(k)
            for d, st in self.delivers.get(k, []):
                if d not in self.status:
                    self.status[d] = st
                    self.orbits.setdefault(d, [])
                    if st[0] == "inherit" and st[1] != "0":
                        self.frontier.add(d)    # M-P4b event 1
            for d, v in self.gives.get(k, {}).items():
                self.queue.append((d, v))
        self.opened_order.append((bucket, seen))

    def _solve(self):
        while self.queue:
            d, v = self.queue.pop(0)
            if d not in self.val:           # write-once, like production
                self.val[d] = v
                if v != 0:
                    self.frontier.add(d)    # M-P4b event 2

    def frontier_drivers(self):
        """Snapshot-and-clear, the production rule (DESIGN.md §2)."""
        drv = sorted(self.frontier)
        self.frontier.clear()
        return drv

    def ops(self, **override):
        kw = dict(
            drivers=self.nonzero,
            survey=self._survey,
            unopened=lambda ds: pp.unopened_pairs(ds, self.surveys,
                                                  self.opened),
            det_fresh=lambda ds: pp.budget_pairs(ds, self.surveys,
                                                 self.opened, self.budget),
            open_keys=self._open,
            solve=self._solve,
            undetermined=self.undetermined,
            eliminate=self._eliminate,
            n_graphs=lambda: len(self.status),
            n_nonzero=lambda: len(self.nonzero()),
            set_phase=self.phases.append,
            add_wall=self._add_wall,
            save=self.saves.append,
            verify=self._verify,
            log=self.log_lines.append)
        kw.update(override)
        return pp.PostSOps(**kw)

    def _eliminate(self):
        self.eliminations += 1

    def _verify(self, drivers, pairs):
        self.verified.append((list(drivers), list(pairs)))

    def _add_wall(self, seconds):
        self.wall += seconds

    def snapshot(self):
        return copy.deepcopy(self)

    def state(self):
        """What a resume must reproduce: the opened set, the registry and
        the values. Instrumentation is deliberately excluded."""
        return (sorted(self.opened), sorted(self.status.items()),
                sorted(self.val.items()))


A, B, C, D = b"A" * DIG, b"B" * DIG, b"C" * DIG, b"D" * DIG


def cascade_world():
    """Round 1 discovers and values B; round 2 drives on B and discovers
    C; round 3 terminates. The shape the L = 12 residue has, and the one
    `--sweep-sample` reproduced at L = 9.

    A is nonzero with fibre 2 open and fibre 1 unopened; fibre 1 carries
    B (a graph nothing had discovered) and propagation values it 1/4;
    B's other fibre 3 carries C, whose ORACLE value is 0, so the cascade
    stops there.
    """
    return World(
        orbits={A: [1, 2], B: [1, 3]},
        status={A: ("unknown",)}, val={A: Fraction(1)},
        opened=[2],
        delivers={1: [(B, ("unknown",))], 3: [(C, ("inherit", "0"))]},
        gives={1: {B: Fraction(1, 4)}})


def test_two_productive_rounds_then_termination():
    w = cascade_world()
    recs = pp.run_post_s_sweep(w.ops())

    assert [r["round"] for r in recs] == [1, 2]
    assert [r["fibres_opened"] for r in recs] == [1, 1]
    assert [r["new_graphs"] for r in recs] == [1, 1]      # B, then C
    assert [r["nonzero_before"] for r in recs] == [1, 2]  # A, then A+B
    assert [r["nonzero_after"] for r in recs] == [2, 2]   # C is zero
    assert [r["det_rounds"] for r in recs] == [0, 0]
    # round 3 ran and found nothing: three phase tags, two records
    assert w.phases == [1, 2, 3]
    assert w.opened == {key(1), key(2), key(3)}
    assert w.val[B] == Fraction(1, 4)


def test_the_terminating_round_surveys_but_opens_nothing():
    w = cascade_world()
    pp.run_post_s_sweep(w.ops())
    assert [b for b, ks in w.opened_order] == ["post_s", "post_s"]
    assert w.surveyed[-1] == sorted([A, B])      # round 3's driver survey
    assert w.opened_order[-1][1] == [key(3)]     # nothing after it


def test_a_second_run_over_the_finished_state_is_a_no_op():
    """Idempotence, which is what makes the current implementation
    resumable at all (M-4H): re-entering the stage on a closed state does
    zero productive rounds."""
    w = cascade_world()
    pp.run_post_s_sweep(w.ops())
    before = w.state()
    recs = pp.run_post_s_sweep(w.ops())
    assert recs == [] and w.state() == before


def test_empty_population_is_zero_rounds():
    """The measured situation at L = 8, 9, 10, 11: every nonzero graph is
    already closed, so the stage opens nothing and returns immediately."""
    w = World(orbits={A: [1]}, status={A: ("unknown",)},
              val={A: Fraction(3)}, opened=[1])
    assert pp.run_post_s_sweep(w.ops()) == []
    assert w.phases == [1] and w.opened_order == []


def test_zero_valued_graphs_never_drive_a_round():
    w = World(orbits={A: [1], B: [2]},
              status={A: ("unknown",), B: ("inherit", "0")},
              val={A: Fraction(0)})
    assert pp.run_post_s_sweep(w.ops()) == []
    assert w.opened == set()


def test_determination_rounds_are_nested_and_counted():
    """Opening a fibre can deliver an UNDETERMINED unknown; the inner loop
    then opens its fibres on the K budget until nothing is left."""
    w = World(
        orbits={A: [1, 2], D: [3, 4]},
        status={A: ("unknown",)}, val={A: Fraction(1)},
        opened=[2],
        delivers={1: [(D, ("unknown",))]},
        gives={4: {D: Fraction(0)}},         # only the SECOND det open
        budget=1)                            # values D -> two det rounds
    recs = pp.run_post_s_sweep(w.ops())
    assert len(recs) == 1 and recs[0]["det_rounds"] == 2
    assert [b for b, _ks in w.opened_order] == ["post_s", "post_s_det",
                                                "post_s_det"]
    assert w.opened == {key(k) for k in (1, 2, 3, 4)}


def test_termination_after_elimination():
    """An undetermined unknown with no fresh orbit left: the inner loop
    calls `_eliminate` ONCE and breaks instead of spinning."""
    w = World(
        orbits={A: [1, 2], D: [1]},          # D's only fibre is fibre 1
        status={A: ("unknown",)}, val={A: Fraction(1)},
        opened=[2],
        delivers={1: [(D, ("unknown",))]})   # ... which round 1 opens
    recs = pp.run_post_s_sweep(w.ops())
    assert len(recs) == 1 and recs[0]["det_rounds"] == 0
    assert w.eliminations == 1
    assert D in w.undetermined()             # still undetermined, and we stop


def test_a_shared_fibre_key_is_opened_once_by_the_smallest_owner():
    """Two nonzero drivers holding the same unopened fibre -- the four's
    own shape. The stage must open it ONCE, count one fibre and two driver
    incidences (review round 3, finding 6), and the owner that supplies the
    spec must be the smaller digest, not whoever the pool finished first.
    """
    w = World(orbits={A: [7], B: [7]},
              status={A: ("unknown",), B: ("unknown",)},
              val={A: Fraction(1), B: Fraction(2)})
    recs = pp.run_post_s_sweep(w.ops())
    assert len(recs) == 1
    assert recs[0]["fibres_opened"] == 1
    assert recs[0]["driver_incidences"] == 2
    assert recs[0]["drivers"] == 2
    assert w.owners[key(7)] == A


def test_save_is_called_once_per_productive_round_after_the_record():
    """The seam M-P4a turns into a recovery point: `save(r)` fires at the
    end of round r, when `pending` is empty and the state is a legitimate
    resume point -- and NOT on the terminating round, which changes
    nothing."""
    w = cascade_world()
    recs = pp.run_post_s_sweep(w.ops())
    assert w.saves == [1, 2] == [r["round"] for r in recs]


def test_start_round_and_records_continue_a_resumed_stage():
    """A Phase-P resume re-enters with the rounds it already completed
    (M-P4a): the numbering continues and the earlier records survive."""
    w = cascade_world()
    prior = [{"round": 1, "note": "restored"}]
    recs = pp.run_post_s_sweep(w.ops(), start_round=1, records=prior)
    assert recs is prior
    assert [r["round"] for r in recs] == [1, 2, 3]
    assert w.phases == [2, 3, 4]


def test_crash_inside_a_round_replays_to_the_same_state():
    """The defect-B situation: the stage has no recovery point, so a crash
    resumes from the det checkpoint and re-runs the whole stage. Model it
    exactly -- snapshot, crash inside round 2, restore, re-run -- and
    require the final state to be identical to the uninterrupted one.
    """
    clean = cascade_world()
    pp.run_post_s_sweep(clean.ops())
    reference = clean.state()

    w = cascade_world()
    resume_point = w.snapshot()          # the det checkpoint
    calls = [0]

    def crashing_open(pairs, bucket):
        calls[0] += 1
        if calls[0] == 2:                # round 2's open
            raise RuntimeError("node died")
        w._open(pairs, bucket)

    with pytest.raises(RuntimeError):
        pp.run_post_s_sweep(w.ops(open_keys=crashing_open))
    assert w.state() != reference        # the crash really lost work

    replayed = resume_point
    recs = pp.run_post_s_sweep(replayed.ops())
    assert replayed.state() == reference
    assert [r["round"] for r in recs] == [1, 2]


def test_a_crash_after_the_save_boundary_replays_only_the_last_round():
    """What the M-P4a recovery point buys: restoring the round-1 boundary
    and re-running leaves the same final state, having redone one round
    instead of the stage."""
    clean = cascade_world()
    pp.run_post_s_sweep(clean.ops())
    reference = clean.state()

    w = cascade_world()
    boundary = {}

    def save(r):
        if r == 1:
            boundary["w"] = w.snapshot()

    with pytest.raises(RuntimeError):
        pp.run_post_s_sweep(w.ops(
            save=save,
            n_nonzero=lambda: (_ for _ in ()).throw(
                RuntimeError("node died")) if len(w.opened) > 2
            else len(w.nonzero())))

    resumed = boundary["w"]
    recs = pp.run_post_s_sweep(resumed.ops(), start_round=1)
    assert resumed.state() == reference
    assert [r["round"] for r in recs] == [2]


def test_ops_contract_is_explicit():
    """The seam is a contract: a missing or misspelt callback must fail
    loudly at construction, not silently at the first round that needs
    it."""
    fields = pp.PostSOps._FIELDS
    full = {f: (lambda *a, **k: None) for f in fields}
    pp.PostSOps(**full)                          # complete: fine
    with pytest.raises(TypeError) as e:
        pp.PostSOps(**{f: full[f] for f in fields if f != "solve"})
    assert "solve" in str(e.value)
    with pytest.raises(TypeError) as e:
        pp.PostSOps(sove=None, **full)
    assert "sove" in str(e.value)


def test_production_drives_the_shared_control_flow():
    """`main` must CALL `run_post_s_sweep` rather than carry a copy of the
    loop -- the same guard `test_post_s_sweep.py` puts on the selection
    logic, for the same reason (a copy is what these tests would stop
    testing)."""
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    body = src[src.index("    _post_s_log = []"):]
    body = body[:body.index("        in_phase[0] = False")]
    assert "run_post_s_sweep(_post_s_ops" in body
    assert "while True:" not in body          # no second copy of the loop


def test_the_frontier_offers_exactly_what_the_global_rescan_offers():
    """M-P4b's equivalence, at toy scale: driving on "what became nonzero
    since the last round" must offer the SAME (key, owner, spec) triples
    as re-scanning every nonzero graph -- triple-set equality, because the
    owner decides the stored spec's labeling and hence the record bytes.

    The two driver sets are genuinely different here (round 2: {A, B}
    globally, {B} on the frontier), so the assertion is not vacuous --
    which is the same property the forced L = 9 configuration gives the
    real pipeline under BOOTSTRAP_RULES_VERIFY_FRONTIER=1.
    """
    g = cascade_world()
    g_pairs = []
    pp.run_post_s_sweep(g.ops(verify=lambda drv, pairs:
                              g_pairs.append((list(drv), list(pairs)))))

    f = cascade_world()
    f_pairs = []
    pp.run_post_s_sweep(f.ops(
        drivers=f.frontier_drivers,
        verify=lambda drv, pairs: f_pairs.append((list(drv), list(pairs)))))

    assert [p for _d, p in g_pairs] == [p for _d, p in f_pairs]
    assert [len(d) for d, _p in g_pairs] == [1, 2, 2]      # global
    assert [len(d) for d, _p in f_pairs] == [1, 1, 0]      # frontier
    assert f.state() == g.state()
    assert f.opened_order == g.opened_order


def test_the_frontier_is_cleared_before_the_round_dispatches():
    """Ordering matters: a graph that becomes nonzero DURING round r must
    land in the set round r+1 reads, and a driver of round r must not be
    re-offered. Snapshot-and-clear at the top of the round is what gives
    both."""
    w = cascade_world()
    seen = []
    pp.run_post_s_sweep(w.ops(
        drivers=lambda: (lambda d: (seen.append(d), d)[1])(
            w.frontier_drivers())))
    assert seen == [[A], [B], []]
    assert w.frontier == set()
