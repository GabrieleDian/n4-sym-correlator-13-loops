"""B-8a -- the pre-satisfaction skip `--presat` of `scripts/pipeline_prototype.py`
(`scientific_log/barren_fibres/B8_DESIGN.md`).

review round 5 of barren_fibres (the build review) found the feature had no
tests of its own: the fast suite only proved nothing ELSE broke. These are
the tests it named, in two tiers:

  fast   the arithmetic (`PresatState` against an exact Fraction reference,
         D growth included, and its fail-closed paths), the sym transport,
         the streaming filter under a racing `opened`, Phase P's re-test
         before its empty-round break, the refusals (before any state is
         touched), and source canaries for the wiring the design depends on
  slow   real `P(7)` / `P(9)` runs: `--sweep-sample` feeds the accumulator
         EVERY known nonzero driver (round 5, finding 1), `--stop-after=s1`
         records the flag, a checkpoint refuses a flipped flag in both
         directions, and a crash after a sweep, inside Phase S and inside
         Phase P resumes to the uninterrupted run's four shas.
"""
import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# one module instance across every test file (see test_post_s_integration)
pp = sys.modules.get("pipeline_prototype")
if pp is None:
    _spec = importlib.util.spec_from_file_location(
        "pipeline_prototype", ROOT / "scripts" / "pipeline_prototype.py")
    pp = importlib.util.module_from_spec(_spec)
    sys.modules["pipeline_prototype"] = pp
    _spec.loader.exec_module(pp)

slow = pytest.mark.slow
SRC = (ROOT / "scripts" / "pipeline_prototype.py").read_text()


def _have(*loops):
    return all((ROOT / "data" / "f_graphs" / f"f_graph_{n}.parquet").exists()
               for n in loops)


# ------------------------------------------------------------- helpers --

def _blob(keys):
    """A K2(a) survey blob over `keys` (spec bytes irrelevant here)."""
    return b"".join(k + bytes((0, 1, 2, 3)) for k in keys)


def _sym(syms):
    from array import array
    return array("H", syms).tobytes()


def _key(i):
    return i.to_bytes(16, "big")


# ---------------------------------------------------------- fast tests --

def test_presat_prepass_matches_fraction_reference_with_D_growth():
    """acc[k] == D x sum v/sym, exactly, after every driver -- through
    denominators and syms that force D to grow (and every entry to be
    rescaled) more than once."""
    drivers = {
        b"d1": (Fraction(1), [(_key(1), 1), (_key(2), 2)]),
        b"d2": (Fraction(1, 3), [(_key(1), 1), (_key(3), 5)]),
        b"d3": (Fraction(-5, 2), [(_key(2), 2), (_key(3), 1), (_key(4), 7)]),
        b"d4": (Fraction(7, 4), [(_key(4), 3), (_key(1), 6)]),
        b"d5": (Fraction(-1, 3), [(_key(1), 1)]),
    }
    surveys = {d: _blob([k for k, _ in recs]) for d, (_, recs) in
               drivers.items()}
    survey_sym = {d: _sym([s for _, s in recs]) for d, (_, recs) in
                  drivers.items()}
    st = pp.PresatState()
    ref = {}
    for i, d in enumerate(drivers):
        n_new, n_rec = st.add_drivers([d], lambda x: drivers[x][0], surveys,
                                      survey_sym)
        assert (n_new, n_rec) == (1, len(drivers[d][1]))
        v, recs = drivers[d]
        for k, s in recs:
            ref[k] = ref.get(k, Fraction(0)) + v / s
        assert set(st.acc) == set(ref)
        for k in ref:
            assert st.acc[k] == ref[k] * st.D, (d, k)
    assert st.grows >= 3, st.grows          # D really grew, repeatedly
    # key 1: 1/1 + (1/3)/1 + (7/4)/6 + (-1/3)/1 = 1 + 7/24 -> nonzero
    assert st.keep(_key(1))
    # idempotent: a seen driver adds nothing
    before = dict(st.acc)
    assert st.add_drivers(list(drivers), lambda x: drivers[x][0], surveys,
                          survey_sym) == (0, 0)
    assert st.acc == before


def test_presat_zero_sum_is_pre_satisfied_and_undecided_is_kept():
    st = pp.PresatState()
    surveys = {b"a": _blob([_key(9)]), b"b": _blob([_key(9)]),
               b"u": _blob([_key(9), _key(8)])}
    syms = {b"a": _sym([2]), b"b": _sym([1])}
    vals = {b"a": Fraction(1), b"b": Fraction(-1, 2)}
    st.add_drivers([b"a", b"b"], vals.get, surveys, syms)
    assert st.acc[_key(9)] == 0 and not st.keep(_key(9))   # 1/2 - 1/2 = 0
    st.set_undecided([b"u"], surveys)       # an undetermined member
    assert st.keep(_key(9)) and st.keep(_key(8))


@pytest.mark.parametrize("case", ["zero_value", "no_value", "no_sym",
                                  "length_mismatch"])
def test_presat_prepass_fails_closed(case):
    st = pp.PresatState()
    surveys = {b"d": _blob([_key(1), _key(2)])}
    syms = {b"d": _sym([1, 1])}
    val = {b"d": Fraction(3)}
    if case == "zero_value":
        val[b"d"] = Fraction(0)
    elif case == "no_value":
        val = {}
    elif case == "no_sym":
        syms = {}
    elif case == "length_mismatch":
        syms[b"d"] = _sym([1])
    with pytest.raises((SystemExit, KeyError)):
        st.add_drivers([b"d"], val.get, surveys, syms)


def test_presat_streaming_opened_race_never_skips_an_unopened_key():
    """The stream is consumed while `absorb` inserts into `opened`. A
    concurrent probe can MISS an insertion (the flat set's rehash), never
    invent one. Model both: an `opened` that grows as keys are yielded and
    misses every other probe. Every kept, initially-unopened key must be
    yielded; no pre-satisfied key and no initially-opened key ever is."""
    keys = [_key(i) for i in range(40)]
    surveys = {b"d1": _blob(keys[:25]), b"d2": _blob(keys[10:40])}
    st = pp.PresatState()
    presat_keys = {keys[i] for i in range(0, 40, 3)}
    kept = set(keys) - presat_keys
    for k in kept:
        st.acc[k] = 1
    for k in presat_keys:
        st.acc[k] = 0
    initially_opened = {keys[1], keys[20]}

    class RacingOpened(set):
        probes = 0

        def __contains__(self, k):
            RacingOpened.probes += 1
            if RacingOpened.probes % 2 and k not in initially_opened:
                return False            # a racing probe MISSES
            return set.__contains__(self, k)

    opened = RacingOpened(initially_opened)
    counts = {}
    yielded = []
    for k, d, spec in pp.presat_stream([b"d1", b"d2"], surveys, opened, st,
                                       counts):
        yielded.append(k)
        set.add(opened, k)              # absorb inserts it
    ys = set(yielded)
    assert not (ys & presat_keys), "a pre-satisfied key was opened"
    assert not (ys & initially_opened), "an opened key was re-offered"
    assert kept - initially_opened <= ys, "an unopened key was SKIPPED"
    assert counts["deferred_keys"] == len(presat_keys - initially_opened)


def test_presat_phase_p_retests_deferred_before_empty_break():
    """§2.5: a key deferred in one round must be re-offered in a later one
    once it stops being pre-satisfied -- here by a member becoming
    undetermined -- so that round's pairs are NOT empty and the stage does
    not break early. `presat_filter_sorted` is what `_post_s_unopened`
    returns to `run_post_s_sweep`, BEFORE its `if not pairs: break`."""
    k = _key(5)
    surveys = {b"a": _blob([k]), b"b": _blob([k]), b"u": _blob([k])}
    syms = {b"a": _sym([1]), b"b": _sym([1])}
    vals = {b"a": Fraction(1), b"b": Fraction(-1)}
    st = pp.PresatState()
    st.add_drivers([b"a", b"b"], vals.get, surveys, syms)
    pairs = pp.unopened_pairs([b"a", b"b"], surveys, set())
    out, n_t, n_d = pp.presat_filter_sorted(pairs, st)
    assert out == [] and (n_t, n_d) == (1, 1)       # round 1: deferred
    st.set_undecided([b"u"], surveys)                # round 2: undecided
    out, n_t, n_d = pp.presat_filter_sorted(pairs, st)
    assert out == pairs and n_d == 0                 # re-offered, in order
    # and the wiring: the filter runs INSIDE the unopened op
    assert "unopened=_post_s_unopened," in SRC
    assert "out, n_t, n_d = presat_filter_sorted(pairs, _ps)" in SRC


def test_presat_phase_p_state_machine_offers_a_formerly_deferred_key():
    """review round 6: drive the REAL Phase-P control flow
    (`run_post_s_sweep` over `PostSOps`) with the unopened op built exactly
    as production's `_post_s_unopened` is -- prepass (`add_drivers` +
    `set_undecided`), then `presat_filter_sorted(unopened_pairs(...))`.

    Round 1: drivers A (+1) and B (-1) cancel on K1, so K1 is DEFERRED;
    A's other key K2 is opened and delivers U, which solve() values 1/2.
    Round 2: U is a new driver, K1's sum is no longer zero -- K1 is the
    round's ONLY work, and it must be opened rather than lost to the
    `if not pairs: break`. Round 3 is empty and ends the stage."""
    K1, K2 = _key(1), _key(2)
    A, B, U = b"A" * 16, b"B" * 16, b"U" * 16
    orbits = {A: [K1, K2], B: [K1], U: [K1]}
    status = {A: ("inherit", "1"), B: ("inherit", "-1")}
    val = {}
    surveys, survey_sym, opened = {}, {}, set()
    queue, rounds_opened = [], []
    st = pp.PresatState()

    def value_of(d):
        s0 = status[d]
        return Fraction(s0[1]) if s0[0] == "inherit" else val.get(d)

    def nonzero():
        return sorted(d for d in status if (value_of(d) or 0) != 0)

    def undetermined():
        return sorted(d for d, s0 in status.items()
                      if s0[0] == "unknown" and d not in val)

    def survey(ds):
        for d in ds:
            if d not in surveys:
                surveys[d] = _blob(orbits[d])
                survey_sym[d] = _sym([1] * len(orbits[d]))

    def unopened(ds):                    # production's _post_s_unopened
        pairs = pp.unopened_pairs(ds, surveys, opened)
        st.add_drivers(ds, value_of, surveys, survey_sym)
        und = undetermined()
        survey(und)
        st.set_undecided(und, surveys)
        out, _n_t, _n_d = pp.presat_filter_sorted(pairs, st)
        return out

    def open_keys(pairs, bucket):
        got = []
        for k, _d, _sp in pairs:
            if k in opened:
                continue
            opened.add(k)
            got.append(k)
            if k == K2 and U not in status:
                status[U] = ("unknown",)
                queue.append((U, Fraction(1, 2)))
        rounds_opened.append((bucket, got))

    def solve():
        while queue:
            d, v = queue.pop(0)
            val.setdefault(d, v)

    ops = pp.PostSOps(
        drivers=nonzero, survey=survey, unopened=unopened,
        det_fresh=lambda ds: pp.budget_pairs(ds, surveys, opened, 1),
        open_keys=open_keys, solve=solve, undetermined=undetermined,
        eliminate=lambda: None, n_graphs=lambda: len(status),
        n_nonzero=lambda: len(nonzero()), set_phase=lambda r: None,
        add_wall=lambda s0: None, save=lambda r: None,
        verify=lambda d, p: None, log=lambda m: None)
    recs = pp.run_post_s_sweep(ops)
    post = [got for bucket, got in rounds_opened if bucket == "post_s"]
    assert post[0] == [K2], post          # round 1: K1 deferred, K2 opened
    assert post[1] == [K1], post          # round 2: K1 is the only work
    assert K1 in opened
    assert len(recs) >= 2 and recs[1]["fibres_opened"] == 1, recs
    # the power of the test: without the prepass adding the NEW driver U,
    # K1 stays pre-satisfied and the stage ends at round 2 with K1 unopened
    assert st.acc[K1] != 0


def test_presat_phase_p_uses_global_drivers_and_unfiltered_determination():
    """§2.5's two load-bearing lines, canaried: under --presat the frontier
    is off (global drivers every round), and neither determination loop is
    filtered (Phase S's exit argument needs every fresh fibre eligible)."""
    assert ("_frontier_mode = post_s_sweep and not post_s_global and not "
            "presat") in SRC
    assert "drivers=(nonzero_digests if (post_s_global or presat)" in SRC
    assert ("det_fresh=lambda ds: budget_pairs(ds, surveys, opened, "
            "budget),") in SRC
    assert "pairs = budget_pairs(undet, surveys, opened, budget)" in SRC
    # the sweep tests only after the full prepass
    i = SRC.index("_pst = _presat_prepass(_acc_drv, pool")
    j = SRC.index("pairs = presat_stream(nz, surveys, opened, _ps, _pst)")
    assert i < j


def test_presat_is_in_the_checkpoint_identity():
    # v19 since B-8b-1 (presat_d0 follows presat in the tuple)
    assert pp._CKPT_VERSION == 20
    assert ("# v18 (B-8a): the pre-satisfaction skip\n               "
            "bool(presat),") in SRC
    assert "eliminate_each_round, shard_step1, presat, " in SRC


def test_presat_sym_transport_alignment_and_default_tuple(monkeypatch):
    """`_survey_job` keeps its 2-tuple unless the flag is set (every other
    caller -- owner_pipeline, owner_resident_run, benches -- unpacks 2),
    and under the flag the u16 syms align record for record with the
    blob and equal the orbits' own."""
    if not _have(6):
        pytest.skip("loop 6 data not present")
    from bootstrap_rules.datasets import load_loop
    from bootstrap_rules.highlights import highlight_orbits
    fgs = load_loop(6).fgraphs
    checked = 0
    for fg in fgs[:40]:
        spec = pp.pack_spec(fg.n, sorted(fg.adj.items()))
        monkeypatch.setitem(pp._G, "presat", False)
        plain = pp._survey_job((b"x" * 16, spec))
        assert len(plain) == 2
        monkeypatch.setitem(pp._G, "presat", True)
        d, blob, sy = pp._survey_job((b"x" * 16, spec))
        assert blob == plain[1]
        from array import array
        a = array("H")
        a.frombytes(sy)
        assert len(a) * (pp.DIG + 4) == len(blob)
        assert list(a) == [o.sym for o in
                           highlight_orbits(fg, "double_triangle")[1]]
        checked += len(a)
    assert checked > 0


@pytest.mark.parametrize("case", ["shards", "r0_budget", "budget0",
                                  "diag_unswept", "delta", "batched",
                                  "verify_frontier"])
def test_presat_refuses_unsupported_modes_before_state(case, tmp_path,
                                                       monkeypatch):
    """Every refusal of §4 fires at the top of `main`, before any lock,
    input or root is touched: the run's two write roots stay empty."""
    out, rec = tmp_path / "artifacts", tmp_path / "records"
    out.mkdir()
    monkeypatch.setattr(pp, "OUT", out)
    monkeypatch.setattr(pp, "RECORDS_ROOT", rec)
    monkeypatch.setitem(pp._G, "presat", False)
    kw, budget = {}, 1
    if case == "shards":
        kw = {"shards": 2, "shard_dir": str(tmp_path / "shards")}
    elif case == "r0_budget":
        kw = {"r0_budget": 5}
    elif case == "budget0":
        budget = 0
    elif case == "diag_unswept":
        kw = {"diag_unswept": True}
    elif case == "delta":
        monkeypatch.setattr(pp, "_DELTA_DRIVERS", True)
    elif case == "batched":
        monkeypatch.setattr(pp, "_BATCHED_SWEEP", True)
    elif case == "verify_frontier":
        monkeypatch.setattr(pp, "_VERIFY_FRONTIER", True)
    with pytest.raises(SystemExit) as ex:
        pp.main(7, 1, budget, 2, False, presat=True, **kw)
    assert "--presat" in str(ex.value) and "refuse" in str(ex.value)
    assert pp._G["presat"] is False           # not armed
    assert not list(out.iterdir()) and not rec.exists()
    assert not (tmp_path / "shards").exists()


# ---------------------------------------------------------- slow tests --

needs7 = pytest.mark.skipif(not _have(6, 7), reason="loop 6/7 data absent")
needs9 = pytest.mark.skipif(not _have(8, 9), reason="loop 8/9 data absent")


def _inproc(tmp_path, monkeypatch, L, tag, **kw):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    monkeypatch.setattr(pp, "OUT", tmp_path / "artifacts")
    monkeypatch.setattr(pp, "RECORDS_ROOT", (tmp_path / "records").resolve())
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ok = pp.main(L, 1, 1, 4, False, out_tag=tag, **kw)
    finally:
        sys.stdout.write(buf.getvalue())
    return ok, buf.getvalue()


@slow
@needs7
def test_presat_sweep_sample_accumulates_all_known_nonzero_drivers(
        tmp_path, monkeypatch):
    """Round 5, finding 1: under --sweep-sample the sweep's CANDIDATES come
    from the sample, but the accumulator must hold every known nonzero
    driver -- a partial sum can be zero where the full one is not."""
    ok, _ = _inproc(tmp_path, monkeypatch, 7, "ps_sample", sweep_sample=1000,
                    post_s_sweep=True, presat=True)
    art = json.loads((tmp_path / "artifacts" /
                      "prototype_L7_ps_sample.json").read_text())
    assert ok and art["wrong"] == 0 and art["missing_nonzero_nondtless"] == 0
    s1 = art["presat_stats"][0]
    assert s1["at"] == "s1"
    assert s1["candidate_drivers"] < s1["acc_drivers"]
    assert s1["new_drivers"] == s1["acc_drivers"]
    assert art["presat"] is True
    assert art["presat_stats_scope"] == "this invocation only"
    assert [st["at"] for st in art["presat_stats"][1:]] == \
        [f"p{i}" for i in range(1, len(art["presat_stats"]))]


@slow
@needs7
def test_presat_stop_after_s1_records_flag_and_stats(tmp_path, monkeypatch):
    _inproc(tmp_path, monkeypatch, 7, "ps_s1", stop_after="s1", presat=True)
    art = json.loads((tmp_path / "artifacts" /
                      "prototype_L7_ps_s1_s1rate.json").read_text())
    assert art["presat"] is True
    assert [st["at"] for st in art["presat_stats"]] == ["s1"]
    assert art["presat_stats_scope"] == "this invocation only"


def _env(tmp_path):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    return dict(os.environ,
                BOOTSTRAP_RULES_ENGINE=os.environ.get(
                    "BOOTSTRAP_RULES_ENGINE", "pure"),
                BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
                BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"))


def _cmd(L, *extra):
    return [sys.executable, "-u", str(ROOT / "scripts" /
                                      "pipeline_prototype.py"), str(L),
            "--procs=4", *extra]


def _clear_locks(ck, stdout):
    """What the operator does after a SIGKILL (a lock never steals)."""
    Path(str(ck) + ".lock").unlink(missing_ok=True)
    m = re.search(r"^  record stream lock taken: (\S+)", stdout, re.M)
    if m:
        Path(m.group(1)).unlink(missing_ok=True)


def _crash_and_resume(tmp_path, L, flags, phase, nth):
    """Whole run -> its SHAS and per-phase counts; the same run killed right
    after its `nth` save of `phase`; resume -> must reproduce both.

    review round 6: the FIRST `sweep` save is the round-0 boundary and the
    FIRST `det` save is the Phase-S entry (det_done = 0), so a test that
    wants a COMPLETED sweep or determination round must take a later one.
    The resumed run must also say it resumed from that save's phase."""
    env = _env(tmp_path)
    ck = tmp_path / "ck.pkl"
    whole = subprocess.run(_cmd(L, *flags, f"--checkpoint={ck}",
                                "--out-tag=whole"), cwd=ROOT, env=env,
                           capture_output=True, text=True)
    assert "P(L) EXACT" in whole.stdout, whole.stdout[-2000:]
    ref = re.search(r"^SHAS: (.*)$", whole.stdout, re.M).group(1)
    saves = re.findall(r"checkpoint #(\d+) -> \S+ \((\w+),", whole.stdout)
    picks = [int(n) for n, ph in saves if ph == phase]
    assert len(picks) >= nth, f"only {len(picks)} {phase} saves: {saves}"
    target = picks[nth - 1]
    ck.unlink(missing_ok=True)
    crashed = subprocess.run(
        _cmd(L, *flags, f"--checkpoint={ck}", "--out-tag=crashed"), cwd=ROOT,
        env=dict(env, BOOTSTRAP_RULES_CKPT_EXIT_AFTER=str(target)),
        capture_output=True, text=True)
    assert f"simulated crash after checkpoint #{target}" in crashed.stdout
    _clear_locks(ck, crashed.stdout)
    resumed = subprocess.run(
        _cmd(L, *flags, f"--resume={ck}", f"--checkpoint={ck}",
             "--out-tag=resumed"), cwd=ROOT, env=env, capture_output=True,
        text=True)
    assert "P(L) EXACT" in resumed.stdout, (resumed.stdout[-2000:],
                                            resumed.stderr[-2000:])
    assert f"phase {phase}" in resumed.stdout
    assert re.search(r"^SHAS: (.*)$", resumed.stdout, re.M).group(1) == ref
    out = tmp_path / "artifacts"
    a = json.loads((out / f"prototype_L{L}_whole.json").read_text())
    b = json.loads((out / f"prototype_L{L}_resumed.json").read_text())
    assert b["opened"] == a["opened"], (a["opened"], b["opened"])
    assert b["fibres"] == a["fibres"] and b["graphs"] == a["graphs"]
    return resumed.stdout


FORCED7 = ["--sweep-sample=1000", "--post-s-sweep", "--presat"]


@slow
@needs9
def test_presat_resume_after_sweep_matches_uninterrupted(tmp_path):
    """Killed after the save that closes sweep 1 (the 2nd `sweep` save; the
    1st is the round-0 boundary): the resume must rebuild the accumulator
    from every driver and re-enter sweep 2."""
    out = _crash_and_resume(tmp_path, 9, ["--presat"], "sweep", nth=2)
    assert re.search(r"sweep 2: presat tested", out)


@slow
@needs7
def test_presat_resume_after_phase_p_round_matches_uninterrupted(tmp_path):
    """The first `post_s` save closes Phase-P round 1 (M-P4a)."""
    out = _crash_and_resume(tmp_path, 7, FORCED7, "post_s", nth=1)
    assert "resuming after round 1" in out


@slow
@needs9
def test_presat_resume_during_determination_matches_uninterrupted(tmp_path):
    """Killed after the save that closes determination round 1 (the 2nd
    `det` save; the 1st is the Phase-S entry, det_done = 0)."""
    _crash_and_resume(tmp_path, 9, ["--presat"], "det", nth=2)


@slow
@needs7
@pytest.mark.parametrize("first,second", [(["--presat"], []),
                                          ([], ["--presat"])])
def test_checkpoint_refuses_presat_flag_flip_both_directions(tmp_path, first,
                                                             second):
    env = _env(tmp_path)
    ck = tmp_path / "ck.pkl"
    crashed = subprocess.run(
        _cmd(7, *first, f"--checkpoint={ck}", "--out-tag=a"), cwd=ROOT,
        env=dict(env, BOOTSTRAP_RULES_CKPT_EXIT_AFTER="1"),
        capture_output=True, text=True)
    assert "simulated crash" in crashed.stdout, crashed.stdout[-2000:]
    _clear_locks(ck, crashed.stdout)
    refused = subprocess.run(
        _cmd(7, *second, f"--resume={ck}", f"--checkpoint={ck}",
             "--out-tag=b"), cwd=ROOT, env=env,
        capture_output=True, text=True)
    assert refused.returncode != 0
    msg = refused.stdout + refused.stderr
    assert "written under config" in msg and "presat" in msg, msg[-1500:]


# =====================================================================
# B-8b-1 -- `--presat-d0` (scientific_log/barren_fibres/B8b_DESIGN.md §2
# item 9; NEXT_SESSION_B8b1.md WP2 item 12): Phase D0 back, round 0
# tested at the D0 state with its nonzero RHS FOLDED into the accumulator.
# UNGATED until the WP5 review.
# =====================================================================

def test_presat_d0_fold_matches_fraction_reference_and_opens_no_d0_key():
    """The fold against an exact Fraction reference, through D growth, and
    the L = 7 finding as a unit test: a round-0 key with NO D0 member must
    come out OPENED (keep True), because its RHS is nonzero -- folding only
    the keys that already had an entry would leave it at acc 0, which reads
    as pre-satisfied."""
    drivers = {b"d1": (Fraction(1, 2), [(_key(1), 1), (_key(2), 2)]),
               b"d2": (Fraction(-3), [(_key(1), 3), (_key(3), 1)])}
    surveys = {d: _blob([k for k, _ in r]) for d, (_, r) in drivers.items()}
    syms = {d: _sym([y for _, y in r]) for d, (_, r) in drivers.items()}
    st = pp.PresatState()
    st.add_drivers(list(drivers), lambda x: drivers[x][0], surveys, syms)
    ref = {}
    for v, recs in drivers.values():
        for k, y in recs:
            ref[k] = ref.get(k, Fraction(0)) + v / y
    # round-0 keys: (key, c(j), o.sym). key 1: 1/2 - 1 = -1/2 = c/sym with
    # c = -1, sym = 2 -> PRE-SATISFIED; key 2: 1/4 vs c = 1/3, sym = 4 ->
    # unsatisfied; key 9: no D0 member, c = 5/7, sym = 3 -> must be OPENED;
    # key 3 is a sweep key (RHS 0) and is not folded
    folds = [(_key(1), Fraction(-1), 2), (_key(2), Fraction(1, 3), 4),
             (_key(9), Fraction(5, 7), 3)]
    D0 = st.D
    fresh = [st.fold_rhs(k, c, y) for k, c, y in folds]
    assert fresh == [False, False, True]     # key 9 had no D0 member
    assert st.D > D0 and st.D % (3 * 4) == 0 and st.D % (7 * 3) == 0
    for k, c, y in folds:
        ref[k] = ref.get(k, Fraction(0)) - c / y
    assert set(st.acc) == set(ref)
    for k in ref:
        assert st.acc[k] == ref[k] * st.D, k       # exact, every key
    assert not st.keep(_key(1))                    # deferred
    assert st.keep(_key(2))                        # opened
    assert st.keep(_key(9))                        # opened: no D0 member
    assert st.keep(_key(3))                        # sweep key: sum -3 != 0
    # the partial fold (the withdrawn first L = 7 form) would have missed 9
    partial = pp.PresatState()
    partial.acc[_key(9)] = 0
    assert not partial.keep(_key(9))


@pytest.mark.parametrize("c,sym", [(Fraction(0), 1), (Fraction(1), 0),
                                   (Fraction(1), 70000)])
def test_presat_d0_fold_fails_closed(c, sym):
    with pytest.raises(SystemExit):
        pp.PresatState().fold_rhs(_key(1), c, sym)


def test_presat_d0_pass2_list_is_independent_of_completion_order():
    """[r8-1, r9]: the pass-2 list -- which `next_lo` indexes -- is built
    from pass-1 results by `r0_pass2_list`, and two DIFFERENT completion
    orders (asserted different) give the identical list: ascending
    position in nz_prev, empty images dropped, orbit order kept."""
    nz_prev = [3, 7, 8, 11, 20, 21, 40]
    res = {3: [("k3a",), ("k3b",)], 7: [], 8: [("k8",)], 11: [],
           20: [("k20b",), ("k20a",)], 21: [], 40: [("k40",)]}
    order_a = [40, 3, 21, 8, 20, 7, 11]
    order_b = [7, 20, 11, 40, 8, 3, 21]
    assert order_a != order_b and sorted(order_a) == sorted(order_b)
    la = pp.r0_pass2_list(((g, res[g]) for g in order_a), nz_prev)
    lb = pp.r0_pass2_list(((g, res[g]) for g in order_b), nz_prev)
    assert la == lb == [(3, [("k3a",), ("k3b",)]), (8, [("k8",)]),
                        (20, [("k20b",), ("k20a",)]), (40, [("k40",)])]
    for bad in ([(3, [])] * 2 + [(g, []) for g in nz_prev[1:]],   # twice
                [(g, []) for g in nz_prev[1:]],                   # missing
                [(g, []) for g in nz_prev] + [(99, [])]):         # foreign
        with pytest.raises(SystemExit):
            pp.r0_pass2_list(iter(bad), nz_prev)


def _g_loop6(monkeypatch):
    """The worker globals round 0 reads, for loop-(L-1) = 6 (L = 7)."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.datasets import load_loop
    from bootstrap_rules.symmetry import graph_key
    dlm1 = load_loop(6, keep_rotation=True)   # as main() loads it
    monkeypatch.setitem(pp._G, "dlm1", dlm1)
    monkeypatch.setitem(pp._G, "idx_prev", {
        cert_digest(graph_key(fg)[0]): i for i, fg in
        enumerate(dlm1.fgraphs)})
    monkeypatch.setitem(pp._G, "known", frozenset())
    monkeypatch.setitem(pp._G, "rulec", True)
    monkeypatch.setitem(pp._G, "r0_budget", 0)
    return dlm1, [i for i in range(len(dlm1)) if dlm1.coeffs[i] != 0]


def test_presat_d0_pull_job_keys_are_r0_orbits_keys(monkeypatch):
    """[r8-4]: ONE enumeration. `_pull_job(gi)` opens exactly the keys of
    `_r0_orbits(G)`, in its order; `_pull_job(gi, orbits=...)` (pass 2)
    returns the identical records for the full list and exactly the
    sublist's keys for a sublist."""
    if not _have(6):
        pytest.skip("loop 6 data not present")
    dlm1, nz = _g_loop6(monkeypatch)
    checked = 0
    for gi in nz[:8]:
        orbs = pp._r0_orbits(dlm1.fgraphs[gi])
        full, _st = pp._pull_job(gi)
        assert [r[0] for r in full] == [o[0] for o in orbs]
        again, _st = pp._pull_job(gi, orbits=orbs)
        assert again == full
        sub = orbs[1::2]
        part, _st = pp._pull_job_orbits((gi, sub))
        assert [r[0] for r in part] == [o[0] for o in sub]
        assert pp._r0_keys_job(gi) == (gi, orbs)
        checked += len(orbs)
    assert checked > 0


def test_pull_job_r0_budget_opens_the_smallest_keys(monkeypatch):
    """review round 11 F8: the refactored `_pull_job`'s --r0-budget branch
    (no --presat) opens exactly the r0b smallest-key orbits of an image,
    and refuses an orbit list under a budget."""
    if not _have(6):
        pytest.skip("loop 6 data not present")
    dlm1, nz = _g_loop6(monkeypatch)
    checked = 0
    for gi in nz[:8]:
        keys = sorted(o[0] for o in pp._r0_orbits(dlm1.fgraphs[gi]))
        if len(keys) < 2:
            continue
        monkeypatch.setitem(pp._G, "r0_budget", 1)
        one, _st = pp._pull_job(gi)
        assert [r[0] for r in one] == keys[:1]
        monkeypatch.setitem(pp._G, "r0_budget", 2)
        two, _st = pp._pull_job(gi)
        assert [r[0] for r in two] == keys[:2]
        with pytest.raises(SystemExit):
            pp._pull_job(gi, orbits=pp._r0_orbits(dlm1.fgraphs[gi]))
        monkeypatch.setitem(pp._G, "r0_budget", 0)
        checked += 1
    assert checked > 0


def test_presat_d0_refused_at_L12_before_state(tmp_path, monkeypatch):
    """review round 11 F7: --presat-d0 is not certified at L >= 12."""
    out, rec = tmp_path / "artifacts", tmp_path / "records"
    out.mkdir()
    monkeypatch.setattr(pp, "OUT", out)
    monkeypatch.setattr(pp, "RECORDS_ROOT", rec)
    with pytest.raises(SystemExit) as ex:
        pp.main(12, 1, 1, 2, False, presat=True, presat_d0=True)
    assert "not certified at L >= 12" in str(ex.value)
    assert not list(out.iterdir()) and not rec.exists()


def test_presat_d0_verify_job_detects_a_wrong_value(monkeypatch):
    """`_verify_d0_job` agrees on a D0 graph as registered and DISagrees
    when its value is planted wrong (the unit half of the VERIFY_D0
    test; the integration half is slow)."""
    if not _have(6):
        pytest.skip("loop 6 data not present")
    dlm1, nz = _g_loop6(monkeypatch)
    out = pp._d0_job(nz[0])
    assert out and len({d for d, _sp, _v in out}) == len(out)   # deduped
    d, sp, v = out[0]
    assert v == str(Fraction(dlm1.coeffs[nz[0]]))
    assert pp._verify_d0_job((d, sp, ("inherit", v)))[1] is True
    wrong = str(Fraction(v) + 1)
    ok_, got = pp._verify_d0_job((d, sp, ("inherit", wrong)))[1:]
    assert ok_ is False and got == ("inherit", v)


def test_presat_d0_refused_without_presat_before_state(tmp_path,
                                                       monkeypatch):
    out, rec = tmp_path / "artifacts", tmp_path / "records"
    out.mkdir()
    monkeypatch.setattr(pp, "OUT", out)
    monkeypatch.setattr(pp, "RECORDS_ROOT", rec)
    with pytest.raises(SystemExit) as ex:
        pp.main(7, 1, 1, 2, False, presat_d0=True)
    assert "--presat-d0 requires --presat" in str(ex.value)
    assert not list(out.iterdir()) and not rec.exists()
    # and every B-8a refusal still fires under --presat-d0
    with pytest.raises(SystemExit) as ex:
        pp.main(7, 1, 1, 2, False, presat=True, presat_d0=True, r0_budget=5)
    assert "--presat" in str(ex.value) and "refuse" in str(ex.value)
    assert not list(out.iterdir()) and not rec.exists()


def test_presat_d0_cli_refuses_without_presat():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" /
                                            "pipeline_prototype.py"),
                        "7", "--presat-d0"], cwd=ROOT, capture_output=True,
                       text=True)
    assert r.returncode != 0
    assert "--presat-d0 requires --presat" in r.stdout + r.stderr


def test_presat_d0_wiring_canaries():
    assert pp._CKPT_VERSION == 20
    assert ("# v19 (B-8b-1): Phase D0 and the round-0 test\n"
            "               bool(presat_d0))") in SRC
    assert "presat, \"\n                f\"presat_d0) = " in SRC
    assert '"--presat-d0")' in SRC and "[--presat [--presat-d0]]" in SRC
    # D0 registers graphs BEFORE status (open_keys' invariant 2)
    i = SRC.index("                            graphs[d] = sp\n"
                  "                            _fresh_keys[\"graphs\"]"
                  ".append(d)\n                            status[d] = "
                  "(\"inherit\", v)")
    assert i > 0
    # pass 1 runs before the batch loop, and the loop opens the pass-2 list
    i1 = SRC.index("r0_items, _r0_rec = _presat_r0_pass1(test=True)")
    i2 = SRC.index("step = max(64, len(r0_items) // 12)")
    i3 = SRC.index("r0_job, r0_items[lo:lo + step], chunksize=4):")
    assert i1 < i2 < i3
    # the R1 census counts d0 as early
    assert 'if tag not in ("d0", "r0", "s1"):' in SRC
    # VERIFY_D0 is output-only: not in the config tuple
    cfg = SRC[SRC.index("    _ck_cfg = ("):SRC.index("    if resume:\n")]
    assert "VERIFY_D0" not in cfg


# ------------------------------------------------ slow: B-8b-1 runs --

D0 = ["--presat", "--presat-d0"]


def _run(tmp_path, L, flags, tag, env_extra=None, ck=None, resume=False):
    env = _env(tmp_path)
    for k in ("BOOTSTRAP_RULES_VERIFY_D0", "BOOTSTRAP_RULES_TEST_R0_REVERSE",
              "BOOTSTRAP_RULES_CKPT_EXIT_AFTER"):
        env.pop(k, None)             # only what the test itself sets
    env.update(env_extra or {})
    extra = []
    if ck is not None:
        extra = ([f"--resume={ck}"] if resume else []) + [
            f"--checkpoint={ck}"]
    return subprocess.run(_cmd(L, *flags, *extra, f"--out-tag={tag}"),
                          cwd=ROOT, env=env, capture_output=True, text=True)


def _art(tmp_path, L, tag):
    return json.loads((tmp_path / "artifacts" /
                       f"prototype_L{L}_{tag}.json").read_text())


def _d0_crash_and_resume(tmp_path, L, phase, nth, resume_env=None):
    """B-8b-1 [r9]: the uninterrupted run; the same run killed after its
    `nth` save of `phase`; the resume. The resume must reproduce the four
    shas and the final opened_sha, and every barrier record the RESUMED
    invocation emits must equal the uninterrupted run's record with the
    same tag (`_barriers` is not checkpointed: tail-by-tag)."""
    ck = tmp_path / "ck.pkl"
    whole = _run(tmp_path, L, D0, "whole", ck=ck)
    assert "P(L) EXACT" in whole.stdout, whole.stdout[-2000:]
    ref = re.search(r"^SHAS: (.*)$", whole.stdout, re.M).group(1)
    saves = re.findall(r"checkpoint #(\d+) -> \S+ \((\w+),", whole.stdout)
    picks = [int(n) for n, ph in saves if ph == phase]
    assert len(picks) >= nth, f"only {len(picks)} {phase} saves: {saves}"
    ck.unlink(missing_ok=True)
    crashed = _run(tmp_path, L, D0, "crashed", ck=ck, env_extra={
        "BOOTSTRAP_RULES_CKPT_EXIT_AFTER": str(picks[nth - 1])})
    assert f"simulated crash after checkpoint #{picks[nth - 1]}" \
        in crashed.stdout, crashed.stdout[-2000:]
    _clear_locks(ck, crashed.stdout)
    resumed = _run(tmp_path, L, D0, "resumed", env_extra=resume_env,
                   ck=ck, resume=True)
    assert "P(L) EXACT" in resumed.stdout, (resumed.stdout[-2000:],
                                            resumed.stderr[-2000:])
    assert f"phase {phase}" in resumed.stdout
    assert re.search(r"^SHAS: (.*)$", resumed.stdout, re.M).group(1) == ref
    a, b = _art(tmp_path, L, "whole"), _art(tmp_path, L, "resumed")
    assert b["opened_sha"] == a["opened_sha"]
    assert b["opened"] == a["opened"] and b["fibres"] == a["fibres"]
    assert b["d0"] == a["d0"]
    by_tag = {r["tag"]: r for r in a["barriers"]}
    if phase in ("r0", "sweep"):
        # a sweep follows the resume, so its barriers are re-emitted
        assert b["barriers"], "the resumed invocation emitted no barrier"
    else:
        # `_barriers` records round 0 and the sweeps only; a resume in
        # Phase S or P runs neither, so it emits none (round 11 F6 test)
        assert b["barriers"] == [], b["barriers"]
    for r in b["barriers"]:
        assert r == by_tag[r["tag"]], r["tag"]
    return a, b, resumed.stdout


@slow
@needs9
def test_presat_d0_resume_inside_round0_under_reversed_pass1(tmp_path):
    """Killed after the 2nd `r0` save (inside pass 2); resumed with pass 1
    submitted in REVERSED order (the test hook). The completion sequences
    must DIFFER -- else the comparison proves nothing -- and the round-0
    decision, the pass-2 list, and so what the cursor skips, must not."""
    a, b, out = _d0_crash_and_resume(
        tmp_path, 9, "r0", 2,
        resume_env={"BOOTSTRAP_RULES_TEST_R0_REVERSE": "1"})
    ra = [r for r in a["presat_stats"] if r["at"] == "r0"]
    rb = [r for r in b["presat_stats"] if r["at"] == "r0"]
    assert len(ra) == len(rb) == 1 and ra[0]["tested"] and rb[0]["tested"]
    ra, rb = ra[0], rb[0]
    assert rb["test_hook_reversed"] is True and ra["test_hook_reversed"] \
        is False
    # review round 11 F8: the full sha256 of each completion sequence and
    # its length -- both complete sequences, asserted DIFFERENT
    assert rb["pass1_completed"] == ra["pass1_completed"] == ra["images"]
    assert len(ra["pass1_completion_sha256"]) == 64
    assert rb["pass1_completion_sha256"] != ra["pass1_completion_sha256"]
    for k in ("keys_enumerated", "keys_deferred", "keys_opened",
              "keys_opened_no_d0_member", "images_pass2", "D_after_fold",
              "pass2_list_sha16", "pass2_keys_sha16"):
        assert rb[k] == ra[k], k
    assert "TEST HOOK (BOOTSTRAP_RULES_TEST_R0_REVERSE)" in out
    assert "D0 — " in out and "restored" in out


@slow
@needs9
def test_presat_d0_resume_after_sweep1_refolds_and_verifies(tmp_path):
    """Killed after the save closing sweep 1 (the 2nd `sweep` save): the
    resume redoes the round-0 fold (untested), rebuilds the accumulator
    from every driver at the next prepass, and -- with VERIFY_D0 -- still
    ORACLE-checks EVERY D0 graph, although D0 ran in the crashed
    invocation [r8-3]."""
    a, b, out = _d0_crash_and_resume(
        tmp_path, 9, "sweep", 2,
        resume_env={"BOOTSTRAP_RULES_VERIFY_D0": "1"})
    assert "round-0 fold redone after the resume" in out
    fold = [r for r in b["presat_stats"] if r["at"] == "r0"]
    assert len(fold) == 1 and fold[0]["tested"] is False
    assert fold[0]["keys_folded"] == a["presat_stats"][0]["keys_folded"]
    v = b["verify_d0"]
    assert v["checked"] == v["distinct"] == b["d0"]["graphs"] > 0
    assert v["disagreements"] == 0
    assert v["checked_digests_sha"] == b["d0"]["sha"]
    assert a["verify_d0"] is None          # the whole run did not verify


@slow
@needs9
def test_presat_d0_resume_during_determination(tmp_path):
    """review round 11 F6: killed after the save closing determination round
    1 (the 2nd `det` save; the 1st is the Phase-S entry). The resume redoes
    the round-0 fold untested and skips the completed sweeps; with
    VERIFY_D0 it still checks every D0 graph."""
    a, b, out = _d0_crash_and_resume(
        tmp_path, 9, "det", 2,
        resume_env={"BOOTSTRAP_RULES_VERIFY_D0": "1"})
    assert "round-0 fold redone after the resume" in out
    assert b["verify_d0"]["checked"] == b["d0"]["graphs"] > 0
    assert b["verify_d0"]["checked_digests_sha"] == b["d0"]["sha"]


@slow
@needs7
def test_presat_d0_resume_after_phase_p_round(tmp_path):
    """review round 11 F6: the forced Phase P (post_s_closure's L = 7
    configuration) under --presat --presat-d0, killed after its first
    `post_s` save (round 1 closed): the resume redoes the fold, and the
    next round's prepass adds the global nonzero driver set."""
    ck = tmp_path / "ck.pkl"
    flags = ["--sweep-sample=1000", "--post-s-sweep", "--presat",
             "--presat-d0"]
    whole = _run(tmp_path, 7, flags, "whole", ck=ck)
    assert "P(L) EXACT" in whole.stdout, whole.stdout[-2000:]
    ref = re.search(r"^SHAS: (.*)$", whole.stdout, re.M).group(1)
    saves = re.findall(r"checkpoint #(\d+) -> \S+ \((\w+),", whole.stdout)
    picks = [int(n) for n, ph in saves if ph == "post_s"]
    assert picks, saves
    ck.unlink(missing_ok=True)
    crashed = _run(tmp_path, 7, flags, "crashed", ck=ck, env_extra={
        "BOOTSTRAP_RULES_CKPT_EXIT_AFTER": str(picks[0])})
    assert "simulated crash" in crashed.stdout, crashed.stdout[-2000:]
    _clear_locks(ck, crashed.stdout)
    resumed = _run(tmp_path, 7, flags, "resumed", ck=ck, resume=True,
                   env_extra={"BOOTSTRAP_RULES_VERIFY_D0": "1"})
    assert "P(L) EXACT" in resumed.stdout, (resumed.stdout[-2000:],
                                            resumed.stderr[-2000:])
    assert "phase post_s" in resumed.stdout
    assert "round-0 fold redone after the resume" in resumed.stdout
    assert re.search(r"^SHAS: (.*)$", resumed.stdout, re.M).group(1) == ref
    a, b = _art(tmp_path, 7, "whole"), _art(tmp_path, 7, "resumed")
    assert b["opened_sha"] == a["opened_sha"] and b["d0"] == a["d0"]
    assert b["verify_d0"]["checked"] == b["d0"]["graphs"]


@slow
@needs7
def test_presat_d0_stop_after_s1_writes_opened_sha(tmp_path, monkeypatch):
    """review round 11 F5: the s1-rate artifact carries `opened_sha` (the s1
    barrier's fibres_sha), with and without --presat-d0."""
    for tag, kw in (("s1a", {"presat": True}),
                    ("s1b", {"presat": True, "presat_d0": True})):
        _inproc(tmp_path, monkeypatch, 7, tag, stop_after="s1", **kw)
        art = json.loads((tmp_path / "artifacts" /
                          f"prototype_L7_{tag}_s1rate.json").read_text())
        assert re.fullmatch(r"[0-9a-f]{16}", art["opened_sha"] or "")
        assert art["presat_d0"] is bool(kw.get("presat_d0"))


@slow
@needs7
def test_presat_d0_verify_d0_refuses_a_planted_wrong_value(tmp_path,
                                                           monkeypatch):
    """VERIFY_D0 must FAIL the run when a D0 value is wrong. The value is
    planted CONSISTENTLY (every image emitting that parent emits the wrong
    value), so D0's own duplicate assert cannot catch it: only the ORACLE
    can, and the run must refuse right after D0, before round 0. (In-process,
    so that the planted job can be monkeypatched into the pool.)"""
    # the target is fixed in the parent BEFORE the pool forks (workers
    # inherit _PLANT); `main` sets these _G entries itself, so register
    # them with monkeypatch to have them restored afterwards
    for k in ("presat", "dlm1", "idx_prev", "known", "rulec", "r0_budget",
              "rulec_member"):
        monkeypatch.setitem(pp._G, k, pp._G.get(k))
    _g_loop6(monkeypatch)
    nz0 = [i for i in range(len(pp._G["dlm1"]))
           if pp._G["dlm1"].coeffs[i] != 0][0]
    _PLANT.clear()
    _PLANT["real"] = pp._d0_job
    _PLANT["d"] = pp._d0_job(nz0)[0][0]
    monkeypatch.setattr(pp, "_d0_job", _planted_d0_job)
    monkeypatch.setattr(pp, "_VERIFY_D0", True)
    with pytest.raises(SystemExit) as ex:
        _inproc(tmp_path, monkeypatch, 7, "planted", presat=True,
                presat_d0=True, zero_registry=True)
    assert "VERIFY_D0" in str(ex.value) and "disagree" in str(ex.value)
    assert _PLANT["d"].hex() in str(ex.value)


_PLANT = {}


def _planted_d0_job(gi):
    """Module-level (a pool pickles its task function by reference): the
    real `_d0_job` with ONE parent's value made wrong, everywhere."""
    return [(d, sp, str(Fraction(v) + 1) if d == _PLANT["d"] else v)
            for d, sp, v in _PLANT["real"](gi)]


@slow
@needs7
@pytest.mark.parametrize("first,second", [(D0, ["--presat"]),
                                          (["--presat"], D0)])
def test_checkpoint_refuses_presat_d0_flag_flip_both_directions(
        tmp_path, first, second):
    ck = tmp_path / "ck.pkl"
    crashed = _run(tmp_path, 7, first, "a", ck=ck,
                   env_extra={"BOOTSTRAP_RULES_CKPT_EXIT_AFTER": "1"})
    assert "simulated crash" in crashed.stdout, crashed.stdout[-2000:]
    _clear_locks(ck, crashed.stdout)
    refused = _run(tmp_path, 7, second, "b", ck=ck, resume=True)
    assert refused.returncode != 0
    msg = refused.stdout + refused.stderr
    assert "written under config" in msg and "presat_d0" in msg, msg[-1500:]
