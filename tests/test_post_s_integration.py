"""Phase P end to end, on real f-graph data at L = 7 (M-P5 follow-up).

review round 1 of `post_s_closure/` (finding 3) was right about the gap
these tests fill: `test_post_s_orchestration.py` drives the shipped
control flow over a TOY state model whose frontier events are the toy's
own, so deleting production's `_became_nonzero` calls in `absorb`,
`solve` and `_eliminate` would have left every test green. The four-sha
gates cannot catch it either -- at L <= 11 Phase P is empty in the gated
configurations, so nothing drives on the frontier at all.

What makes a real test affordable: `--sweep-sample=1000` at **L = 7**
makes the dry-round rule fire on the sample, so Phase D exits with almost
nothing closed, and the whole run takes ~8 s. The truncated-and-repaired
run lands on the **same four shas as the standard run** (1,259 fibres,
133 graphs, values 15c53685a33f92a8); without the stage the same
configuration stops at 909 fibres and misses 8 nonzero graphs.

That configuration is REPRODUCIBLE only because review round 2 (finding 6)
caught that the sampler took `nz[::N]` in `status` INSERTION order, which
is pool completion order -- so "sweep 1 is dry at L = 7" was a property
of a particular draw, not of the code, and this test could have flipped
on any change to discovery order. The sampler now sorts first, and the
draw is a function of the state.

WHAT THESE TESTS DO AND DO NOT COVER. They exercise the `solve` event and
the checkpointed frontier, both mutation-verified. They do NOT reach the
INHERIT-at-discovery event, `_eliminate`'s callback or the injection
event -- no runnable configuration does; see
`test_every_frontier_event_site_is_still_wired`, which says so and
canaries them.

Marked slow by the repo's convention (`pyproject.toml`: "long-running
validations (loops >= 7)"), so the gate for any change to
`scripts/pipeline_prototype.py` must run `pytest -m slow -k post_s`
alongside the fast suite and the four shas.
"""
import contextlib
import hashlib
import importlib.util
import io
import itertools
import json
import os
import re
import shutil
import subprocess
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

# review round 2 (finding 6): the module-wide slow mark hid the cheap
# unit and canary tests from the fast suite too. Only the three
# data-backed pipeline runs carry it now.
slow = pytest.mark.slow

L = 7
SAMPLE = 1000            # 1-in-N drivers in sweep 1 -> a dry sweep 1


def _have_data():
    return all((ROOT / "data" / "f_graphs" / f"f_graph_{n}.parquet").exists()
               for n in (L - 1, L))


needs_data = pytest.mark.skipif(not _have_data(),
                                reason="loop 6/7 f-graph data not present")


_STREAM_TAKEN = re.compile(r"^  record stream lock taken: (\S+)/records\.lock ",
                           re.M)


def _stream_dirs_in(text):
    """The run directories a run REPORTED creating, read from its stdout
    -- for LOOKING at them, never for removing them.

    review round 11, finding 1 -- the TWELFTH instance of this branch's
    class, in a test: a cleanup that globbed `pipeline_records_L7_<tag>-*`
    in the shared `data/` and unlinked whatever it found would, with two
    pytest sessions on one tag, delete the other session's live stream
    and its exclusion token. Round 12, finding 1 -- the THIRTEENTH:
    retiring exactly the directory the child NAMED is still acting on a
    name resolved afresh, and a symlink put there in between is followed
    into a stranger's directory. So no test removes anything any more:
    every run's stream root and artifact directory are put under the
    test's own `tmp_path` (`_roots`), which pytest owns exclusively and
    retires itself."""
    return [Path(m) for m in _STREAM_TAKEN.findall(text)]


def _roots(tmp_path):
    """The two write locations a run has, both inside `tmp_path`."""
    return {"BOOTSTRAP_RULES_OUT_DIR": str(tmp_path / "artifacts"),
            "BOOTSTRAP_RULES_RECORDS_ROOT": str(tmp_path / "records")}


def _env(tmp_path):
    """A subprocess environment whose writes all land under `tmp_path`."""
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    return dict(os.environ, BOOTSTRAP_RULES_ENGINE=os.environ.get(
        "BOOTSTRAP_RULES_ENGINE", "pure"), **_roots(tmp_path))


def _inproc(tmp_path, monkeypatch):
    """The same two roots, for an in-process `main()` (canonical, as the
    module makes its own at import)."""
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    monkeypatch.setattr(pp, "OUT", tmp_path / "artifacts")
    monkeypatch.setattr(pp, "RECORDS_ROOT", (tmp_path / "records").resolve())


def _run(tmp_path, monkeypatch, tag, **kw):
    """One in-process `P(7)`, artifact and record stream under tmp_path
    (never the tracked `scientific_log/loop13_programme/` or the shared
    `data/`)."""
    _inproc(tmp_path, monkeypatch)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ok = pp.main(L, 1, 1, 4, False, out_tag=tag, **kw)
    finally:
        sys.stdout.write(buf.getvalue())
    art = json.loads(
        (tmp_path / "artifacts" / f"prototype_L{L}_{tag}.json").read_text())
    art["_ok"] = ok
    # review round 8's test assessment: a `_drop_stream()` that releases
    # the lock but never unlinks is semantically equivalent to the real
    # one from inside the process, so only the leftovers show it. A run
    # that reached its artifact has retired its stream — meaning
    # `records.bin` and `records.lock` are gone. The DIRECTORY stays, on
    # purpose: review round 9 (finding 1) showed that `rmdir`ing a name in
    # the shared `data/` parent is the tenth instance of this branch's
    # class, and declining destroys nothing.
    #
    # The directory is the one THIS run named on its stdout (round 11,
    # finding 1): not a glob on the tag, which also matched what a
    # crashed or mutated earlier run left behind (it happened, twice),
    # and not a glob on the name's shape, which is what made mutation 11
    # fail for the wrong reason. It is looked at, not removed: it lives
    # under tmp_path (round 12, finding 1).
    mine = _stream_dirs_in(buf.getvalue())
    assert len(mine) == 1, mine
    for d in mine:
        assert d.is_relative_to(tmp_path), d
        assert not list(d.iterdir()), f"the stream was not retired: {d}"
    return art


def _shas(a):
    return (a["system_sha"], a["content_sha"], a["status_sha"],
            a["final_values_sha"])


@slow
@needs_data
def test_the_truncated_run_is_repaired_to_the_standard_answer(tmp_path,
                                                                monkeypatch):
    """The positive path, with its control. This is the assertion the
    whole programme rests on: the stage RECOVERS graphs a run without it
    loses, and lands on the standard run's state."""
    ref = _run(tmp_path, monkeypatch, "ref")
    assert ref["_ok"] and ref["missing_nonzero_nondtless"] == 0

    fixed = _run(tmp_path, monkeypatch, "fixed", sweep_sample=SAMPLE,
                 post_s_sweep=True)
    broken = _run(tmp_path, monkeypatch, "broken", sweep_sample=SAMPLE)

    # the stage ran, and productively
    rounds = fixed["post_s_sweep"]["rounds"]
    assert len(rounds) >= 2, rounds
    assert rounds[0]["fibres_opened"] > 0 and rounds[0]["new_graphs"] > 0

    # and it repaired the truncation exactly
    assert _shas(fixed) == _shas(ref)
    assert fixed["fibres"] == ref["fibres"] and fixed["graphs"] == ref["graphs"]
    assert fixed["_ok"] and fixed["missing_nonzero_nondtless"] == 0

    # the control shows the test has power
    assert not broken["_ok"]
    assert broken["missing_nonzero_nondtless"] > 0
    assert broken["fibres"] < ref["fibres"]


@slow
@needs_data
def test_the_production_frontier_reproduces_the_production_rescan(
        tmp_path, monkeypatch):
    """The frontier's own falsifier, on the REAL event wiring: with
    `_VERIFY_FRONTIER` on, every Phase-P round asserts that the frontier's
    (key, owner, spec) triples are exactly the global rescan's. A missing
    `_became_nonzero` call anywhere in `absorb` / `solve` makes the
    frontier a strict subset and this run raises."""
    was = pp._VERIFY_FRONTIER
    pp._VERIFY_FRONTIER = True
    try:
        checked = _run(tmp_path, monkeypatch, "verify",
                       sweep_sample=SAMPLE, post_s_sweep=True)
    finally:
        pp._VERIFY_FRONTIER = was
    glob = _run(tmp_path, monkeypatch, "global", sweep_sample=SAMPLE,
                post_s_sweep=True, post_s_global=True)

    assert _shas(checked) == _shas(glob)
    # and the two really did drive on different sets: round 2's frontier
    # is smaller than the population the rescan would have offered
    r2 = checked["post_s_sweep"]["rounds"][1]
    assert r2["drivers"] < r2["nonzero_before"]
    assert glob["post_s_sweep"]["rounds"][1]["drivers"] == \
        glob["post_s_sweep"]["rounds"][1]["nonzero_before"]


@slow
@needs_data
def test_a_crash_inside_phase_p_resumes_from_the_round_boundary(tmp_path):
    """The v10 recovery point and the v11 frontier restore, through a real
    process death: `BOOTSTRAP_RULES_CKPT_EXIT_AFTER` exits like SIGKILL
    (`os._exit`), so this one must be a subprocess."""
    ck = tmp_path / "ck.pkl"
    tags = ("ps_whole", "ps_crashed", "ps_resumed")
    args = [sys.executable, "-u", str(ROOT / "scripts" /
                                      "pipeline_prototype.py"), str(L),
            "--procs=4", f"--sweep-sample={SAMPLE}", "--post-s-sweep",
            f"--checkpoint={ck}"]
    # every write of every child -- artifacts, stream, locks -- lands
    # under tmp_path, which pytest owns and retires; the test removes
    # nothing (round 12, finding 1)
    env = _env(tmp_path)
    _crash_case(args, env, ck, tags, tmp_path / "artifacts")


def _crash_case(args, env, ck, tags, out):
    whole = subprocess.run(args + [f"--out-tag={tags[0]}"], cwd=ROOT,
                           env=env, capture_output=True, text=True)
    assert "P(L) EXACT" in whole.stdout, whole.stdout[-2000:]
    ref = re.search(r"^SHAS: (.*)$", whole.stdout, re.M).group(1)
    saves = re.findall(r"checkpoint #(\d+) -> \S+ \((\w+),", whole.stdout)
    first_post_s = next(int(n) for n, ph in saves if ph == "post_s")

    ck.unlink(missing_ok=True)
    crashed = subprocess.run(
        args + [f"--out-tag={tags[1]}"], cwd=ROOT, capture_output=True,
        text=True,
        env=dict(env, BOOTSTRAP_RULES_CKPT_EXIT_AFTER=str(first_post_s)))
    assert "simulated crash" in crashed.stdout
    assert "P(L) EXACT" not in crashed.stdout

    # The crash exits through `os._exit`, so it leaves its run locks
    # behind exactly as a `kill -9` or a SLURM walltime kill would. The
    # resume REFUSES until an operator removes them — a lock never steals
    # (review round 5), so this is the path a real recovery takes, and the
    # refusal has to name the holder rather than just fail.
    lock = Path(str(ck) + ".lock")
    assert lock.exists()

    def _resume(from_ck, tag=tags[2]):
        return subprocess.run(
            args + [f"--out-tag={tag}", f"--resume={from_ck}"], cwd=ROOT,
            env=env, capture_output=True, text=True)

    # review round 8's test assessment: "stream lock moved after
    # truncation" was NOT caught, because nothing checked that a refused
    # resume left the crash suffix alone — which is the whole reason the
    # acquisition sits above the truncation. Every refusal below is
    # checked against the bytes the crash left.
    slock = Path(re.search(r"^  record stream lock taken: (\S+)",
                           crashed.stdout, re.M).group(1))
    sbin = slock.with_name("records.bin")
    # A CRASH SUFFIX, without which this measurement has no power. The
    # `CKPT_EXIT_AFTER` hook dies immediately after a save, which flushes
    # and fsyncs the stream, so the file ends exactly at the checkpointed
    # offset and the resume's `truncate()` is a no-op — a lock acquired
    # BELOW the truncation would then look identical to one acquired
    # above it. (review round 9, finding 3, having caught that the
    # mutation I claimed to have run was not the one I described; the
    # real one then survived this test until this suffix was added.) A
    # real SIGKILL mid-phase leaves exactly this: bytes past the last
    # checkpointed offset, which only a successful resume may discard.
    sbin.write_bytes(sbin.read_bytes() + b"CRASH-SUFFIX-BYTES")
    after_crash = sbin.stat().st_size

    refused = _resume(ck)
    assert refused.returncode != 0
    assert "is LOCKED by another run" in refused.stderr
    assert f"rm {lock}" in refused.stderr
    assert sbin.stat().st_size == after_crash, "a REFUSED resume truncated"
    lock.unlink()

    # review round 7, finding 1 — the SEVENTH instance of this branch's
    # class, and the regression test for it. `<ckpt>.lock` guards a
    # pathname; the record stream is named INSIDE the checkpoint, so a
    # copy of it (what a careful operator makes before a risky resume)
    # has a free `<ckpt>.lock` and the same stream. With the checkpoint's
    # own lock now removed, BOTH the original and a copy must still be
    # refused — by the lock that lives where the stream does. The refusal
    # is asserted BEFORE the lock's existence (review round 12, finding
    # 3): a fresh run that announces a lock it never took must be caught
    # here, by a resume that proceeds, not by a parsing error.
    still = _resume(ck)
    assert still.returncode != 0, \
        "a resume PROCEEDED against a crashed run's stream"
    assert "record stream" in still.stderr and str(slock) in still.stderr
    assert slock.exists()
    assert sbin.stat().st_size == after_crash

    ck_copy = ck.with_name("ck-copy.pkl")
    shutil.copy2(ck, ck_copy)
    try:
        via_copy = _resume(ck_copy)
        assert via_copy.returncode != 0, \
            "a checkpoint COPY reached the same stream unguarded"
        assert str(slock) in via_copy.stderr
        assert sbin.stat().st_size == after_crash
    finally:
        ck_copy.unlink(missing_ok=True)
        Path(str(ck_copy) + ".lock").unlink(missing_ok=True)
    slock.unlink()

    resumed = subprocess.run(
        args + [f"--out-tag={tags[2]}", f"--resume={ck}"], cwd=ROOT,
        env=env, capture_output=True, text=True)
    assert "P(L) EXACT" in resumed.stdout, resumed.stdout[-2000:]
    # and the SUCCESSFUL resume is the only thing allowed to discard it
    assert not sbin.exists() or sbin.stat().st_size < after_crash
    assert re.search(r"^SHAS: (.*)$", resumed.stdout, re.M).group(1) == ref
    # it resumed INTO Phase P, restored the frontier, and did not redo
    # the rounds it had already finished
    assert "resumed from" in resumed.stdout and "phase post_s" in resumed.stdout
    assert "restored from the checkpoint" in resumed.stdout
    # the crash was after the FIRST Phase-P save, i.e. round 1
    assert "resuming after round 1" in resumed.stdout
    # ... and the whole run's rounds are all in the resumed artifact
    art = json.loads((out / f"prototype_L{L}_{tags[2]}.json").read_text())
    ref_art = json.loads((out / f"prototype_L{L}_{tags[0]}.json").read_text())
    assert [r["round"] for r in art["post_s_sweep"]["rounds"]] == \
        [r["round"] for r in ref_art["post_s_sweep"]["rounds"]]


def test_eliminate_reports_the_nonzero_values_it_back_substitutes():
    """The third event site, which the L = 7 run does not reach (its
    determination never falls back to elimination). `_eliminate` is
    module-level, so the callback contract is testable directly.

    One equation `x/1 + y/1 = 3` with both members undetermined, then `x`
    resolved to 1: back-substitution must value `y = 2` AND report it, so
    a graph first valued by the Gaussian fallback still enters the
    frontier."""
    from fractions import Fraction
    x, y = b"x" * pp.DIG, b"y" * pp.DIG
    status = {x: ("unknown",), y: ("unknown",)}
    val = {}
    blocked = {b"k" * pp.DIG: (x + y, (1, 1), "3")}
    seen = []
    pp._eliminate(blocked, status, val, lambda d: val.get(d), seen.append)
    assert seen == []                       # nothing determined yet
    val[x] = Fraction(1)
    pp._eliminate(blocked, status, val, lambda d: val.get(d), seen.append)
    assert val[y] == Fraction(2)
    assert seen == [y]


def test_eliminate_does_not_report_a_zero():
    """A graph the fallback values ZERO is not a Phase-P driver and must
    not enter the frontier."""
    from fractions import Fraction
    x, y = b"x" * pp.DIG, b"y" * pp.DIG
    status = {x: ("unknown",), y: ("unknown",)}
    val = {x: Fraction(3)}
    blocked = {b"k" * pp.DIG: (x + y, (1, 1), "3")}
    seen = []
    pp._eliminate(blocked, status, val, lambda d: val.get(d), seen.append)
    assert val[y] == 0 and seen == []


def test_inherit_nonzero_is_the_discovery_time_predicate():
    """Frontier event 1, the one no runnable configuration reaches (see
    the module note below): a graph is nonzero AT DISCOVERY iff the
    ORACLE gave it an INHERIT value whose string is not "0". The string
    convention is shared with `nonzero_driver_digests` and is the part
    that would break silently if `_oracle`'s rendering changed."""
    assert pp.inherit_nonzero(("inherit", "1/2"))
    assert pp.inherit_nonzero(("inherit", "-2"))
    assert not pp.inherit_nonzero(("inherit", "0"))
    assert not pp.inherit_nonzero(("unknown",))     # no value yet
    assert not pp.inherit_nonzero(("zero",))


def test_every_frontier_event_site_is_still_wired():
    """CANARIES, not proofs, for the event sites no runnable
    configuration reaches -- and the honest list of which those are.

    Mutation-tested 2026-09-07, whole Phase-P suite per mutation:

      `solve`'s event deleted            -> 2 tests here FAIL
      the checkpointed frontier emptied  -> the crash test FAILS
      `absorb`'s INHERIT event deleted   -> nothing fails
      `_eliminate`'s callback -> None    -> nothing fails
      the `--inject-values` event deleted-> nothing fails

    The last three are not covered by any run we can make: at L = 7 and
    at L = 9 the graphs that become nonzero after the Phase-D exit are
    all seeds valued by propagation (never INHERIT-nonzero at discovery),
    the determination inside Phase P never falls back to elimination, and
    no forced configuration injects values. Each is nonetheless required
    by the equivalence argument, so what this test can do -- assert the
    call is still there -- it does, and the claim in the module docstring
    is scoped accordingly. The runtime falsifiers that WOULD catch a
    missing event, in any run where it fires, are
    BOOTSTRAP_RULES_VERIFY_FRONTIER=1 and `--diag-unswept`'s
    `after_post_s` count.
    """
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()

    def window_after(body, pred, n=6):
        lines = body.splitlines()
        return ["\n".join(lines[i:i + n]) for i, ln in enumerate(lines)
                if pred(ln.strip())]

    # M12-D.6 step 1 (2026-09-13): absorb's registration half is
    # `register(rec)`; the ONE assignment to `val` is `publish_value`,
    # which fires the event itself -- solve(), the residual solve, the
    # determination fallback, Phase P's elimination and --inject-values
    # all go through it, and each batch publisher drains afterwards
    register = src[src.index("    def register(rec):"):]
    register = register[:register.index("    def enqueue(key, norm):")]
    sites = window_after(register, lambda l: l.startswith("status[d] = "))
    assert len(sites) == 2, "register's registration sites moved"
    for w in sites:
        assert "inherit_nonzero(" in w and "_became_nonzero(" in w

    pub = src[src.index("    def publish_value(d, v):"):]
    pub = pub[:pub.index("    def solve():")]
    sites = window_after(pub, lambda l: l.startswith("val[d] = v"))
    assert len(sites) == 1 and "_became_nonzero(d)" in sites[0]
    assert "watch.pop(d, [])" in pub

    solve = src[src.index("    def solve():"):]
    solve = solve[:solve.index("    def survey(")]
    assert "publish_value(unknown, acc / coef)" in solve
    assert "val[unknown] = " not in solve

    inject = window_after(src, lambda l: l == "publish_value(_d, _v)")
    assert len(inject) == 1
    assert "val[_d] = _v" not in src
    # every _eliminate call publishes through the primitive
    import re
    calls = [c for c in re.findall(r"_eliminate\(\s*blocked, status, val, value_of[^)]*\)", src)
             if "on_nonzero=None" not in c]          # the def line itself
    assert len(calls) == 3 and all("publish=publish_value" in c for c in calls), calls

    # both `_eliminate` call sites hand it the callback
    calls = [i for i in range(len(src))
             if src.startswith("_eliminate(", i)
             and not src.startswith("def _eliminate(", max(0, i - 4))]
    # three since the barrier-solve probe (bbe963f, M12-D.2): the
    # determination loop, PostSOps, and `_residual_solve` at every r0 /
    # sweep barrier -- each must hand the callback over
    assert len(calls) == 3, "the _eliminate call sites moved"
    for i in calls:
        # M12-D.6 step 1: the callback IS the publication primitive, which
        # fires the event (see publish_value above)
        assert "publish=publish_value" in src[i:i + 220]


@slow
@needs_data
def test_dump_state_reads_the_stream_through_the_held_descriptor(
        tmp_path, monkeypatch):
    """`dump_s1_state` is the one stream reader that `read()`s rather than
    mmaps, so it is the one the `os.dup` mistake broke (it returned b""
    because the writer sits at EOF). review round 4 asked for committed
    evidence: this pins the dump's sha against the value the pathname
    reader produced before `_stream_reader` existed, measured on the
    commit that predates it (8bc100751ff2663c…)."""
    out = tmp_path / "dump7.json"
    _inproc(tmp_path, monkeypatch)       # the s1 run writes its own
    buf = io.StringIO()                  # `_s1rate.json` artifact there
    try:
        with contextlib.redirect_stdout(buf):
            ok = pp.main(L, 1, 1, 4, False, out_tag="ps_dump",
                         zero_registry=True, dump_state=str(out),
                         stop_after="s1")
    finally:
        sys.stdout.write(buf.getvalue())
    assert ok
    # the dump is a binary blob (`S1DUMP01` + records), and its sha256 is
    # what the run prints and what the pre-`_stream_reader` commit produced
    assert out.read_bytes()[:8] == b"S1DUMP01"
    assert hashlib.sha256(out.read_bytes()).hexdigest() == \
        "8bc100751ff2663c490056650c25b0afba03751b4371a08b40d66f903547d819"


@slow
@needs_data
def test_the_record_stream_survives_an_artifact_write_that_fails(tmp_path,
                                                                monkeypatch):
    """review round 7, finding 2, behaviourally: the whole point of moving
    `_drop_stream()` below the artifact write is that the recovery
    material outlives a failure to commit the result. A source-order
    assertion cannot show that; this injects the failure.

    The run must raise, and the stream directory and its `records.bin`
    must still be there afterwards."""
    _inproc(tmp_path, monkeypatch)

    def _boom(path, text):
        raise OSError("ENOSPC on the artifact")

    monkeypatch.setattr(pp, "_write_json_durably", _boom)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), pytest.raises(OSError):
            pp.main(L, 1, 1, 4, False, out_tag="ps_nofsync")
    finally:
        sys.stdout.write(buf.getvalue())
    sdirs = _stream_dirs_in(buf.getvalue())
    assert len(sdirs) == 1, sdirs
    assert sdirs[0].is_relative_to(tmp_path)
    assert (sdirs[0] / "records.bin").exists()


@slow
@needs_data
def test_two_runs_with_one_tag_in_one_process_get_distinct_namespaces(
        tmp_path, monkeypatch):
    """review round 10 (finding 3) and round 11 (finding 2). A clean run
    LEAVES its empty directory, so the second `main()` with the same tag
    in the same process must not collide with the first -- and the
    repair must be a guarantee, not a nonce that happens to differ.
    The clock is frozen and the sequence made to REPEAT its first value,
    so the second run's first candidate IS the first run's directory:
    only the retry on the exclusive `mkdir` can get it a namespace of
    its own, and it must do so without removing the first one."""
    _inproc(tmp_path, monkeypatch)
    monkeypatch.setattr(pp.time, "monotonic_ns", lambda: 1234567890123)
    monkeypatch.setattr(pp, "_STREAM_DIR_SEQ", iter([7, 7, 8]))
    made = []
    for _ in range(2):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = pp.main(L, 1, 1, 4, False, out_tag="ps_twice")
        sys.stdout.write(buf.getvalue())
        assert ok
        made += _stream_dirs_in(buf.getvalue())
    assert len(made) == 2 and made[0] != made[1], made
    assert made[0].name.endswith("x7") and made[1].name.endswith("x8")
    assert made[0].is_dir() and made[1].is_dir()   # neither removed
    # and when EVERY candidate collides, the refusal names the root the
    # run actually used, not the repository's `data/` (round 13, f. 3)
    monkeypatch.setattr(pp, "_STREAM_DIR_SEQ", itertools.repeat(7))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit) as ex:
        pp.main(L, 1, 1, 4, False, out_tag="ps_twice")
    assert "64 candidate run directories" in str(ex.value)
    assert str(tmp_path / "records") in str(ex.value)
    assert "data" not in str(ex.value).split("for tag")[0].replace(
        str(tmp_path / "records"), "")


@slow
@needs_data
def _crash_for_escape_test(tmp_path, tag):
    """A crashed run with a checkpoint and a stream, for the two
    leaf-escape tests. Returns (args, env, ck, stream lock path). Every
    write lands under tmp_path; nothing is cleaned up by the test."""
    ck = tmp_path / "ck.pkl"
    args = [sys.executable, "-u", str(ROOT / "scripts" /
                                      "pipeline_prototype.py"), str(L),
            "--procs=4", f"--sweep-sample={SAMPLE}", "--post-s-sweep",
            f"--checkpoint={ck}", f"--out-tag={tag}"]
    env = _env(tmp_path)
    whole = subprocess.run(args, cwd=ROOT, env=env, capture_output=True,
                           text=True)
    saves = re.findall(r"checkpoint #(\d+) -> \S+ \((\w+),", whole.stdout)
    first_post_s = next(int(n) for n, ph in saves if ph == "post_s")
    ck.unlink(missing_ok=True)
    crashed = subprocess.run(
        args, cwd=ROOT, capture_output=True, text=True,
        env=dict(env, BOOTSTRAP_RULES_CKPT_EXIT_AFTER=str(first_post_s)))
    assert "simulated crash" in crashed.stdout
    slock = Path(re.search(r"^  record stream lock taken: (\S+)",
                           crashed.stdout, re.M).group(1))
    assert slock.is_relative_to(tmp_path), slock
    return args, env, ck, slock


@slow
@needs_data
def test_a_resume_under_a_different_records_root_is_refused_untouched(
        tmp_path):
    """review round 13, finding 1 -- the FOURTEENTH instance. The records
    root is an environment input (round 12), and the checkpoint used to
    name only the run directory's BASENAME: a resume under root B would
    resolve that basename in B, find a prefix-matching `records.bin`
    there, and truncate and append through it -- a namespace the
    checkpoint never identified, with A's lock irrelevant. v13 records
    the root and refuses a different one BEFORE building the path.

    Crash under root A, copy the run directory to root B without its
    lock, remove the checkpoint lock, resume under B: refused, naming
    both roots, and neither stream's bytes change."""
    args, env, ck, slock = _crash_for_escape_test(tmp_path, "ps_root")
    sdir_a = slock.parent
    sbin_a = sdir_a / "records.bin"
    root_b = tmp_path / "records_b"
    sdir_b = root_b / sdir_a.name
    shutil.copytree(sdir_a, sdir_b)
    (sdir_b / "records.lock").unlink()       # B is unlocked and matches
    before_a, before_b = sbin_a.read_bytes(), (sdir_b / "records.bin").read_bytes()
    Path(str(ck) + ".lock").unlink(missing_ok=True)

    refused = subprocess.run(
        args + [f"--resume={ck}"], cwd=ROOT, capture_output=True,
        text=True, env=dict(env, BOOTSTRAP_RULES_RECORDS_ROOT=str(root_b)))
    assert refused.returncode != 0, refused.stdout[-2000:]
    assert "record-stream root" in refused.stderr, refused.stderr[-800:]
    assert str(root_b.resolve()) in refused.stderr
    assert str(sdir_a.parent.resolve()) in refused.stderr
    assert sbin_a.read_bytes() == before_a, "A's stream was modified"
    assert (sdir_b / "records.bin").read_bytes() == before_b, \
        "B's stream was modified"
    assert not (sdir_b / "records.lock").exists(), "B was locked"


@slow
@needs_data
def test_a_resume_under_the_wrong_config_is_refused_before_any_root_or_stream_is_held(
        tmp_path):
    """review round 19 -- the TWENTIETH instance. The loop / engine / config
    acceptance tests ran AFTER the stream had been opened, locked and
    its prefix hashed, so a legitimate checkpoint resumed under the
    wrong result-shaping config held the root and the stream lock before
    discovering it was not entitled to them. They run in the header
    region now. Crash, remove both locks, resume with `--sweeps=2`
    (config element 0): refused on the config, the `(held)` line never
    printed, and no `records.lock` created."""
    args, env, ck, slock = _crash_for_escape_test(tmp_path, "ps_wrongcfg")
    Path(str(ck) + ".lock").unlink(missing_ok=True)
    slock.unlink(missing_ok=True)
    refused = subprocess.run(args + [f"--resume={ck}", "--sweeps=2"],
                             cwd=ROOT, env=env, capture_output=True,
                             text=True)
    assert refused.returncode != 0, refused.stdout[-2000:]
    assert "(held)" not in refused.stdout, "the root was held before the config refusal"
    assert not slock.exists(), "the stream lock was taken before the config refusal"
    assert "different result-shaping config" in refused.stderr, refused.stderr[-600:]


def _retrailer(path, mutate):
    """Rewrite a checkpoint's HEADER through `mutate(hdr) -> hdr` and
    recompute the body trailer, so the file passes the trailer check and
    fails only the structural test the mutation targets."""
    import pickle, io, hashlib
    raw = path.read_bytes()
    body = raw[:-pp._CKPT_TRAILER_LEN]
    f = io.BytesIO(body)
    hdr = pickle.load(f)
    rest = body[f.tell():]
    new_body = pickle.dumps(mutate(hdr)) + rest
    path.write_bytes(new_body + pp._CKPT_MAGIC
                     + hashlib.blake2b(new_body, digest_size=16).digest())


def _retrailer_sections(path, keep):
    """Rewrite a checkpoint keeping only the body sections `keep(name)`
    accepts, and recompute the trailer -- a structurally SHORT checkpoint
    that passes every byte-level check."""
    import pickle, io, hashlib
    raw = path.read_bytes()
    body = raw[:-pp._CKPT_TRAILER_LEN]
    f = io.BytesIO(body)
    hdr = pickle.load(f)
    out = [pickle.dumps(hdr)]
    while f.tell() < len(body):
        name, buf = pickle.load(f)
        if keep(name):
            out.append(pickle.dumps((name, buf), protocol=4))
    new_body = b"".join(out)
    path.write_bytes(new_body + pp._CKPT_MAGIC
                     + hashlib.blake2b(new_body, digest_size=16).digest())


@slow
@needs_data
def test_a_checkpoint_without_its_zero_key_sections_is_refused_untouched(tmp_path):
    """review round 21 -- the TWENTY-SECOND instance. The writer always
    emits `zero_keys_meta` and its chunks; the reader treated them as
    OPTIONAL, so a correctly re-trailered checkpoint with every zero-key
    section removed restored an empty table, passed the post-read digest
    and the Phase-P checks, and reached acquisition and the truncation.
    v14's section manifest refuses it, normally and under `python -O`,
    before `(held)`, before any `records.lock`, with the stream's crash
    suffix untouched."""
    args, env, ck, slock = _crash_for_escape_test(tmp_path, "ps_nozero")
    sbin = slock.with_name("records.bin")
    Path(str(ck) + ".lock").unlink(missing_ok=True)
    slock.unlink(missing_ok=True)
    sbin.write_bytes(sbin.read_bytes() + b"CRASH-SUFFIX-BYTES")
    before = sbin.read_bytes()
    _retrailer_sections(ck, lambda name: not name.startswith("zero_keys"))
    for optimise in ([], ["-O"]):
        cmd = [sys.executable] + optimise + args[1:] + [f"--resume={ck}"]
        refused = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                                 text=True)
        assert refused.returncode != 0, refused.stdout[-2000:]
        assert "(held)" not in refused.stdout, "the root was held on a short body"
        assert not slock.exists(), "the stream lock was taken on a short body"
        assert sbin.read_bytes() == before, "the crash suffix was touched"
        assert "manifest" in refused.stderr, refused.stderr[-600:]


@slow
@needs_data
def test_bytes_after_the_end_marker_are_refused(tmp_path):
    """review round 22 (its probe): a section appended AFTER `__end__` was
    inside the trailer digest but never read, so a re-trailered file
    with such a tail was accepted as a whole. The reader now requires
    the end marker to sit immediately before the trailer."""
    import pickle, hashlib
    args, env, ck, slock = _crash_for_escape_test(tmp_path, "ps_tail")
    Path(str(ck) + ".lock").unlink(missing_ok=True)
    slock.unlink(missing_ok=True)
    raw = ck.read_bytes()
    body = raw[:-pp._CKPT_TRAILER_LEN] + pickle.dumps(("late", b"x"), protocol=4)
    ck.write_bytes(body + pp._CKPT_MAGIC
                   + hashlib.blake2b(body, digest_size=16).digest())
    refused = subprocess.run(args + [f"--resume={ck}"], cwd=ROOT, env=env,
                             capture_output=True, text=True)
    assert refused.returncode != 0, refused.stdout[-2000:]
    assert "(held)" not in refused.stdout
    assert not slock.exists()
    assert "between the end marker and the trailer" in refused.stderr, refused.stderr[-600:]


@slow
@needs_data
def test_a_structurally_short_checkpoint_is_refused_even_under_python_O(tmp_path):
    """review round 21 (the seam it named before the content filter cut the
    review off): the body-structure acceptance tests -- the opened-key
    set present, its count and capacity as declared -- were `assert`s,
    which vanish under `python -O`, so a checkpoint whose key sections
    were dropped would be ACCEPTED there and the stream acquired on its
    behalf. They are refusals now. Drop every `opened_keys` section
    (keep the meta), re-trailer, resume under `python -O`: refused on
    "opened key set short", no `(held)`, no `records.lock`."""
    args, env, ck, slock = _crash_for_escape_test(tmp_path, "ps_shortkeys")
    Path(str(ck) + ".lock").unlink(missing_ok=True)
    slock.unlink(missing_ok=True)
    _retrailer_sections(ck, lambda name: name != "opened_keys")
    optimised = [sys.executable, "-O"] + args[1:]      # drop "-u", add -O
    refused = subprocess.run(optimised + [f"--resume={ck}"], cwd=ROOT,
                             env=env, capture_output=True, text=True)
    assert refused.returncode != 0, refused.stdout[-2000:]
    assert "(held)" not in refused.stdout, "the root was held on a short checkpoint"
    assert not slock.exists(), "the stream lock was taken on a short checkpoint"
    assert ("manifest" in refused.stderr
            or "opened key set short" in refused.stderr), refused.stderr[-600:]


@slow
@needs_data
def test_a_correctly_trailered_but_malformed_checkpoint_holds_nothing(tmp_path):
    """review round 20 -- the TWENTY-FIRST instance. The trailer proves the
    bytes are unchanged, not that they form a valid checkpoint; the body's
    structure, its post-read digest, the Phase-P fields and the frontier
    were validated only AFTER the root and `records.lock` had been held.
    A re-trailered checkpoint with `frontier` removed must be refused on
    that field with no `(held)` line and no stream lock created."""
    args, env, ck, slock = _crash_for_escape_test(tmp_path, "ps_malformed")
    Path(str(ck) + ".lock").unlink(missing_ok=True)
    slock.unlink(missing_ok=True)

    def drop_frontier(hdr):
        del hdr["frontier"]
        return hdr

    _retrailer(ck, drop_frontier)
    refused = subprocess.run(args + [f"--resume={ck}"], cwd=ROOT, env=env,
                             capture_output=True, text=True)
    assert refused.returncode != 0, refused.stdout[-2000:]
    assert "(held)" not in refused.stdout, "the root was held before the body was accepted"
    assert not slock.exists(), "the stream lock was taken before the body was accepted"
    assert "frontier" in refused.stderr, refused.stderr[-600:]


@slow
@needs_data
def test_a_resume_whose_root_is_gone_is_refused_without_recreating_it(tmp_path):
    """review round 16 (finding 1), re-anchored after round 18. The one
    place a resume opens the root is AFTER its checkpoint has been
    accepted; if the root has been removed in between, `_root_dfd()`
    must refuse -- and must not CREATE the root to find out that the
    stream is not there (which is what an `mkdir(exist_ok=True)` inside
    the open would do, mutation 16). Crash under a root, remove the
    whole root tree and the checkpoint lock, resume: refused, root
    still absent."""
    args, env, ck, slock = _crash_for_escape_test(tmp_path, "ps_rootgone")
    root = Path(env["BOOTSTRAP_RULES_RECORDS_ROOT"])
    assert slock.is_relative_to(root)
    shutil.rmtree(root)
    Path(str(ck) + ".lock").unlink(missing_ok=True)
    refused = subprocess.run(args + [f"--resume={ck}"], cwd=ROOT, env=env,
                             capture_output=True, text=True)
    assert refused.returncode != 0, refused.stdout[-2000:]
    assert not root.exists(), "a refused resume RECREATED the records root"
    assert "does not exist" in refused.stderr, refused.stderr[-600:]


@slow
@needs_data
def test_a_root_given_as_a_symlink_is_recorded_canonically_and_a_retarget_is_refused(
        tmp_path):
    """review round 14, finding 1 -- the FIFTEENTH instance. v13 recorded
    `RECORDS_ROOT.resolve()` at every save, so a root that is a SYMLINK
    retargeted after the stream was opened made the checkpoint name a
    directory the bytes were not in. The root is canonical ONCE now.

    Crash with the root given as a symlink to A: the run must announce
    and record A itself. Retarget the link to B (a copy of A's run
    directory, unlocked), resume through the link: refused, naming A
    and B, both streams untouched."""
    root_a = (tmp_path / "A").resolve()
    root_a.mkdir()
    link = tmp_path / "rootlink"
    link.symlink_to(root_a, target_is_directory=True)
    ck = tmp_path / "ck.pkl"
    args = [sys.executable, "-u", str(ROOT / "scripts" /
                                      "pipeline_prototype.py"), str(L),
            "--procs=4", f"--sweep-sample={SAMPLE}", "--post-s-sweep",
            f"--checkpoint={ck}", "--out-tag=ps_rootlink"]
    env = dict(_env(tmp_path), BOOTSTRAP_RULES_RECORDS_ROOT=str(link))
    whole = subprocess.run(args, cwd=ROOT, env=env, capture_output=True,
                           text=True)
    saves = re.findall(r"checkpoint #(\d+) -> \S+ \((\w+),", whole.stdout)
    first_post_s = next(int(n) for n, ph in saves if ph == "post_s")
    ck.unlink(missing_ok=True)
    crashed = subprocess.run(
        args, cwd=ROOT, capture_output=True, text=True,
        env=dict(env, BOOTSTRAP_RULES_CKPT_EXIT_AFTER=str(first_post_s)))
    assert "simulated crash" in crashed.stdout
    slock = Path(re.search(r"^  record stream lock taken: (\S+)",
                           crashed.stdout, re.M).group(1))
    # the REAL directory, whatever the run printed: the property under
    # test is asserted on the resume first (a mutation that records the
    # root as given must fail because the resume PROCEEDS into B, not on
    # how the root was announced), and the announcement is checked last
    sdir_a = slock.resolve().parent
    assert sdir_a.is_relative_to(root_a), sdir_a
    sbin_a = sdir_a / "records.bin"

    root_b = (tmp_path / "B").resolve()
    shutil.copytree(sdir_a, root_b / sdir_a.name)
    (root_b / sdir_a.name / "records.lock").unlink()
    before_a = sbin_a.read_bytes()
    before_b = (root_b / sdir_a.name / "records.bin").read_bytes()
    link.unlink()
    link.symlink_to(root_b, target_is_directory=True)   # retargeted
    Path(str(ck) + ".lock").unlink(missing_ok=True)

    refused = subprocess.run(args + [f"--resume={ck}"], cwd=ROOT,
                             env=env, capture_output=True, text=True)
    assert refused.returncode != 0, \
        "a resume through the RETARGETED root PROCEEDED into B"
    assert sbin_a.read_bytes() == before_a
    assert (root_b / sdir_a.name / "records.bin").read_bytes() == before_b
    assert not (root_b / sdir_a.name / "records.lock").exists()
    assert "record-stream root" in refused.stderr, refused.stderr[-800:]
    assert str(root_a) in refused.stderr and str(root_b) in refused.stderr
    # and the crashed run had announced the root canonically: A itself
    assert f"record-stream root: {root_a}" in crashed.stdout
    assert slock.is_relative_to(root_a), slock


@slow
@needs_data
def test_a_HARD_LINKED_records_bin_is_refused_and_the_victim_untouched(
        tmp_path):
    """review round 10, finding 2. `O_NOFOLLOW` stops a SYMLINK; a hard
    link walks straight past it — same inode, same mode, `S_ISREG` true,
    and a second name outside the run's directory that keeps the bytes
    after the resume truncates and appends through them. A stream this
    run owns has exactly one name, so `st_nlink != 1` is refused."""
    args, env, ck, slock = _crash_for_escape_test(tmp_path, "ps_hardlink")
    sbin = slock.with_name("records.bin")
    if True:
        # ON THE SAME FILESYSTEM as the stream: `os.link` across devices
        # is EXDEV; the stream is under tmp_path now, so the victim is too
        victim = tmp_path / "victim_hardlink.bin"
        # the victim IS the stream, under a second name: the digest of
        # the authorised prefix matches, so only the link count can
        # refuse this
        os.link(sbin, victim)
        before = victim.read_bytes()
        Path(str(ck) + ".lock").unlink(missing_ok=True)
        slock.unlink(missing_ok=True)

        refused = subprocess.run(args + [f"--resume={ck}"], cwd=ROOT,
                                 env=env, capture_output=True, text=True)
        assert refused.returncode != 0, refused.stdout[-2000:]
        assert "links" in refused.stderr, refused.stderr[-500:]
        assert victim.read_bytes() == before, "the victim was modified"


@slow
@needs_data
def test_a_symlinked_records_bin_is_refused_and_the_victim_untouched(
        tmp_path):
    """review round 9, finding 2, behaviourally. Round 8 bound the
    DIRECTORY; the leaf could still escape it. A crashed run's
    `records.bin` replaced by a symlink pointing outside the locked
    directory would be locked in A and truncated in B.

    Produce a real crash, point `records.bin` at a victim file outside
    the directory, clear the stale locks, and resume: it must refuse, and
    the victim must be byte-for-byte what it was."""
    args, env, ck, slock = _crash_for_escape_test(tmp_path, "ps_symlink")
    sdir = slock.parent
    sbin = sdir / "records.bin"
    if True:
        victim = tmp_path / "victim.bin"
        # the victim carries the checkpoint-authorised prefix, so only
        # the symlink check can refuse this — not the digest
        victim.write_bytes(sbin.read_bytes())
        before = victim.read_bytes()
        sbin.unlink()
        sbin.symlink_to(victim)
        Path(str(ck) + ".lock").unlink(missing_ok=True)
        slock.unlink(missing_ok=True)

        refused = subprocess.run(args + [f"--resume={ck}"], cwd=ROOT,
                                 env=env, capture_output=True, text=True)
        assert refused.returncode != 0, refused.stdout[-2000:]
        assert victim.read_bytes() == before, "the victim was modified"
