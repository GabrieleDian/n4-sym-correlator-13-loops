"""l13_memory LI (scientific_log/l13_memory/evidence/li/PREREG_LI.md E4): the late injection, the
elimination's record tag (ST review F1) and the fail-closed stop file, frozen with the
pre-registration, before the code.

LI   `owner_pipeline.py --resume --late-inject=PATH`: at Phase P's entry (position (4, 0, 1): after
     `--stop-after=S`, before p1) the injection barrier values the free unknowns a stopped run left;
     a later resume adopts it with or without the flag (with it, the same file); a run that has begun
     Phase P refuses it; one injection per run. `triangle_closure.py --run=<stopped> --free-from=<same>`
     computes the file from the stopped run (no emit, so no --emit-out).
F1   `owner_barrier_with_elim` writes the ROUND's tag into CLOSED.json (`elim`), so `_adopt("elim")`
     accepts it; the owner tasks' payload keeps `tag: det`.
STOP a stop file that cannot be checked (an error other than ENOENT) stops the run, and is refused at
     the start.
DRY  `owner_resident.check_injection`: before the late injection's barrier issues a task, the coordinator
     refuses what the inject task would refuse (a value against a valued or dropped graph) and what the
     drain would refuse (a parked record fully valued with a nonzero residual) -- a task issued with a
     file binds the round to it, so a later refusal would leave a run no corrected file can resume.

Fast: the command line's refusals; the barrier position; the late injection's decisions in memory;
the F1 wiring and adoption; the fail-closed stop file; the run() wiring.
Slow (L = 8, three local shards, --presat --presat-audit --budget=0):
  * stop at S; the closure on the stopped run equals it on a certified run; a late injection of
    already-valued graphs and one undiscovered digest is a no-op: EXACT, the same four shas and emit;
  * a conflicting value is refused by the dry run before any task, then the right file completes EXACT;
  * a run that has closed a barrier past Phase S refuses a late injection and is left unchanged;
  * after the late injection closed: another file is refused, no flag adopts it;
  * the closure refuses a stopped run that is not its own --free-from, and --emit-out on one.
"""
import inspect
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import owner_pipeline as op  # noqa: E402

# ------------------------------------------------------------------ the command line


def _refusal(tmp_path, extra, where="main"):
    x = tmp_path / "x"
    extra = [a.replace("{T}", str(tmp_path)) for a in extra]
    with pytest.raises(SystemExit) as e:
        op.main(["8", "--shards=2", f"--shard-dir={x}"] + extra)
    assert not x.exists(), "a refused command line created the run directory"
    return str(e.value)


@pytest.mark.parametrize("extra,why", [
    (["--late-inject={T}/inj.tsv", "--post-s-sweep"], "--late-inject values a stopped run's free unknowns and needs --resume"),
    (["--late-inject={T}/inj.tsv", "--resume"], "--late-inject happens at Phase P's entry and needs --post-s-sweep"),
    (["--late-inject={T}/inj.tsv", "--resume", "--post-s-sweep", "--inject-values={T}/inj.tsv"],
     "--late-inject with --inject-values: a run takes one injection"),
    (["--late-inject={T}/missing.tsv", "--resume", "--post-s-sweep"], "--late-inject=PATH needs an existing file"),
    (["--late-inject", "--resume", "--post-s-sweep"], "--late-inject=PATH needs an existing file"),
])
def test_the_command_line_refuses_a_misplaced_late_injection(tmp_path, extra, why):
    (tmp_path / "inj.tsv").write_text("00" * 16 + "\t1\n")
    assert why in _refusal(tmp_path, extra)


def test_late_inject_is_a_known_option():
    assert "late-inject" in op._KNOWN_OPTS


# ------------------------------------------------------------------ the position


def _ns(point=None, stop_file=None):
    ns = SimpleNamespace(stop_point=op.parse_stop_point(point), stop_file=stop_file, index=0, _phase_p=None)
    ns._barrier_pos = lambda tag: op.OwnerRun._barrier_pos(ns, tag)
    return ns


def test_the_late_injection_lies_between_the_end_of_phase_s_and_p1():
    assert "self._phase_p = 0" in inspect.getsource(op.OwnerRun.late_injection)
    ns = _ns()
    ns._phase_p = 0
    pos = op.OwnerRun._barrier_pos(ns, "inj")
    assert pos == (4, 0, 1)
    assert pos > op.parse_stop_point("S")[1] and pos > (3, 0)
    assert pos < op.parse_stop_point("p1")[1] < op.parse_stop_point("P")[1]


@pytest.mark.parametrize("point,stops", [("S", True), ("D", True), ("p1", False), ("P", False), ("audit", False)])
def test_which_points_stop_before_the_late_injection(point, stops):
    assert 'self._adopt("inj")' in inspect.getsource(op.OwnerRun.injection)
    assert "self.injection(late=True)" in inspect.getsource(op.OwnerRun.late_injection)
    ns = _ns(point)
    ns.index, ns._phase_p = 9, 0
    if stops:
        with pytest.raises(op._Stopped) as e:
            op.OwnerRun._stop_check(ns, "inj")
        assert e.value.next == "round009_inj"
    else:
        op.OwnerRun._stop_check(ns, "inj")


# ------------------------------------------------------------------ the late injection's decisions


def _late_ns(index, closed, late_sha=None):
    """closed: [(name, record)]; late_sha: the --late-inject file's sha256, or None (no flag)."""
    calls = []
    ns = SimpleNamespace(index=index, _phase_p=None,
                         chain=SimpleNamespace(by_name={n: r for n, r in closed},
                                               closed=[dict(r, name=n) for n, r in closed]),
                         late=({"file": {"name": "f.tsv", "sha256": late_sha}, "fingerprint": "x"}
                               if late_sha else None))
    ns.injection = lambda late=False: calls.append(late) or "INJECTED"
    return ns, calls


def _rec(name, late=True, sha="a" * 64):
    return name, {"barrier": name, "tag": name.split("_", 1)[1],
                  **({"inject": {"late": late, "file": {"name": "f.tsv", "sha256": sha}}} if name.endswith("_inj") else {})}


def test_no_flag_and_nothing_closed_is_phase_p_as_before():
    ns, calls = _late_ns(7, [_rec("round006_elim")])
    assert op.OwnerRun.late_injection(ns) is None and calls == [] and ns._phase_p == 0


def test_the_flag_on_a_run_stopped_at_s_runs_the_barrier():
    ns, calls = _late_ns(7, [_rec("round005_det"), _rec("round006_elim")], late_sha="a" * 64)
    assert op.OwnerRun.late_injection(ns) == "INJECTED" and calls == [True]


def test_the_flag_on_a_run_past_phase_s_is_too_late():
    ns, calls = _late_ns(7, [_rec("round006_elim"), _rec("round007_audit")], late_sha="a" * 64)
    with pytest.raises(op.sh.ShardRefusal, match="already closed round007_audit"):
        op.OwnerRun.late_injection(ns)
    assert calls == []


def test_a_closed_late_injection_is_adopted_without_the_flag_and_with_the_same_file():
    for sha in (None, "a" * 64):
        ns, calls = _late_ns(7, [_rec("round006_elim"), _rec("round007_inj")], late_sha=sha)
        assert op.OwnerRun.late_injection(ns) == "INJECTED" and calls == [True]


def test_a_closed_late_injection_refuses_another_file():
    ns, calls = _late_ns(7, [_rec("round006_elim"), _rec("round007_inj")], late_sha="b" * 64)
    with pytest.raises(op.sh.ShardRefusal, match="already consumed"):
        op.OwnerRun.late_injection(ns)
    assert calls == []


def test_an_early_injection_at_phase_p_entry_is_not_taken_for_a_late_one():
    ns, calls = _late_ns(7, [_rec("round006_elim"), _rec("round007_inj", late=False)])
    with pytest.raises(op.sh.ShardRefusal, match="is not a late injection"):
        op.OwnerRun.late_injection(ns)


# ------------------------------------------------------------------ F1: the elimination's record


def test_the_drain_record_carries_the_rounds_tag():
    s = inspect.getsource(op.OwnerRun.owner_barrier_with_elim)
    rec = s[s.index('rec = {"kind": "CLOSED"'):]
    rec = rec[:rec.index("\n")]
    assert '"tag": self.ex._round["tag"]' in rec and '"tag": tag,' not in rec
    # the owner tasks' payloads keep the caller's tag (det for the elimination's drain)
    assert '"tag": tag, "round": rnd, "prev": prev_b' in s
    e = inspect.getsource(op.OwnerRun.elimination)
    assert 'self._begin("elim")' in e and 'self.owner_barrier_with_elim("det", r + 1' in e


def _adopt_ns(name, rec):
    ns = SimpleNamespace(index=int(name[5:8]), chain=SimpleNamespace(by_name={name: rec}, tombstones={}),
                         _pre={name: {"targets": None}}, stop_point=None, stop_file=None, _phase_p=None,
                         segments=[], closed=[], adopted=[], ex=SimpleNamespace(rounds=[]), reclaim=False,
                         _owed=[], prev="unchanged", dispatched=None, _pre_dispatched=None)
    ns._k_binds_of = lambda r: op.OwnerRun._k_binds_of(ns, r)
    return ns


def test_adopt_accepts_an_elimination_record_with_its_rounds_tag_and_refuses_another():
    rec = {"barrier": "round006_elim", "tag": "elim", "attempts": {}, "segments": []}
    ns = _adopt_ns("round006_elim", rec)
    assert op.OwnerRun._adopt(ns, "elim") is rec and ns.adopted == ["round006_elim"] and ns.index == 7
    old = {"barrier": "round006_elim", "tag": "det", "attempts": {}, "segments": []}
    with pytest.raises(op.sh.ShardRefusal, match="carries tag 'det', this run expects 'elim'"):
        op.OwnerRun._adopt(_adopt_ns("round006_elim", old), "elim")
    # and the drain writes the round's tag, so a fresh elimination's record is the accepted kind
    assert '"tag": self.ex._round["tag"]' in inspect.getsource(op.OwnerRun.owner_barrier_with_elim)


# ------------------------------------------------------------------ the fail-closed stop file

needs_nonroot = pytest.mark.skipif(os.geteuid() == 0, reason="root reads through mode 000")


@needs_nonroot
def test_a_stop_file_that_cannot_be_checked_stops_the_run(tmp_path):
    d = tmp_path / "locked"
    d.mkdir()
    ns = _ns(stop_file=str(d / "STOP"))
    ns.index = 3
    op.OwnerRun._stop_check(ns, "s2")                         # checkable and absent: no stop
    d.chmod(0)
    try:
        with pytest.raises(op._Stopped) as e:
            op.OwnerRun._stop_check(ns, "s2")
        assert "cannot be checked" in e.value.why and e.value.next == "round003_s2"
    finally:
        d.chmod(0o700)


@needs_nonroot
def test_a_stop_file_that_cannot_be_checked_is_refused_at_the_start(tmp_path):
    d = tmp_path / "locked"
    d.mkdir()
    d.chmod(0)
    try:
        out = _refusal(tmp_path, [f"--stop-file={d}/STOP"])
    finally:
        d.chmod(0o700)
    assert "cannot be checked" in out


# ------------------------------------------------------------------ the run() wiring


def test_run_calls_the_late_injection_at_phase_p_entry_and_records_the_stops_unknowns():
    s = inspect.getsource(op.OwnerRun.run)
    assert s.index("self.late_injection()") < s.index("rec = self.post_s_round(r)")
    assert s.index("det = self.determination()") < s.index("self.late_injection()")
    w = inspect.getsource(op.OwnerRun._write_stopped)
    assert 'st.n_unknown = self.k_counter("n_unknown")' in w and '"n_unknown": st.n_unknown' in w


def test_the_stopped_artifact_records_the_undetermined_count(tmp_path, monkeypatch):
    monkeypatch.setattr(op, "OUT", tmp_path)
    ns = SimpleNamespace(L=8, N=3, out_tag="t", stop_point=op.parse_stop_point("S"), stop_file=None,
                         presat=True, presat_audit=True, reclaim=False, memory={}, walls={}, t0=time.time(),
                         provenance={}, mw=SimpleNamespace(close=lambda: {}), _mem_mark=lambda label: None,
                         closed=[{"barrier": "round006_elim"}], adopted=[])
    st = op._Stopped("after S", "round007_p1")
    st.n_unknown = 2
    op.OwnerRun._write_stopped(ns, st)
    assert json.loads((tmp_path / "owner_L8_t_stopped.json").read_text())["n_unknown"] == 2


# ------------------------------------------------------------------ the dry run

from fractions import Fraction as F  # noqa: E402

import owner_resident as OR  # noqa: E402


def test_parked_residuals_closes_only_fully_valued_records_in_the_eliminations_convention():
    a, b, c = b"a" * 16, b"b" * 16, b"c" * 16
    vals = {a: F(-17, 4), b: F(0), c: None}
    rows = [(b"k1" + bytes(14), [(a, 1), (b, 1)], F(-17, 4)),     # -17/4 - (-17/4 + 0) = 0
            (b"k2" + bytes(14), [(a, 2), (b, 1)], F(1)),          # 1 - (-17/8) = 25/8
            (b"k3" + bytes(14), [(a, 1), (c, 1)], F(0))]          # c unvalued: skipped
    got = OR.parked_residuals(rows, vals.get)
    assert got == [(b"k1" + bytes(14), F(0)), (b"k2" + bytes(14), F(25, 8))]


def test_the_late_injection_runs_the_dry_run_before_its_barrier_begins():
    s = inspect.getsource(op.OwnerRun.injection)
    assert s.index("OR.check_injection(") < s.index('self._begin("inj")')
    assert s.index("if late:") < s.index("OR.check_injection(")
    c = inspect.getsource(OR.check_injection)
    assert "parked_residuals(" in c and "blocked.bin" in c and "dropped.keys" in c


# ------------------------------------------------------------------ slow (L = 8)

slow = pytest.mark.slow
needs_data = pytest.mark.skipif(not (__import__("packed_input").PACKED_DIR / "loop_7.pkl0").exists(),
                                reason="needs PACKED_DIR/loop_7.pkl0 (l13_memory M-5: data/packed_loops_c1)")
SHAS_RE = re.compile(r"^SHAS: system (\w+) content (\w+) status (\w+) values (\w+)$", re.M)
LINE = ("--presat", "--presat-audit", "--budget=0")


def _env(tmp_path):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BOOTSTRAP_RULES_", "PIPELINE_"))}
    env.pop("PYTHONOPTIMIZE", None)
    return dict(env, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0",
                BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
                BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"))


def _run(tmp_path, tag, *extra, resume=False):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
           "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep",
           f"--shard-dir={tmp_path / tag}", f"--emit={tmp_path / (tag + '.tsv')}", f"--out-tag={tag}",
           *LINE, *extra] + (["--resume"] if resume else [])
    return subprocess.run(cmd, cwd=ROOT, env=_env(tmp_path), capture_output=True, text=True, timeout=1800)


def _closure(tmp_path, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "triangle_closure.py"), "8", "--procs=4", *args],
                          cwd=ROOT, env=_env(tmp_path), capture_output=True, text=True, timeout=1800)


def _exact(p):
    return p.returncode == 0 and "P(L) EXACT" in p.stdout and "STOPPED" not in p.stdout


def _listing(d):
    return sorted((str(p.relative_to(d)), p.stat().st_size, p.stat().st_mtime_ns) for p in Path(d).rglob("*"))


def _plumb(tmp_path, ref_emit, name="plumb.tsv", bump=None):
    """Two nonzero inherit rows of the emit with their values (equal repeats), one undiscovered digest;
    bump=i adds 1 to row i's value (a conflict)."""
    rows = sorted(ln.split("\t") for ln in Path(ref_emit).read_text().splitlines())
    nz = [(d, v) for d, s, v in rows if s == "inherit" and v != "0"][:2]
    out = [(d, str(__import__("fractions").Fraction(v) + (1 if bump == i else 0))) for i, (d, v) in enumerate(nz)]
    out.append(("00" * 16, "5"))
    p = tmp_path / name
    p.write_text("".join(f"{d}\t{v}\n" for d, v in out))
    return p


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    t = tmp_path_factory.mktemp("li_ref")
    p = _run(t, "ref")
    assert _exact(p), (p.stdout + p.stderr)[-3000:]
    return t, p


@slow
@needs_data
def test_l8_stop_at_s_closure_on_the_stopped_run_then_a_noop_late_injection(tmp_path, ref):
    rt, rp = ref
    p0 = _run(tmp_path, "lin", "--stop-after=S")
    assert p0.returncode == 0 and "STOPPED after S before " in p0.stdout and ", 0 undetermined digest(s)" in p0.stdout
    assert json.loads((tmp_path / "artifacts" / "owner_L8_lin_stopped.json").read_text())["n_unknown"] == 0
    c1 = _closure(tmp_path, f"--run={tmp_path / 'lin'}", f"--free-from={tmp_path / 'lin'}",
                  f"--inject-out={tmp_path / 'inj_stop.tsv'}")
    c2 = _closure(tmp_path, f"--run={rt / 'ref'}", f"--inject-out={tmp_path / 'inj_ref.tsv'}")
    assert c1.returncode == 0 and c2.returncode == 0, (c1.stdout + c1.stderr + c2.stderr)[-3000:]
    assert "-> SOLVED" in c1.stdout and (tmp_path / "inj_stop.tsv").read_bytes() == (tmp_path / "inj_ref.tsv").read_bytes()
    plumb = _plumb(tmp_path, rt / "ref.tsv")
    p1 = _run(tmp_path, "lin", f"--late-inject={plumb}", resume=True)
    assert _exact(p1), (p1.stdout + p1.stderr)[-3000:]
    assert "late inject: 3 pairs, 0 published, 2 equal repeats, 1 undiscovered skipped" in p1.stdout
    assert SHAS_RE.search(p1.stdout).groups() == SHAS_RE.search(rp.stdout).groups()
    assert (tmp_path / "lin.tsv").read_bytes() == (rt / "ref.tsv").read_bytes()
    inj = [d for d in (tmp_path / "lin").iterdir() if d.name.endswith("_inj")]
    assert len(inj) == 1
    rec = json.loads((inj[0] / "CLOSED.json").read_bytes())
    assert rec["tag"] == "inj" and rec["inject"]["late"] is True and rec["inject"]["published"] == 0
    art = json.loads((tmp_path / "artifacts" / "owner_L8_lin.json").read_text())
    assert art["late_inject"]["stats"]["equal_repeats"] == 2 and art["inject"] is None


@slow
@needs_data
def test_l8_a_conflicting_late_value_is_refused_then_the_right_file_completes(tmp_path, ref):
    rt, rp = ref
    assert _run(tmp_path, "lc", "--stop-after=S").returncode == 0
    bad = _plumb(tmp_path, rt / "ref.tsv", name="bad.tsv", bump=0)
    before = _listing(tmp_path / "lc")
    p = _run(tmp_path, "lc", f"--late-inject={bad}", resume=True)
    assert p.returncode != 0 and "the file says" in (p.stdout + p.stderr), (p.stdout + p.stderr)[-3000:]
    assert not any(d.name.endswith("_inj") for d in (tmp_path / "lc").iterdir()), "the dry run issued a barrier"
    assert [x for x in _listing(tmp_path / "lc") if not x[0].startswith("coordinator")] == \
        [x for x in before if not x[0].startswith("coordinator")]
    good = _plumb(tmp_path, rt / "ref.tsv")
    p = _run(tmp_path, "lc", f"--late-inject={good}", resume=True)
    assert _exact(p), (p.stdout + p.stderr)[-3000:]
    assert SHAS_RE.search(p.stdout).groups() == SHAS_RE.search(rp.stdout).groups()


@slow
@needs_data
def test_l8_a_run_past_phase_s_refuses_a_late_injection_and_is_left_unchanged(tmp_path, ref):
    rt, rp = ref
    assert _run(tmp_path, "lt", "--stop-after=audit").returncode == 0
    before = _listing(tmp_path / "lt")
    p = _run(tmp_path, "lt", f"--late-inject={_plumb(tmp_path, rt / 'ref.tsv')}", resume=True)
    assert p.returncode != 0 and "a late injection comes before Phase P" in (p.stdout + p.stderr)
    assert _listing(tmp_path / "lt") == before
    p = _run(tmp_path, "lt", resume=True)
    assert _exact(p) and SHAS_RE.search(p.stdout).groups() == SHAS_RE.search(rp.stdout).groups()


@slow
@needs_data
def test_l8_after_a_late_injection_another_file_is_refused_and_no_flag_adopts_it(tmp_path, ref):
    rt, rp = ref
    assert _run(tmp_path, "la", "--stop-after=S").returncode == 0
    plumb = _plumb(tmp_path, rt / "ref.tsv")
    p = _run(tmp_path, "la", f"--late-inject={plumb}", "--stop-after=P", resume=True)
    assert p.returncode == 0 and "STOPPED after P before " in p.stdout, (p.stdout + p.stderr)[-3000:]
    other = tmp_path / "other.tsv"
    other.write_text(plumb.read_text() + "11" * 16 + "\t3\n")
    p = _run(tmp_path, "la", f"--late-inject={other}", resume=True)
    assert p.returncode != 0 and "already consumed" in (p.stdout + p.stderr)
    p = _run(tmp_path, "la", resume=True)
    assert _exact(p), (p.stdout + p.stderr)[-3000:]
    assert re.search(r"round\d{3}_inj: ADOPTED", p.stdout)
    assert SHAS_RE.search(p.stdout).groups() == SHAS_RE.search(rp.stdout).groups()


@slow
@needs_data
def test_l8_the_closure_refuses_a_stopped_run_that_is_not_its_own_free_from(tmp_path, ref):
    rt, _rp = ref
    assert _run(tmp_path, "cs", "--stop-after=S").returncode == 0
    c = _closure(tmp_path, f"--run={tmp_path / 'cs'}")
    assert c.returncode != 0 and "or a stopped run given as its own --free-from" in (c.stdout + c.stderr)
    c = _closure(tmp_path, f"--run={tmp_path / 'cs'}", f"--free-from={tmp_path / 'cs'}", f"--emit-out={tmp_path / 'e.tsv'}")
    assert c.returncode != 0 and "a stopped run has none" in (c.stdout + c.stderr)
