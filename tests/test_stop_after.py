"""l13_memory ST (scientific_log/l13_memory/evidence/st/PREREG_ST.md E4): a stop before ANY barrier,
frozen with the pre-registration, before the code.

`--stop-after=<point>`: the run never BEGINS a barrier past <point> -- d0, r0, s<k>, D (the end of
Phase D), S (of Phase S), p<k>, P (of Phase P), audit, or round<n> (the barrier of index n). The
barriers are ordered d0 < r0 < s<k> < Phase S (det, elim, inj) < p<r> < Phase P round r's
determination < audit < X. `--stop-file=PATH`: nor any barrier once PATH exists. The run stops where
it would begin one, before anything of it is computed or written, exits 0 with no terminal record
and an artifact owner_L<L>_<tag>_stopped[.n].json that never overwrites an earlier stop's; --resume
continues.

Fast: the parser (every form, every refusal); the order (a canonical barrier sequence: each point
stops before exactly the barrier pre-registered for it); the stop file; the command line's
refusals, before anything is created; the wiring (_adopt's not-closed branch and the certify call
the check; run() catches the stop; every barrier path adopts before it begins); the artifact's
names.
Slow (L = 8, three local shards, --presat --presat-audit --budget=0):
  * a stop before EVERY barrier (round<k>, k = 0, 1, ...), each invocation closing exactly the k-th
    barrier of an unstopped run, ends EXACT with the same shas, the same emit file and the same
    attempt and segment bindings in every CLOSED.json;
  * the named points under --reclaim, and a point already behind the run (it stops at once);
  * the stop file created mid-run, a resume with it still present refused, then EXACT.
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

INF = float("inf")

# ------------------------------------------------------------------ the parser


@pytest.mark.parametrize("v,want", [
    ("d0", ("pos", (0,), "d0")),
    ("r0", ("pos", (1,), "r0")),
    ("s1", ("pos", (2, 1), "s1")),
    ("s12", ("pos", (2, 12), "s12")),
    ("D", ("pos", (2, INF), "D")),
    ("S", ("pos", (3, INF), "S")),
    ("p1", ("pos", (4, 1, 0), "p1")),
    ("p3", ("pos", (4, 3, 0), "p3")),
    ("P", ("pos", (4, INF), "P")),
    ("audit", ("pos", (5,), "audit")),
    ("round0", ("index", 0, "round0")),
    ("round007", ("index", 7, "round007")),
    ("round15", ("index", 15, "round15")),
])
def test_the_parser_accepts_every_point(v, want):
    assert op.parse_stop_point(v) == want


@pytest.mark.parametrize("v", ["", "s0", "p0", "s01", "S1", "D0", "d1", "r1", "audit1", "round", "round-1",
                               "x", "R0", "det", "elim", "X", "s", "p", " r0", "r0 "])
def test_the_parser_refuses_anything_else(v):
    with pytest.raises(SystemExit) as e:
        op.parse_stop_point(v)
    assert "is not a stop point" in str(e.value)


def test_no_point_is_none():
    assert op.parse_stop_point(None) is None


# ------------------------------------------------------------------ the order

# a canonical run: Phase D ends at s3; Phase S injects, determines twice and eliminates;
# Phase P round 1 determines and eliminates, round 2 determines, round 3 is the zero-work close
SEQ = [("d0", None), ("r0", None), ("s1", None), ("s2", None), ("s3", None), ("inj", None), ("det", None),
       ("det", None), ("elim", None), ("p1", 1), ("det", 1), ("elim", 1), ("p2", 2), ("det", 2), ("p3", 3),
       ("audit", 3), ("X", 3)]
# the index of the barrier each point stops BEFORE (None: the run completes)
STOPS_BEFORE = {"d0": 1, "r0": 2, "s1": 3, "s2": 4, "s3": 5, "s4": 5, "s9": 5, "D": 5, "S": 9, "p1": 10, "p2": 13,
                "p3": 15, "p9": 15, "P": 15, "audit": 16, **{f"round{k}": k + 1 for k in range(16)}, "round16": None,
                "round99": None}


def _ns(point=None, stop_file=None):
    ns = SimpleNamespace(stop_point=op.parse_stop_point(point), stop_file=stop_file, index=0, _phase_p=None)
    ns._barrier_pos = lambda tag: op.OwnerRun._barrier_pos(ns, tag)
    return ns


def _walk(ns):
    """-> (index, _Stopped) of the first barrier of SEQ the check stops before, or (None, None)."""
    for i, (tag, ph) in enumerate(SEQ):
        ns.index, ns._phase_p = i, ph
        try:
            op.OwnerRun._stop_check(ns, tag)
        except op._Stopped as st:
            return i, st
    return None, None


@pytest.mark.parametrize("point", sorted(STOPS_BEFORE))
def test_each_point_stops_before_exactly_its_barrier(point):
    i, st = _walk(_ns(point))
    assert i == STOPS_BEFORE[point], (point, i)
    if i is not None:
        assert st.why == f"after {point}"
        assert st.next == f"round{i:03d}_{SEQ[i][0]}"


def test_no_point_and_no_file_never_stops():
    assert _walk(_ns()) == (None, None)


def test_the_stop_file_stops_before_the_next_barrier_once_it_exists(tmp_path):
    f = tmp_path / "STOP"
    ns = _ns(stop_file=str(f))
    for i, (tag, ph) in enumerate(SEQ[:6]):
        ns.index, ns._phase_p = i, ph
        op.OwnerRun._stop_check(ns, tag)                       # absent: no stop
    f.write_text("")
    ns.index, ns._phase_p = 6, None
    with pytest.raises(op._Stopped) as e:
        op.OwnerRun._stop_check(ns, "det")
    assert e.value.why == f"at the stop file {f}" and e.value.next == "round006_det"
    f.unlink()
    f.symlink_to(tmp_path / "nowhere")                         # a dangling link counts as present
    with pytest.raises(op._Stopped):
        op.OwnerRun._stop_check(ns, "det")


def test_the_stop_file_and_a_point_together_stop_at_the_first(tmp_path):
    f = tmp_path / "STOP"
    ns = _ns("s2", str(f))
    assert _walk(ns)[0] == 4                                   # the point first
    ns = _ns("audit", str(f))
    ns.index, ns._phase_p = 3, None
    op.OwnerRun._stop_check(ns, "s2")
    f.write_text("")
    with pytest.raises(op._Stopped) as e:
        op.OwnerRun._stop_check(ns, "s2")                      # the file first
    assert e.value.why.startswith("at the stop file")


def test_an_unknown_tag_is_refused():
    ns = _ns("S")
    with pytest.raises(op.sh.ShardRefusal):
        op.OwnerRun._stop_check(ns, "q1")


# ------------------------------------------------------------------ the command line


def _cli_refusal(tmp_path, extra):
    x = tmp_path / "x"
    extra = [a.replace("{T}", str(tmp_path)).replace("{X}", str(x)) for a in extra]
    with pytest.raises(SystemExit) as e:
        op.main(["8", "--shards=2", f"--shard-dir={x}"] + extra)
    assert not x.exists(), "a refused command line created the run directory"
    return str(e.value)


@pytest.mark.parametrize("extra,why", [
    (["--stop-after=s0"], "is not a stop point"),
    (["--stop-after=round"], "is not a stop point"),
    (["--stop-after=d0"], "without --presat"),
    (["--stop-after=p1"], "without --post-s-sweep"),
    (["--stop-after=P"], "without --post-s-sweep"),
    (["--stop-after=audit", "--presat"], "without --presat-audit"),
    (["--stop-file=rel/STOP"], "needs an absolute path"),
    (["--stop-file={X}/STOP"], "inside the run directory"),
    (["--presat", "--r0-stripes=4", "--stop-file={T}/STOP"], "--stop-after or --stop-file with --r0-stripes > 1"),
    (["--presat", "--r0-stripes=4", "--stop-after=r0"], "--stop-after or --stop-file with --r0-stripes > 1"),
])
def test_the_command_line_refuses_before_anything_starts(tmp_path, extra, why):
    assert why in _cli_refusal(tmp_path, extra)


def test_a_stop_file_present_at_the_start_is_refused(tmp_path):
    (tmp_path / "STOP").write_text("")
    assert "exists already" in _cli_refusal(tmp_path, ["--stop-file={T}/STOP"])


# ------------------------------------------------------------------ the wiring


def _src(fn):
    return inspect.getsource(fn)


def test_adopt_checks_the_stop_where_the_round_is_not_closed():
    s = _src(op.OwnerRun._adopt)
    i = s.index("if rec is None:")
    j = s.index("return None", i)
    assert "self._stop_check(tag)" in s[i:j]


def test_certify_checks_the_stop_before_it_begins_X():
    s = _src(op.OwnerRun.certify)
    assert s.index('self._stop_check("X")') < s.index("begin_round(")


def test_run_catches_the_stop_and_phase_p_sets_the_position():
    s = _src(op.OwnerRun.run)
    assert re.search(r"except _Stopped as st:\s+self\._write_stopped\(st\)\s+return \"stopped\"", s)
    assert s.index("self._phase_p = r") < s.index("self.post_s_round(r)")
    assert 'self.stop_after == "r0"' not in s


@pytest.mark.parametrize("meth", ["round0", "_round0_presat", "_sweep", "determination", "injection",
                                  "elimination", "presat_audit_round"])
def test_every_barrier_path_adopts_and_so_checks_before_it_begins(meth):
    assert "self._stop_check(tag)" in _src(op.OwnerRun._adopt)
    s = _src(getattr(op.OwnerRun, meth))
    tags = re.findall(r"self\._begin\(([^)]*)\)", s)
    assert tags, meth
    for t in set(tags):
        assert f"self._adopt({t})" in s and s.index(f"self._adopt({t})") < s.index(f"self._begin({t})"), (meth, t)


def test_the_stopped_artifact_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(op, "OUT", tmp_path)
    ns = SimpleNamespace(L=8, N=3, out_tag="t", stop_point=op.parse_stop_point("r0"), stop_file=None,
                         presat=True, presat_audit=True, reclaim=False, memory={}, walls={}, t0=time.time(),
                         provenance={}, mw=SimpleNamespace(close=lambda: {}), _mem_mark=lambda label: None,
                         closed=[{"barrier": "round000_d0"}, {"barrier": "round001_r0"}], adopted=["round000_d0"])
    for k in range(3):
        op.OwnerRun._write_stopped(ns, op._Stopped("after r0", "round002_s1"))
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["owner_L8_t_stopped.1.json", "owner_L8_t_stopped.2.json", "owner_L8_t_stopped.json"]
    art = json.loads((tmp_path / "owner_L8_t_stopped.json").read_text())
    assert art["stopped_after"] == "r0"
    assert art["stop"] == {"why": "after r0", "next": "round002_s1", "last_closed": "round001_r0",
                           "closed_by_this_run": ["round001_r0"], "stop_file": None}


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


def _cmd(tmp_path, tag, *extra, resume=False):
    return [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
            "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep",
            f"--shard-dir={tmp_path / tag}", f"--emit={tmp_path / (tag + '.tsv')}", f"--out-tag={tag}",
            *LINE, *extra] + (["--resume"] if resume else [])


def _run(tmp_path, tag, *extra, resume=False):
    return subprocess.run(_cmd(tmp_path, tag, *extra, resume=resume), cwd=ROOT, env=_env(tmp_path),
                          capture_output=True, text=True, timeout=1800)


def _exact(p):
    return p.returncode == 0 and "P(L) EXACT" in p.stdout and "STOPPED" not in p.stdout


def _rounds(run_dir):
    return sorted(p.name for p in run_dir.iterdir() if re.fullmatch(r"round\d{3}_\w+", p.name))


def _stops(tmp_path, tag):
    """The stopped artifacts of leg `tag`, in the order they were written."""
    a = tmp_path / "artifacts"
    names = [f"owner_L8_{tag}_stopped.json"] + [f"owner_L8_{tag}_stopped.{n}.json" for n in range(1, 100)]
    return [json.loads((a / n).read_text()) for n in names if (a / n).is_file()]


def _declared(attempt_dir):
    """The role files an attempt's manifest declares: {role: (sha256, bytes, count)}. The manifest
    itself carries the attempt's walls and memory, so its own sha differs between any two runs."""
    m = json.loads((Path(attempt_dir) / "manifest.json").read_bytes())
    if "files" in m:
        return {r: (v["sha"], v["bytes"], v.get("count")) for r, v in sorted(m["files"].items())}
    return {r: (v["sha256"], v["bytes"], v.get("count")) for r, v in sorted(m["projection"]["roles"].items())}


def _bindings(run_dir):
    """Per closed barrier: its tag, the role files every bound attempt declares (by step and
    position) and its segments."""
    out = {}
    for r in _rounds(run_dir):
        c = run_dir / r / "CLOSED.json"
        if not c.is_file():
            continue
        rec = json.loads(c.read_bytes())
        att = {}
        for step, v in sorted((rec.get("attempts") or {}).items()):
            if step == "C":
                for g, lst in sorted(v.items(), key=lambda kv: int(kv[0])):
                    att[f"C{g}"] = [_declared(e["dir"]) for e in lst]
            else:
                att[step] = [_declared(e["dir"]) for e in (v if isinstance(v, list) else [v]) if e]
        out[r] = (rec.get("tag"), att, [(s["path"], s["sha"], s["bytes"]) for s in rec.get("segments") or []])
    return out


@slow
@needs_data
def test_l8_a_stop_before_every_barrier_is_identical_to_no_stop(tmp_path):
    ref = _run(tmp_path, "ref")
    assert _exact(ref), (ref.stdout + ref.stderr)[-3000:]
    want = _rounds(tmp_path / "ref")
    assert want[-1].endswith("_X") and len(want) >= 6
    k = 0
    while True:
        p = _run(tmp_path, "stg", f"--stop-after=round{k}", resume=k > 0)
        if _exact(p):
            break
        assert p.returncode == 0 and f"STOPPED after round{k} before round{k + 1:03d}_" in p.stdout, \
            (k, (p.stdout + p.stderr)[-3000:])
        assert not (tmp_path / "stg" / "CERTIFIED.json").exists()
        k += 1
        assert k < len(want), "more stops than barriers"
    assert k == len(want) - 1                                  # the last invocation closed X
    st = _stops(tmp_path, "stg")
    assert [s["stop"]["closed_by_this_run"] for s in st] == [[w] for w in want[:-1]]
    assert _rounds(tmp_path / "stg") == want
    assert SHAS_RE.search(p.stdout).groups() == SHAS_RE.search(ref.stdout).groups()
    assert (tmp_path / "stg.tsv").read_bytes() == (tmp_path / "ref.tsv").read_bytes()
    assert _bindings(tmp_path / "stg") == _bindings(tmp_path / "ref")
    atts = [p_.name for p_ in (tmp_path / "stg").glob("round*/*/shard*.a*") if p_.is_dir()]
    assert atts and all(a.endswith(".a0") for a in atts), "a stop relaunched an attempt"


@slow
@needs_data
def test_l8_the_named_points_under_reclaim_and_a_point_behind_the_run(tmp_path):
    ref = _run(tmp_path, "ref")
    assert _exact(ref), (ref.stdout + ref.stderr)[-3000:]
    want = _rounds(tmp_path / "ref")
    seq = ["d0", "r0", "d0", "s1", "D", "S", "P", "audit"]
    for i, pt in enumerate(seq):
        p = _run(tmp_path, "pts", "--reclaim", f"--stop-after={pt}", resume=i > 0)
        assert p.returncode == 0 and f"STOPPED after {pt} before " in p.stdout, (pt, (p.stdout + p.stderr)[-3000:])
    p = _run(tmp_path, "pts", "--reclaim", resume=True)
    assert _exact(p), (p.stdout + p.stderr)[-3000:]
    st = _stops(tmp_path, "pts")
    assert [s["stopped_after"] for s in st] == seq
    mine = [s["stop"]["closed_by_this_run"] for s in st]
    assert mine[0] == [want[0]] and mine[1] == [want[1]] and mine[2] == []   # d0 again: behind the run
    assert [b for m in mine for b in m] == want[:-1]          # every barrier once; the last run closed X
    assert _rounds(tmp_path / "pts") == want
    assert SHAS_RE.search(p.stdout).groups() == SHAS_RE.search(ref.stdout).groups()
    assert (tmp_path / "pts.tsv").read_bytes() == (tmp_path / "ref.tsv").read_bytes()
    assert list((tmp_path / "pts").glob("round*/RECLAIMED.json")), "--reclaim deleted nothing"


@slow
@needs_data
def test_l8_the_stop_file_mid_run_then_a_refused_resume_then_exact(tmp_path):
    ref = _run(tmp_path, "ref")
    assert _exact(ref), (ref.stdout + ref.stderr)[-3000:]
    want = _rounds(tmp_path / "ref")
    stop = tmp_path / "STOP"
    trig = tmp_path / "fil" / "round002_s1" / "CLOSED.json"
    logf = tmp_path / "fil.log"
    with open(logf, "w") as fh:
        pr = subprocess.Popen(_cmd(tmp_path, "fil", f"--stop-file={stop}"), cwd=ROOT, env=_env(tmp_path),
                              stdout=fh, stderr=subprocess.STDOUT, text=True)
        t0 = time.time()
        while not trig.exists() and pr.poll() is None and time.time() - t0 < 1500:
            time.sleep(0.02)
        stop.write_text("")
        pr.wait(timeout=1800)
    out = logf.read_text()
    assert pr.returncode == 0 and f"STOPPED at the stop file {stop} before " in out, out[-3000:]
    s = _stops(tmp_path, "fil")[-1]["stop"]
    assert s["last_closed"] in want and want.index(s["last_closed"]) >= 2 and s["next"] != want[-1] \
        and not (tmp_path / "fil" / "CERTIFIED.json").exists()
    before = sorted(str(p_) for p_ in (tmp_path / "fil").rglob("*"))
    p = _run(tmp_path, "fil", f"--stop-file={stop}", resume=True)
    assert p.returncode != 0 and "exists already" in (p.stdout + p.stderr)
    assert sorted(str(p_) for p_ in (tmp_path / "fil").rglob("*")) == before, "a refused resume changed the run"
    stop.unlink()
    p = _run(tmp_path, "fil", f"--stop-file={stop}", resume=True)
    assert _exact(p), (p.stdout + p.stderr)[-3000:]
    assert SHAS_RE.search(p.stdout).groups() == SHAS_RE.search(ref.stdout).groups()
    assert (tmp_path / "fil.tsv").read_bytes() == (tmp_path / "ref.tsv").read_bytes()
    assert _bindings(tmp_path / "fil") == _bindings(tmp_path / "ref")
