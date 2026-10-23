"""l13_memory FV (scientific_log/l13_memory/evidence/fv/PREREG_FV.md): `triangle_closure.py --recheck`.

A run that consumed a late injection (`owner_pipeline.py --late-inject`) carries free values that no
cusp-side check can test: the cusp equations fix only their sum. `--recheck=<the stopped closure's
json>` sets those values aside and re-derives them from the certified state's triangle equations.

Tested here:
  * `load_recheck` accepts the stopped closure of THIS run and refuses everything else -- another
    run, an unsolved or certified-run closure, another loop / engine / input, no free unknown, a
    missing or wrong spec, a digest the run does not hold valued, a value the run does not carry;
  * `--recheck` and `--free-from` exclude each other, before the run is read;
  * `judge_recheck` names exactly the recheck unknowns that differ;
  * the completed emit never carries a recheck or control row (so, with equal values, the files are
    byte-identical to a run without the flag);
  * slow, an L = 8 run end to end: every unknown's spec in the json hashes to its digest; a recheck of
    two nonzero graphs and one zero graph (in no nz.run) passes with the files unchanged; a value the
    run does not carry is refused; a run made to carry a wrong value is a RECHECK MISMATCH (exit 1)
    and writes neither file.
"""
import hashlib
import heapq
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from bootstrap_rules.datasets import load_loop

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import triangle_closure as tc                               # noqa: E402
from pipeline_prototype import pack_spec                    # noqa: E402

ENGINE = os.environ.get("BOOTSTRAP_RULES_ENGINE")


def _graphs(k, loop=6):
    """k nonzero graphs of the loop's dataset: [(hex digest, spec bytes, value)]."""
    data = load_loop(loop)
    out = []
    for fg, c in zip(data.fgraphs, data.coeffs):
        if c != 0:
            spec = pack_spec(fg.n, sorted(fg.adj.items()))
            out.append((tc._spec_digest(spec).hex(), spec, c))
            if len(out) == k:
                return out
    raise AssertionError("not enough nonzero graphs")


class _Reg:
    def __init__(self, vals):
        self.vals = vals

    def get(self, d):
        return ("registered", self.vals[d]) if d in self.vals else ("absent", None)


def _setup(tmp_path, **over):
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    gs = _graphs(2)
    r = {"solved": True, "run_kind": "STOPPED", "run": str(run), "free_from": str(run), "loop": 6,
         "engine": ENGINE, "input": {"sha256": "aa" * 32},
         "unknowns": {h: {"kind": "free", "value": str(v), "spec": s.hex()} for h, s, v in gs}}
    r["unknowns"]["ff" * 16] = {"kind": "dtless", "value": "25/8", "spec": "00"}
    r.update(over)
    p = tmp_path / "stopped.json"
    p.write_text(json.dumps(r))
    reg = _Reg({bytes.fromhex(h): v for h, _, v in gs})
    return p, run, gs, reg, r


def _load(p, run, reg, L=6, engine=None, sha="aa" * 32):
    return tc.load_recheck(str(p), str(run), L, ENGINE if engine is None else engine, {"sha256": sha}, reg)


def test_load_recheck_accepts_this_runs_stopped_closure(tmp_path):
    p, run, gs, reg, _ = _setup(tmp_path)
    out, dt, sha = _load(p, run, reg)
    assert {h: e["injected"] for h, e in out.items()} == {h: str(v) for h, _, v in gs}
    assert {h: e["spec"] for h, e in out.items()} == {h: s for h, s, _ in gs}
    assert dt == {"ff" * 16: "25/8"}
    assert sha == hashlib.sha256(p.read_bytes()).hexdigest()
    # the run directory given by another path to the same place is the same run
    (tmp_path / "alias").symlink_to(run)
    assert _load(p, tmp_path / "alias", reg)[0].keys() == out.keys()


def _mutate(r, gs, what):
    h0, h1 = gs[0][0], gs[1][0]
    U = r["unknowns"]
    if what == "spec-missing":
        del U[h0]["spec"]
    elif what == "spec-other-graph":
        U[h0]["spec"] = U[h1]["spec"]
    elif what == "spec-not-hex":
        U[h0]["spec"] = "zz"
    elif what == "spec-garbage":
        U[h0]["spec"] = "00"
    elif what == "value-garbage":
        U[h0]["value"] = "x/y"
    elif what == "no-free":
        for u in U.values():
            u["kind"] = "dtless"


@pytest.mark.parametrize("over, what, needle", [
    ({"solved": False}, None, "not a SOLVED closure of a STOPPED run"),
    ({"run_kind": "CORE_CERTIFIED"}, None, "not a SOLVED closure of a STOPPED run"),
    ({"run": "/elsewhere"}, None, "not --run="),
    ({"free_from": "/elsewhere"}, None, "not --run="),
    ({"free_from": None}, None, "not --run="),
    ({"loop": 7}, None, "L = 7"),
    ({"engine": "another"}, None, "engine 'another'"),
    ({"input": {"sha256": "bb" * 32}}, None, "input is not the run's"),
    ({}, "no-free", "no free unknown"),
    ({}, "spec-missing", "no spec in"),
    ({}, "spec-other-graph", "hashes to"),
    ({}, "spec-not-hex", "does not decode"),
    ({}, "spec-garbage", "does not decode"),
    ({}, "value-garbage", "value 'x/y'"),
])
def test_load_recheck_refuses(tmp_path, over, what, needle):
    p, run, gs, reg, r = _setup(tmp_path, **over)
    if what:
        _mutate(r, gs, what)
        p.write_text(json.dumps(r))
    with pytest.raises(tc.Refusal, match=needle.replace("(", r"\(")):
        _load(p, run, reg)


def test_load_recheck_refuses_what_the_run_does_not_carry(tmp_path):
    p, run, gs, reg, _ = _setup(tmp_path)
    d0 = bytes.fromhex(gs[0][0])
    with pytest.raises(tc.Refusal, match="not in the certified run"):
        _load(p, run, _Reg({k: v for k, v in reg.vals.items() if k != d0}))
    with pytest.raises(tc.Refusal, match="unvalued in the certified run"):
        _load(p, run, _Reg({**reg.vals, d0: None}))
    with pytest.raises(tc.Refusal, match="did not consume this closure's values"):
        _load(p, run, _Reg({**reg.vals, d0: reg.vals[d0] + 1}))
    with pytest.raises(tc.Refusal, match="not json"):
        p.write_text("{")
        _load(p, run, reg)


def test_recheck_and_free_from_are_exclusive(tmp_path):
    with pytest.raises(tc.Refusal, match="one or the other"):
        tc.main(["8", f"--run={tmp_path / 'none'}", f"--free-from={tmp_path / 'none'}", "--recheck=x.json"])
    with pytest.raises(SystemExit):
        tc.main(["8", f"--run={tmp_path / 'none'}", "--rechek=x.json"])


def test_judge_recheck():
    F = Fraction
    U = {"a": {"kind": "recheck", "truth": "-17/4"}, "b": {"kind": "recheck", "truth": "0"},
         "c": {"kind": "control", "truth": "1"}, "d": {"kind": "dtless", "truth": None}}
    sol = {"a": F(-17, 4), "b": F(0), "c": F(2), "d": F(3)}
    assert tc.judge_recheck(U, sol) == ({"a": "-17/4", "b": "0"}, {})
    sol.update(a=F(0), b=F(-17, 4))
    assert tc.judge_recheck(U, sol) == ({"a": "0", "b": "-17/4"}, {"a": ["-17/4", "0"], "b": ["0", "-17/4"]})


def test_the_completed_emit_never_carries_a_recheck_or_control_row(tmp_path):
    assert tc.DELIVERED == ("dtless", "free")
    h = lambda c: c * 32                                     # noqa: E731
    emit = tmp_path / "emit.tsv"
    emit.write_text(f"{h('1')}\tdet\t5\n{h('3')}\tdet\t-1\n{h('5')}\tinject\t-17/4\n{h('7')}\tdet\t2\n")
    cert = {"emit": str(emit), "emit_sha": hashlib.sha256(emit.read_bytes()).hexdigest()[:16]}
    U = {h("2"): {"kind": "dtless"}, h("3"): {"kind": "free"}, h("5"): {"kind": "recheck"},
         h("7"): {"kind": "control"}}
    sol = {h("2"): Fraction(25, 8), h("3"): Fraction(4), h("5"): Fraction(0), h("7"): Fraction(9)}
    rep = tc.write_completed_emit(cert, str(tmp_path / "out.tsv"), sol, U, lambda s: None)
    assert (tmp_path / "out.tsv").read_text() == (f"{h('1')}\tdet\t5\n{h('2')}\ttriangle\t25/8\n"
                                                  f"{h('3')}\ttriangle\t4\n{h('5')}\tinject\t-17/4\n"
                                                  f"{h('7')}\tdet\t2\n")
    assert (rep["replaced"], rep["inserted"]) == (1, 1)


# ------------------------------------------------------------------- slow: an L = 8 run end to end

slow = pytest.mark.slow
needs_data = pytest.mark.skipif(not (__import__("packed_input").PACKED_DIR / "loop_7.pkl0").exists(),
                                reason="needs PACKED_DIR/loop_7.pkl0 (l13_memory M-5: data/packed_loops_c1)")

PATCHED = """import sys
sys.path.insert(0, {scripts!r})
from fractions import Fraction
import triangle_closure as tc
PATCH = {{bytes.fromhex({h!r}): Fraction({v!r})}}
_v = tc.Registry.value
tc.Registry.value = lambda self, d: PATCH[d] if d in PATCH else _v(self, d)
try:
    sys.exit(tc.main(sys.argv[1:]))
except tc.Refusal as e:
    print(f"triangle_closure: REFUSED -- {{e}}", file=sys.stderr)
    sys.exit(2)
"""


@slow
@needs_data
def test_recheck_at_L8_end_to_end(tmp_path):
    (tmp_path / "artifacts").mkdir()
    env = dict(os.environ, BOOTSTRAP_RULES_ENGINE="nauty", BOOTSTRAP_RULES_PACKED_INPUT="1",
               PYTHONHASHSEED="0", BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
               BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"))
    run = tmp_path / "run"
    p = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8",
                        "--shards=3", "--shard-procs=1", "--procs=3", "--shard-launcher=local",
                        "--post-s-sweep", f"--shard-dir={run}", f"--emit={tmp_path / 'emit.tsv'}",
                        "--out-tag=fvt"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
    assert p.returncode == 0 and "P(L) EXACT" in p.stdout, (p.stdout + p.stderr)[-3000:]

    def closure(tag, *extra, script=None):
        cmd = [sys.executable, "-u", str(script or ROOT / "scripts" / "triangle_closure.py"), "8", f"--run={run}",
               "--procs=3", "--as-unknown=10", f"--out={tmp_path / (tag + '.json')}",
               f"--inject-out={tmp_path / (tag + '.tsv')}", f"--emit-out={tmp_path / (tag + '_emit.tsv')}", *extra]
        return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)

    a = closure("a")
    assert a.returncode == 0 and "RECHECK" not in a.stdout, (a.stdout + a.stderr)[-3000:]
    ra = json.loads((tmp_path / "a.json").read_text())
    assert "recheck" not in ra
    # every unknown's spec hashes to its digest (the engine is the run's: check in a nauty subprocess)
    specs = {h: u["spec"] for h, u in ra["unknowns"].items()}
    chk = subprocess.run([sys.executable, "-c", "import sys, json; sys.path.insert(0, 'scripts'); "
                          "import triangle_closure as tc; S = json.loads(sys.argv[1]); "
                          "print(sum(tc._spec_digest(bytes.fromhex(s)).hex() == h for h, s in S.items()))",
                          json.dumps(specs)], cwd=ROOT, env=env, capture_output=True, text=True)
    assert chk.stdout.strip() == str(len(specs)) and len(specs) == 11, chk.stdout + chk.stderr

    # the recheck input: two nonzero graphs (the LARGEST blake2b, disjoint from the controls) and one
    # zero graph of the dataset that the run registered -- in no nz.run, like 0fef2355 at L = 12
    pick = subprocess.run([sys.executable, "-c", """
import sys, json, heapq, hashlib
sys.path.insert(0, 'scripts')
import triangle_closure as tc, sharded as sh
from pipeline_prototype import pack_spec
from bootstrap_rules.datasets import load_loop
cert, slices = tc.final_slices(sys.argv[1]); reg = tc.Registry(slices)
nz = []
for sdir, mf in slices:
    raw, cnt = tc._role_bytes(sdir, mf, 'nz.run')
    nz += [(hashlib.blake2b(d, digest_size=8).digest(), d, bytes(s)) for d, s in sh.iter_run(raw, 'drivers', cnt, sdir)]
U = {d.hex(): {'kind': 'free', 'value': str(reg.value(d)), 'spec': s.hex()} for _, d, s in heapq.nlargest(2, nz)}
data = load_loop(8)
for fg, c in zip(data.fgraphs, data.coeffs):
    if c == 0:
        s = pack_spec(fg.n, sorted(fg.adj.items())); d = tc._spec_digest(s)
        if reg.get(d) == ('registered', 0):
            U[d.hex()] = {'kind': 'free', 'value': '0', 'spec': s.hex()}
            break
print(json.dumps(U))
""", str(run)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert pick.returncode == 0, pick.stderr[-2000:]
    U = json.loads(pick.stdout)
    assert len(U) == 3 and sorted(u["value"] for u in U.values()).count("0") >= 1
    assert not set(U) & set(ra["unknowns"])
    rj = json.loads((run / "run.json").read_text())
    stopped = {"solved": True, "run_kind": "STOPPED", "run": str(run), "free_from": str(run), "loop": 8,
               "engine": "nauty", "input": rj["input"], "unknowns": U}
    (tmp_path / "rc.json").write_text(json.dumps(stopped))

    b = closure("b", f"--recheck={tmp_path / 'rc.json'}")
    assert b.returncode == 0 and "RECHECK L=8: 3/3 injected free value(s) re-derived exactly -> PASS" in b.stdout, \
        (b.stdout + b.stderr)[-3000:]
    rb = json.loads((tmp_path / "b.json").read_text())
    assert rb["recheck"]["n"] == 3 and rb["recheck"]["mismatch"] == {}
    assert rb["recheck"]["values"] == {h: u["value"] for h, u in U.items()}
    assert rb["control"] == ra["control"] == {"n": 10, "mismatch": {}}
    for f in ("b.tsv", "b_emit.tsv"):
        assert (tmp_path / f).read_bytes() == (tmp_path / f.replace("b", "a", 1)).read_bytes(), f
    assert {h: u["value"] for h, u in rb["unknowns"].items() if u["kind"] != "recheck"} == \
        {h: u["value"] for h, u in ra["unknowns"].items()}

    # a value the run does not carry: refused before the scans
    h0 = sorted(h for h, u in U.items() if u["value"] != "0")[0]
    wrong = str(Fraction(U[h0]["value"]) + 1)
    U[h0]["value"] = wrong
    (tmp_path / "rc_mm.json").write_text(json.dumps(stopped))
    c = closure("c", f"--recheck={tmp_path / 'rc_mm.json'}")
    assert c.returncode == 2 and "did not consume this closure's values" in c.stderr, (c.stdout + c.stderr)[-3000:]

    # a run made to carry the wrong value (what a wrong late injection leaves): RECHECK MISMATCH
    (tmp_path / "patched.py").write_text(PATCHED.format(scripts=str(ROOT / "scripts"), h=h0, v=wrong))
    d = closure("d", f"--recheck={tmp_path / 'rc_mm.json'}", script=tmp_path / "patched.py")
    assert d.returncode == 1 and "RECHECK L=8: 2/3 injected free value(s) re-derived exactly -> MISMATCH" in d.stdout, \
        (d.stdout + d.stderr)[-3000:]
    rd = json.loads((tmp_path / "d.json").read_text())
    assert rd["recheck"]["mismatch"] == {h0: [wrong, rb["recheck"]["values"][h0]]}
    assert not (tmp_path / "d.tsv").exists() and not (tmp_path / "d_emit.tsv").exists()
