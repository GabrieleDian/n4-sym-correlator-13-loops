"""l13_memory MG (scientific_log/l13_memory/evidence/mg/PREREG_MG.md E4): the memory guard and
the job script's memory check, frozen with the pre-registration, before the code.

MG-1  scripts/memguard.py: reads the node's used memory (MemTotal - MemAvailable) every period;
      READY after its first read; on used > min(limit, MemTotal) -- or, after trip_after_s, on
      any reading -- writes the attempt's result marker (kind "refusal", reason "MEMORY GUARD:
      ...") O_EXCL and SIGKILLs the target and its descendants; does nothing when the marker
      already exists; its record on stdout at a trip or after "E".
MG-2  the coordinator: the per-node limits read at construction (SHARDED_NODE_MEM_MIB, else
      scontrol RealMemory ^ SLURM_MEM_PER_NODE under srun, else MemTotal locally), refused when
      unreadable and before the shard directory exists; the issuance's `mem_guard`; the one-shot
      trip hook; the per-host summary of a step; the refusal message.
MG-3  the task side: sharded.MemGuard refuses when its guard never becomes ready.
MG-4  the command line: --mem-guard and --mem-guard-trip refused when misused, before anything.
MG-5  jobs/maxwell/mem_need_guard.sh: q x per-task GiB against the smallest shard node's limit.
Slow: L = 8, N = 3 local -- an armed run, a tripped run (refused, nothing retried, no lock
      left), and its resume to the armed run's four shas.

Every guard and pipeline process runs in a subprocess; the fake allocations use a fake
scontrol on PATH, and no test launches a real srun step.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sharded as sh  # noqa: E402

GUARD = ROOT / "scripts" / "memguard.py"
NEED = ROOT / "jobs" / "maxwell" / "mem_need_guard.sh"
needs_guard = pytest.mark.skipif(not NEED.exists(), reason="the Maxwell-only mem_need_guard.sh is not shipped")
GiB = 1 << 30
MiB = 1 << 20


def _meminfo(path, total_kb, avail_kb):
    Path(path).write_text(f"MemTotal:       {total_kb} kB\nMemFree:        {avail_kb // 2} kB\n"
                          f"MemAvailable:   {avail_kb} kB\nBuffers:        0 kB\n")


def _target(tmp_path, children=0):
    """A process (and `children` sleeping children of it) the guard may kill."""
    code = ("import subprocess, sys, time\n"
            f"ps = [subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']) for _ in range({children})]\n"
            "print(' '.join(str(p.pid) for p in ps), flush=True)\n"
            "time.sleep(600)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    kids = [int(x) for x in p.stdout.readline().split()]
    return p, kids


def _alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().split()[2] != "Z"
    except OSError:
        return False


def _guard(target_pid, limit, step_dir, shard=0, attempt=0, trip_after=None, meminfo=None, period=0.05):
    env = dict(os.environ)
    if meminfo is not None:
        env["MEMGUARD_MEMINFO"] = str(meminfo)
    args = [sys.executable, "-I", "-S", str(GUARD), str(target_pid), str(limit), str(period),
            str(step_dir), str(shard), str(attempt)] + ([str(trip_after)] if trip_after is not None else [])
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)


def _kill(p, kids=()):
    for pid in [p.pid, *kids]:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    p.wait()


# ------------------------------------------------------------------ MG-1: the guard process

def test_guard_ready_and_record_without_a_trip(tmp_path):
    mi = tmp_path / "meminfo"
    _meminfo(mi, 100 * 1024 * 1024, 90 * 1024 * 1024)          # 100 GiB total, 10 GiB used
    t, kids = _target(tmp_path)
    g = _guard(t.pid, 50 * GiB, tmp_path, meminfo=mi)
    try:
        line = g.stdout.readline()
        assert line.startswith("READY "), line
        time.sleep(0.3)
        out, _ = g.communicate("E\n", timeout=30)
        rec = json.loads(out.strip().splitlines()[-1])
        assert rec["mechanism"] == "memguard" and rec["version"] == 1
        assert rec["tripped"] is False and rec["failures"] == 0 and rec["samples"] >= 1
        assert rec["memtotal_bytes"] == 100 * GiB and rec["limit_bytes"] == 50 * GiB
        assert rec["effective_bytes"] == 50 * GiB
        assert rec["max_used_bytes"] == 10 * GiB and rec["used_start_bytes"] == 10 * GiB
        assert _alive(t.pid)
        assert not list(tmp_path.glob("result_*"))
    finally:
        _kill(t, kids)


def test_guard_trips_writes_the_refusal_and_kills_the_target_and_its_descendants(tmp_path):
    mi = tmp_path / "meminfo"
    _meminfo(mi, 100 * 1024 * 1024, 10 * 1024 * 1024)          # 90 GiB used
    t, kids = _target(tmp_path, children=2)
    g = _guard(t.pid, 80 * GiB, tmp_path, shard=3, attempt=1, meminfo=mi)
    try:
        out, _ = g.communicate(timeout=60)
        rec = json.loads(out.strip().splitlines()[-1])
        assert rec["tripped"] is True and rec["killed"] == 3, rec
        t.wait(timeout=30)
        time.sleep(0.2)
        assert not _alive(t.pid) and not any(_alive(k) for k in kids)
        m = json.loads((tmp_path / "result_shard3.a1.json").read_text())
        assert m["kind"] == "refusal" and m["rc"] == 3
        assert m["reason"].startswith("MEMORY GUARD:"), m["reason"]
        assert m["mem_guard"]["tripped"] is True and m["mem_guard"]["max_used_bytes"] == 90 * GiB
    finally:
        _kill(t, kids)


def test_guard_never_kills_when_the_result_marker_exists(tmp_path):
    mi = tmp_path / "meminfo"
    _meminfo(mi, 100 * 1024 * 1024, 10 * 1024 * 1024)
    (tmp_path / "result_shard0.a0.json").write_text('{"kind": "done"}')
    t, kids = _target(tmp_path)
    g = _guard(t.pid, 80 * GiB, tmp_path, meminfo=mi)
    try:
        out, _ = g.communicate(timeout=60)
        rec = json.loads(out.strip().splitlines()[-1])
        assert rec["killed"] == 0, rec
        assert _alive(t.pid)
        assert json.loads((tmp_path / "result_shard0.a0.json").read_text()) == {"kind": "done"}
    finally:
        _kill(t, kids)


def test_guard_trip_after_seconds(tmp_path):
    mi = tmp_path / "meminfo"
    _meminfo(mi, 100 * 1024 * 1024, 90 * 1024 * 1024)
    t, kids = _target(tmp_path)
    t0 = time.monotonic()
    g = _guard(t.pid, 50 * GiB, tmp_path, trip_after=0.6, meminfo=mi)
    try:
        assert g.stdout.readline().startswith("READY ")
        out, _ = g.communicate(timeout=60)
        rec = json.loads(out.strip().splitlines()[-1])
        assert rec["tripped"] is True and rec["trip_after_s"] == 0.6
        assert time.monotonic() - t0 >= 0.6
        assert json.loads((tmp_path / "result_shard0.a0.json").read_text())["reason"].startswith("MEMORY GUARD:")
    finally:
        _kill(t, kids)


def test_guard_that_cannot_read_is_never_ready(tmp_path):
    t, kids = _target(tmp_path)
    g = _guard(t.pid, 50 * GiB, tmp_path, meminfo=tmp_path / "absent")
    try:
        out, _ = g.communicate(timeout=60)
        assert g.returncode == 2 and out.startswith("NOT READY "), out
        assert _alive(t.pid)
    finally:
        _kill(t, kids)


def test_memguard_wrapper_refuses_when_not_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMGUARD_MEMINFO", str(tmp_path / "absent"))
    with pytest.raises(sh.ShardRefusal, match="MEMORY GUARD"):
        sh.MemGuard(50 * GiB, 0.05, str(tmp_path), 0, 0, ready_timeout=20)


def test_memguard_wrapper_record(tmp_path, monkeypatch):
    mi = tmp_path / "meminfo"
    _meminfo(mi, 100 * 1024 * 1024, 90 * 1024 * 1024)
    monkeypatch.setenv("MEMGUARD_MEMINFO", str(mi))
    g = sh.MemGuard(50 * GiB, 0.05, str(tmp_path), 0, 0)
    time.sleep(0.2)
    rec = g.close()
    assert rec["mechanism"] == "memguard" and rec["tripped"] is False and rec["failures"] == 0
    assert rec["samples"] >= 1 and rec["max_used_bytes"] == 10 * GiB
    assert g.close() == rec                       # idempotent


# ------------------------------------------------------------------ MG-2: the coordinator

def _kw(tmp_path, name="sd"):
    return dict(shard_dir=tmp_path / name, n=4, procs=2, loop=7,
                engine=os.environ.get("BOOTSTRAP_RULES_ENGINE", "pure"),
                flags={"rulec": True, "rulec_member": False, "memprof": False},
                input_info={"name": "x", "sha256": "0" * 64, "bytes": 0},
                take_lock=lambda *a, **k: ("lock", None, None, None),
                release_lock=lambda *a, **k: None)


def _memtotal():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemTotal:"):
            return int(ln.split()[1]) * 1024
    raise AssertionError("no MemTotal")


def test_unarmed_issuance_has_no_mem_guard_and_armed_has_it(tmp_path, monkeypatch):
    monkeypatch.delenv("SHARDED_NODE_MEM_MIB", raising=False)
    ex = sh.ShardExecutor(**_kw(tmp_path), mem_guard=False)
    try:
        assert "mem_guard" not in ex._issuance(1, 0, "r0.K", "0" * 64)
    finally:
        ex.close()
    ex = sh.ShardExecutor(**_kw(tmp_path, "sd_armed"), mem_guard=True)
    try:
        assert "mem_guard" in ex._issuance(1, 0, "r0.K", "0" * 64)
    finally:
        ex.close()


def test_armed_local_limit_is_this_hosts_memtotal(tmp_path, monkeypatch):
    monkeypatch.delenv("SHARDED_NODE_MEM_MIB", raising=False)
    ex = sh.ShardExecutor(**_kw(tmp_path), mem_guard=True)
    try:
        assert ex.mem_limits == {0: _memtotal()}
        mg = ex._issuance(1, 0, "r0.K", "0" * 64)["mem_guard"]
        assert mg["limit_bytes"] == _memtotal() and mg["period_s"] == 0.2 and mg["source"]
        assert "trip_after_s" not in mg
    finally:
        ex.close()


def test_the_override_and_its_refusals(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARDED_NODE_MEM_MIB", "2048")
    ex = sh.ShardExecutor(**_kw(tmp_path), mem_guard=True)
    try:
        assert ex.mem_limits == {0: 2048 * MiB}
    finally:
        ex.close()
    for bad in ("abc", "0", "-5", ""):
        monkeypatch.setenv("SHARDED_NODE_MEM_MIB", bad)
        with pytest.raises(sh.ShardRefusal, match="SHARDED_NODE_MEM_MIB"):
            sh.ShardExecutor(**_kw(tmp_path, f"bad{len(bad)}{bad[:1]}"), mem_guard=True)
        assert not (tmp_path / f"bad{len(bad)}{bad[:1]}").exists()


def test_the_trip_hook_fires_once_on_its_shard_and_step(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARDED_NODE_MEM_MIB", "4096")
    ex = sh.ShardExecutor(**_kw(tmp_path), mem_guard=True, mem_guard_trip=("det.B", 1, 3.0))
    try:
        assert "trip_after_s" not in ex._issuance(0, 0, "det.B", "0" * 64)["mem_guard"]
        assert "trip_after_s" not in ex._issuance(1, 0, "s1.B", "0" * 64)["mem_guard"]
        assert ex._issuance(1, 0, "det.B", "0" * 64)["mem_guard"]["trip_after_s"] == 3.0
        assert "trip_after_s" not in ex._issuance(1, 1, "det.B", "0" * 64)["mem_guard"]
    finally:
        ex.close()


def _fake_scontrol(tmp_path, realmem):
    """`scontrol show hostnames` -> h0 h1 h2; `scontrol show node -o hK` -> RealMemory from
    `realmem` (a {host: MiB} map; a missing host prints no RealMemory field)."""
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    lines = ["#!/bin/sh", 'if [ "$2" = hostnames ]; then printf "h0\\nh1\\nh2\\n"; exit 0; fi',
             'if [ "$2" = node ]; then case "$4" in']
    for h, m in realmem.items():
        lines.append(f"  {h}) echo \"NodeName={h} CPUTot=96 RealMemory={m} ThreadsPerCore=2\";;")
    lines += ['  *) echo "NodeName=$4 CPUTot=96 ThreadsPerCore=2";;', "esac; exit 0; fi", "exit 1"]
    (b / "scontrol").write_text("\n".join(lines) + "\n")
    (b / "scontrol").chmod(0o755)
    return str(b)


def _srun_env(monkeypatch, tmp_path, realmem, mem_per_node=None):
    monkeypatch.delenv("SHARDED_NODE_MEM_MIB", raising=False)
    monkeypatch.setenv("PATH", f"{_fake_scontrol(tmp_path, realmem)}:{os.environ['PATH']}")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "3")
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "96(x3)")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "h[0-2]")
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    if mem_per_node is None:
        monkeypatch.delenv("SLURM_MEM_PER_NODE", raising=False)
    else:
        monkeypatch.setenv("SLURM_MEM_PER_NODE", str(mem_per_node))


def test_srun_limits_are_each_shard_nodes_realmemory(tmp_path, monkeypatch):
    _srun_env(monkeypatch, tmp_path, {"h0": 1000, "h1": 462000, "h2": 718000})
    ex = sh.ShardExecutor(**_kw(tmp_path), launcher="srun", srun_nodes=2, srun_cpus=8, mem_guard=True)
    try:
        assert ex.mem_limits == {1: 462000 * MiB, 2: 718000 * MiB}
        # shard i runs on node 1 + (i mod 2)
        assert ex._issuance(0, 0, "r0.K", "0" * 64)["mem_guard"]["limit_bytes"] == 462000 * MiB
        assert ex._issuance(1, 0, "r0.K", "0" * 64)["mem_guard"]["limit_bytes"] == 718000 * MiB
    finally:
        ex.close()


def test_srun_limit_takes_the_smaller_of_realmemory_and_mem_per_node(tmp_path, monkeypatch):
    _srun_env(monkeypatch, tmp_path, {"h0": 1000, "h1": 462000, "h2": 718000}, mem_per_node=500000)
    ex = sh.ShardExecutor(**_kw(tmp_path), launcher="srun", srun_nodes=2, srun_cpus=8, mem_guard=True)
    try:
        assert ex.mem_limits == {1: 462000 * MiB, 2: 500000 * MiB}
    finally:
        ex.close()


def test_srun_unreadable_limit_is_refused_before_the_directory(tmp_path, monkeypatch):
    _srun_env(monkeypatch, tmp_path, {"h0": 1000, "h1": 462000})           # h2 has no RealMemory
    with pytest.raises(sh.ShardRefusal, match="RealMemory"):
        sh.ShardExecutor(**_kw(tmp_path), launcher="srun", srun_nodes=2, srun_cpus=8, mem_guard=True)
    assert not (tmp_path / "sd").exists()


def test_srun_unarmed_reads_no_memory(tmp_path, monkeypatch):
    _srun_env(monkeypatch, tmp_path, {})                                     # no RealMemory anywhere
    ex = sh.ShardExecutor(**_kw(tmp_path), launcher="srun", srun_nodes=2, srun_cpus=8, mem_guard=False)
    try:
        assert "mem_guard" not in ex._issuance(0, 0, "r0.K", "0" * 64)
    finally:
        ex.close()
    with pytest.raises(sh.ShardRefusal, match="RealMemory"):                 # the same allocation, armed
        sh.ShardExecutor(**_kw(tmp_path, "sd2"), launcher="srun", srun_nodes=2, srun_cpus=8, mem_guard=True)


def test_the_per_host_summary():
    def meta(host, peak, eff, total, samples):
        return {"host": host, "mem_guard": {"mechanism": "memguard", "max_used_bytes": peak,
                                            "effective_bytes": eff, "memtotal_bytes": total,
                                            "samples": samples, "failures": 0, "tripped": False}}
    s = sh.mem_guard_summary([meta("a", 5, 100, 120, 3), meta("a", 7, 100, 120, 4), meta("b", 2, 90, 95, 1)])
    assert s == {"a": {"peak_used_bytes": 7, "effective_bytes": 100, "memtotal_bytes": 120, "tasks": 2, "samples": 7},
                 "b": {"peak_used_bytes": 2, "effective_bytes": 90, "memtotal_bytes": 95, "tasks": 1, "samples": 1}}
    assert sh.mem_guard_summary([{"host": "a"}, {"host": "b"}]) is None


def test_the_refusal_names_every_trip_and_the_resume():
    trips = [{"shard": 0, "attempt": 0, "result": {"host": "max-wn097", "reason": "MEMORY GUARD: used 452 GiB",
                                                   "mem_guard": {"max_used_bytes": 452 * GiB, "effective_bytes": 451 * GiB}}},
             {"shard": 5, "attempt": 0, "result": {"host": "max-wn097", "reason": "MEMORY GUARD: used 452 GiB",
                                                   "mem_guard": {"max_used_bytes": 452 * GiB, "effective_bytes": 451 * GiB}}}]
    msg = sh.mem_guard_refusal("det.B", trips)
    assert msg.startswith("MEMORY GUARD:") and "det.B" in msg and "--resume" in msg
    assert "shard 0" in msg and "shard 5" in msg and "max-wn097" in msg


# ------------------------------------------------------------------ MG-4: the command line

def _cli_env(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BOOTSTRAP_RULES_", "PIPELINE_", "SLURM_"))}
    env.pop("PYTHONOPTIMIZE", None)
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    return dict(env, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0",
                BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
                BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"))


def _cli(tmp_path, *extra):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
           "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep", "--budget=0",
           "--presat", "--presat-audit", f"--shard-dir={tmp_path / 'x'}", f"--emit={tmp_path / 'x.tsv'}",
           "--out-tag=x", *extra]
    p = subprocess.run(cmd, cwd=ROOT, env=_cli_env(tmp_path), capture_output=True, text=True, timeout=600)
    return p, p.stdout + p.stderr


def test_mem_guard_takes_no_value(tmp_path):
    p, out = _cli(tmp_path, "--mem-guard=yes")
    assert p.returncode != 0 and "unknown argument" not in out and "--mem-guard" in out, out[-3000:]
    assert not (tmp_path / "x").exists()


def test_mem_guard_trip_needs_mem_guard(tmp_path):
    p, out = _cli(tmp_path, "--mem-guard-trip=r0.K:1")
    assert p.returncode != 0 and "unknown argument" not in out, out[-3000:]
    assert "--mem-guard-trip" in out and "--mem-guard" in out
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("bad", ["r0.K", "r0.K:x", "r0.K:3", "r0.K:1@-1", "r0.K:1@x", "K:1", "r0.K:-1"])
def test_mem_guard_trip_malformed(tmp_path, bad):
    p, out = _cli(tmp_path, "--mem-guard", f"--mem-guard-trip={bad}")
    assert p.returncode != 0 and "unknown argument" not in out, out[-3000:]
    assert "--mem-guard-trip" in out, out[-3000:]
    assert not (tmp_path / "x").exists()


# ------------------------------------------------------------------ MG-5: the job script's check

def _need(tmp_path, args, realmem, nodelist="h[0-2]", mem_per_node=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    env["PATH"] = f"{_fake_scontrol(tmp_path, realmem)}:{env['PATH']}"
    if nodelist is not None:
        env["SLURM_JOB_NODELIST"] = nodelist
    if mem_per_node is not None:
        env["SLURM_MEM_PER_NODE"] = str(mem_per_node)
    p = subprocess.run(["bash", "-c", f"source {NEED}; mem_need_guard {args}"], env=env,
                       capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout + p.stderr


@needs_guard
def test_mem_need_guard_admits_and_refuses(tmp_path):
    rm = {"h0": 1000, "h1": 462000, "h2": 718000}            # the coordinator's node is not a shard node
    rc, out = _need(tmp_path, "4 4 2", rm)
    assert rc == 0 and "memory:" in out and "451" in out, out    # 462000 MiB = 451 GiB, the smaller shard node
    rc, out = _need(tmp_path, "200 4 2", rm)
    assert rc == 5 and "memory:" in out, out
    rc, out = _need(tmp_path, "112.5 4 2", rm)                    # 450 <= 451
    assert rc == 0, out
    rc, out = _need(tmp_path, "113 4 2", rm)                      # 452 > 451
    assert rc == 5, out


@needs_guard
def test_mem_need_guard_takes_the_smaller_of_realmemory_and_mem_per_node(tmp_path):
    rc, out = _need(tmp_path, "4 4 2", {"h0": 1000, "h1": 462000, "h2": 718000}, mem_per_node=10240)
    assert rc == 5, out                                           # 16 GiB > 10 GiB


@needs_guard
def test_mem_need_guard_unreadable_or_malformed(tmp_path):
    rm = {"h0": 1000, "h1": 462000, "h2": 718000}
    assert _need(tmp_path, "4 4 2", {"h0": 1000, "h1": 462000})[0] == 4      # h2 has no RealMemory
    assert _need(tmp_path, "abc 4 2", rm)[0] == 4
    assert _need(tmp_path, "4 x 2", rm)[0] == 4
    assert _need(tmp_path, "4 4", rm)[0] == 4
    assert _need(tmp_path, "4 4 3", rm)[0] == 4                   # K = 3 needs 4 nodes, the list has 3
    assert _need(tmp_path, "4 4 2", rm, nodelist=None)[0] == 4


# ------------------------------------------------------------------ slow: L = 8, trip and resume

def _run(tmp_path, d, *extra, resume=False):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
           "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep", "--budget=0",
           "--presat", "--presat-audit", f"--shard-dir={tmp_path / d}", f"--emit={tmp_path / (d + '.tsv')}",
           f"--out-tag={d}", *extra] + (["--resume"] if resume else [])
    p = subprocess.run(cmd, cwd=ROOT, env=_cli_env(tmp_path), capture_output=True, text=True, timeout=1800)
    return p, p.stdout + p.stderr


def _shas(tmp_path, d):
    return json.loads((tmp_path / "artifacts" / f"owner_L8_{d}.json").read_text())["certified"]["shas"]


@pytest.mark.slow
@pytest.mark.skipif(not (ROOT / "data" / "packed_loops_c1" / "loop_7.pkl0").exists(), reason="needs the loop-7 input")
def test_L8_trip_refusal_and_resume(tmp_path):
    p, out = _run(tmp_path, "arm", "--mem-guard")
    assert p.returncode == 0 and "P(L) owner-resident: EXACT" in out, out[-3000:]
    ref = _shas(tmp_path, "arm")
    p, out = _run(tmp_path, "trip", "--mem-guard", "--mem-guard-trip=r0.B0V:1")
    assert p.returncode != 0 and "MEMORY GUARD" in out, out[-3000:]
    run = tmp_path / "trip"
    (step,) = list(run.glob("round*_r0/B0V"))
    m = json.loads((step / "result_shard1.a0.json").read_text())
    assert m["kind"] == "refusal" and m["reason"].startswith("MEMORY GUARD:")
    assert not (step / "shard1.a0" / "manifest.json").exists()
    assert not list(step.glob("issued_shard*.a1.json"))                      # nothing retried
    assert not list(step.parent.glob("CLOSED.json"))
    assert not list(run.rglob("*.lock"))
    p, out = _run(tmp_path, "trip", "--mem-guard", resume=True)
    assert p.returncode == 0 and "P(L) owner-resident: EXACT" in out, out[-3000:]
    assert _shas(tmp_path, "trip") == ref
    art = json.loads((tmp_path / "artifacts" / "owner_L8_trip.json").read_text())
    assert art["adopted"], art["adopted"]
    mj = json.loads((step / "merge.json").read_text())
    assert mj["accepted"]["1"]["attempt"] == 1
    assert [a["class"] for a in mj["attempts"]["1"]] == ["refused", "done"]
    assert mj["mem_guard"]
