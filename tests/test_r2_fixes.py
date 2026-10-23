"""l13_memory R2-fix (scientific_log/l13_memory/evidence/r2fix/PREREG_R2FIX.md E4):
review round 2's fixes, frozen with the pre-registration, before the code.

F1  --shard-threads-per-core reaches the wave guard as an int (it arrived as the
    string "1", so `srun_tpc == 1` was False and the guard undercounted 2x).
F2  the record's automorphism counts and rhs length refuse with ValueError, and
    every task logs the largest raw aut and rhs length beside n.
F3  the ledger's reclaim replay keeps every live K slice (it counted only the
    last two, so it dropped det11's slice across the striped audits).
F4  scripts/spec_codec.py is part of the tasks' source fingerprint.
F5  the AV / R0K stripe filters call the tested `stripe_of`.
F6  a sidecar that cannot be spawned voids the memory record, never the task.
F7  --stop-after=r0 with --r0-stripes > 1 is refused (a striped run cannot resume).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sharded as sh                                                      # noqa: E402


# ------------------------------------------------------------------ F1

def test_threads_per_core_is_normalized_to_an_int():
    assert sh.normalize_tpc(None) is None
    assert sh.normalize_tpc("1") == 1 and sh.normalize_tpc(1) == 1 and sh.normalize_tpc("2") == 2
    for bad in ("x", "0", 0, "-1", "1.5", ""):
        with pytest.raises(sh.ShardRefusal):
            sh.normalize_tpc(bad)


def _env(tmp_path, **extra):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BOOTSTRAP_RULES_", "PIPELINE_", "SLURM_"))}
    env.pop("PYTHONOPTIMIZE", None)
    return dict(env, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0",
                BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
                BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"), **extra)


def _fake_slurm(tmp_path):
    """A fake allocation of two 96-CPU nodes with 2 threads per core, and FAKE srun /
    scontrol that fail at once: a layout the guard wrongly accepts can never launch a
    real step from a test."""
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    for name in ("srun", "scontrol"):
        p = b / name
        p.write_text("#!/bin/sh\necho fake-$0 >&2\nexit 1\n")
        p.chmod(0o755)
    return {"PATH": f"{b}:{os.environ['PATH']}", "SLURM_JOB_NUM_NODES": "2",
            "SLURM_JOB_CPUS_PER_NODE": "96(x2)", "SLURM_JOB_NODELIST": "fake[1-2]",
            "SLURM_JOB_ID": "1", "SHARDED_THREADS_PER_CORE": "2"}


def _srun_cli(tmp_path, shards):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", f"--shards={shards}",
           "--shard-procs=8", "--procs=8", "--shard-launcher=srun", "--shard-nodes=1", "--shard-cpus=8",
           "--shard-threads-per-core=1", "--post-s-sweep", "--presat", "--budget=0",
           f"--shard-dir={tmp_path / 'x'}", f"--emit={tmp_path / 'x.tsv'}", "--out-tag=x"]
    return subprocess.run(cmd, cwd=ROOT, env=_env(tmp_path, **_fake_slurm(tmp_path)),
                          capture_output=True, text=True, timeout=600)


def test_the_cli_refuses_an_oversubscribed_srun_layout(tmp_path):
    """8 shards x 8 CPUs x 2 threads per core = 128 > 96: the guard must refuse."""
    p = _srun_cli(tmp_path, 8)
    out = p.stdout + p.stderr
    assert p.returncode != 0 and "steps would run in waves" in out, out[-3000:]


def test_the_cli_passes_the_guard_with_a_layout_that_fits(tmp_path):
    """6 x 8 x 2 = 96: the guard passes (the run then fails on the fake srun)."""
    p = _srun_cli(tmp_path, 6)
    assert "steps would run in waves" not in (p.stdout + p.stderr)


# ------------------------------------------------------------------ F2

@pytest.mark.parametrize("auts,rhs", [((65536,), "1"), ((-1,), "1"), ((1,), "7" * 65536)],
                         ids=["aut_65536", "aut_negative", "rhs_65536_bytes"])
def test_the_record_refuses_with_valueerror(auts, rhs):
    with pytest.raises(ValueError):
        sh.encode_record(b"\x01" * 16, bytes(16 * len(auts)), auts, rhs)


def test_every_task_logs_its_largest_aut_and_rhs():
    sh._REC_AUT_MAX[0] = 0
    sh._REC_RHS_MAX[0] = 0
    sh.encode_record(b"\x01" * 16, bytes(32), (3, 48), "-17/4")
    sh.encode_record(b"\x02" * 16, bytes(16), (65535,), "1/2")
    assert sh._REC_AUT_MAX[0] == 65535 and sh._REC_RHS_MAX[0] == len("-17/4")


# ------------------------------------------------------------------ F3

def test_the_replay_keeps_the_live_k_slice_across_k_less_closes():
    import owner_bytes_ledger as LB
    # K bytes per close, the striped tail's shape: det, det, det, p1, audit x4
    k = [5, 7, 3, 0, 0, 0, 0, 0]
    rows = LB.replay_k(k)
    before = [r["k_before"] for r in rows]
    after = [r["k_after"] for r in rows]
    # close i reclaims slice i-2 only when i-1 or i published K (owner_reclaim.compute_targets)
    assert before == [5, 12, 15, 10, 3, 3, 3, 3]
    assert after == [5, 12, 10, 3, 3, 3, 3, 3]
    assert [r["k_reclaimed"] for r in rows] == [0, 0, 5, 7, 0, 0, 0, 0]
    # a chain with K at every close is the old rule exactly
    rows = LB.replay_k([2, 2, 2, 2])
    assert [r["k_after"] for r in rows] == [2, 4, 4, 4]


# ------------------------------------------------------------------ F4, F5

def test_spec_codec_is_in_the_source_fingerprint():
    assert "scripts/spec_codec.py" in sh.SOURCE_FILES


def test_the_stripe_filters_call_stripe_of():
    src = (ROOT / "scripts" / "sharded.py").read_text()
    assert "* s_m // 256" not in src and src.count("stripe_of(") >= 3     # the def and the two filters


# ------------------------------------------------------------------ F6

def test_a_sidecar_that_cannot_spawn_voids_only_the_record(monkeypatch):
    import subprocess as sp

    def boom(*a, **k):
        raise OSError("no fork")
    monkeypatch.setattr(sp, "Popen", boom)
    mw = sh.MemSidecar(period_s=0.5)
    mw.mark("task")
    rec = mw.close()
    assert rec["failures"] == {"status": -1, "smaps": -1} and "error" in rec


# ------------------------------------------------------------------ F7

def test_stop_after_with_stripes_is_refused(tmp_path):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
           "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep", "--presat",
           "--budget=0", "--r0-stripes=4", "--stop-after=r0",
           f"--shard-dir={tmp_path / 'x'}", f"--emit={tmp_path / 'x.tsv'}", "--out-tag=x"]
    p = subprocess.run(cmd, cwd=ROOT, env=_env(tmp_path), capture_output=True, text=True, timeout=900)
    out = p.stdout + p.stderr
    assert p.returncode != 0 and "--stop-after" in out and "stripes" in out, out[-3000:]
