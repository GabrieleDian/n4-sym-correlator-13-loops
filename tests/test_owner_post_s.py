"""pipeline_completion C-2 -- Phase P in the owner-resident mode
(`scientific_log/pipeline_completion/C2_DESIGN.md`).

Fast: the pieces the stage is made of -- which tags are sweeps (the resume
fold of `dispatched`), the discovery code of a `p<r>` round, the 1-in-K
sampler against the prototype's `sorted(nz)[::k]`, and the command line's
refusals. Slow: the forced fixture at L = 7 (`--sweep-sample=1000
--post-s-sweep`) reproducing the SINGLE-NODE prototype's four shas, and its
control FAILING without the flag (8 missing nonzero graphs, as
`post_s_closure` recorded)."""
import hashlib
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import owner_resident as OR  # noqa: E402
import sharded as sh  # noqa: E402


def test_which_tags_are_sweeps():
    import owner_pipeline as op
    for t in ("s1", "s12", "p1", "p30"):
        assert op._is_sweep_tag(t), t
    for t in ("r0", "det", "inj", "elim", "X", "p", "s", "px", "sp1", "p1x", ""):
        assert not op._is_sweep_tag(t), t


def test_a_phase_p_round_registers_under_post_s():
    assert OR.disc_of("p1") == OR.disc_of("p7") == OR.DISC["post_s"]
    assert OR.disc_of("s3") == 3 and OR.disc_of("det") == OR.DISC["det"]
    with pytest.raises(ValueError):
        OR.disc_of("p")
    with pytest.raises(ValueError):
        OR.disc_of("px")


@pytest.mark.parametrize("n_owners", [1, 3, 4, 7])
@pytest.mark.parametrize("k", [1, 2, 3, 7, 1000])
def test_the_sample_is_the_prototypes_sorted_slice(n_owners, k):
    """`--sweep-sample=k` on owner-partitioned driver runs keeps exactly the
    digests `sorted(nz)[::k]` keeps: the owners' parts are a range partition
    in digest order, so a global index can be carried across them."""
    import owner_pipeline as op
    ds = sorted({hashlib.blake2b(f"s{i}".encode(), digest_size=16).digest() for i in range(2500)})
    drivers = {}
    for o in range(n_owners):
        mine = [d for d in ds if sh.owner(d, n_owners) == o]
        drivers[o] = (b"".join(sh.encode_driver(d, b"spec" + d[:2]) for d in mine), len(mine))
    fake = types.SimpleNamespace(N=n_owners)
    out, total = op.OwnerRun._sample(fake, drivers, k)
    got = [dg for o in range(n_owners) for dg, _sp in sh.iter_run(out[o][0], "drivers")]
    assert got == ds[::k] and total == len(ds[::k])
    # the specs travel with their digests
    for o in range(n_owners):
        for dg, sp in sh.iter_run(out[o][0], "drivers"):
            assert sp == b"spec" + dg[:2]


@pytest.mark.parametrize("bad", ["--sweep-sample=0", "--sweep-sample=-3", "--sweep-sample=abc",
                                 "--post-s-sweep=yes", "--diag-unswept=no"])
def test_the_command_line_refuses_a_malformed_c2_option(bad, tmp_path):
    import owner_pipeline as op
    with pytest.raises(SystemExit) as e:
        op.main(["7", "--shards=2", f"--shard-dir={tmp_path / 'x'}", bad])
    assert "refuse" in str(e.value)


# ---------------------------------------------------------------- slow

slow = pytest.mark.slow
needs_data = pytest.mark.skipif(not (__import__("packed_input").PACKED_DIR / "loop_6.pkl0").exists(),
                                reason="needs PACKED_DIR/loop_6.pkl0 (l13_memory M-5: data/packed_loops_c1)")


def _env(tmp_path):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    # nauty: the packed inputs were built under it and refuse another engine
    return dict(os.environ, BOOTSTRAP_RULES_ENGINE="nauty",
                BOOTSTRAP_RULES_PACKED_INPUT="1", PYTHONHASHSEED="0",
                BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
                BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"))


@slow
@needs_data
def test_the_forced_l7_fixture_reproduces_the_single_node_shas_and_its_control_fails(tmp_path):
    env = _env(tmp_path)
    sn = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / "pipeline_prototype.py"), "7",
                         "--procs=4", "--sweep-sample=1000", "--post-s-sweep", "--out-tag=c2t_sn"],
                        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert "P(L) EXACT" in sn.stdout, sn.stdout[-2000:]
    s = re.search(r"^SHAS: system (\w+) content (\w+) status (\w+) values (\w+)$", sn.stdout, re.M).groups()
    base = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "7", "--shards=3",
            "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--sweep-sample=1000"]
    on = subprocess.run(base + [f"--shard-dir={tmp_path / 'on'}", "--post-s-sweep", "--diag-unswept",
                                f"--emit={tmp_path / 'on.tsv'}", "--expect-shas=" + ",".join(s),
                                "--out-tag=c2t_on"],
                        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert on.returncode == 0 and "P(L) EXACT" in on.stdout, (on.stdout + on.stderr)[-3000:]
    assert "diag-unswept @after_post_s: 0 of" in on.stdout
    assert re.search(r"post-S round 1: \d+ triples", on.stdout)
    off = subprocess.run(base + [f"--shard-dir={tmp_path / 'off'}", f"--emit={tmp_path / 'off.tsv'}",
                                 "--out-tag=c2t_off"],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert off.returncode != 0 and "COVERAGE FAIL" in off.stdout and "missing non-DT-less 8" in off.stdout, \
        (off.stdout + off.stderr)[-3000:]
