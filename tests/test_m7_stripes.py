"""l13_memory M-7 (PREREG_M7.md E4): key-striped round 0 and audit, frozen with
the pre-registration, before the code.

`--r0-stripes=m` (default 1 = today) runs the --presat round-0 barrier and the
closure audit as m passes; pass s surveys every driver but AV and R0K emit only
the keys k with stripe(k) = k[2] * m // 256 == s (the key's third byte:
independent of owner(), which reads the first two). m = 1 leaves every task
payload, the run identity and every byte unchanged.

Fast: the stripe function partitions the keys; the command line refuses m
without --presat, with --resume, and a non-integer / out-of-range m.
Slow: L = 8 --presat --budget=0 --presat-audit at m = 3 against m = 1 -- EXACT,
the same four shas, the same emit, the census -- and m = 1's run.json carries no
stripe key.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sharded as sh                                                      # noqa: E402


@pytest.mark.parametrize("m", [1, 2, 3, 4, 7, 64])
def test_the_stripes_partition_the_keys(m):
    keys = [bytes([a, b, c]) + bytes(13) for a in (0, 0x7f, 0xff) for b in (0, 0x80) for c in range(256)]
    seen = {}
    for k in keys:
        s = sh.stripe_of(k, m)
        assert 0 <= s < m
        seen.setdefault(s, 0)
        seen[s] += 1
    assert sorted(seen) == list(range(m))                   # every stripe gets keys
    assert sh.stripe_of(b"\x00\x00\x00" + bytes(13), 1) == 0 and sh.stripe_of(b"\xff" * 16, 1) == 0
    # independent of the owner bytes: the same third byte, any first two, the same stripe
    assert len({sh.stripe_of(bytes([a, b, 77]) + bytes(13), m) for a in range(0, 256, 17) for b in (0, 255)}) == 1


def _env(tmp_path):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BOOTSTRAP_RULES_", "PIPELINE_"))}
    env.pop("PYTHONOPTIMIZE", None)
    return dict(env, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0",
                BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
                BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"))


def _cli(tmp_path, *extra):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
           "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep",
           f"--shard-dir={tmp_path / 'x'}", f"--emit={tmp_path / 'x.tsv'}", "--out-tag=x", *extra]
    return subprocess.run(cmd, cwd=ROOT, env=_env(tmp_path), capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("extra,why", [
    (("--r0-stripes=4",), "needs --presat"),
    (("--presat", "--budget=0", "--r0-stripes=0"), "integer"),
    (("--presat", "--budget=0", "--r0-stripes=x"), "integer"),
    (("--presat", "--budget=0", "--r0-stripes=65"), "integer"),
    (("--presat", "--budget=0", "--r0-stripes=4", "--resume"), "cannot --resume"),
])
def test_the_command_line_refuses_stripes_misuse(tmp_path, extra, why):
    p = _cli(tmp_path, *extra)
    assert p.returncode != 0 and why in (p.stdout + p.stderr), (p.stdout + p.stderr)[-2000:]


SHAS_RE = re.compile(r"^SHAS: system (\w+) content (\w+) status (\w+) values (\w+)$", re.M)
needs_data = pytest.mark.skipif(not (__import__("packed_input").PACKED_DIR / "loop_7.pkl0").exists(),
                                reason="needs PACKED_DIR/loop_7.pkl0")


def _run(tmp_path, tag, *extra):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
           "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep",
           "--presat", "--budget=0", "--presat-audit",
           f"--shard-dir={tmp_path / tag}", f"--emit={tmp_path / (tag + '.tsv')}", f"--out-tag={tag}", *extra]
    p = subprocess.run(cmd, cwd=ROOT, env=_env(tmp_path), capture_output=True, text=True, timeout=1800)
    assert p.returncode == 0 and "P(L) EXACT" in p.stdout, (p.stdout + p.stderr)[-3000:]
    return p


@pytest.mark.slow
@needs_data
def test_presat_l8_striped_equals_unstriped(tmp_path):
    p1 = _run(tmp_path, "m1")
    p3 = _run(tmp_path, "m3", "--r0-stripes=3")
    assert SHAS_RE.search(p1.stdout).groups() == SHAS_RE.search(p3.stdout).groups()
    assert (tmp_path / "m1.tsv").read_bytes() == (tmp_path / "m3.tsv").read_bytes()
    assert "COVERAGE OK" in p1.stdout and "COVERAGE OK" in p3.stdout
    a1 = json.loads((tmp_path / "artifacts" / "owner_L8_m1.json").read_text())
    a3 = json.loads((tmp_path / "artifacts" / "owner_L8_m3.json").read_text())
    tags1 = [c["tag"] for c in a1["closed"]]
    tags3 = [c["tag"] for c in a3["closed"]]
    assert tags1.count("r0") == 1 and tags3.count("r0") == 3
    assert tags1.count("audit") == 1 and tags3.count("audit") == 3
    run1 = json.loads((tmp_path / "m1" / "run.json").read_text())
    assert "r0_stripes" not in json.dumps(run1)
    run3 = json.loads((tmp_path / "m3" / "run.json").read_text())
    assert '"r0_stripes": 3' in json.dumps(run3)
