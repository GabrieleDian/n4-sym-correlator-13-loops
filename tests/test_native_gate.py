"""The native engine end to end at eight loops (docs/REPRODUCE.md, steps 0.5 and 1): the graph records, plrun's input,
the run, and the checks G3-a to G3-d against the published data.

Slow (about a minute). Needs the native build (`build/cpu/plrun`, or N4_PLRUN) and the packed loops 7 and 8
(`scripts/packed_input.py build`); skipped without them.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLRUN = Path(os.environ.get("N4_PLRUN", ROOT / "build" / "cpu" / "plrun"))
PACKED = ROOT / "data" / "packed_loops_c1"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not PLRUN.exists(), reason=f"no native build at {PLRUN}"),
    pytest.mark.skipif(not all((PACKED / f"loop_{L}.pkl0").exists() for L in (7, 8)),
                       reason="the packed loops 7 and 8 are not built"),
]


def run(args, **kw):
    env = dict(os.environ, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0")
    p = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True, **kw)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout


def test_plrun_reproduces_eight_loops(tmp_path):
    g1, g3, out = tmp_path / "g1", tmp_path / "g3", tmp_path / "out"
    run([sys.executable, "harness/probes/g1_extract.py", "7", "8", f"--out={g1}", "--procs=4"])
    run([sys.executable, "harness/probes/g3/g3_prep.py", "8", f"--out={g3}", f"--g1={g1}"])
    run([str(PLRUN), str(g3), "8", str(out)], timeout=600)
    res = json.loads(run([sys.executable, "harness/gr3_check.py", "8", f"--out={out}"]))
    for gate in ("G3a", "G3b", "G3c", "G3d"):
        assert "PASS" in res[gate], (gate, res[gate])
    assert res["verdict"] == "PASS"
