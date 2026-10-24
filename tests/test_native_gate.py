"""The native engine end to end at eight loops (docs/REPRODUCE.md, steps 0.5, 1 and 5): the graph records, plrun's
input, the run, and the checks G3-a to G3-d against the published data; pltri's terms of the violated triangle
equations against the pre-images generated from each image (scripts/paper_row6.py, both routes).

Slow (about a minute). Needs the native build (`build/cpu/plrun` and `pltri`, or N4_PLRUN and N4_PLTRI), the packed
loops 7 and 8 (`scripts/packed_input.py build`) and their nonzero files (`filter-nonzero`); skipped without them.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLRUN = Path(os.environ.get("N4_PLRUN", ROOT / "build" / "cpu" / "plrun"))
PLTRI = Path(os.environ.get("N4_PLTRI", ROOT / "build" / "cpu" / "pltri"))
PACKED = ROOT / "data" / "packed_loops_c1"
PACKED_NZ = ROOT / "data" / "packed_loops_nz"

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


@pytest.fixture(scope="module")
def g3(tmp_path_factory):
    d = tmp_path_factory.mktemp("native8")
    run([sys.executable, "harness/probes/g1_extract.py", "7", "8", f"--out={d / 'g1'}", "--procs=4"])
    run([sys.executable, "harness/probes/g3/g3_prep.py", "8", f"--out={d / 'g3'}", f"--g1={d / 'g1'}"])
    return d / "g3"


def test_plrun_reproduces_eight_loops(g3, tmp_path):
    out = tmp_path / "out"
    run([str(PLRUN), str(g3), "8", str(out)], timeout=600)
    res = json.loads(run([sys.executable, "harness/gr3_check.py", "8", f"--out={out}"]))
    for gate in ("G3a", "G3b", "G3c", "G3d"):
        assert "PASS" in res[gate], (gate, res[gate])
    assert res["verdict"] == "PASS"
    # the same run with its last equation cut off records.bin: the certification counts fewer than the run wrote
    import shutil
    import struct
    cut = tmp_path / "cut"
    shutil.copytree(out, cut)
    data = (cut / "records.bin").read_bytes()
    o = last = 0
    while o < len(data):
        last = o
        o += 16 + 12 * struct.unpack_from("<i", data, o)[0]
    (cut / "records.bin").write_bytes(data[:last])
    env = dict(os.environ, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0")
    p = subprocess.run([sys.executable, "harness/gr3_check.py", "8", f"--out={cut}"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert p.returncode == 1 and "FAIL" in json.loads(p.stdout)["G3c"], p.stdout[-2000:]
    # and with one equation replaced by another balanced one of the same length (the count unchanged): every
    # equation holds, and only the binding to the run's recorded checksum refuses it
    changed = tmp_path / "changed"
    shutil.copytree(out, changed)
    data = (changed / "records.bin").read_bytes()
    spans, o = [], 0
    while o < len(data):
        n = 16 + 12 * struct.unpack_from("<i", data, o)[0]
        spans.append((o, n))
        o += n
    a, b = next((x, y) for x in spans for y in spans if x[0] < y[0] and x[1] == y[1] and
                data[x[0]:x[0] + x[1]] != data[y[0]:y[0] + y[1]])
    data = data[:b[0]] + data[a[0]:a[0] + a[1]] + data[b[0] + b[1]:]
    (changed / "records.bin").write_bytes(data)
    p = subprocess.run([sys.executable, "harness/gr3_check.py", "8", f"--out={changed}"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    g3c = json.loads(p.stdout)["G3c"]["FAIL"]
    assert p.returncode == 1 and g3c["unbalanced"] == 0 and not g3c["outputs_bound"]["records.bin"], p.stdout[-2000:]


# loop 8, row 6, numerator 0: coefficient 2, four triangle orbits with four different images
TARGET = "9d37053fc4826730cf44fafbcc8c50e9"


@pytest.mark.skipif(not PLTRI.exists(), reason=f"no native build at {PLTRI}")
@pytest.mark.skipif(not all((PACKED_NZ / f"loop_{L}.pkl0").exists() for L in (7, 8)),
                    reason="the nonzero packed loops 7 and 8 are not built")
def test_pltri_terms_are_the_pulled_ones(g3, tmp_path):
    # with the target moved from 2 to 3, its four equations are the violated ones; --terms leaves the table as it is
    run([str(PLTRI), "pub", str(g3), str(tmp_path / "a"), f"--override={TARGET}:3", "--table"])
    run([str(PLTRI), "pub", str(g3), str(tmp_path / "b"), f"--override={TARGET}:3", "--table", "--terms"])
    assert (tmp_path / "a.tsv").read_bytes() == (tmp_path / "b.tsv").read_bytes()
    js = json.loads((tmp_path / "b.json").read_text())
    assert js["violations"] == 4 and len(js["violation_terms"]) == 4
    # paper_row6.py refuses unless pltri's terms are, image by image, the nonzero pre-images generated from it
    run([sys.executable, "scripts/paper_row6.py", "--loop=8", "--row=6", "--numerator=0", f"--pltri={tmp_path / 'b.json'}",
         "--pull", f"--out={tmp_path / 'row6.json'}"], timeout=600)
    rep = json.loads((tmp_path / "row6.json").read_text())
    assert rep["digest"] == TARGET and rep["published"] == "2" and rep["value"] == "3"
    assert len(rep["equations"]) == 4
    for eq in rep["equations"]:
        assert eq["fixed"] == "2" and eq["residual"] == eq["target_weight"]


@pytest.mark.skipif(not PLTRI.exists(), reason=f"no native build at {PLTRI}")
def test_pltri_l13_refuses_inputs_that_are_not_the_exported_ones(g3, tmp_path):
    # a synthetic export of the loop-8 records (harness/gr9_ref.py devdata): pltri l13 runs on it, and refuses the same
    # export with two records of the bound prefix swapped, or with one loop-7 value changed, before any equation
    d, REC = tmp_path / "dev", 192
    run([sys.executable, "harness/gr9_ref.py", "devdata", str(g3), str(d), "--L=8"])
    l13 = d / "l13"
    run([str(PLTRI), "l13", str(l13 / "export"), str(l13 / "recs.seg"), str(l13 / "family.bin"), str(l13),
         str(tmp_path / "ok")])
    recs = bytearray((l13 / "recs.seg").read_bytes())
    i, j = 0, len(recs) // REC - 1
    recs[i * REC:(i + 1) * REC], recs[j * REC:(j + 1) * REC] = recs[j * REC:(j + 1) * REC], recs[i * REC:(i + 1) * REC]
    (tmp_path / "swapped.seg").write_bytes(recs)
    env = dict(os.environ, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0")
    p = subprocess.run([str(PLTRI), "l13", str(l13 / "export"), str(tmp_path / "swapped.seg"), str(l13 / "family.bin"),
                        str(l13), str(tmp_path / "bad")], cwd=ROOT, env=env, capture_output=True, text=True)
    assert p.returncode != 0 and "not the exported prefix" in p.stdout + p.stderr, p.stdout + p.stderr
    bad = tmp_path / "prev_changed"
    bad.mkdir()
    (bad / "prev.rec").symlink_to((l13 / "prev.rec").resolve())
    val = bytearray((l13 / "prev.val").read_bytes())
    val[0] ^= 1
    (bad / "prev.val").write_bytes(val)
    p = subprocess.run([str(PLTRI), "l13", str(l13 / "export"), str(l13 / "recs.seg"), str(l13 / "family.bin"),
                        str(bad), str(tmp_path / "bad2")], cwd=ROOT, env=env, capture_output=True, text=True)
    assert p.returncode != 0 and "input_fingerprint" in p.stdout + p.stderr, p.stdout + p.stderr
