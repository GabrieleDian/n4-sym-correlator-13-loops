"""harness/gr9_dtless.py and gr11_check.py tri (the end-game's trifinal): pltri's violations taken against the DT-less
equations. A violation closed by the DT-less values passes; a balanced site that the values would break, and a
reconciliation made from another pltri report, are refused. Synthetic reports; no data needed."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def py(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, timeout=60)


def write(tmp_path, known, rhs, violations):
    g = {"system": {"determined_dtless": {"d1": "1"}},
         "equations": [{"image": "img1", "known_lhs_sum": known, "rhs_sum": rhs, "unknown_terms": {"d1": "1"},
                        "known_lhs_terms": 1, "rhs_terms": 1}]}
    p = {"violations": len(violations), "violation_list": violations, "seeing": 0, "sites": 10, "table_sha256": "t"}
    (tmp_path / "g.json").write_text(json.dumps(g))
    (tmp_path / "p.json").write_text(json.dumps(p))
    r = py(ROOT / "harness" / "gr9_dtless.py", f"--l13={tmp_path / 'p.json'}", f"--gr8j={tmp_path / 'g.json'}",
           f"--out={tmp_path / 'q.json'}")
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads((tmp_path / "q.json").read_text())


def tri(tmp_path):
    return py(ROOT / "harness" / "gr11_check.py", "tri", tmp_path / "p.json", tmp_path / "q.json",
              tmp_path / "g.json").returncode


def test_a_violation_closed_by_the_dtless_value_passes(tmp_path):
    # known 0, rhs 1: A = -1, closed by 1 x c(d1) = 1
    q = write(tmp_path, "0", "1", [["img1", "-1", "0", "0", "1", 1, 0, 1]])
    assert q["all_match_and_close"] and tri(tmp_path) == 0


def test_a_balanced_site_the_dtless_value_would_break_is_refused(tmp_path):
    q = write(tmp_path, "1", "1", [])
    assert not q["all_match_and_close"] and tri(tmp_path) == 1


def test_a_reconciliation_of_another_report_is_refused(tmp_path):
    write(tmp_path, "0", "1", [["img1", "-1", "0", "0", "1", 1, 0, 1]])
    p = json.loads((tmp_path / "p.json").read_text())
    p["violation_list"] = [["img2", "-1", "0", "0", "1", 1, 0, 1]]      # the same count, another site
    p["table_sha256"] = "u"
    (tmp_path / "p.json").write_text(json.dumps(p))
    assert tri(tmp_path) == 1
