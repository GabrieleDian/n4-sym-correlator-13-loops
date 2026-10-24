"""harness/gr12_export.py's work directory: a cached unit is reused only if its bytes hash to what its json recorded,
and a work directory made for other inputs is refused. No data needed."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
X = pytest.importorskip("gr12_export")


def test_a_unit_of_the_recorded_size_but_other_bytes_is_not_reused(tmp_path):
    u, j = tmp_path / "slice00.bin", tmp_path / "slice00.json"
    u.write_bytes(b"0123456789")
    j.write_text(json.dumps({"bytes": 10, "sha256": X.sha256_file(u)}))
    assert X.unit_done(str(u), str(j))
    u.write_bytes(b"0123456780")                       # the same size, one byte changed
    assert not X.unit_done(str(u), str(j))


def test_a_work_directory_serves_one_set_of_inputs(tmp_path):
    a = tmp_path / "a.json"
    a.write_text("{}")
    ident = {"L": 13, "dtless": {"path": str(a), "sha256": X.sha256_file(a)}}
    X.bind_work(str(tmp_path), ident)
    X.bind_work(str(tmp_path), ident)                  # the same inputs: reused
    a.write_text('{"x": 1}')
    other = {"L": 13, "dtless": {"path": str(a), "sha256": X.sha256_file(a)}}
    with pytest.raises(X.Refusal):
        X.bind_work(str(tmp_path), other)
    with pytest.raises(X.Refusal):
        X.bind_work(str(tmp_path), dict(ident, L=12))


def test_a_work_directory_with_units_but_no_binding_is_refused(tmp_path):
    (tmp_path / "map").mkdir()
    (tmp_path / "map" / "slice00.json").write_text("{}")
    with pytest.raises(X.Refusal):
        X.bind_work(str(tmp_path), {"L": 13})
