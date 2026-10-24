"""release/flatten.py same: two files of the release format compared row by row, footers and row groups aside; a
changed value, a missing row or a file of another format is not SAME. No data needed."""
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
ROWS = {"Dial": ["bcde,acde,abde,abce,abcd", "bcd,acd,abd,abc"], "Numerator": ["", "ab"],
        "coeff_num": pa.array([1, -1], pa.int32()), "coeff_den": pa.array([1, 8], pa.int32())}


def same(a, b):
    p = subprocess.run([sys.executable, str(ROOT / "release" / "flatten.py"), "same", str(a), str(b)],
                       capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout


def test_same_rows_are_same_and_any_difference_is_not(tmp_path):
    t = pa.table(ROWS)
    pq.write_table(t.replace_schema_metadata({"n4ds": '{"source": "/a"}'}), tmp_path / "a.parquet")
    pq.write_table(t.replace_schema_metadata({"n4ds": '{"source": "/b"}'}), tmp_path / "b.parquet", row_group_size=1)
    assert same(tmp_path / "a.parquet", tmp_path / "b.parquet")[0] == 0
    pq.write_table(t.set_column(3, "coeff_den", pa.array([1, 4], pa.int32())), tmp_path / "c.parquet")
    assert same(tmp_path / "a.parquet", tmp_path / "c.parquet")[0] == 1
    pq.write_table(t.slice(0, 1), tmp_path / "d.parquet")
    assert same(tmp_path / "a.parquet", tmp_path / "d.parquet")[0] == 1


def test_a_file_of_the_authors_format_is_refused(tmp_path):
    for name, coeffs in (("x", ["1", "2"]), ("y", ["3", "4"])):
        pq.write_table(pa.table({"Dial": ROWS["Dial"], "Coefficients": coeffs, "Numerators": ["", "ab"]}),
                       tmp_path / f"{name}.parquet")
    rc, out = same(tmp_path / "x.parquet", tmp_path / "y.parquet")
    assert rc == 2 and "REFUSED" in out
