"""scripts/fishnet_local_system.py's Computed13 reads the 13-loop file in either format, the authors' three columns or
the released one, and gives the same values, including a dial whose rows span two row groups of the released file.
The graphs' keys are given directly (Computed13.key is the writer's canonical labelling). No data needed."""
import sys
from fractions import Fraction
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "harness"), str(ROOT / "src")]
import fishnet_local_system as F                                          # noqa: E402
from bootstrap_rules.fgraphs import COEFF_DECODE_ALL                      # noqa: E402

CHAR = {v: c for c, v in sorted(COEFF_DECODE_ALL.items(), reverse=True)}
ROWS = [("aaa", "", Fraction(1)), ("bbb", "", Fraction(-1, 8)), ("bbb", "ab", Fraction(3, 4)), ("bbb", "cd", Fraction(2)),
        ("ccc", "", Fraction(-42))]


def files(tmp_path):
    rel = pa.table({"Dial": [r[0] for r in ROWS], "Numerator": [r[1] for r in ROWS],
                    "coeff_num": pa.array([r[2].numerator for r in ROWS], pa.int32()),
                    "coeff_den": pa.array([r[2].denominator for r in ROWS], pa.int32())})
    pq.write_table(rel, tmp_path / "rel.parquet", row_group_size=2)       # "bbb" spans row groups 0 and 1
    by = {}
    for d, n, v in ROWS:
        by.setdefault(d, []).append((n, v))
    aut = pa.table({"Dial": list(by), "Numerators": [";".join(n for n, _ in x) for x in by.values()],
                    "Coefficients": ["".join(CHAR[v] for _, v in x) for x in by.values()]})
    pq.write_table(aut, tmp_path / "aut.parquet", row_group_size=1)
    return tmp_path / "rel.parquet", tmp_path / "aut.parquet"


def test_both_formats_give_the_same_values(tmp_path, monkeypatch):
    monkeypatch.setattr(F.Computed13, "key", staticmethod(lambda fg: fg))
    rel, aut = files(tmp_path)
    want = {f"{d}|{n}": v for d, n, v in ROWS}
    want.update({"bbb|zz": Fraction(0), "ddd|": Fraction(0)})          # absent: 0
    items = {k: tuple(k.split("|")) for k in want}
    for path in (rel, aut):
        assert F.Computed13(str(path)).values(dict(items)) == want, path
    assert pq.ParquetFile(rel).metadata.num_row_groups == 3
