"""harness/gr12_m42.py, the anti-prism statement of section 6, on files of the released format: it passes with the
13-loop carrier of -42 (the rung pre-image of the 16-point anti-prism) as the one -42, and fails without it, with it
twice, or with -42 on another f-graph. No data needed."""
import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CARRIER = ("cpgq,cqfp,aqbp,fnlp,gomq,bndp,aoeq,ikmj,hjlk,hmoi,hiln,dnki,eojh,dfkl,egjm,acbfd,agebc", "p,q")
OTHER = ("bcde,acde,abde,abce,abcd", "")


def check(tmp_path, rows):
    f = tmp_path / "f.parquet"
    pq.write_table(pa.table({"Dial": [r[0] for r in rows], "Numerator": [r[1] for r in rows],
                             "coeff_num": pa.array([r[2] for r in rows], pa.int32()),
                             "coeff_den": pa.array([1] * len(rows), pa.int32())}), f)
    env = dict(os.environ, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0",
               PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'scripts'}")
    return subprocess.run([sys.executable, str(ROOT / "harness" / "gr12_m42.py"), f"--file={f}",
                           f"--out={tmp_path / 'm42.json'}"], capture_output=True, text=True, env=env,
                          timeout=600).returncode


def test_the_carrier_alone_passes(tmp_path):
    assert check(tmp_path, [(*OTHER, 3), (*CARRIER, -42)]) == 0


def test_without_it_twice_or_elsewhere_fails(tmp_path):
    assert check(tmp_path, [(*OTHER, 3)]) == 1
    assert check(tmp_path, [(*CARRIER, -42), (*CARRIER, -42)]) == 1
    assert check(tmp_path, [(*OTHER, -42)]) == 1
