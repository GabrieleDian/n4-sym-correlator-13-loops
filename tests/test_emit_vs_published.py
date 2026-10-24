"""scripts/emit_vs_published.py on the published loop-6 data: a digest emitted twice is refused, also when its later
value is the expected difference; --expect-differ passes the listed difference only."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "f_graphs" / "f_graph_6.parquet").exists(),
                                reason="needs the published data in data/f_graphs: bash scripts/fetch_published.sh")


def published_emit(tmp_path):
    """The published loop-6 vector as an emit (digest, status, value), from the packed loop 6 when present."""
    code = f"""
import sys
sys.path[:0] = [{str(ROOT / 'scripts')!r}, {str(ROOT / 'src')!r}]
from bootstrap_rules.datasets import iter_rows, split_numerators
from bootstrap_rules.fgraphs import COEFF_DECODE
from bootstrap_rules.graph import fgraph_from_row
from bootstrap_rules.canonical import cert_digest
from bootstrap_rules.symmetry import graph_key
from fractions import Fraction
with open({str(tmp_path / 'emit.tsv')!r}, 'w') as fh:
    for dial, cs, ns in iter_rows(6):
        for num, ch in zip(split_numerators(ns), cs):
            v = Fraction(COEFF_DECODE[ch])
            if v:
                fh.write(f"{{cert_digest(graph_key(fgraph_from_row(dial, num))[0]).hex()}}\\tk\\t{{v}}\\n")
"""
    env = {"BOOTSTRAP_RULES_ENGINE": "nauty", "PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin"}
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 0, p.stderr
    return (tmp_path / "emit.tsv").read_text().splitlines()


def compare(tmp_path, lines, *extra):
    (tmp_path / "e.tsv").write_text("\n".join(lines) + "\n")
    env = {"BOOTSTRAP_RULES_ENGINE": "nauty", "PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "emit_vs_published.py"), "--loop=6",
                           f"--emit={tmp_path / 'e.tsv'}", "--procs=2", *extra], capture_output=True, text=True,
                          env=env, timeout=300).returncode


def test_the_published_vector_passes_and_a_listed_difference_only(tmp_path):
    lines = published_emit(tmp_path)
    assert compare(tmp_path, lines) == 0
    d = lines[0].split("\t")[0]
    changed = [f"{d}\tk\t999"] + lines[1:]
    assert compare(tmp_path, changed) == 1
    assert compare(tmp_path, changed, f"--expect-differ={d}:999") == 0
    assert compare(tmp_path, changed, f"--expect-differ={d}:998") == 1


def test_a_digest_emitted_twice_is_refused(tmp_path):
    lines = published_emit(tmp_path)
    d = lines[0].split("\t")[0]
    assert compare(tmp_path, [f"{d}\tk\t998"] + lines) != 0
    assert compare(tmp_path, [f"{d}\tk\t998", f"{d}\tk\t999"] + lines[1:], f"--expect-differ={d}:999") != 0
    # a zero row beside the nonzero one, in either order, with and without the expected difference
    assert compare(tmp_path, [f"{d}\tk\t0"] + lines) != 0
    assert compare(tmp_path, lines + [f"{d}\tk\t0"]) != 0
    assert compare(tmp_path, [f"{d}\tk\t999", f"{d}\tk\t0"] + lines[1:], f"--expect-differ={d}:999") != 0
