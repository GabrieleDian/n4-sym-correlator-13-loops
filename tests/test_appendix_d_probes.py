"""Appendix D's checks of the fibre theorem against a direct enumeration (docs/REPRODUCE.md, appendix D), at the
smallest loop that has them: every cusp with a planar 3-connected host of every six-loop image (1,108). The paper's
populations are the seven- and eight-loop images (14,460 and 241,799 cusps)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "f_graphs" / "f_graph_6.parquet").exists(),     # (argument 7: the six-loop images)
                                reason="needs the published data in data/f_graphs: bash scripts/fetch_published.sh")


def run(tmp_path, script):
    env = dict(os.environ, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0", N4_WORK=str(tmp_path))
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), "7"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=600)


def test_every_fibre_is_the_split_candidate_set(tmp_path):
    p = run(tmp_path, "probe_split_equals_unpinch.py")
    out = json.loads((tmp_path / "split_equals_unpinch_L7.json").read_text())
    assert p.returncode == 0 and out["EXACT"] == 1108 and out["MISMATCH"] == 0, p.stdout[-2000:]


def test_the_bound_and_the_singleton_law_hold(tmp_path):
    p = run(tmp_path, "probe_k0_bound.py")
    out = json.loads((tmp_path / "k0_bound_L7.json").read_text())
    assert p.returncode == 0 and out["cusp_orbits_covered"] == 1108 and out["BOUND_VIOLATED"] == 0, p.stdout[-2000:]


def test_a_generator_that_refuses_an_eligible_host_fails_the_check(tmp_path):
    # the chord-host generator under test replaced by one that refuses every host: the eligibility is decided
    # independently, so the refusals are mismatches, not skips
    code = f"""
import sys
sys.path[:0] = [{str(ROOT / 'scripts')!r}, {str(ROOT / 'src')!r}]
import bootstrap_rules.sideways_embed as se
se._enumerate_h0_candidates = lambda *a, **k: None
import probe_split_equals_unpinch as P
sys.exit(P.main(7))
"""
    env = dict(os.environ, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0", N4_WORK=str(tmp_path))
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    out = json.loads((tmp_path / "split_equals_unpinch_L7.json").read_text())
    assert p.returncode == 1 and out["MISMATCH"] > 0, p.stdout[-2000:]
