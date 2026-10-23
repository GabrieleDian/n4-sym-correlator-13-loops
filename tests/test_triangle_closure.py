"""pipeline_completion C-4: the triangle closure as a stage.

Two properties carry the stage and are tested here directly:

  * the DT-LESS SUB-FIBRE (`unshrink_triangle_dtless`) is exactly the DT-less
    part of the full fibre (`unshrink_triangle`, itself gated against the
    push) on every F1 image of the dataset -- the prune "at most one corner
    positive per site" must lose nothing -- and the union over those images
    is exactly the dataset's DT-less census;
  * the exact solver refuses what it must refuse (rank deficit,
    inconsistency) and solves what it must solve.

The slow test runs the whole stage on an owner-resident L = 8 run built in
`tmp_path`: it must generate the loop-8 DT-less graph blind, solve it to -1,
and re-derive a positive control of nonzero graphs exactly.
"""
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from bootstrap_rules.canonical import cert_digest
from bootstrap_rules.datasets import load_loop
from bootstrap_rules.highlights import highlight_orbits, raw_double_triangles
from bootstrap_rules.pinch import shrink_triangle
from bootstrap_rules.symmetry import graph_key
from bootstrap_rules.unshrink import (unshrink_triangle, unshrink_triangle_dtless,
                                      v_free_double_triangle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

DTLESS_L8 = "8161b284a4b41d2faae236492c4b2471"


def _f1_images(loop):
    """{image cert: (image fg, merged vertex, aut)} over every triangle of
    every f-graph of the loop's dataset whose image passes F1."""
    out = {}
    for fg in load_loop(loop).fgraphs:
        for o in highlight_orbits(fg, "triangle")[1]:
            img = shrink_triangle(fg, o.rep)
            if not v_free_double_triangle(img.fg, img.merged):
                out.setdefault(img.cert, (img.fg, img.merged, img.aut))
    return out


def _digests(pre):
    return {cert_digest(graph_key(cand)[0]) for cand, *_ in pre}


@pytest.mark.parametrize("loop", [6, 7, 8])
def test_the_dtless_subfibre_is_the_dtless_part_of_the_full_fibre(loop):
    census = {cert_digest(graph_key(fg)[0]) for fg in load_loop(loop).fgraphs
              if not raw_double_triangles(fg)}
    union = set()
    for cert, (img, v, aut) in _f1_images(loop).items():
        full = unshrink_triangle(img, v, image_cert=cert, image_aut=aut)
        want = {cert_digest(graph_key(c)[0]) for c, *_ in full if not raw_double_triangles(c)}
        got = _digests(unshrink_triangle_dtless(img, v, image_cert=cert, image_aut=aut))
        assert got == want, (loop, cert)
        union |= got
    # the generator, run over every F1 image, finds exactly the census
    assert union == census
    if loop == 8:
        assert len(union) == 1
        # the digest is ENGINE-specific (certs differ between canonical.py and
        # nauty); the recorded one is nauty's, the campaign engine
        if os.environ.get("BOOTSTRAP_RULES_ENGINE") == "nauty":
            assert {d.hex() for d in union} == {DTLESS_L8}
    else:
        assert union == set()


def test_an_image_with_a_v_free_double_triangle_has_no_dtless_preimage():
    """Theorem A, used as an early exit: every image that FAILS F1 must give
    an empty DT-less fibre (checked on the loop-7 dataset's images)."""
    seen = 0
    for fg in load_loop(7).fgraphs[:300]:
        for o in highlight_orbits(fg, "triangle")[1]:
            img = shrink_triangle(fg, o.rep)
            if v_free_double_triangle(img.fg, img.merged):
                full = unshrink_triangle(img.fg, img.merged, image_cert=img.cert, image_aut=img.aut)
                assert not any(not raw_double_triangles(c) for c, *_ in full)
                seen += 1
                if seen >= 40:
                    return
    assert seen > 0


def test_the_solver():
    from triangle_closure import solve_exact
    F = Fraction
    # unique, overdetermined and consistent
    rows = [("a", {"x": F(1)}, F(3)), ("b", {"x": F(2), "y": F(1)}, F(7)), ("c", {"y": F(1, 2)}, F(1, 2))]
    sol, rank, bad = solve_exact(rows, ["x", "y"])
    assert sol == {"x": 3, "y": 1} and rank == 2 and not bad
    # rank deficit: y never appears
    sol, rank, bad = solve_exact([("a", {"x": F(1)}, F(3))], ["x", "y"])
    assert sol is None and rank == 1
    # inconsistent
    sol, rank, bad = solve_exact([("a", {"x": F(1)}, F(3)), ("b", {"x": F(2)}, F(5))], ["x"])
    assert sol is None and bad


slow = pytest.mark.slow
needs_data = pytest.mark.skipif(not (__import__("packed_input").PACKED_DIR / "loop_7.pkl0").exists(),
                                reason="needs PACKED_DIR/loop_7.pkl0 (l13_memory M-5: data/packed_loops_c1)")


@slow
@needs_data
def test_the_stage_generates_and_solves_the_loop8_dtless_graph(tmp_path):
    (tmp_path / "artifacts").mkdir()
    env = dict(os.environ, BOOTSTRAP_RULES_ENGINE="nauty", BOOTSTRAP_RULES_PACKED_INPUT="1",
               PYTHONHASHSEED="0", BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
               BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"))
    run = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8",
                          "--shards=3", "--shard-procs=1", "--procs=3", "--shard-launcher=local",
                          "--post-s-sweep", f"--shard-dir={tmp_path / 'run'}",
                          f"--emit={tmp_path / 'emit.tsv'}", "--out-tag=c4t"],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
    assert run.returncode == 0 and "P(L) EXACT" in run.stdout, (run.stdout + run.stderr)[-3000:]
    out = tmp_path / "c4.json"
    st = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / "triangle_closure.py"), "8",
                         f"--run={tmp_path / 'run'}", "--procs=3", "--as-unknown=10",
                         f"--out={out}", f"--inject-out={tmp_path / 'inj.tsv'}",
                         f"--emit-out={tmp_path / 'emit_c4.tsv'}"],
                        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert st.returncode == 0, (st.stdout + st.stderr)[-3000:]
    res = json.loads(out.read_text())
    dtless = {h: u for h, u in res["unknowns"].items() if u["kind"] == "dtless"}
    assert dtless == {DTLESS_L8: dtless[DTLESS_L8]} and dtless[DTLESS_L8]["value"] == "-1"
    assert res["control"] == {"n": 10, "mismatch": {}}
    assert (tmp_path / "inj.tsv").read_text() == f"{DTLESS_L8}\t-1\n"
    rows = [ln.split("\t") for ln in (tmp_path / "emit_c4.tsv").read_text().splitlines()]
    assert [r[0] for r in rows] == sorted(r[0] for r in rows)
    assert [DTLESS_L8, "triangle", "-1"] in rows
    assert len(rows) == len((tmp_path / "emit.tsv").read_text().splitlines()) + 1
