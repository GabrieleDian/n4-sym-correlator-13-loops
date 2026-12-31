"""The anti-prism's cusp equation at 2M points (paper, section 8): the closed form's members, their decomposition, the
generated fibre, the figures, the control at 12 points, A_6 = -5 from the published seven-loop coefficients, and the
refusals of ap_local.py, ap_inputs.py and ap_check.py."""
import copy
import json
import os
import struct
import subprocess
import sys
from fractions import Fraction as F
from functools import lru_cache
from math import prod
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "harness")]
import ap_inputs as ai  # noqa: E402
import ap_local as al  # noqa: E402
from antiprism_system import (A_of, antiprism_cert, apexes_and_fans, coeff, contract_to_segment, cut_locus,  # noqa: E402
                              member_graph, members, real_arcs)
from ap_check import checks  # noqa: E402
from bootstrap_rules import symmetry  # noqa: E402

al_pp = ai.pp                       # pipeline_prototype, whose functions ap_local.run replaces

ENV = dict(os.environ, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0", PYTHONPATH=str(ROOT / "src"))


@pytest.mark.parametrize("M", range(4, 10))
def test_the_coefficients_sum_to_zero_over_the_equation(M):
    cs = [c for _, _, c in members(M)]
    assert sum(cs) == 0 and coeff((M - 2,), (M - 2,)) == A_of(M)


@pytest.fixture(autouse=True)
def isolated():
    """the nauty engine; and what ap_local.run replaces in the pipeline's module is put back for the other tests"""
    engine, oracle, prev, g, w = symmetry.ENGINE, al_pp._oracle, al_pp._prev_coeff, dict(al_pp._G), dict(al.W)
    symmetry.set_engine("nauty")
    antiprism_cert.cache_clear()
    yield
    symmetry.set_engine(engine)
    antiprism_cert.cache_clear()
    al_pp._oracle, al_pp._prev_coeff = oracle, prev
    for d, old in ((al_pp._G, g), (al.W, w)):
        d.clear()
        d.update(old)


@pytest.mark.parametrize("M", range(4, 11))
def test_every_member_is_the_product_of_its_segments(M):
    """conjectures (M) and (Z): if the marked vertices alternate between the two polygons along the belt, every segment
    contracts to an anti-prism and the coefficient is the product of theirs; otherwise the coefficient is zero"""
    size = {antiprism_cert(p): p for p in range(3, M + 1)}
    for alpha, beta, c in members(M):
        fg = member_graph(M, alpha, beta)
        a, b, inner, outer = apexes_and_fans(M, alpha, beta)
        marked = [b] + sorted((set(inner) | set(outer)) - {a, b}) + [a]        # the walk from b to a
        assert cut_locus(fg)[0] <= set(marked) and len(marked) == 2 * len(alpha)
        if any((x - y) % 2 == 0 for x, y in zip(marked, marked[1:])):
            assert c == 0
            continue
        ps = []
        for s, t in real_arcs(M, fg, a, b):
            seg, cert = contract_to_segment(M, fg, a, b, s, t)
            ps.append(size[cert])
            assert len(seg) == 2 * ps[-1]
        assert len(ps) == 2 * len(alpha) - 1 and c == prod(A_of(p) for p in ps)


@pytest.mark.parametrize("M", range(4, 12))
def test_the_generated_fibre_is_the_closed_forms(M):
    class One:
        def value(self, d):
            return al.Aff(1)
    out, S, _ = al.run(M, One(), 0, 1, 10, 600, f"fibre {M}", False, None)
    assert out["LS_check"]["pass"]


def test_a_changed_relation_is_not_the_papers():
    """the elimination is over the rationals: a coefficient changed by a multiple of two primes is another relation"""
    rel = {"A": F(1), **{i: -c for i, c in enumerate(ai.WANT)}}
    rows = [{**rel, "y": F(1)}, {"y": F(3), "z": F(1)}, {"y": F(2), "z": F(5)}, {"w": F(1), 0: F(1)}]
    keep = ["A", 0, 1, 2, 3, 4]
    assert ai.eliminate(rows, keep) == (4, [[1] + [-c for c in ai.WANT]])
    rows[0][2] += 2147483647 * 2147483629
    assert ai.eliminate(rows, keep)[1] != [[1] + [-c for c in ai.WANT]]


def test_a_rung_image_with_another_stabiliser_is_not_a_cusp_equation(monkeypatch):
    class Shim:
        fgraphs, coeffs = [], []
    ai.pp._prev_coeff, ai.pp._oracle, ai.W["values"] = ai.g10._prev, ai.g10._oracle_sym, ai.Symbol()
    ai.pp._G.clear()
    ai.pp._G.update(dlm1=Shim(), known=frozenset())
    pinch, done = ai.pinch_double_triangle, {True: 0, False: 0}

    def other_stabiliser(fg, rep):
        im = pinch(fg, rep)
        im._cert, im._aut = im.cert, 99
        return im
    for a, b, _ in members(6):
        fg = member_graph(6, a, b)
        d, sp = ai.digest(fg), ai.pp.pack_spec(fg.n, sorted(fg.adj.items()))
        for im, conf in ai.rungs((d, sp))[1].items():
            assert ai.is_cusp_equation((d, sp, im, conf))
            assert not ai.is_cusp_equation((d, sp, (not im[0], im[1]), conf))
            done[im[0]] += 1
            with monkeypatch.context() as m:
                m.setattr(ai, "pinch_double_triangle", other_stabiliser)
                assert not ai.is_cusp_equation((d, sp, im, conf))
    assert done[True] and done[False]


def test_the_vector_refuses_a_row_marked_zero_that_has_a_value(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "plrun" / "export" / "final").mkdir(parents=True)
    ds = [bytes([i]) * 16 for i in (1, 2, 3)]
    nz = np.zeros(2, dtype=[("h1", "<u8"), ("h2", "<u8"), ("V", "<i4"), ("slot", "<u4")])
    nz[0], nz[1] = (11, 12, 65536 // 4, 5), (31, 32, 65536, 9)
    nz.tofile(tmp_path / "plrun" / "export" / "final" / "nz.bin")

    def vector(kinds, rows=((11, 12, 5), (21, 22, 7), (31, 32, 9)), ds=ds):
        p = tmp_path / "run" / "ident.bin"
        p.write_bytes(b"".join(d + struct.pack("<QQBI", h1, h2, k, s) for d, k, (h1, h2, s) in zip(ds, kinds, rows)))
        v = al.FinalValues(str(tmp_path), {})
        return v, al.ident_check(str(p), v, 2, step=2)
    v, (ok, kinds, one) = vector((0, 2, 0))
    assert ok and one and list(kinds[:3]) == [2, 0, 1] and [v.value(d).c for d in ds] == [F(1, 4), 0, 1]
    assert not vector((0, 2, 0), ds=[ds[0], ds[2], ds[1]])[1][0]                # not in digest order
    # each with as many nonzero rows as nz.bin: a zero row exchanged with a nonzero one, a wrong hash, one slot twice
    assert vector((0, 0, 2))[1][1][0] == 2 and not vector((0, 0, 2))[1][2]
    assert not vector((0, 2, 0), ((11, 12, 5), (21, 22, 7), (31, 99, 9)))[1][2]
    assert not vector((0, 2, 0), ((11, 12, 5), (21, 22, 7), (11, 12, 5)))[1][2]
    v, (ok, kinds, one) = vector((0, 2, 2))
    assert list(kinds[:3]) == [1, 0, 2] and not one
    with pytest.raises(al.Refusal, match="marked zero"):
        v.value(ds[2])


def _refuse(_):
    raise al.Refusal("a worker's refusal")


def test_a_workers_refusal_reaches_the_parent():
    with al.get_context("fork").Pool(1) as pool, pytest.raises(al.Refusal, match="a worker's"):
        pool.map_async(_refuse, [0]).get(timeout=60)


def _mutants():
    def put(which, path, v):
        def f(a, b):
            x = (a, b)[which]
            for k in path[:-1]:
                x = x[k]
            x[path[-1]] = v
        return f
    def both(k, v):
        def f(a, b):
            for m in ("members", "members_when_determined"):
                if k is None:
                    a[m]["items"] = v
                else:
                    a[m]["items"][0][k] = v
        return f
    return [both("value", "999"), both("determined", False), both("contradictions", 1), both(None, []),
            put(0, ("A_M", "value"), "0"), put(0, ("solved",), False), put(0, ("members", "agree"), 41),
            put(0, ("round0_statuses",), {"inherit=closed form": 106, "zero!=closed form": 1, "zero": 344, "unknown": 42}),
            put(0, ("members_when_determined", "agree"), 41), put(0, ("rounds", 1, "cusp_equations"), 2707),
            put(1, ("five", 2, "value"), "1"), put(1, ("rung_rule", "non_planar"), 9385),
            put(1, ("elimination", "relations_left"), []), put(1, ("thirteen_loop_unknowns",), 1)]


@pytest.mark.parametrize("i", range(-1, len(_mutants())))
def test_the_papers_numbers(i):
    a, b = (json.loads((ROOT / "reference" / "ap18" / f"{x}.json").read_text()) for x in ("l14", "inputs"))
    if i >= 0:
        a, b = copy.deepcopy(a), copy.deepcopy(b)
        _mutants()[i](a, b)
    assert all(checks(a, b).values()) == (i < 0)


def test_the_members_at_eighteen_points():
    from bootstrap_rules.symmetry import graph_key
    keys = {}
    for a, b, c in members(9):
        keys.setdefault(graph_key(member_graph(9, a, b))[0], set()).add(c)
    assert all(len(c) == 1 for c in keys.values())
    assert len(keys) == 494 and sum(c != {0} for c in keys.values()) == 127


def test_the_figures_are_the_papers(tmp_path):
    out = tmp_path / "catalan.tex"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "antiprism_figures.py"), str(out)], check=True, env=ENV,
                   timeout=300)
    assert out.read_text() == (ROOT / "paper" / "figures" / "catalan.tex").read_text()


@pytest.mark.skipif(not all((ROOT / "data" / "packed_loops_c1" / f"loop_{L}.pkl0").exists() for L in (7, 8)),
                    reason="needs the packed loops 7 and 8 (docs/REPRODUCE.md, step 0.2)")
def test_the_control_at_twelve_points(tmp_path):
    p = subprocess.run([sys.executable, str(ROOT / "harness" / "ap_local.py"), "control", "6", "--procs=2",
                        "--mutate=auto", "--members=1", f"--out={tmp_path / 'c6'}"], capture_output=True, text=True,
                       env=ENV, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    j = json.loads((tmp_path / "c6.json").read_text())
    assert j["clean"]["A_M"] == {"determined": True, "value": "-5"} and j["mutant_caught"]
    assert j["clean"]["members"]["published"] == {"agree": 14, "differ": []}


def test_a_run_that_did_not_solve_is_not_a_success():
    sys.path.insert(0, str(ROOT / "harness"))
    from ap_local import solved
    ok = {"stop": "determined", "A_M": {"determined": True}, "contradictions": [], "contradictions_B": [],
          "rounds": [0, 1, 2], "determined_round": 1,
          "members": {"undetermined": 0, "unknown_at_round0": 1, "items": [{"contradictions": 0}]}}
    assert solved(ok, True)
    for k, v in (("stop", "wall"), ("stop", "contradiction"), ("A_M", {"determined": False}), ("contradictions", [1]),
                 ("contradictions_B", [1]), ("rounds", [0, 1])):
        assert not solved({**ok, k: v}, False)
    for k, v in (("undetermined", 1), ("items", []), ("items", [{"contradictions": 1}])):
        assert not solved({**ok, "members": {**ok["members"], k: v}}, True)
