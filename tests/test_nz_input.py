"""l13_memory NZ (scientific_log/l13_memory/evidence/nz/PREREG_NZ.md E4): the
nonzero-only loop-(L-1) input, frozen with the pre-registration, before the code.

NZ-1  the PKLNZ001 file: the full file's nonzero rows in order (`filter_nonzero`,
      `write_subset`), the same rows from the parquet (`build_nonzero`, with a
      carried value vector and its pre-listed differences), refusals.
NZ-2  `_prev_coeff`: a miss raises under the full input and reads 0 under the
      nonzero input; the audit refuses a lookup the full file contradicts;
      `_oracle`'s conflicts are refusals, not asserts.
NZ-3  `--input=full|nonzero`, `--input-audit`: refusals at the command line and
      at open; BOOTSTRAP_RULES_PACKED_NZ_DIR is pinned.
Slow: L = 8 with the nonzero input and the audit against the full input --
      EXACT, the same four shas and emit, the audit counters.

Every test that opens a packed file runs in a subprocess under the nauty engine
(the shipped packed files are nauty-built), so the suite passes under both engines.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sharded as sh                                                      # noqa: E402

FULL = ROOT / "data" / "packed_loops_c1"
needs_data = pytest.mark.skipif(
    not ((FULL / "loop_7.pkl0").exists() and (FULL / "loop_8.pkl0").exists()
         and (ROOT / "data" / "f_graphs" / "f_graph_8.parquet").exists()),
    reason="needs data/packed_loops_c1/loop_{7,8}.pkl0 and data/f_graphs/f_graph_8.parquet")

PRELUDE = (f"import sys\nsys.path[:0] = [{str(ROOT / 'scripts')!r}, {str(ROOT / 'src')!r}]\n"
           "from fractions import Fraction\n")


def _env(tmp_path, **extra):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BOOTSTRAP_RULES_", "PIPELINE_", "SLURM_"))}
    env.pop("PYTHONOPTIMIZE", None)
    return dict(env, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0",
                BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
                BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"),
                BOOTSTRAP_RULES_PACKED_NZ_DIR=str(tmp_path / "nz"), **extra)


def _py(tmp_path, code, timeout=900, **extra):
    p = subprocess.run([sys.executable, "-c", PRELUDE + code], cwd=ROOT, env=_env(tmp_path, **extra),
                       capture_output=True, text=True, timeout=timeout)
    return p, p.stdout + p.stderr


# ------------------------------------------------------------------ NZ-1: the file

@needs_data
@pytest.mark.parametrize("loop,n", [(7, 127), (8, 1060)], ids=["loop7", "loop8"])
def test_filter_nonzero_keeps_exactly_the_nonzero_rows_in_order(tmp_path, loop, n):
    p, out = _py(tmp_path, f"""
import packed_input as P
path, n = P.filter_nonzero({loop}, dst_dir={str(tmp_path / 'nz')!r})
full = P.PackedLoop(str(P.PACKED_DIR / "loop_{loop}.pkl0"))
nz = P.PackedLoop(str(path))
assert P.NZ_MAGIC == b"PKLNZ001" and bytes(nz._mm[:8]) == P.NZ_MAGIC
assert n == {n} == nz.n and nz.nonzero_only is True and full.nonzero_only is False
rows = [i for i in range(full.n) if full.coeffs[i] != 0]
assert len(rows) == nz.n
for k, i in enumerate(rows):
    assert nz.digest(k) == full.digest(i)
    assert nz.coeffs[k] == full.coeffs[i] != 0
    g, h = nz.fgraphs[k], full.fgraphs[i]
    assert g.n == h.n and g.adj == h.adj and g.rot == h.rot
idx = P.PackedIndex(P.ensure_index({loop}, directory={str(tmp_path / 'nz')!r}), nz)
assert all(idx.find(nz.digest(k)) == k for k in range(nz.n))
print("NZOK")
""")
    assert p.returncode == 0 and "NZOK" in out, out[-3000:]


@needs_data
def test_filter_nonzero_refuses_an_existing_destination(tmp_path):
    p, out = _py(tmp_path, f"""
import packed_input as P
P.filter_nonzero(7, dst_dir={str(tmp_path / 'nz')!r})
try:
    P.filter_nonzero(7, dst_dir={str(tmp_path / 'nz')!r})
    print("OVERWROTE")
except BaseException as e:
    print("REFUSED", type(e).__name__)
""")
    assert p.returncode == 0 and "REFUSED" in out and "OVERWROTE" not in out, out[-3000:]


@needs_data
def test_a_nonzero_file_refuses_a_zero_coefficient(tmp_path):
    p, out = _py(tmp_path, f"""
import shutil, struct
import packed_input as P
from bootstrap_rules.fgraphs import COEFF_DECODE
path, n = P.filter_nonzero(7, dst_dir={str(tmp_path / 'nz')!r})
bad = {str(tmp_path / 'bad.pkl0')!r}
shutil.copy(path, bad)
zero = [i for i, ch in enumerate(sorted(COEFF_DECODE)) if Fraction(COEFF_DECODE[ch]) == 0]
assert len(zero) == 1
raw = bytearray(open(bad, "rb").read())
sizes = struct.unpack_from("<6Q", raw, 24)
raw[72 + sizes[0] + sizes[1] + 5] = zero[0]          # row 5's coefficient byte := the zero code
open(bad, "wb").write(raw)
try:
    P.PackedLoop(bad)
    print("ACCEPTED")
except ValueError as e:
    print("REFUSED", e)
""")
    assert p.returncode == 0 and "REFUSED" in out and "ACCEPTED" not in out, out[-3000:]


@needs_data
def test_write_subset_writes_the_listed_rows(tmp_path):
    """E-NEG's corrupted input is made by this writer: the even-position rows of the
    nonzero loop-7 file (64 of 127), with its own index."""
    p, out = _py(tmp_path, f"""
import packed_input as P
path, n = P.filter_nonzero(7, dst_dir={str(tmp_path / 'nz')!r})
nz = P.PackedLoop(str(path))
import os
os.makedirs({str(tmp_path / 'half')!r})
dst = {str(tmp_path / 'half' / 'loop_7.pkl0')!r}
P.write_subset(str(path), list(range(0, nz.n, 2)), dst, P.NZ_MAGIC)
h = P.PackedLoop(dst)
assert h.n == 64 and h.nonzero_only
assert all(h.digest(k) == nz.digest(2 * k) and h.coeffs[k] == nz.coeffs[2 * k] for k in range(h.n))
P.PackedIndex(P.ensure_index(7, directory={str(tmp_path / 'half')!r}), h)
print("SUBSETOK")
""")
    assert p.returncode == 0 and "SUBSETOK" in out, out[-3000:]


@needs_data
def test_build_nonzero_from_the_parquet_equals_the_filtered_file(tmp_path):
    p, out = _py(tmp_path, f"""
import packed_input as P
a, na = P.filter_nonzero(8, dst_dir={str(tmp_path / 'nz')!r})
b, nb, rep = P.build_nonzero(8, dst_dir={str(tmp_path / 'pq')!r})
assert na == nb == 1060 and rep == {{}}
assert open(a, "rb").read() == open(b, "rb").read()
print("PQOK")
""")
    assert p.returncode == 0 and "PQOK" in out, out[-3000:]


@needs_data
def test_build_nonzero_carries_a_value_vector_and_refuses_what_was_not_listed(tmp_path):
    p, out = _py(tmp_path, f"""
import os, packed_input as P
from bootstrap_rules.fgraphs import COEFF_DECODE
ref, n = P.filter_nonzero(8, dst_dir={str(tmp_path / 'nz')!r})
nz = P.PackedLoop(str(ref))
vals = {{nz.digest(k).hex(): nz.coeffs[k] for k in range(nz.n)}}
d0 = nz.digest(3).hex()
alpha = sorted({{Fraction(COEFF_DECODE[c]) for c in COEFF_DECODE}} - {{Fraction(0), vals[d0]}})
v2 = alpha[0]
T = {str(tmp_path)!r}
def tsv(name, m):
    path = os.path.join(T, name)
    with open(path, "w") as fh:
        for d, v in m.items():
            fh.write(f"{{d}}\\t{{v}}\\n")
    return path
def attempt(tag, values, differ=()):
    try:
        out = P.build_nonzero(8, dst_dir=os.path.join(T, "b_" + tag), values=values, expect_differ=differ)
        print(tag, "BUILT")
        return out
    except BaseException as e:
        print(tag, "REFUSED", type(e).__name__)
# (a) the published values themselves
pa, na, ra = attempt("a", tsv("a.tsv", vals))
assert ra == {{}} and open(pa, "rb").read() == open(ref, "rb").read()
# (b) one value changed and listed
chg = dict(vals); chg[d0] = v2
pb, nb, rb = attempt("b", tsv("b.tsv", chg), (d0,))
assert set(rb) == {{d0}} and P.PackedLoop(str(pb)).coeffs[3] == v2
# (c) changed, not listed; (d) listed, not changed
attempt("c", tsv("c.tsv", chg))
attempt("d", tsv("d.tsv", vals), (d0,))
# (e) a digest missing; (f) an extra digest; (g) a zero value; (h) outside the alphabet
m = dict(vals); del m[d0]; attempt("e", tsv("e.tsv", m))
m = dict(vals); m["00" * 16] = Fraction(1); attempt("f", tsv("f.tsv", m))
m = dict(vals); m[d0] = Fraction(0); attempt("g", tsv("g.tsv", m), (d0,))
m = dict(vals); m[d0] = Fraction(1, 1234567); attempt("h", tsv("h.tsv", m), (d0,))
""")
    assert p.returncode == 0, out[-3000:]
    got = dict(re.findall(r"^([a-h]) (BUILT|REFUSED)", out, re.M))
    assert got == {"a": "BUILT", "b": "BUILT", "c": "REFUSED", "d": "REFUSED", "e": "REFUSED",
                   "f": "REFUSED", "g": "REFUSED", "h": "REFUSED"}, out[-3000:]


@needs_data
def test_build_nonzero_reads_the_values_from_a_released_file(tmp_path):
    # the release format (README "Data"): one nonzero f-graph per row, here in the reverse order of the parquet
    p, out = _py(tmp_path, f"""
import os, pyarrow as pa, pyarrow.parquet as pq, packed_input as P
from bootstrap_rules.datasets import iter_rows, split_numerators
from bootstrap_rules.fgraphs import COEFF_DECODE
T = {str(tmp_path)!r}
ref, n = P.filter_nonzero(8, dst_dir=os.path.join(T, "nz"))
nz = P.PackedLoop(str(ref))
rows = [[dial, num, Fraction(COEFF_DECODE[ch])] for dial, cs, ns in iter_rows(8)
        for num, ch in zip(split_numerators(ns), cs) if Fraction(COEFF_DECODE[ch]) != 0]
assert len(rows) == nz.n == 1060 and all(rows[k][2] == nz.coeffs[k] for k in range(nz.n))
d0 = nz.digest(3).hex()
v2 = sorted({{Fraction(COEFF_DECODE[c]) for c in COEFF_DECODE}} - {{Fraction(0), rows[3][2]}})[0]
def release(name, rs):
    path = os.path.join(T, name + ".parquet")
    rs = rs[::-1]
    pq.write_table(pa.table({{"Dial": [r[0] for r in rs], "Numerator": [r[1] for r in rs],
                             "coeff_num": pa.array([r[2].numerator for r in rs], pa.int32()),
                             "coeff_den": pa.array([r[2].denominator for r in rs], pa.int32())}}), path)
    return path
def attempt(tag, values, differ=()):
    try:
        out = P.build_nonzero(8, dst_dir=os.path.join(T, "b_" + tag), values=values, expect_differ=differ)
        print(tag, "BUILT")
        return out
    except BaseException as e:
        print(tag, "REFUSED", type(e).__name__)
# (a) the published values: the filtered file, byte for byte
pa_, na, ra = attempt("a", release("a", rows))
assert ra == {{}} and open(pa_, "rb").read() == open(ref, "rb").read()
# (b) one value changed and listed: the file a TSV of the same values builds
chg = [list(r) for r in rows]; chg[3][2] = v2
pb, nb, rb = attempt("b", release("b", chg), (d0,))
with open(os.path.join(T, "b.tsv"), "w") as fh:
    for k, r in enumerate(chg):
        fh.write(f"{{nz.digest(k).hex()}}\\t{{r[2]}}\\n")
pt, nt, rt = attempt("t", os.path.join(T, "b.tsv"), (d0,))
assert rb == rt == {{d0: (str(rows[3][2]), str(v2))}} and open(pb, "rb").read() == open(pt, "rb").read()
# (c) changed, not listed; (d) a row missing; (e) a row twice
attempt("c", release("c", chg))
attempt("d", release("d", rows[:-1]))
attempt("e", release("e", rows + rows[:1]))
""")
    assert p.returncode == 0, out[-3000:]
    got = dict(re.findall(r"^([a-t]) (BUILT|REFUSED)", out, re.M))
    assert got == {"a": "BUILT", "b": "BUILT", "t": "BUILT", "c": "REFUSED", "d": "REFUSED", "e": "REFUSED"}, out[-3000:]


# ------------------------------------------------------------------ NZ-2: the readers

_SETUP = """
import packed_input as P, pipeline_prototype as pp
full = P.PackedLoop(str(P.PACKED_DIR / "loop_7.pkl0"))
fidx = P.PackedIndex(P.ensure_index(7), full)
path, n = P.filter_nonzero(7, dst_dir=NZD)
nz = P.PackedLoop(str(path))
nidx = P.PackedIndex(P.ensure_index(7, directory=NZD), nz)
zero_rows = [i for i in range(full.n) if full.coeffs[i] == 0]
nonzero_rows = [i for i in range(full.n) if full.coeffs[i] != 0]
assert zero_rows and nonzero_rows
ABSENT = bytes(16)
assert fidx.find(ABSENT) < 0
"""


@needs_data
def test_prev_coeff_reads_a_miss_as_zero_only_under_the_nonzero_input(tmp_path):
    p, out = _py(tmp_path, f"NZD = {str(tmp_path / 'nz')!r}\n" + _SETUP + """
# the full input: today's lookup, a miss raises
pp._G.update(dlm1=full, idx_prev=fidx)
pp._G.pop("prev_nonzero", None); pp._G.pop("prev_audit", None)
assert all(pp._prev_coeff(full.digest(i)) == full.coeffs[i] for i in range(full.n))
try:
    pp._prev_coeff(ABSENT); print("FULL-MISS-ACCEPTED")
except KeyError:
    pass
assert not pp._PREV_STATS                      # nothing is counted under the full input
# the nonzero input: every full-file graph reads its coefficient, zeros by the miss
pp._G.update(dlm1=nz, idx_prev=nidx, prev_nonzero=True)
assert all(pp._prev_coeff(full.digest(i)) == full.coeffs[i] for i in range(full.n))
assert pp._prev_coeff(ABSENT) == 0
assert pp._PREV_STATS["nz_hit"] == len(nonzero_rows)
assert pp._PREV_STATS["nz_zero"] == len(zero_rows) + 1
print("SEMOK")
""")
    assert p.returncode == 0 and "SEMOK" in out and "FULL-MISS-ACCEPTED" not in out, out[-3000:]


@needs_data
def test_the_audit_refuses_what_the_full_file_contradicts(tmp_path):
    p, out = _py(tmp_path, f"NZD = {str(tmp_path / 'nz')!r}\n" + _SETUP + """
pp._G.update(dlm1=nz, idx_prev=nidx, prev_nonzero=True, prev_audit=(full, fidx))
pp._PREV_STATS.clear()
assert all(pp._prev_coeff(full.digest(i)) == full.coeffs[i] for i in range(full.n))
assert pp._PREV_STATS["nz_audited"] == full.n == pp._PREV_STATS["nz_hit"] + pp._PREV_STATS["nz_zero"]
def expect_refusal(tag, d):
    try:
        pp._prev_coeff(d); print(tag, "PASSED")
    except RuntimeError as e:
        print(tag, "REFUSED" if "NZ audit" in str(e) else "OTHER", e)
# (1) a digest that is not a loop-7 f-graph at all
expect_refusal("absent", ABSENT)
# (2) a nonzero graph missing from the nonzero file (its lookup misses)
d_nz = full.digest(nonzero_rows[0])
class Hole:
    def __init__(self, idx, hole): self.idx, self.hole = idx, hole
    def find(self, d): return -1 if d == self.hole else self.idx.find(d)
    def __getitem__(self, d):
        r = self.find(d)
        if r < 0: raise KeyError(d)
        return r
    def __len__(self): return len(self.idx)
pp._G["idx_prev"] = Hole(nidx, d_nz)
expect_refusal("hole", d_nz)
# (3) a hit whose coefficient disagrees with the full file
pp._G["idx_prev"] = nidx
class Shifted:
    nonzero_only = True
    def __init__(self, pk, k): self.pk, self.k, self.n, self.loop = pk, k, pk.n, pk.loop
    @property
    def coeffs(self):
        pk, k = self.pk, self.k
        class C:
            def __getitem__(s, i): return pk.coeffs[i] + (1 if i == k else 0)
            def __len__(s): return pk.n
        return C()
    def __len__(self): return self.n
pp._G["dlm1"] = Shifted(nz, 0)
expect_refusal("wrongvalue", nz.digest(0))
""")
    assert p.returncode == 0, out[-3000:]
    got = dict(re.findall(r"^(absent|hole|wrongvalue) (\w+)", out, re.M))
    assert got == {"absent": "REFUSED", "hole": "REFUSED", "wrongvalue": "REFUSED"}, out[-3000:]


def test_oracle_conflicts_are_refusals_not_asserts():
    import inspect
    import pipeline_prototype as pp
    src = inspect.getsource(pp._oracle)
    assert "assert " not in src, "an assert vanishes under -O; the conflicts must be refusals"
    assert "descent conflict" in src and "INHERIT/ZERO conflict" in src and "raise " in src
    assert "_prev_coeff(" in src
    for f in (pp._open_job_normal, pp._open_job):
        assert "idx_prev" not in inspect.getsource(f) or "_prev_coeff(" in inspect.getsource(f)


# ------------------------------------------------------------------ NZ-3: the plumbing

def _cli(tmp_path, *extra, **env_extra):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
           "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep", "--presat",
           "--budget=0", f"--shard-dir={tmp_path / 'x'}", f"--emit={tmp_path / 'x.tsv'}", "--out-tag=x", *extra]
    p = subprocess.run(cmd, cwd=ROOT, env=_env(tmp_path, **env_extra), capture_output=True, text=True,
                       timeout=600)
    return p, p.stdout + p.stderr


def test_the_cli_refuses_an_unknown_input_kind(tmp_path):
    p, out = _cli(tmp_path, "--input=bogus")
    assert p.returncode != 0 and "unknown argument" not in out, out[-3000:]
    assert "full" in out and "nonzero" in out, out[-3000:]


def test_the_audit_needs_the_nonzero_input(tmp_path):
    p, out = _cli(tmp_path, "--input-audit")
    assert p.returncode != 0 and "unknown argument" not in out, out[-3000:]
    assert "--input-audit" in out and "nonzero" in out, out[-3000:]


@needs_data
def test_a_missing_nonzero_file_is_refused_legibly(tmp_path):
    (tmp_path / "nz").mkdir()
    p, out = _cli(tmp_path, "--input=nonzero")
    assert p.returncode != 0 and "unknown argument" not in out, out[-3000:]
    assert "loop_7.pkl0" in out and str(tmp_path / "nz") in out, out[-3000:]
    assert not (tmp_path / "x").exists(), "a refused launch must not create the run directory"


@needs_data
def test_a_full_file_under_the_nonzero_kind_is_refused(tmp_path):
    import shutil
    (tmp_path / "nz").mkdir()
    shutil.copy(FULL / "loop_7.pkl0", tmp_path / "nz" / "loop_7.pkl0")
    p, out = _cli(tmp_path, "--input=nonzero")
    assert p.returncode != 0 and "unknown argument" not in out, out[-3000:]
    assert "PKLNZ001" in out or "nonzero" in out, out[-3000:]
    assert not (tmp_path / "x").exists(), "a refused launch must not create the run directory"


def test_the_nonzero_directory_is_pinned():
    assert "BOOTSTRAP_RULES_PACKED_NZ_DIR" in sh.PINNED_ENV


# ------------------------------------------------------------------ slow: L = 8 end to end

def _run(tmp_path, tag, *extra):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
           "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep", "--presat",
           "--presat-audit", "--budget=0", f"--shard-dir={tmp_path / ('op_' + tag)}",
           f"--emit={tmp_path / ('emit_' + tag + '.tsv')}", f"--out-tag={tag}", *extra]
    p = subprocess.run(cmd, cwd=ROOT, env=_env(tmp_path), capture_output=True, text=True, timeout=3600)
    return p, p.stdout + p.stderr


@pytest.mark.slow
@needs_data
def test_L8_nonzero_input_with_the_audit_equals_the_full_input(tmp_path):
    p, out = _py(tmp_path, f"""
import packed_input as P
P.filter_nonzero(7, dst_dir={str(tmp_path / 'nz')!r})
P.ensure_index(7, directory={str(tmp_path / 'nz')!r})
print("BUILT")
""")
    assert p.returncode == 0 and "BUILT" in out, out[-3000:]
    pf, of = _run(tmp_path, "full")
    pn, on = _run(tmp_path, "nz", "--input=nonzero", "--input-audit")
    for p_, o_ in ((pf, of), (pn, on)):
        assert p_.returncode == 0 and "P(L) owner-resident: EXACT" in o_, o_[-3000:]
    sf = re.search(r"^SHAS: .*$", of, re.M).group(0)
    sn = re.search(r"^SHAS: .*$", on, re.M).group(0)
    assert sf == sn
    assert (tmp_path / "emit_full.tsv").read_bytes() == (tmp_path / "emit_nz.tsv").read_bytes()
    rf = json.loads((tmp_path / "op_full" / "run.json").read_text())
    rn = json.loads((tmp_path / "op_nz" / "run.json").read_text())
    assert "kind" not in rf["input"] and "audit" not in rf["input"]
    assert rn["input"]["kind"] == "nonzero" and rn["input"]["audit"]["name"] == "loop_7.pkl0"
    tot = {"nz_hit": 0, "nz_zero": 0, "nz_audited": 0}
    for side, run in (("full", tmp_path / "op_full"), ("nz", tmp_path / "op_nz")):
        for m in run.glob("round*/*/shard*.a*/manifest.json"):
            kc = json.loads(m.read_text())["projection"].get("kpath_counts") or {}
            if side == "full":
                assert not any(k.startswith("nz_") for k in kc), m
            else:
                for k in tot:
                    tot[k] += kc.get(k, 0)
    assert tot["nz_hit"] > 0 and tot["nz_zero"] > 0, tot
    assert tot["nz_audited"] == tot["nz_hit"] + tot["nz_zero"], tot
