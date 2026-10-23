"""l13_memory NC (scientific_log/l13_memory/evidence/nc/PREREG_NC.md E4): the L = 13
launch line, frozen with the pre-registration, before the code.

NC-1  `--accept-uncensused`: the explicit opt-in that lets --presat run with --no-census
      (it needs --presat, --no-census and --presat-audit); without it the B-9 refusal
      stands; with it the terminal record is CORE_CERTIFIED and says "uncensused".
NC-2  `triangle_closure.bind_input`: the loop-(L-1) input of the run, from NZ_DIR when the
      run's input record says "nonzero", PACKED_DIR otherwise; name, size, sha256 and
      kind checked, any mismatch refused.
Slow: L = 8 -- the uncensused nonzero-input line against the censused full-input line
      (same four shas), then the triangle closure on each (the same solution, the same
      inject file and completed emit; the DT-less 8161b284 = -1).

Every test that opens a packed file or runs the pipeline does so in a subprocess under the
nauty engine (the shipped packed files are nauty-built), so the suite passes under both.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data" / "packed_loops_c1"
needs_data = pytest.mark.skipif(not (FULL / "loop_7.pkl0").exists(), reason="needs data/packed_loops_c1/loop_7.pkl0")
PRELUDE = f"import sys\nsys.path[:0] = [{str(ROOT / 'scripts')!r}, {str(ROOT / 'src')!r}]\n"


def _env(tmp_path, **extra):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BOOTSTRAP_RULES_", "PIPELINE_", "SLURM_"))}
    env.pop("PYTHONOPTIMIZE", None)
    return dict(env, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0",
                BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
                BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"),
                BOOTSTRAP_RULES_PACKED_NZ_DIR=str(tmp_path / "nz"), **extra)


def _py(tmp_path, code, timeout=900):
    p = subprocess.run([sys.executable, "-c", PRELUDE + code], cwd=ROOT, env=_env(tmp_path),
                       capture_output=True, text=True, timeout=timeout)
    return p, p.stdout + p.stderr


def _cli(tmp_path, *extra):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
           "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep", "--budget=0",
           f"--shard-dir={tmp_path / 'x'}", f"--emit={tmp_path / 'x.tsv'}", "--out-tag=x", *extra]
    p = subprocess.run(cmd, cwd=ROOT, env=_env(tmp_path), capture_output=True, text=True, timeout=600)
    return p, p.stdout + p.stderr


# ------------------------------------------------------------------ NC-1: the opt-in

def test_accept_uncensused_needs_presat(tmp_path):
    p, out = _cli(tmp_path, "--no-census", "--accept-uncensused")
    assert p.returncode != 0 and "unknown argument" not in out, out[-3000:]
    assert "--accept-uncensused" in out and "--presat" in out, out[-3000:]
    assert not (tmp_path / "x").exists()


def test_accept_uncensused_needs_no_census(tmp_path):
    p, out = _cli(tmp_path, "--presat", "--presat-audit", "--accept-uncensused")
    assert p.returncode != 0 and "unknown argument" not in out, out[-3000:]
    assert "--accept-uncensused" in out and "--no-census" in out, out[-3000:]
    assert not (tmp_path / "x").exists()


def test_accept_uncensused_needs_the_audit(tmp_path):
    p, out = _cli(tmp_path, "--presat", "--no-census", "--accept-uncensused")
    assert p.returncode != 0 and "unknown argument" not in out, out[-3000:]
    assert "--accept-uncensused" in out and "--presat-audit" in out, out[-3000:]
    assert not (tmp_path / "x").exists()


def test_presat_without_the_census_and_without_the_opt_in_is_still_refused(tmp_path):
    p, out = _cli(tmp_path, "--presat", "--presat-audit", "--no-census")
    assert p.returncode != 0, out[-3000:]
    assert "no --emit or --no-census" in out, out[-3000:]          # the B-9 refusal, its tested phrase
    assert "--accept-uncensused" in out, out[-3000:]               # and the hint to the opt-in
    assert not (tmp_path / "x").exists()


def test_the_opt_in_passes_the_presat_checks(tmp_path):
    """With the opt-in the --presat checks pass: the launch is refused only later, by the
    missing nonzero input (an empty NZ_DIR), and creates no run directory."""
    (tmp_path / "nz").mkdir()
    p, out = _cli(tmp_path, "--presat", "--presat-audit", "--no-census", "--accept-uncensused", "--input=nonzero")
    assert p.returncode != 0 and "unknown argument" not in out, out[-3000:]
    assert "no --emit or --no-census" not in out and "does not exist" in out, out[-3000:]
    assert not (tmp_path / "x").exists()


# ------------------------------------------------------------------ NC-2: the triangle closure's input

_RUN = """
import hashlib, os, shutil
import packed_input as P, triangle_closure as TC
NZD = {nzd!r}
path, n = P.filter_nonzero(7, dst_dir=NZD)
full = P.PACKED_DIR / "loop_7.pkl0"
def rec(p, kind=None):
    r = {{"name": "loop_7.pkl0", "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(),
         "bytes": os.path.getsize(p)}}
    if kind:
        r["kind"] = kind
    return {{"loop": 8, "input": r}}
def attempt(tag, rj):
    try:
        pth, dl = TC.bind_input(rj, 8)
        print(tag, "BOUND", pth, dl.nonzero_only)
    except TC.Refusal as e:
        print(tag, "REFUSED", e)
"""


@needs_data
def test_bind_input_picks_the_directory_by_kind(tmp_path):
    p, out = _py(tmp_path, _RUN.format(nzd=str(tmp_path / "nz")) + """
attempt("nz", rec(path, "nonzero"))
attempt("full", rec(full))
""")
    assert p.returncode == 0, out[-3000:]
    assert re.search(rf"^nz BOUND {re.escape(str(tmp_path / 'nz' / 'loop_7.pkl0'))} True$", out, re.M), out[-3000:]
    assert re.search(rf"^full BOUND {re.escape(str(FULL / 'loop_7.pkl0'))} False$", out, re.M), out[-3000:]


@needs_data
def test_bind_input_refuses_a_sha_mismatch(tmp_path):
    p, out = _py(tmp_path, _RUN.format(nzd=str(tmp_path / "nz")) + """
attempt("nzkind_fullsha", rec(full, "nonzero"))      # the record names the full file's bytes
attempt("fullkind_nzsha", rec(path))                 # the record names the nonzero file's bytes
""")
    assert p.returncode == 0, out[-3000:]
    got = dict(re.findall(r"^(nzkind_fullsha|fullkind_nzsha) (\w+)", out, re.M))
    assert got == {"nzkind_fullsha": "REFUSED", "fullkind_nzsha": "REFUSED"}, out[-3000:]


@needs_data
def test_bind_input_refuses_a_kind_the_file_does_not_have(tmp_path):
    """The sha matches (a FULL file sits in NZ_DIR and the record names it) but the record
    says "nonzero": the file's magic decides, and the kind check refuses."""
    p, out = _py(tmp_path, _RUN.format(nzd=str(tmp_path / "nz")) + """
os.makedirs(NZD + "_full")
shutil.copy(full, NZD + "_full/loop_7.pkl0")
P.NZ_DIR = P.Path(NZD + "_full")
attempt("magic", rec(NZD + "_full/loop_7.pkl0", "nonzero"))
""")
    assert p.returncode == 0, out[-3000:]
    assert re.search(r"^magic REFUSED", out, re.M), out[-3000:]


# ------------------------------------------------------------------ slow: L = 8 end to end

def _run(tmp_path, tag, *extra):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
           "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep", "--presat",
           "--presat-audit", "--budget=0", f"--shard-dir={tmp_path / ('op_' + tag)}",
           f"--emit={tmp_path / ('emit_' + tag + '.tsv')}", f"--out-tag={tag}", *extra]
    p = subprocess.run(cmd, cwd=ROOT, env=_env(tmp_path), capture_output=True, text=True, timeout=3600)
    return p, p.stdout + p.stderr


def _tc(tmp_path, tag):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "triangle_closure.py"), "8",
           f"--run={tmp_path / ('op_' + tag)}", "--as-unknown=20", "--procs=4",
           f"--out={tmp_path / ('tc_' + tag + '.json')}", f"--inject-out={tmp_path / ('inj_' + tag + '.tsv')}",
           f"--emit-out={tmp_path / ('emitc_' + tag + '.tsv')}"]
    p = subprocess.run(cmd, cwd=ROOT, env=_env(tmp_path), capture_output=True, text=True, timeout=3600)
    return p, p.stdout + p.stderr


@pytest.mark.slow
@needs_data
def test_L8_the_uncensused_nonzero_line_and_its_triangle_closure(tmp_path):
    p, out = _py(tmp_path, f"""
import packed_input as P
P.filter_nonzero(7, dst_dir={str(tmp_path / 'nz')!r})
print("BUILT")
""")
    assert p.returncode == 0 and "BUILT" in out, out[-3000:]
    pf, of = _run(tmp_path, "full")
    pu, ou = _run(tmp_path, "unc", "--input=nonzero", "--no-census", "--accept-uncensused", "--no-truth")
    for p_, o_ in ((pf, of), (pu, ou)):
        assert p_.returncode == 0 and "P(L) owner-resident: EXACT" in o_, o_[-3000:]
    assert "P(L) SELF-CONSISTENT" in ou
    assert re.search(r"^SHAS: .*$", of, re.M).group(0) == re.search(r"^SHAS: .*$", ou, re.M).group(0)
    assert (tmp_path / "emit_full.tsv").read_bytes() == (tmp_path / "emit_unc.tsv").read_bytes()
    assert (tmp_path / "op_full" / "CERTIFIED.json").exists()
    assert (tmp_path / "op_unc" / "CORE_CERTIFIED.json").exists() and not (tmp_path / "op_unc" / "CERTIFIED.json").exists()
    rec = json.loads((tmp_path / "op_unc" / "CORE_CERTIFIED.json").read_text())
    assert rec["kind"] == "CORE_CERTIFIED" and rec["reasons"] == [] and rec["census"] is None
    assert rec["uncensused"] is True and rec["input"]["kind"] == "nonzero"
    assert "uncensused" not in json.loads((tmp_path / "op_full" / "CERTIFIED.json").read_text())
    res = {}
    for tag in ("full", "unc"):
        p_, o_ = _tc(tmp_path, tag)
        assert p_.returncode == 0 and "SOLVED" in o_ and "NOT SOLVED" not in o_, o_[-3000:]
        res[tag] = json.loads((tmp_path / f"tc_{tag}.json").read_text())
    assert (tmp_path / "inj_full.tsv").read_bytes() == (tmp_path / "inj_unc.tsv").read_bytes()
    assert (tmp_path / "emitc_full.tsv").read_bytes() == (tmp_path / "emitc_unc.tsv").read_bytes()
    for k in ("unknowns", "rank", "n_equations", "control", "dtless_generated", "used_known_values"):
        assert res["full"][k] == res["unc"][k], k
    dt = {h: u["value"] for h, u in res["unc"]["unknowns"].items() if u["kind"] == "dtless"}
    assert dt == {"8161b284a4b41d2faae236492c4b2471": "-1"}
    assert res["unc"]["input"]["kind"] == "nonzero"
