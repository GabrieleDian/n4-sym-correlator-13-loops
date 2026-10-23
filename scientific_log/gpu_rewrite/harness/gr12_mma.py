"""gpu_rewrite GR-12, check F (GR12_PREREG.md section 3): a sample of an f_graph_<L>.parquet opened with the paper's
correlator_tools.m (reported, not gated).

    python gr12_mma.py --file=<parquet> --out-dir=<dir> [--package=<correlator_tools.m>] [--sample=300]

Needs `math` on PATH (`module load mathematica/14.3`, CLUSTER_GUIDE.md section 2). The package is copied with its
load-time `checkLocalData` (a download from Hugging Face) commented out. The sample: every row with an extended
coefficient character, up to 100 rows with the letter q, and rows spread evenly over the file. Each row is rendered as
the package's graph string `dial|coefficients|numerators`, the trivial numerator as a single space (as the authors
wrote it: `StringSplit` drops an empty last field). The script asks the package for every row's coefficients (with the
unpatched `coefficientDecodingRule` first, the positive control, then extended by COEFF_DECODE_EXT), numerators,
dials and faces, and compares: every coefficient a number and equal to the file's, the numerator and vertex counts,
V - E + F = 2 from the package's own faces.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [f"{ROOT}/src"]
from bootstrap_rules.fgraphs import COEFF_DECODE_ALL, COEFF_DECODE_EXT  # noqa: E402

PKG = f"{ROOT}/litterature/arXiv-2503.15593v1/anc/correlator_tools.m"


def mfrac(v):
    return f"({v.numerator}/{v.denominator})" if v.denominator != 1 else f"({v.numerator})"


def main(argv):
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    import pyarrow.parquet as pq
    path, out = o["file"], o["out_dir"] if "out_dir" in o else o["out-dir"]
    k = int(o.get("sample", 300))
    os.makedirs(out, exist_ok=False)
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    step = max(1, n // k)
    take, ext_rows, q_rows = [], 0, 0
    i = 0
    for b in pf.iter_batches(batch_size=200_000):
        t = b.to_pydict()
        for dial, cs, ns in zip(t["Dial"], t["Coefficients"], t["Numerators"]):
            e = any(ch in COEFF_DECODE_EXT for ch in cs)
            q = "q" in dial and q_rows < 100
            if e or q or i % step == 0:
                take.append((dial, cs, ns))
                ext_rows += e
                q_rows += q
            i += 1
    with open(os.path.join(out, "sample.txt"), "w") as f:
        for dial, cs, ns in take:
            nums = ";".join(x if x else " " for x in ns.split(";"))
            f.write(f"{dial}|{cs}|{nums}\n")
    with open(os.path.join(out, "expected.txt"), "w") as f:
        for dial, cs, ns in take:
            vals = ",".join(mfrac(COEFF_DECODE_ALL[ch]) for ch in cs)
            f.write(f"{{{{{vals}}},{len(ns.split(';'))},{len(dial.split(','))}}}\n")
    src = open(o.get("package", PKG)).read().split("\n")
    hit = [j for j, line in enumerate(src) if line.strip() in ("checkLocalData", "checkLocalData;")]
    if len(hit) != 1:
        raise SystemExit(f"the package's load-time checkLocalData line: {len(hit)} found, 1 expected")
    src[hit[0]] = "(* " + src[hit[0]] + " *)"
    open(os.path.join(out, "ct_nodl.m"), "w").write("\n".join(src))
    ext = ", ".join(f'"{ch}" -> {mfrac(v)}' for ch, v in sorted(COEFF_DECODE_EXT.items()))
    wl = f'''Get[FileNameJoin[{{Directory[], "ct_nodl.m"}}]];
lines = ReadList["sample.txt", String];
out[k_, v_] := WriteString[$Output, k, " ", ToString[v], "\n"];
exp = ToExpression /@ ReadList["expected.txt", String];
u = Flatten[graphCoefficients[lines]];
out["N", Length[lines]];
out["UNPATCHED_STRINGS", Count[u, _String]];
coefficientDecodingRule = Join[coefficientDecodingRule, Association[{ext}]];
c = graphCoefficients[lines];
out["PATCHED_NONNUMBER", Count[Flatten[c], x_ /; Not[NumberQ[x]]]];
out["COEFF_EQUAL", Count[Transpose[{{c, exp[[All, 1]]}}], {{a_, a_}}]];
nm = graphNumerators[lines];
out["NUMCOUNT_EQUAL", Count[Transpose[{{Length /@ nm, exp[[All, 2]]}}], {{a_, a_}}]];
dl = graphDials[lines];
out["VERTS_EQUAL", Count[Transpose[{{Length /@ dl, exp[[All, 3]]}}], {{a_, a_}}]];
fc = graphFaces[lines];
eu = MapThread[#1 - #2 + Length[Join @@ #3] &, {{Length /@ dl, (Total[Length /@ #]/2) & /@ dl, fc}}];
out["EULER2", Count[eu, 2]];
out["Q_ROWS", Count[dl, d_ /; MemberQ[Flatten[d], "q"]]];
'''
    open(os.path.join(out, "check.wl"), "w").write(wl)
    r = subprocess.run(["math", "-noprompt", "-script", "check.wl"], cwd=out, capture_output=True, text=True,
                       timeout=3600)
    open(os.path.join(out, "math.out"), "w").write(r.stdout + "\n--- stderr\n" + r.stderr)
    got = dict(re.findall(r"^([A-Z_0-9]+) (\d+)$", r.stdout, re.M))
    got = {k2: int(v) for k2, v in got.items()}
    N = len(take)
    q_taken = sum("q" in dial for dial, _, _ in take)   # the sample's rows with q: every row at 17 vertices
    ok = (r.returncode == 0 and got.get("N") == N and got.get("PATCHED_NONNUMBER") == 0
          and got.get("COEFF_EQUAL") == N and got.get("NUMCOUNT_EQUAL") == N and got.get("VERTS_EQUAL") == N
          and got.get("EULER2") == N and got.get("Q_ROWS") == q_taken
          and (got.get("UNPATCHED_STRINGS", 0) > 0) == (ext_rows > 0))
    rep = {"programme": "gpu_rewrite GR-12 check F", "file": path, "rows_sampled": N, "rows_extended": ext_rows,
           "rows_q": q_rows, "rows_q_sampled": q_taken, "math_exit": r.returncode, "math": got,
           "result": "PASS" if ok else "FAIL",
           "positive_control": "the unpatched rule leaves an extended character as a string" if ext_rows else
           "no extended character in the sample: the control is vacuous here"}
    json.dump(rep, open(os.path.join(out, "F.json"), "w"), indent=1)
    print(json.dumps(rep))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
