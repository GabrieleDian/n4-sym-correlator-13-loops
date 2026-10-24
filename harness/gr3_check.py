"""gpu_rewrite GR-3: the gates G3-a ... G3-e (GR3_PREREG.md) on plrun's output.

    python gr3_check.py <L> --out=<plrun outdir> [--other=<outdir of the other build>]
  G3-a  the emit = the certified vector graph by graph; every nonzero dataset graph discovered except the DT-less ones
        (no double triangle: `dt_counts`), which are exactly the missing; 0 outside the dataset; indices distinct
  G3-b  the recorded --presat counts (GR3_REFERENCE.md), barrier by barrier
  G3-c  Fraction certification of every record with the final values (exact integers: sum V_t M/a_t == rhsV M/rden)
  G3-d  the run's counters: 0 errors, 0 collisions, audit failed 0
  G3-e  (--other) emit.bin, records.bin, barriers.jsonl without its wall fields: byte-identical
"""
import hashlib
import json
import os
import re
import struct
import sys
from math import gcd

import numpy as np
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/harness/probes/g3")
from g3_prep import ctab, packed  # noqa: E402

BF = f"{ROOT}/data/barren_fibres"
EXPECT = {
    8: dict(d0=(1508, 839), r0=(14561, 6796, 774, 199, 575, 9674), sweeps=[170, 12, 2, 0], dend=(0, 1059, 1123, 2466),
            det=[], P=None, audit=(1059, 14697, 6597, 10120, 0), final=(2466, 1123)),
    9: dict(d0=(16430, 9139), r0=(189941, 76061, 10799, 3109, 7690, 117937), sweeps=[5, 0], dend=(54, 10525, 11881, 27234),
            det=[669, 8], P=None, audit=(10525, 186504, 72934, 121824, 0), final=(27911, 11923)),
    10: dict(d0=(209221, 113320), r0=(2646237, 985525, 131130, 39416, 91714, 1603566), sweeps=[16723, 1483, 0],
             dend=(1561, 136432, 159712, 358557), det=[22208, 3269, 588, 230, 28], P=(1, 0),
             audit=(136433, 2734271, 945746, 1703298, 0), final=(384880, 162993)),
    11: dict(d0=(3093793, 1690722), r0=(43395714, 14558312, 2112941, 694555, 1418386, 25340422), sweeps=[177676, 926, 0],
             dend=(49770, 2048258, 2507063, 5385336), det=[799736, 159147, 32520, 7514, 1476, 463, 173, 194], P=(3, 0),
             audit=(2048261, 45675457, 13857745, 27291990, 0), final=(6386559, 2661047)),
}
EMIT = np.dtype([("idx", "<i8"), ("stat", "u1"), ("dropped", "u1"), ("known", "u1"), ("pad", "u1"), ("val", "<i4"),
                 ("born", "<i4"), ("valued", "<i4")])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def barriers(out):
    rows = [json.loads(x) for x in open(f"{out}/barriers.jsonl")]
    return rows


def counts(rows):
    by = {}
    d0 = next(r for r in rows if r.get("tag") == "d0")
    r0 = next(r for r in rows if r.get("tag") == "r0")
    by["d0"] = (d0["records"], d0["new_inherit_nz"])
    by["r0"] = (r0["contributions"], r0["items"], r0["failed"], r0["pulled"], r0["via_row"], r0["balanced"])
    by["sweeps"] = [r["records"] for r in rows if re.fullmatch(r"s\d+", r.get("tag", ""))]
    e = next(r for r in rows if r.get("tag") == "phase_d_end")
    by["dend"] = (e["undetermined"], e["nonzero"], e["registered"], e["opened"])
    by["det"] = [r["records"] for r in rows if re.fullmatch(r"det\d+", r.get("tag", ""))]
    pc = [r for r in rows if re.fullmatch(r"p\d+-close", r.get("tag", ""))]
    pp = [r for r in rows if re.fullmatch(r"p\d+", r.get("tag", ""))]
    by["P"] = None if not pc and not pp else ((pc[0]["drivers"], pc[0]["contributions"]) if pc and not pp else "productive")
    a = next(r for r in rows if r.get("tag") == "audit")
    by["audit"] = (a["drivers"], a["contributions"], a["items"], a["keys"], a["failed"])
    last = [r for r in rows if "n_opened" in r][-1]
    by["final"] = (last["n_opened"], last["n_registered"])
    return by


def dt_counts(L, cert):
    """per graph of the packed loop-L file: 0 iff it has no double triangle (the DT-less graphs, which the cusp rule
    cannot reach), read from the research dataset's graphs_L<L>.parquet (shape_n_fibres) when present, else decided
    directly for the nonzero graphs (the zero ones are never compared; they are given 1)"""
    path = f"{BF}/graphs_L{L}.parquet"
    if os.path.exists(path):
        gt = pq.read_table(path, columns=["graph", "shape_n_fibres"])
        nf = gt.column("shape_n_fibres").to_numpy()
        assert (gt.column("graph").to_numpy() == np.arange(len(nf))).all()
        return nf
    sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/scripts"]
    from bootstrap_rules.highlights import raw_double_triangles
    from packed_input import PACKED_DIR, PackedLoop
    pk = PackedLoop(str(PACKED_DIR / f"loop_{L}.pkl0"))
    nf = np.ones(len(cert), dtype=np.int64)
    for i in np.flatnonzero(cert != 0).tolist():
        nf[i] = len(raw_double_triangles(pk.fgraphs[i]))
    return nf


def main():
    L = int(sys.argv[1])
    opt = dict(x[2:].split("=", 1) for x in sys.argv[2:] if x.startswith("--"))
    out = opt["out"]
    s = json.load(open(f"{out}/summary.json"))
    res = {"L": L, "backend": s["backend"], "summary": {k: v for k, v in s.items() if k != "errors"}}
    em = np.fromfile(f"{out}/emit.bin", dtype=EMIT)
    # ---- G3-a
    _, cidx, _ = packed(L)
    tab = ctab()
    cert = np.array([int(tab[c] * 65536) for c in range(len(tab))], dtype=np.int64)[cidx]
    nf = dt_counts(L, cert)
    inds = em["idx"]
    a = {"discovered": int(len(em)), "outside_dataset": int((inds < 0).sum()),
         "indices_distinct": bool(len(np.unique(inds)) == len(inds)), "unvalued": int((em["known"] == 0).sum())}
    ok = inds >= 0
    a["values_differing"] = int((em["val"][ok].astype(np.int64) != cert[inds[ok]]).sum())
    a["dropped_with_nonzero_certified"] = int(((em["dropped"] == 1) & ok & (cert[np.maximum(inds, 0)] != 0)).sum())
    nzset = set(np.flatnonzero(cert != 0).tolist())
    disc = set(inds[ok].tolist())
    missing = nzset - disc
    dtless = set(np.flatnonzero((cert != 0) & (nf == 0)).tolist())
    a.update(nonzero_dataset=len(nzset), nonzero_discovered=len(nzset & disc), missing=len(missing),
             dtless_nonzero=len(dtless), missing_equals_dtless=missing == dtless)
    a_ok = a["outside_dataset"] == 0 and a["indices_distinct"] and a["unvalued"] == 0 and a["values_differing"] == 0 \
        and a["dropped_with_nonzero_certified"] == 0 and a["missing_equals_dtless"]
    res["G3a"] = {"PASS" if a_ok else "FAIL": a}
    # ---- G3-b
    got = counts(barriers(out))
    exp = EXPECT[L]
    b = {k: {"run": got[k], "recorded": exp[k]} for k in exp}
    b_ok = all((tuple(got[k]) if isinstance(got[k], (list, tuple)) else got[k]) ==
               (tuple(exp[k]) if isinstance(exp[k], (list, tuple)) else exp[k]) for k in exp)
    res["G3b"] = {"PASS" if b_ok else "FAIL": b}
    # ---- G3-c: exact certification of every record
    val = {int(i): int(v) for i, v in zip(inds.tolist(), em["val"].tolist())}
    known = {int(i): int(k) for i, k in zip(inds.tolist(), em["known"].tolist())}
    data = open(f"{out}/records.bin", "rb").read()
    # the files are the ones the run wrote: their sizes and BLAKE2b-256 against summary.json's outputs
    bound = {}
    for f in ("emit.bin", "records.bin"):
        rec = (s.get("outputs") or {}).get(f) or {}
        raw = data if f == "records.bin" else open(f"{out}/{f}", "rb").read()
        bound[f] = rec.get("bytes") == len(raw) and rec.get("blake2b256") == hashlib.blake2b(raw, digest_size=32).hexdigest()
    o, nrec, bad, unval = 0, 0, 0, 0
    while o < len(data):
        nt, rv, rd = struct.unpack_from("<iqi", data, o)
        o += 16
        terms = [struct.unpack_from("<qi", data, o + 12 * t) for t in range(nt)]
        o += 12 * nt
        M = rd
        for _, at in terms:
            M = M * at // gcd(M, at)
        lhs = 0
        for g, at in terms:
            if not known.get(g, 0):
                unval += 1
            lhs += val.get(g, 0) * (M // at)
        bad += lhs != rv * (M // rd)
        nrec += 1
    c = {"records": nrec, "summary_records": s["records"], "unbalanced": bad, "unvalued_terms": unval,
         "outputs_bound": bound}
    # every record the run wrote: a records.bin cut at a record boundary, or with another equation in place of one,
    # would certify other equations
    res["G3c"] = {"PASS" if bad == 0 and unval == 0 and nrec > 0 and nrec == s["records"] and all(bound.values())
                  else "FAIL": c}
    # ---- G3-d
    d = {"errors": int(sum(s["errors"])), "hash_collisions": s["hash_collisions"], "audit_failed": s["audit_failed"],
         "graphs_not_in_dataset": s["graphs_not_in_dataset"]}
    res["G3d"] = {"PASS" if all(v == 0 for v in d.values()) else "FAIL": d}
    # ---- G3-e
    def blob(dd):
        lines = [re.sub(r', "wall": [0-9.]+', "", x) for x in open(f"{dd}/barriers.jsonl")]
        return {"emit.bin": sha(open(f"{dd}/emit.bin", "rb").read()), "records.bin": sha(open(f"{dd}/records.bin", "rb").read()),
                "barriers.jsonl (no wall)": sha("".join(lines).encode())}
    mine = blob(out)
    res["sha256"] = mine
    if "other" in opt:
        theirs = blob(opt["other"])
        same = {k: mine[k] == theirs[k] for k in mine}
        res["G3e"] = {"PASS" if all(same.values()) else "FAIL": same}
    gates = [k for k in res if k.startswith("G3")]
    res["verdict"] = "PASS" if all("PASS" in res[k] for k in gates) else "FAIL"
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
