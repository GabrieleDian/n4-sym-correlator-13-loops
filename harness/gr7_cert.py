"""gpu_rewrite GR-7 (GR7_PREREG.md §4): the exact certification of a plrun output directory -- GR-3's G3-c, in parallel.

    python gr7_cert.py <plrun outdir> [--procs=N] [--out=<json>]

Every record of records.bin (nterms i32, rhsV i64, rden i32, then nterms x (index i64, a i32)) is checked with the
run's own final values (emit.bin, by index; the negative indices of a nonzero-only dataset included):
    sum_t V_t * (M / a_t) == rhsV * (M / rden),   M = lcm(rden, a_1, ..., a_n),   in Python integers (exact).
A term whose graph is absent from the emit or not valued there is counted as unvalued. PASS iff the records read =
summary.json's "records", 0 unbalanced, 0 unvalued terms. The json carries the sha256 of the files it read, which
gr4_adapt.py run --certified=<json> binds (GR-4's review, finding 2).
"""
import hashlib
import json
import os
import struct
import sys
import time
from math import gcd
from multiprocessing import get_context

import numpy as np

EMIT = np.dtype([("idx", "<i8"), ("stat", "u1"), ("dropped", "u1"), ("known", "u1"), ("pad", "u1"), ("val", "<i4"),
                 ("born", "<i4"), ("valued", "<i4")])
G = {}     # fork-shared: the records' bytes, the values by index


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def starts(buf, every):
    """the byte offset of every `every`-th record, and the record count"""
    out, o, n, end = [], 0, 0, len(buf)
    unpack = struct.Struct("<i").unpack_from
    while o < end:
        if n % every == 0:
            out.append(o)
        o += 16 + 12 * unpack(buf, o)[0]
        n += 1
    if o != end:
        raise SystemExit(f"records.bin: the last record runs past the end ({o} > {end})")
    return out, n


def work(task):
    a, b = task
    buf, base, val, known = G["buf"], G["base"], G["val"], G["known"]
    head = struct.Struct("<iqi").unpack_from
    term = struct.Struct("<qi").unpack_from
    o, nrec, bad, unval, first_bad = a, 0, 0, 0, None
    n = len(val)
    while o < b:
        nt, rv, rd = head(buf, o)
        o += 16
        terms = [term(buf, o + 12 * t) for t in range(nt)]
        o += 12 * nt
        M = rd
        for _, at in terms:
            M = M * at // gcd(M, at)
        lhs = 0
        for g, at in terms:
            i = g - base
            if i < 0 or i >= n or not known[i]:
                unval += 1
                continue
            lhs += int(val[i]) * (M // at)
        if lhs != rv * (M // rd):
            bad += 1
            if first_bad is None:
                first_bad = o
        nrec += 1
    return nrec, bad, unval, first_bad


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    out = os.path.abspath(args[0])
    procs = int(opt.get("procs", os.cpu_count() or 1))
    t0 = time.time()
    s = json.load(open(f"{out}/summary.json"))
    em = np.fromfile(f"{out}/emit.bin", dtype=EMIT)
    idx = em["idx"]
    if len(np.unique(idx)) != len(idx):
        raise SystemExit("emit.bin: indices not distinct")
    base, top = int(idx.min()), int(idx.max())
    val = np.zeros(top - base + 1, dtype=np.int64)
    known = np.zeros(top - base + 1, dtype=np.uint8)
    val[idx - base] = em["val"]
    known[idx - base] = em["known"]
    buf = open(f"{out}/records.bin", "rb").read()
    st, nrec = starts(buf, 1 << 18)
    G.update(buf=buf, base=base, val=val, known=known)
    bounds = st + [len(buf)]
    tasks = list(zip(bounds[:-1], bounds[1:]))
    t1 = time.time()
    with get_context("fork").Pool(procs) as pool:
        parts = pool.map(work, tasks, chunksize=1)
    got = sum(p[0] for p in parts)
    bad = sum(p[1] for p in parts)
    unval = sum(p[2] for p in parts)
    fb = next((p[3] for p in parts if p[3] is not None), None)
    res = {"programme": "gpu_rewrite GR-7 gr7_cert.py (G3-c in parallel)", "out": out, "records": got,
           "records_scanned": nrec, "summary_records": s["records"], "unbalanced": bad, "unvalued_terms": unval,
           "first_unbalanced_end_offset": fb, "discovered": int(len(em)), "procs": procs, "chunks": len(tasks),
           "sha256": {"emit.bin": sha256_file(f"{out}/emit.bin"), "records.bin": sha256_file(f"{out}/records.bin"),
                      "summary.json": sha256_file(f"{out}/summary.json")},
           "wall_s": {"load_and_scan": round(t1 - t0, 1), "check": round(time.time() - t1, 1)}}
    res["verdict"] = "PASS" if got == nrec == s["records"] and bad == 0 and unval == 0 and got > 0 else "FAIL"
    txt = json.dumps(res, indent=1)
    if "out" in opt:
        open(opt["out"], "w").write(txt + "\n")
    print(txt)
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
