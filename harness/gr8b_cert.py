"""gpu_rewrite GR-8b (GR8B_PREREG.md §4): the exact certification of a plrun output directory, streamed --
gr7_cert.py rewritten for L = 13 (the owner's choice, PLAN.md §3.4: parallel exact Python, independent of the engine).

    python gr8b_cert.py <plrun outdir> [--procs=N] [--out=<json>]

Every record of records.bin (nterms i32, rhsV i64, rden i32, then nterms x (index i64, a i32)) is checked with the
run's own final values (emit.bin, by index; negative indices included), exactly as gr7_cert.py does:
    sum_t V_t * (M / a_t) == rhsV * (M / rden),   M = lcm(rden, a_1, ..., a_n),   in Python integers.
What changes is the memory: records.bin is memory-mapped by each worker (never read whole), emit.bin is memory-mapped
and turned into two dense arrays (int32 value, u8 known), and the split comes from plrun's sidecar records.idx (the
offset of every 2^18-th record). The sidecar is verified, not trusted: chunk i is parsed from its offset and must end
EXACTLY at chunk i+1's offset (or the file's end) after exactly `every` records (the last chunk: the rest). Chunk 0
starts at 0, a record boundary, so by induction every offset is one: every byte of records.bin is parsed once, in the
sequential parse's records. Without a sidecar (GR-7's outputs) the offsets come from a sequential scan, as gr7_cert.py.
PASS iff the records parsed = summary.json's "records", 0 unbalanced, 0 unvalued terms. The json carries the sha256 of
emit.bin, records.bin, summary.json (and records.idx when present), which gr8b_adapt.py run --certified binds.
"""
import hashlib
import json
import mmap
import os
import struct
import sys
import time
from math import gcd
from multiprocessing import get_context

import numpy as np

EMIT = np.dtype([("idx", "<i8"), ("stat", "u1"), ("dropped", "u1"), ("known", "u1"), ("pad", "u1"), ("val", "<i4"),
                 ("born", "<i4"), ("valued", "<i4")])
G = {}     # fork-shared: the values by index, the records' path


class Refusal(Exception):
    pass


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def scan_starts(mm, every):
    """GR-7's sequential scan (no sidecar): the offset of every `every`-th record, and the record count"""
    out, o, n, end = [], 0, 0, len(mm)
    unpack = struct.Struct("<i").unpack_from
    while o < end:
        if n % every == 0:
            out.append(o)
        o += 16 + 12 * unpack(mm, o)[0]
        n += 1
    if o != end:
        raise Refusal(f"records.bin: the last record runs past the end ({o} > {end})")
    return out, n


def read_sidecar(path, size):
    """records.idx: PLRIDX01 | n_records i64 | every i64 | n_offsets i64 | offsets i64[]"""
    raw = open(path, "rb").read()
    if len(raw) < 32 or raw[:8] != b"PLRIDX01":
        raise Refusal(f"{path}: not a PLRIDX01 sidecar")
    nrec, every, noff = struct.unpack_from("<qqq", raw, 8)
    if len(raw) != 32 + 8 * noff or every < 1 or noff != (nrec + every - 1) // every:
        raise Refusal(f"{path}: {len(raw)} bytes for {noff} offsets of {nrec} records every {every}")
    offs = list(struct.unpack_from(f"<{noff}q", raw, 32))
    if noff and offs[0] != 0:
        raise Refusal(f"{path}: the first offset is {offs[0]}, not 0")
    if any(b <= a for a, b in zip(offs, offs[1:])) or (offs and offs[-1] >= size):
        raise Refusal(f"{path}: the offsets are not increasing inside records.bin ({size} bytes)")
    return offs, nrec, every


def work(task):
    """one chunk [a, b): parse `want` records (None: up to b), check each; -> (records, bad, unvalued, first bad end,
    the offset where the parse ended)"""
    a, b, want = task
    val, known = G["val"], G["known"]
    base, n = G["base"], len(G["val"])
    fh = open(G["records"], "rb")
    buf = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    head = struct.Struct("<iqi").unpack_from
    term = struct.Struct("<qi").unpack_from
    end = len(buf)
    o, nrec, bad, unval, first_bad = a, 0, 0, 0, None
    while (o < b) if want is None else (nrec < want):
        if o + 16 > end:
            break
        nt, rv, rd = head(buf, o)
        if nt < 0 or o + 16 + 12 * nt > end:
            o = end + 1                                 # a record past the end: the tiling check refuses
            break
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
    buf.close()
    fh.close()
    return nrec, bad, unval, first_bad, o


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    if len(args) != 1:
        raise SystemExit(__doc__)
    out = os.path.abspath(args[0])
    procs = int(opt.get("procs", os.cpu_count() or 1))
    t0 = time.time()
    s = json.load(open(f"{out}/summary.json"))
    em = np.memmap(f"{out}/emit.bin", dtype=EMIT, mode="r")
    n_emit = len(em)
    # the dense value arrays, built a block at a time from the mapped emit
    lo, hi = None, None
    B = 1 << 24
    for i in range(0, n_emit, B):
        x = em["idx"][i:i + B]
        lo = int(x.min()) if lo is None else min(lo, int(x.min()))
        hi = int(x.max()) if hi is None else max(hi, int(x.max()))
    if n_emit == 0:
        raise Refusal("emit.bin is empty")
    base, top = lo, hi
    val = np.zeros(top - base + 1, dtype=np.int32)
    known = np.zeros(top - base + 1, dtype=np.uint8)
    seen = np.zeros(top - base + 1, dtype=np.uint8)
    for i in range(0, n_emit, B):
        blk = em[i:i + B]
        j = blk["idx"] - base
        if seen[j].any() or len(np.unique(j)) != len(j):
            raise Refusal("emit.bin: indices not distinct")
        seen[j] = 1
        val[j] = blk["val"]
        known[j] = blk["known"]
    del seen
    rpath = f"{out}/records.bin"
    size = os.path.getsize(rpath)
    side = f"{out}/records.idx"
    if os.path.exists(side):
        offs, nrec_side, every = read_sidecar(side, size)
        source = "records.idx (verified by tiling)"
    else:
        fh = open(rpath, "rb")
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) if size else b""
        every = 1 << 18
        offs, nrec_side = scan_starts(mm, every)
        if size:
            mm.close()
        fh.close()
        source = "a sequential scan"
    G.update(val=val, known=known, base=base, records=rpath)
    bounds = offs + [size]
    tasks = [(bounds[i], bounds[i + 1], every if i + 1 < len(offs) else nrec_side - every * (len(offs) - 1))
             for i in range(len(offs))]
    t1 = time.time()
    with get_context("fork").Pool(procs) as pool:
        parts = pool.map(work, tasks, chunksize=1)
    tiling = all(p[0] == t[2] and p[4] == t[1] for p, t in zip(parts, tasks))
    got = sum(p[0] for p in parts)
    bad = sum(p[1] for p in parts)
    unval = sum(p[2] for p in parts)
    fb = next((p[3] for p in parts if p[3] is not None), None)
    res = {"programme": "gpu_rewrite GR-8b gr8b_cert.py (gr7_cert.py streamed)", "out": out, "records": got,
           "records_index": nrec_side, "summary_records": s["records"], "unbalanced": bad, "unvalued_terms": unval,
           "first_unbalanced_end_offset": fb, "discovered": int(n_emit), "procs": procs, "chunks": len(tasks),
           "split": source, "tiling": tiling,
           "sha256": {"emit.bin": sha256_file(f"{out}/emit.bin"), "records.bin": sha256_file(rpath),
                      "summary.json": sha256_file(f"{out}/summary.json")},
           "wall_s": {"load": round(t1 - t0, 1), "check": round(time.time() - t1, 1)}}
    if os.path.exists(side):
        res["sha256"]["records.idx"] = sha256_file(side)
    # GR-8d (the GR-8b review's finding 1): the checkpoint segments the final export names, hashed now (their exported
    # prefixes), so the adapter can bind the export's slots to this certification
    ejp = f"{out}/export/final/export.json"
    if os.path.exists(ejp):
        ej = json.load(open(ejp))
        seg = {}
        for k in ("graphs_seg", "recs_seg"):
            if k in ej:
                h = hashlib.blake2b(digest_size=16)
                left = ej[k]["bytes"]
                with open(ej[k]["path"], "rb") as fh:
                    while left > 0:
                        b = fh.read(min(1 << 24, left))
                        if not b:
                            raise Refusal(f"{ej[k]['path']} is shorter than {ej[k]['bytes']} bytes")
                        h.update(b); left -= len(b)
                seg[k] = {"bytes": ej[k]["bytes"], "blake2b128": h.hexdigest()}
        res["segments"] = seg
    if not tiling:
        bad_chunks = [i for i, (p, t) in enumerate(zip(parts, tasks)) if not (p[0] == t[2] and p[4] == t[1])]
        res["tiling_failed_chunks"] = bad_chunks[:10]
    res["verdict"] = "PASS" if (tiling and got == nrec_side == s["records"] and bad == 0 and unval == 0 and got > 0) \
        else "FAIL"
    txt = json.dumps(res, indent=1)
    if "out" in opt:
        open(opt["out"], "w").write(txt + "\n")
    print(txt)
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refusal as e:
        print(f"gr8b_cert: REFUSED -- {e}", file=sys.stderr)
        sys.exit(2)
