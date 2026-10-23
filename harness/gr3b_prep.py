"""gpu_rewrite GR-3b: the native residue pass's inputs and the gate's populations (GR3b_PREREG.md).

    python gr3b_prep.py nzprev <L> <out>                 the nonzero loop-(L-1) table (production's prev_coeffs):
                                                         NZPREV01 | u64 loop | u64 count | (digest 16 B, V int32)
                                                         sorted by digest, V = 2^16 c (a non-dyadic c refuses)
    python gr3b_prep.py nonmap <loop> <outdir>           the dataset graphs of <loop> that are NOT among G-1's
                                                         3-connected records: graphs_<loop>.bin (R-a: 256-byte
                                                         slots: digest 16 B, n, m, m x (a, b, mult int8), 1-based)
                                                         and survey_<loop>.bin (R-c: residue.py's 192-byte non-map
                                                         records, adjacency only; graphs with > 55 entries counted)
    python gr3b_prep.py pairs <loop> <out> [--classes=0,2,...] [--procs=N]
                                                         R-c: every DT orbit of every 3-connected <loop> graph
                                                         (G-1's records, highlight_orbits' rep) whose G-2 class is
                                                         in --classes, as residue.py's 196-byte pair blocks
    python gr3b_prep.py oracle <loop> <stride> <out>     R-c: every <stride>-th G-1 record of <loop>
    python gr3b_prep.py index <loop> <stride> <nfake> <out>  R-c: every <stride>-th digest of <loop> + <nfake> others
"""
import hashlib
import json
import mmap
import os
import struct
import sys
from fractions import Fraction

os.environ["BOOTSTRAP_RULES_ENGINE"] = "nauty"      # production's digests are the nauty engine's
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
G1 = os.environ.get("PL_G1", os.path.join(os.environ.get("N4_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")), "g1"))
PACKED = f"{ROOT}/data/packed_loops_c1"
REC = 192


def packed(L):
    fh = open(f"{PACKED}/loop_{L}.pkl0", "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:8] != b"PKLOOP02":
        raise SystemExit(f"loop_{L}.pkl0 is not a PKLOOP02 file")
    loop, n = struct.unpack_from("<QQ", mm, 8)
    sizes = struct.unpack_from("<6Q", mm, 24)
    off, cuts = 72, []
    for s in sizes:
        cuts.append((off, off + s))
        off += s
    if loop != L or off != len(mm):
        raise SystemExit(f"loop_{L}.pkl0: a malformed header")
    return n, mm[cuts[2][0]:cuts[2][1]], mm[cuts[3][0]:cuts[3][1]]


def nzprev(L, out):
    sys.path.insert(0, f"{ROOT}/src")
    from bootstrap_rules.fgraphs import COEFF_DECODE
    tab = [Fraction(COEFF_DECODE[ch]) for ch in sorted(COEFF_DECODE)]     # packed_input's coefficient alphabet
    n, cidx, digs = packed(L - 1)
    rows = []
    for i in range(n):
        c = tab[cidx[i]]
        if c == 0:
            continue
        V = c * 65536
        if V.denominator != 1 or not -2 ** 31 <= V < 2 ** 31:
            raise SystemExit(f"loop {L - 1} graph {i}: coefficient {c} is not an int32 multiple of 2^-16")
        rows.append((digs[16 * i:16 * i + 16], int(V)))
    rows.sort()
    for a, b in zip(rows, rows[1:]):
        if a[0] >= b[0]:
            raise SystemExit("two nonzero graphs share a digest")
    with open(out, "wb") as f:
        f.write(b"NZPREV01" + struct.pack("<QQ", L - 1, len(rows)))
        for d, V in rows:
            f.write(d + struct.pack("<i", V))
    print(json.dumps({"L": L, "loop": L - 1, "graphs": n, "nonzero": len(rows),
                      "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()}))


def nonmap(L, outdir):
    sys.path.insert(0, f"{ROOT}/src")
    sys.path.insert(0, f"{ROOT}/scripts")
    from packed_input import PackedLoop
    n, _, digs = packed(L)
    kept = set()
    with open(f"{G1}/loop_{L}.dig", "rb") as f:
        b = f.read()
    for o in range(0, len(b), 16):
        kept.add(b[o:o + 16])
    pk = PackedLoop(f"{PACKED}/loop_{L}.pkl0")
    os.makedirs(outdir, exist_ok=True)
    ga, sv, over = bytearray(), bytearray(), 0
    count = 0
    for i in range(n):
        d = bytes(digs[16 * i:16 * i + 16])
        if d in kept:
            continue
        fg = pk.fgraphs[i]
        adj = sorted(fg.adj.items())
        if len(adj) > 79:
            raise SystemExit(f"loop {L} graph {i}: {len(adj)} entries exceed the 256-byte slot")
        slot = bytearray(256)
        slot[0:16] = d
        slot[16], slot[17] = fg.n, len(adj)
        for k, ((a, bb), m) in enumerate(adj):
            slot[18 + 3 * k:21 + 3 * k] = struct.pack("<BBb", a, bb, m)
        ga += slot
        count += 1
        if len(adj) > 55:
            over += 1
            continue
        r = bytearray(REC)
        r[0], r[1] = 0, 0xFE
        r[2:18] = d
        r[23], r[24] = fg.n, len(adj)
        for k, ((a, bb), m) in enumerate(adj):
            r[25 + 3 * k:28 + 3 * k] = struct.pack("<BBb", a, bb, m)
        sv += r
    open(f"{outdir}/graphs_{L}.bin", "wb").write(bytes(ga))
    open(f"{outdir}/survey_{L}.bin", "wb").write(bytes(sv))
    print(json.dumps({"loop": L, "graphs": n, "g1_records": len(kept), "non3": count,
                      "survey_records": len(sv) // REC, "over_55_entries": over}))


def _pairs_job(args):
    L, start, end, classes = args
    os.environ["BOOTSTRAP_RULES_ENGINE"] = "nauty"
    sys.path.insert(0, HERE)
    import residue as R
    from bootstrap_rules.highlights import highlight_orbits
    out, cnt = bytearray(), {}
    with open(f"{G1}/loop_{L}.rec", "rb") as f:
        f.seek(start * REC)
        data = f.read((end - start) * REC)
    for o in range(0, len(data), REC):
        r = data[o:o + REC]
        if r[0] == 0:
            continue
        F = R.rec_to_fg(r)
        for ob in highlight_orbits(F, "double_triangle")[1]:
            shared, wings = ob.rep
            u, v = sorted(shared)
            w1, w2 = sorted(wings)
            img = R.pinch_double_triangle(F, (frozenset((u, v)), frozenset((w1, w2))))
            c = R.fclass(img.fg, img.apex, img.wings)[0]
            cnt[c] = cnt.get(c, 0) + 1
            if c in classes:
                out += r + bytes((u - 1, v - 1, w1 - 1, w2 - 1))
    return bytes(out), cnt


def pairs(L, out, classes, procs):
    from multiprocessing import Pool
    n = os.path.getsize(f"{G1}/loop_{L}.rec") // REC
    step = max(1, n // (procs * 8))
    jobs = [(L, s, min(n, s + step), classes) for s in range(0, n, step)]
    total, blob = {}, bytearray()
    with Pool(procs) as p:
        for b, cnt in p.imap(_pairs_job, jobs):
            blob += b
            for k, v in cnt.items():
                total[k] = total.get(k, 0) + v
    open(out, "wb").write(bytes(blob))
    print(json.dumps({"loop": L, "drivers": n, "orbits_by_class": {str(k): total[k] for k in sorted(total)},
                      "selected_classes": sorted(classes), "pairs": len(blob) // 196}))


def oracle(L, stride, out):
    with open(f"{G1}/loop_{L}.rec", "rb") as f:
        data = f.read()
    sel = b"".join(data[o:o + REC] for o in range(0, len(data), REC * stride) if data[o] != 0)
    open(out, "wb").write(sel)
    print(json.dumps({"loop": L, "stride": stride, "records": len(sel) // REC}))


def index(L, stride, nfake, out):
    n, _, digs = packed(L)
    real = [bytes(digs[16 * i:16 * i + 16]) for i in range(0, n, stride)]
    allset = None
    fake, k = [], 0
    while len(fake) < nfake:
        d = hashlib.blake2b(b"gr3b-index-%d" % k, digest_size=16).digest()
        k += 1
        if allset is None:
            allset = {bytes(digs[16 * i:16 * i + 16]) for i in range(n)}
        if d not in allset:
            fake.append(d)
    open(out, "wb").write(b"".join(real + fake))
    print(json.dumps({"loop": L, "stride": stride, "real": len(real), "fake": len(fake)}))


def main():
    a = sys.argv[1:]
    opt = dict(x[2:].split("=", 1) for x in a if x.startswith("--"))
    a = [x for x in a if not x.startswith("--")]
    if a[0] == "nzprev":
        nzprev(int(a[1]), a[2])
    elif a[0] == "nonmap":
        nonmap(int(a[1]), a[2])
    elif a[0] == "pairs":
        classes = {int(x) for x in opt.get("classes", "0,2,3,4,5,6,7").split(",")}
        pairs(int(a[1]), a[2], classes, int(opt.get("procs", os.cpu_count())))
    elif a[0] == "oracle":
        oracle(int(a[1]), int(a[2]), a[3])
    elif a[0] == "index":
        index(int(a[1]), int(a[2]), int(a[3]), a[4])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
