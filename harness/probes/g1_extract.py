"""gpu_feasibility G-1: the population as flat fixed-size records, aligned to the production nauty digests.

Population (PLAN.md §5, G-1): every dataset f-graph whose solid graph is 3-connected at L = 5..11 (G-0's bitset
test), and the nonzero f-graphs at L = 12. One 192-byte record per f-graph, in dataset order (rows, then numerators):

    byte 0      n
    byte 1      nd: number of dashed factors, multiplicity counted (x[a,b]^2 is two entries)
    byte 2      L
    byte 3      0
    4..23       deg[v] for v < n (solid degree), zero-padded (n <= 20)
    24..131     the clockwise rotation system, vertex by vertex, 0-based neighbours (2E <= 108)
    132..191    the dashed factors as sorted 0-based pairs (u < v), one pair per factor (nd <= 30)

Beside it, `loop_<L>.dig`: the production 16-byte digest of each record's graph, read from the repo's packed input
(`data/packed_loops_c1` PKLOOP02 for L = 6..11, `data/packed_loops_nz` PKLNZ001 for L = 12; L = 5 has no packed file
and is digested here with `symmetry.graph_key` + `canonical.cert_digest` under the engine named in the env).
ALIGNMENT is verified, not assumed: the rotation region of the packed file is rebuilt from the parquet for EVERY
graph of the loop and must be byte-identical, and `--sample` graphs per loop are re-digested here and must equal the
packed digest at the same index (which also names the engine that produced the packed digests).

    python g1_extract.py <L> [<L> ...] --out=DIR [--sample=200] [--procs=8]
"""
import json
import os
import random
import struct
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bootstrap_rules.fgraphs import COEFF_DECODE, parse_numerator  # noqa: E402
from kappa_census import masks, three_connected  # noqa: E402

REC = 192
DATA = f"{ROOT}/data/f_graphs"
PACKED = {L: f"{ROOT}/data/packed_loops_c1/loop_{L}.pkl0" for L in range(6, 12)}
PACKED[12] = f"{ROOT}/data/packed_loops_nz/loop_12.pkl0"


def rot_of(dial):
    return [[ord(ch) - 97 for ch in f] for f in dial.split(",")]


def record(L, rot, num):
    n = len(rot)
    dashed = []
    for (i, j), m in sorted(parse_numerator(num).items()):
        dashed += [(i - 1, j - 1)] * m
    nbr = [w for r in rot for w in r]
    assert n <= 20 and len(nbr) <= 108 and len(dashed) <= 30
    b = bytearray(REC)
    b[0], b[1], b[2] = n, len(dashed), L
    b[4:4 + n] = bytes(len(r) for r in rot)
    b[24:24 + len(nbr)] = bytes(nbr)
    b[132:132 + 2 * len(dashed)] = bytes(x for p in dashed for x in p)
    return bytes(b)


def pack_rot(rot):
    """scripts/packed_input._pack_rot of the 1-based rotation: [n, deg, nbrs..., deg, nbrs...]."""
    out = bytearray([len(rot)])
    for r in rot:
        out.append(len(r))
        out.extend(w + 1 for w in r)
    return bytes(out)


def work(args):
    L, dials, coeffs, nums = args
    k3 = three_connected(masks(dials))
    recs, keep, rots = [], [], []
    for d, c, x, k in zip(dials, coeffs, nums, k3):
        rot = rot_of(d)
        pr = pack_rot(rot)
        for ch, num in zip(c, x.split(";")):
            nonzero = COEFF_DECODE[ch] != 0
            if L == 12:
                if not nonzero:
                    continue
                rots.append(pr)          # the NZ packed file holds exactly the nonzero graphs
                keep.append(True)
                recs.append(record(L, rot, num))
                continue
            rots.append(pr)              # the full packed file holds every graph
            keep.append(bool(k))
            if k:
                recs.append(record(L, rot, num))
    return b"".join(recs), np.array(keep, dtype=bool), b"".join(rots), int((~k3).sum())


def batches(L, size=50_000):
    pf = pq.ParquetFile(f"{DATA}/f_graph_{L}.parquet")
    for b in pf.iter_batches(columns=["Dial", "Coefficients", "Numerators"], batch_size=size):
        yield L, b.column(0).to_pylist(), b.column(1).to_pylist(), b.column(2).to_pylist()


def packed_regions(path):
    import mmap
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    magic = mm[:8]
    loop, n = struct.unpack_from("<QQ", mm, 8)
    sizes = struct.unpack_from("<6Q", mm, 24)
    off, cuts = 72, []
    for s in sizes:
        cuts.append((off, off + s))
        off += s
    assert off == len(mm), (off, len(mm))
    return mm, magic, loop, n, cuts


def redigest(L, rows_nums):
    """Production digests recomputed here for (dial, numerator) pairs."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.graph import fgraph_from_row
    from bootstrap_rules.symmetry import ENGINE, graph_key
    return ENGINE, [cert_digest(graph_key(fgraph_from_row(d, x))[0]) for d, x in rows_nums]


def main():
    Ls = [int(x) for x in sys.argv[1:] if not x.startswith("--")]
    opt = dict(x[2:].split("=") for x in sys.argv[1:] if x.startswith("--"))
    out, procs, sample = opt["out"], int(opt.get("procs", 8)), int(opt.get("sample", 200))
    os.makedirs(out, exist_ok=True)
    for L in Ls:
        t0 = time.time()
        recf = open(f"{out}/loop_{L}.rec", "xb")
        keep_all, rots_all, non3 = [], [], 0
        with Pool(procs) as p:
            for recs, keep, rots, nn3 in p.imap(work, batches(L)):
                recf.write(recs)
                keep_all.append(keep)
                rots_all.append(rots)
                non3 += nn3
        recf.close()
        keep = np.concatenate(keep_all)
        N = int(keep.sum())
        assert os.path.getsize(f"{out}/loop_{L}.rec") == N * REC
        # the (dial, numerator) of chosen graphs, by their index in the packed file's order (streamed by batch)
        def pairs_at(idx):
            want, got, i, w = sorted(idx), {}, 0, 0
            pf = pq.ParquetFile(f"{DATA}/f_graph_{L}.parquet")
            for b in pf.iter_batches(columns=["Dial", "Coefficients", "Numerators"], batch_size=50_000):
                for d, c, x in zip(b.column(0).to_pylist(), b.column(1).to_pylist(), b.column(2).to_pylist()):
                    for ch, num in zip(c, x.split(";")):
                        if L != 12 or COEFF_DECODE[ch] != 0:
                            while w < len(want) and want[w] == i:
                                got[i] = (d, num)
                                w += 1
                            i += 1
            assert i == len(keep), (i, len(keep))
            return [got[j] for j in idx]

        meta = {"L": L, "graphs_in_packed_order": len(keep), "population": N, "non3_rows": non3, "rec_bytes": REC}
        rng = random.Random(1000 + L)
        if L in PACKED:
            mm, magic, loop, n, cuts = packed_regions(PACKED[L])
            assert loop == L and n == len(keep), (loop, n, len(keep))
            rot_ok = mm[cuts[1][0]:cuts[1][1]] == b"".join(rots_all)
            digs = np.frombuffer(mm[cuts[3][0]:cuts[3][1]], dtype=np.uint8).reshape(n, 16)
            digs[keep].tofile(f"{out}/loop_{L}.dig")
            idx = sorted(rng.sample(range(n), min(sample, n)))
            pairs = pairs_at(idx)
            engine, mine = redigest(L, pairs)
            dig_ok = sum(bytes(digs[i]) == m for i, m in zip(idx, mine))
            meta.update(packed=PACKED[L], magic=magic.decode(), rot_region_identical=bool(rot_ok),
                        digest_sample=len(idx), digest_sample_equal=dig_ok, sample_engine=engine)
        else:
            pairs = pairs_at(list(range(len(keep))))
            engine, mine = redigest(L, pairs)
            np.frombuffer(b"".join(m for m, kk in zip(mine, keep) if kk), dtype=np.uint8).tofile(
                f"{out}/loop_{L}.dig")
            meta.update(packed=None, digests_computed_here=len(mine), sample_engine=engine)
        meta["seconds"] = round(time.time() - t0, 1)
        with open(f"{out}/loop_{L}.meta.json", "w") as fh:
            json.dump(meta, fh, indent=1)
        print(json.dumps(meta), flush=True)
        # the records must be the packed file's graphs, digest for digest: G-3 binds coefficients through the digests
        if L in PACKED and not (rot_ok and dig_ok == len(idx)):
            for f in (f"{out}/loop_{L}.rec", f"{out}/loop_{L}.dig"):
                if os.path.exists(f):
                    os.rename(f, f + ".unverified")
            raise SystemExit(f"loop {L}: the records do not align with {PACKED[L]} (rotations identical {bool(rot_ok)}, "
                             f"digests {dig_ok} of {len(idx)}); the outputs are kept as .unverified")


if __name__ == "__main__":
    main()
