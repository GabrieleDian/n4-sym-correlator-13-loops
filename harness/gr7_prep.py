"""gpu_rewrite GR-7 (GR7_PREREG.md §1): the L = 12 inputs of plrun, from G-1's verified records.

    python gr7_prep.py <out dir> [--g1=$N4_WORK/g1]
    python gr7_prep.py nzsub <g3 dir of L <= 11> <out dir> [--drop-one]
          G7-g / ND-1: a copy of a full-dataset input directory whose cur.* keeps the NONZERO rows only (prev.*
          symlinked), with the cur.nonzero marker; --drop-one also removes the first nonzero row (ND-1)

  prev.rec / prev.val / prev.idx   the NONZERO loop-11 graphs (G-1's records, data/packed_loops_c1 values); every
                                   nonzero row of the packed file must have a record
  cur.rec (a symlink to G-1's loop_12.rec) / cur.idx / cur.val
                                   the nonzero loop-12 graphs of data/packed_loops_nz/loop_12.pkl0 (PKLNZ001): the
                                   dataset index is the NZ file's row
  cur.nonzero                      the marker of a nonzero-only dataset (plrun: a zero graph outside it is allowed)
  nzprev.bin                       the residue pass's nonzero loop-11 table (gr3b_prep.py nzprev 12)
  prep.json
"""
import hashlib
import json
import mmap
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, f"{ROOT}/harness/probes/g3")
from g3_prep import REC, SCALE, ctab, index_by_digest, load  # noqa: E402

NZ = f"{ROOT}/data/packed_loops_nz/loop_12.pkl0"


def nz_packed(path, L):
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:8] != b"PKLNZ001":
        raise SystemExit(f"{path}: not a PKLNZ001 file")
    loop, n = struct.unpack_from("<QQ", mm, 8)
    sizes = struct.unpack_from("<6Q", mm, 24)
    off, cuts = 72, []
    for s in sizes:
        cuts.append((off, off + s))
        off += s
    if loop != L or off != len(mm):
        raise SystemExit(f"{path}: a malformed header")
    cidx = np.frombuffer(mm[cuts[2][0]:cuts[2][1]], dtype=np.uint8)
    digs = mm[cuts[3][0]:cuts[3][1]]
    return n, cidx, np.frombuffer(digs, dtype=np.uint8).reshape(n, 16), hashlib.sha256(digs).hexdigest()


def nzsub(src, dst, drop_one):
    os.makedirs(dst, exist_ok=True)
    for f in ("prev.rec", "prev.val", "prev.idx"):
        if not os.path.lexists(f"{dst}/{f}"):
            os.symlink(os.path.realpath(f"{src}/{f}"), f"{dst}/{f}")
    rec = np.fromfile(f"{src}/cur.rec", dtype=np.uint8).reshape(-1, REC)
    idx = np.fromfile(f"{src}/cur.idx", dtype=np.int64)
    val = np.fromfile(f"{src}/cur.val", dtype=np.int32)
    keep = np.flatnonzero(val != 0)
    dropped = None
    if drop_one:
        dropped, keep = int(idx[keep[0]]), keep[1:]
    rec[keep].tofile(f"{dst}/cur.rec")
    idx[keep].tofile(f"{dst}/cur.idx")
    val[keep].tofile(f"{dst}/cur.val")
    meta = {"from": os.path.realpath(src), "rows": int(len(keep)), "of": int(len(val)), "dropped_index": dropped}
    open(f"{dst}/cur.nonzero", "w").write(json.dumps(meta) + "\n")
    print(json.dumps(meta))


def main():
    if sys.argv[1] == "nzsub":
        return nzsub(sys.argv[2], sys.argv[3], "--drop-one" in sys.argv)
    out = sys.argv[1]
    opt = dict(x[2:].split("=", 1) for x in sys.argv[2:] if x.startswith("--"))
    g1 = opt.get("g1", os.path.join(os.environ.get("N4_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")), "g1"))
    os.makedirs(out, exist_ok=True)
    L = 12
    tab = ctab()
    vals = [t * SCALE for t in tab]
    if any(v.denominator != 1 for v in vals):
        raise SystemExit("a coefficient is not a multiple of 2^-16")
    vint = np.array([int(v) for v in vals], dtype=np.int64)
    # ---- prev: the nonzero loop-11 graphs; every nonzero packed row must have a record
    prec, pidx, pval = load(L - 1, g1)
    from g3_prep import packed
    _, pcidx, _ = packed(L - 1)
    n_nz_packed = int((vint[pcidx] != 0).sum())
    nz = pval != 0
    if int(nz.sum()) != n_nz_packed:
        raise SystemExit(f"{int(nz.sum())} nonzero loop-11 records, the packed file has {n_nz_packed} nonzero rows")
    prec[nz].tofile(f"{out}/prev.rec")
    pval[nz].tofile(f"{out}/prev.val")
    pidx[nz].tofile(f"{out}/prev.idx")
    # ---- cur: G-1's loop-12 records against the NZ file
    n, cidx, digs, dsha = nz_packed(NZ, L)
    rdig = np.fromfile(f"{g1}/loop_12.dig", dtype=np.uint8).reshape(-1, 16)
    if len(rdig) != n:
        raise SystemExit(f"G-1 has {len(rdig)} loop-12 records, the NZ file {n} rows")
    idx = index_by_digest(digs, rdig)
    if len(np.unique(idx)) != n:
        raise SystemExit("two loop-12 records map to one NZ row")
    cval = vint[cidx[idx]]
    if (cval == 0).any() or np.abs(cval).max() >= 2 ** 31:
        raise SystemExit("a zero or an out-of-range value in the NZ file")
    rec_path = f"{g1}/loop_12.rec"
    if os.path.getsize(rec_path) != n * REC:
        raise SystemExit(f"{rec_path}: not {n} records")
    if os.path.lexists(f"{out}/cur.rec"):
        os.unlink(f"{out}/cur.rec")
    os.symlink(rec_path, f"{out}/cur.rec")
    idx.astype(np.int64).tofile(f"{out}/cur.idx")
    cval.astype(np.int32).tofile(f"{out}/cur.val")
    with open(f"{out}/cur.nonzero", "w") as fh:
        fh.write(json.dumps({"packed": NZ, "rows": int(n), "digest_region_sha256": dsha}) + "\n")
    # ---- the residue pass's table
    r = subprocess.run([sys.executable, f"{HERE}/gr3b_prep.py", "nzprev", str(L), f"{out}/nzprev.bin"], check=True,
                       capture_output=True, text=True)
    meta = {"L": L, "prev_nonzero": int(nz.sum()), "prev_records": len(prec), "cur_records": int(n), "cur": "nonzero",
            "cur_in_packed_order": bool((idx == np.arange(n)).all()), "scale": SCALE,
            "nzprev": json.loads(r.stdout.strip().splitlines()[-1])}
    with open(f"{out}/prep.json", "w") as fh:
        json.dump(meta, fh)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
