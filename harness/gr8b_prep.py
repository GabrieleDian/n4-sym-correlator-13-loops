"""gpu_rewrite GR-8b (GR8B_PREREG.md §2): plrun's input directory for a run WITHOUT a loop-L dataset (L = 13's).

    python gr8b_prep.py g3none <L> <out> [--g1=$N4_WORK/g1]

  prev.rec / prev.val / prev.idx   the nonzero loop-(L-1) graphs: G-1's records (loop_<L-1>.rec / .dig) whose digest is
                                   a row of the nonzero file data/packed_loops_nz/loop_<L-1>.pkl0 (PKLNZ001), in G-1's
                                   order, valued V = 2^16 c from that file (prev.idx: the NZ row). Every NZ row must
                                   have exactly one record.
  nzprev.bin                       the residue pass's nonzero loop-(L-1) table (gr3b_prep.py's NZPREV01 layout), built
                                   from the same NZ file (at L = 13 there is no full loop-12 file)
  cur.none                         the marker: no loop-L dataset (plrun: every graph at -1 - its hash rank)
  prep.json
At L = 12 prev.rec, prev.val and nzprev.bin must equal gpu_scratch/g3/L12's (GR-7's inputs) byte for byte (G8b-e).
"""
import hashlib
import json
import mmap
import os
import struct
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REC = 192
SCALE = 65536


def nz_file(L):
    """PKLNZ001 loop L -> (rows, coefficient byte per row, digests (n, 16) uint8, path)"""
    path = f"{ROOT}/data/packed_loops_nz/loop_{L}.pkl0"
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
    cidx = np.frombuffer(mm[cuts[2][0]:cuts[2][1]], dtype=np.uint8).copy()
    digs = np.frombuffer(mm[cuts[3][0]:cuts[3][1]], dtype=np.uint8).reshape(n, 16).copy()
    return n, cidx, digs, path


def coeff_table():
    sys.path.insert(0, f"{ROOT}/src")
    from bootstrap_rules.fgraphs import COEFF_DECODE
    tab = [Fraction(COEFF_DECODE[ch]) for ch in sorted(COEFF_DECODE)]      # packed_input's coefficient alphabet
    out = []
    for c in tab:
        V = c * SCALE
        if V.denominator != 1 or not -2 ** 31 <= V < 2 ** 31:
            out.append(None)
        else:
            out.append(int(V))
    return out


def keys(d):
    return np.ascontiguousarray(d).view([("a", ">u8"), ("b", ">u8")]).ravel()


def g3none(L, out, g1):
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/cur.rec") or os.path.exists(f"{out}/cur.nonzero"):
        raise SystemExit(f"{out} holds a dataset (cur.rec / cur.nonzero)")
    n, cidx, digs, path = nz_file(L - 1)
    tab = coeff_table()
    V = np.empty(n, dtype=np.int64)
    for c in np.unique(cidx):
        if tab[c] is None or tab[c] == 0:
            raise SystemExit(f"{path}: coefficient byte {c} is zero or not an int32 multiple of 2^-16")
        V[cidx == c] = tab[c]
    rec = np.fromfile(f"{g1}/loop_{L - 1}.rec", dtype=np.uint8).reshape(-1, REC)
    rdig = np.fromfile(f"{g1}/loop_{L - 1}.dig", dtype=np.uint8).reshape(-1, 16)
    if len(rec) != len(rdig):
        raise SystemExit(f"G-1 loop {L - 1}: {len(rec)} records, {len(rdig)} digests")
    nk, rk = keys(digs), keys(rdig)
    order = np.argsort(nk, kind="stable")
    sk = nk[order]
    if len(sk) > 1 and (sk[1:] == sk[:-1]).any():
        raise SystemExit(f"{path}: two rows share a digest")
    pos = np.searchsorted(sk, rk)
    pos[pos >= len(sk)] = 0
    hit = sk[pos] == rk
    rows = order[pos[hit]]                    # the NZ row of each matched record, in G-1's order
    if len(rows) != n or len(np.unique(rows)) != n:
        raise SystemExit(f"{int(hit.sum())} G-1 records match the {n} NZ rows ({len(np.unique(rows))} distinct)")
    rec[hit].tofile(f"{out}/prev.rec")
    V[rows].astype(np.int32).tofile(f"{out}/prev.val")
    rows.astype(np.int64).tofile(f"{out}/prev.idx")
    # the residue pass's table: (digest, V) sorted by digest
    with open(f"{out}/nzprev.bin", "wb") as f:
        f.write(b"NZPREV01" + struct.pack("<QQ", L - 1, n))
        tbl = np.zeros(n, dtype=[("d", "S16"), ("V", "<i4")])
        tbl["d"] = digs[order].view("S16").ravel()
        tbl["V"] = V[order]
        f.write(tbl.tobytes())
    meta = {"L": L, "prev_from": path, "prev_nonzero": int(n), "g1_records": int(len(rec)), "cur": "none",
            "nzprev_sha256": hashlib.sha256(open(f"{out}/nzprev.bin", "rb").read()).hexdigest()}
    open(f"{out}/cur.none", "w").write(json.dumps({"dataset": "none", "L": L}) + "\n")
    json.dump(meta, open(f"{out}/prep.json", "w"))
    print(json.dumps(meta))


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    opt = dict(x[2:].split("=", 1) for x in sys.argv[1:] if x.startswith("--") and "=" in x)
    if len(a) != 3 or a[0] != "g3none":
        raise SystemExit(__doc__)
    g3none(int(a[1]), a[2], opt.get("g1", os.path.join(os.environ.get("N4_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")), "g1")))


if __name__ == "__main__":
    main()
