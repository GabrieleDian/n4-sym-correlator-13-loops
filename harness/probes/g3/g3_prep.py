"""gpu_feasibility G-3: the inputs of round0 (probes/g3/round0.cu), from G-1's verified records.

G-1's records (`g1_extract.py`: 192-byte rotation systems, bound graph by graph to the production digests by
`g1_bind.py`) are re-indexed to the packed inputs' order through their digests, and given their coefficients from the
packed coefficient bytes:
    prev.rec / prev.val / prev.idx   the NONZERO loop-(L-1) graphs (all 3-connected, G-0), V = 2^16 c (int32), index
    cur.rec / cur.idx / cur.val      the 3-connected loop-L graphs (validation only: member -> dataset index, value)
    nzprev.bin                       the nonzero loop-(L-1) table of the native residue pass (gr3b_prep.py nzprev)

    python g3_prep.py <L> --out=DIR [--g1=$N4_WORK/g1]
"""
import json
import mmap
import os
import struct
import sys
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f"{ROOT}/src")
from bootstrap_rules.fgraphs import COEFF_DECODE  # noqa: E402

PACKED = f"{ROOT}/data/packed_loops_c1"
REC = 192
SCALE = 1 << 16


def packed(L):
    fh = open(f"{PACKED}/loop_{L}.pkl0", "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    assert mm[:8] == b"PKLOOP02"
    loop, n = struct.unpack_from("<QQ", mm, 8)
    sizes = struct.unpack_from("<6Q", mm, 24)
    off, cuts = 72, []
    for s in sizes:
        cuts.append((off, off + s))
        off += s
    assert loop == L and off == len(mm)
    cidx = np.frombuffer(mm[cuts[2][0]:cuts[2][1]], dtype=np.uint8)
    dig = np.frombuffer(mm[cuts[3][0]:cuts[3][1]], dtype=np.uint8).reshape(n, 16)
    return n, cidx, dig


def ctab():
    # scripts/packed_input.py: the coefficient byte indexes sorted(COEFF_DECODE)
    return [Fraction(COEFF_DECODE[ch]) for ch in sorted(COEFF_DECODE)]


def index_by_digest(pdig, rdig):
    """packed index of each record digest (all must be found, exactly once)."""
    pk = np.ascontiguousarray(pdig).view([("a", ">u8"), ("b", ">u8")]).ravel()
    rk = np.ascontiguousarray(rdig).view([("a", ">u8"), ("b", ">u8")]).ravel()
    order = np.argsort(pk, kind="stable")
    sk = pk[order]
    pos = np.searchsorted(sk, rk)
    assert (pos < len(sk)).all() and (sk[pos] == rk).all(), "a record digest is not in the packed file"
    assert len(np.unique(pk)) == len(pk)
    return order[pos]


def load(L, g1):
    rec = np.fromfile(f"{g1}/loop_{L}.rec", dtype=np.uint8).reshape(-1, REC)
    dig = np.fromfile(f"{g1}/loop_{L}.dig", dtype=np.uint8).reshape(-1, 16)
    n, cidx, pdig = packed(L)
    idx = index_by_digest(pdig, dig)
    tab = ctab()
    val = np.array([tab[int(c)] * SCALE for c in range(len(tab))])
    assert all(v.denominator == 1 for v in val), "a coefficient is not a multiple of 2^-16"
    vint = np.array([int(v) for v in val], dtype=np.int64)[cidx[idx]]
    assert np.abs(vint).max() < 2 ** 31
    return rec, idx.astype(np.int64), vint.astype(np.int32)


def main():
    L = int(sys.argv[1])
    opt = dict(x[2:].split("=", 1) for x in sys.argv[2:] if x.startswith("--"))
    out, g1 = opt["out"], opt.get("g1", os.path.join(os.environ.get("N4_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "work")), "g1"))
    os.makedirs(out, exist_ok=True)
    prec, pidx, pval = load(L - 1, g1)
    nz = pval != 0
    prec[nz].tofile(f"{out}/prev.rec")
    pval[nz].tofile(f"{out}/prev.val")
    pidx[nz].tofile(f"{out}/prev.idx")
    crec, cidx_, cval = load(L, g1)
    crec.tofile(f"{out}/cur.rec")
    cidx_.tofile(f"{out}/cur.idx")
    cval.tofile(f"{out}/cur.val")
    # the native residue pass's nonzero loop-(L-1) table, where plrun looks for it without PL_NZPREV (GR-3b)
    sys.path.insert(0, f"{ROOT}/harness")
    from gr3b_prep import nzprev
    nzprev(L, f"{out}/nzprev.bin")
    meta = {"L": L, "prev_nonzero": int(nz.sum()), "prev_records": len(prec), "cur_records": len(crec),
            "scale": SCALE}
    with open(f"{out}/prep.json", "w") as fh:
        json.dump(meta, fh)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
