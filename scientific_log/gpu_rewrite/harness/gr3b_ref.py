"""gpu_rewrite GR-3b gate R-c: production's reference, input by input (harness/residue.py's functions), in parallel.

    python gr3b_ref.py <pairs|walk|survey|oracle|index> <L> <in> <out.each> [--procs=N]

out.each: per input block (pairs/walk 196 B, survey/oracle 192 B, index 16 B), in input order: status u8 (0 = the
mode's output follows, 1 = production raised), u32 length, the bytes residue.py's mode writes for that block alone.
The native side writes the same container (`rescall --each`); harness/gr3b_cmp.py compares them.
"""
import os
import struct
import sys

os.environ["BOOTSTRAP_RULES_ENGINE"] = "nauty"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BLOCK = {"pairs": 196, "walk": 196, "survey": 192, "oracle": 192, "index": 16}
_S = {}


def one(mode, L, r):
    import residue as R
    if mode == "pairs":
        if r[0] == 0 and r[1] == 0xFE:
            raise ValueError("a non-map driver in the pairs mode")
        F = R.rec_to_fg(r)
        u, v, w1, w2 = (x + 1 for x in r[192:196])
        res = R.resolve(F, u, v, w1, w2, L)
        if res[0] == 1:
            raise ValueError("a residue pair whose image is sideways with a 3-connected H0")
        return R.pack(res)
    if mode == "walk":
        F = R.nonmap_fg(r) if (r[0] == 0 and r[1] == 0xFE) else R.rec_to_fg(r)
        u, v, w1, w2 = (x + 1 for x in r[192:196])
        return R.walk_payload(F, u, v, w1, w2, L)
    if mode == "survey":
        from bootstrap_rules.highlights import highlight_orbits
        F = R.nonmap_fg(r)
        orbs = highlight_orbits(F, "double_triangle")[1]
        out = bytearray(struct.pack("<I", len(orbs)))
        for o in orbs:
            shared, wings = o.rep
            u, v = sorted(shared)
            w1, w2 = sorted(wings)
            out += bytes((u - 1, v - 1, w1 - 1, w2 - 1)) + struct.pack("<H", o.sym) + R.pack(R.resolve(F, u, v, w1, w2, L))
        return bytes(out)
    if mode == "oracle":
        st, val = R.oracle_of(R.rec_to_fg(r), L)
        V = val * 65536
        if V.denominator != 1:
            st, V = 255, 0
        return struct.pack("<Bi", st, int(V) if st != 255 else 0)
    if mode == "index":
        return struct.pack("<q", _S["pos"].get(bytes(r), -1))
    raise ValueError(mode)


def job(args):
    mode, L, data = args
    out = bytearray()
    b = BLOCK[mode]
    for o in range(0, len(data), b):
        try:
            x = one(mode, L, data[o:o + b])
            out += struct.pack("<BI", 0, len(x)) + x
        except (Exception, SystemExit):
            out += struct.pack("<BI", 1, 0)
    return bytes(out)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    opt = dict(x[2:].split("=", 1) for x in sys.argv[1:] if x.startswith("--"))
    mode, L, inp, outp = a[0], int(a[1]), a[2], a[3]
    procs = int(opt.get("procs", os.cpu_count()))
    data = open(inp, "rb").read()
    b = BLOCK[mode]
    if len(data) % b:
        raise SystemExit(f"{inp}: not a multiple of {b} bytes")
    import residue as R
    if mode in ("survey", "oracle", "pairs", "walk"):
        R.prev_coeffs(L)                         # loaded once, before the fork
    if mode == "index":
        from packed_input import PackedLoop
        pk = PackedLoop(f"{R.ROOT}/data/packed_loops_c1/loop_{L}.pkl0")
        digs = bytes(pk._digs)
        _S["pos"] = {digs[16 * i:16 * i + 16]: i for i in range(pk.n)}
    nb = len(data) // b
    per = max(1, min(64, nb // (procs * 4) or 1))
    chunks = [(mode, L, data[s * b:min(nb, s + per) * b]) for s in range(0, nb, per)]
    from multiprocessing import Pool
    with Pool(procs) as p, open(outp, "wb") as f:
        for x in p.imap(job, chunks):
            f.write(x)


if __name__ == "__main__":
    main()
