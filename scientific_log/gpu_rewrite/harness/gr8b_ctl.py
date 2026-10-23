"""gpu_rewrite GR-8b (GR8B_PREREG.md G8b-b): the export binding's negative controls, applied IN PLACE. Each must then
be REFUSED by gr8b_adapt.py run.

    python gr8b_ctl.py <NB-1|NB-2|NB-3|NB-6> <copy of a finished plrun outdir (--export)>
    python gr8b_ctl.py NB-4 <a stopped plrun outdir of its own, its export/<kind>/> (the export names its recs.seg by
                            an absolute path, so the control corrupts that run's own file)

NB-1 (the GR-7 review's D5): the first nz.bin row dropped, export.json re-written with the file's new bytes and
     BLAKE2b and its counts (n_nonzero, n_registered, n_discovered) decremented -- internally consistent.
NB-2: NB-1, and summary.json edited to match it (the same counts decremented, its digest of export.json updated).
NB-3: the first nz.bin row's V + 1 (2^16), export.json's BLAKE2b of nz.bin updated.
NB-4: one byte flipped in the middle of recs.seg's exported prefix.
NB-6 (GR-8d; the GR-8b review's probe B): two nz.bin rows of different values exchange their slot fields, export.json
     and summary.json re-hashed to match (certify after the edit): each graph is then valued through the other's record.
"""
import hashlib
import json
import os
import struct
import sys


def b2(raw, n=32):
    return hashlib.blake2b(raw, digest_size=n).hexdigest()


def main():
    kind, d = sys.argv[1], sys.argv[2]
    ex = os.path.join(d, "export", "final") if kind != "NB-4" else d
    ej = json.load(open(os.path.join(ex, "export.json")))
    if kind == "NB-6":
        p = os.path.join(ex, "nz.bin")
        raw = bytearray(open(p, "rb").read())
        n = len(raw) // 24
        V0 = struct.unpack_from("<i", raw, 16)[0]
        j = next(i for i in range(1, n) if struct.unpack_from("<i", raw, 24 * i + 16)[0] != V0)
        s0, sj = raw[20:24], raw[24 * j + 20:24 * j + 24]
        raw[20:24], raw[24 * j + 20:24 * j + 24] = sj, s0
        open(p, "wb").write(raw)
        ej["files"]["nz.bin"]["blake2b256"] = b2(bytes(raw))
        txt = json.dumps(ej, indent=1).encode()
        open(os.path.join(ex, "export.json"), "wb").write(txt)
        sp = os.path.join(d, "summary.json")
        sm = json.load(open(sp))
        sm["export_final"]["export.json_blake2b256"] = b2(txt)
        json.dump(sm, open(sp, "w"), indent=1)
    elif kind in ("NB-1", "NB-2", "NB-3"):
        p = os.path.join(ex, "nz.bin")
        raw = bytearray(open(p, "rb").read())
        if kind == "NB-3":
            V = struct.unpack_from("<i", raw, 16)[0]
            struct.pack_into("<i", raw, 16, V + 65536)
        else:
            raw = raw[24:]
            for k in ("n_nonzero", "n_registered", "n_discovered"):
                ej[k] -= 1
        open(p, "wb").write(raw)
        ej["files"]["nz.bin"]["bytes"] = len(raw)
        ej["files"]["nz.bin"]["blake2b256"] = b2(bytes(raw))
        txt = json.dumps(ej, indent=1).encode()
        open(os.path.join(ex, "export.json"), "wb").write(txt)
        if kind == "NB-2":
            sp = os.path.join(d, "summary.json")
            sm = json.load(open(sp))
            for k in ("nonzero", "registered", "discovered"):
                sm[k] -= 1
            sm["export_final"]["export.json_blake2b256"] = b2(txt)
            json.dump(sm, open(sp, "w"), indent=1)
    elif kind == "NB-4":
        rs = ej["recs_seg"]
        p = rs["path"]
        raw = bytearray(open(p, "rb").read())
        raw[rs["bytes"] // 2] ^= 0x40
        open(p, "wb").write(raw)
    else:
        raise SystemExit(__doc__)
    print(json.dumps({"control": kind, "dir": d}))


if __name__ == "__main__":
    main()
