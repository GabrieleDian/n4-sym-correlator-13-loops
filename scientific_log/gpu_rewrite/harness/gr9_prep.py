"""gpu_rewrite GR-9 (GR9_PREREG.md, Amendment 2): pltri's family file from GR-8k's.

    python gr9_prep.py family <family.npz> <plrun dir> --out=<family.bin>

GR-8k's family.npz names each member by its checkpoint graph id (`gid`). Its record slot is graphs.seg's `ridx` at that
row (the export's binding of (h1, h2) to a slot). Each member's (h1, h2, slot) must be a row of the export's
unknown.bin, and the members must be every row of it. Writes <out> (37-byte rows sorted by slot: slot u32, family u8,
x0 num / den, n num / den int64, little-endian) and <out>.json (the counts and the sha256 of every input and of <out>).
Read-only on the run.
"""
import hashlib
import json
import os
import sys

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def refuse(s):
    raise SystemExit(f"refusal: {s}")


def cmd_family(argv):
    args = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    npz, D = args
    out = opts["out"]
    ej = json.load(open(f"{D}/export/S/export.json"))
    gpath = f"{D}/ckpt/graphs.seg"
    if os.path.realpath(gpath) != ej["graphs_seg"]["path"] or os.path.getsize(gpath) < ej["graphs_seg"]["bytes"]:
        refuse("graphs.seg is not the export's")
    z = np.load(npz, allow_pickle=False)
    gid = z["gid"]
    U = len(gid)
    gdt = np.dtype([("h1", "<u8"), ("h2", "<u8"), ("stat", "u1"), ("dropped", "u1"), ("born", "<i2"), ("ridx", "<u4")])
    gs = np.memmap(gpath, dtype=gdt, mode="r", shape=(ej["graphs_seg"]["rows"],))
    if gid.min() < 0 or gid.max() >= len(gs) or len(np.unique(gid)) != U:
        refuse("a family gid outside graphs.seg, or twice")
    g = gs[np.sort(gid)]
    order = np.argsort(gid)
    un = np.fromfile(f"{D}/export/S/unknown.bin", dtype=np.dtype([("h1", "<u8"), ("h2", "<u8"), ("slot", "<u4")]))
    if len(un) != U:
        refuse(f"unknown.bin holds {len(un):,} rows, the families {U:,}")
    a = np.sort(np.array(list(zip(g["h1"], g["h2"], g["ridx"])), dtype=un.dtype), order=["slot", "h1", "h2"])
    b = np.sort(un, order=["slot", "h1", "h2"])
    if not ((a["h1"] == b["h1"]).all() and (a["h2"] == b["h2"]).all() and (a["slot"] == b["slot"]).all()):
        refuse("the members' (h1, h2, slot) are not unknown.bin's rows")
    if (g["dropped"] != 0).any():
        refuse("a dropped family member")
    slot = np.empty(U, dtype=np.uint32)
    slot[order] = g["ridx"]
    fd = np.dtype([("slot", "<u4"), ("fam", "u1"), ("x0n", "<i8"), ("x0d", "<i8"), ("nn", "<i8"), ("nd", "<i8")])
    rows = np.empty(U, dtype=fd)
    rows["slot"] = slot
    for k in ("fam", "x0n", "x0d", "nn", "nd"):
        rows[k] = z[k]
    if (rows["x0d"] <= 0).any() or (rows["nd"] <= 0).any():
        refuse("a non-positive denominator")
    rows = rows[np.argsort(rows["slot"], kind="stable")]
    rows.tofile(out)
    res = {"members": U, "large": int((rows["fam"] == 0).sum()), "small": int((rows["fam"] == 1).sum()),
           "family_npz_sha256": sha(npz), "unknown_bin_sha256": sha(f"{D}/export/S/unknown.bin"), "family_bin_sha256": sha(out),
           "export_json_sha256": sha(f"{D}/export/S/export.json")}
    json.dump(res, open(out + ".json", "w"), indent=1)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "family":
        raise SystemExit(__doc__)
    sys.exit(cmd_family(sys.argv[2:]))
