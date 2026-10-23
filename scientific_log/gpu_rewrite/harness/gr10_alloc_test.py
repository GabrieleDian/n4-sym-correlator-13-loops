"""gpu_rewrite GR-10 (GR10_PREREG.md Amendment 3): L13Values.value() must not allocate in proportion to the tables.

    python gr10_alloc_test.py
A synthetic L13Values over a 10^8-row slot array (kind-0 and kind-1 rows): 10^4 lookups must allocate < 1 MB in total
(tracemalloc, which numpy reports to), and return the planted values. Exit 0 iff so.
"""
import mmap
import os
import struct
import sys
import tempfile
import tracemalloc
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import gr10_cusp14 as g  # noqa: E402

N = 10 ** 8
v = g.L13Values.__new__(g.L13Values)
v.np = np
v.nzslot = np.arange(0, 2 * N, 2, dtype=np.uint32)
v.nzV = (np.arange(N, dtype=np.int64) % 1000 - 500).astype(np.int32) * 64
fd = np.dtype([("slot", "<u4"), ("fam", "u1"), ("x0n", "<i8"), ("x0d", "<i8"), ("nn", "<i8"), ("nd", "<i8")])
v.fam = np.zeros(N // 100, dtype=fd)
v.fam["slot"] = np.arange(1, 2 * N, 200, dtype=np.uint32)[:N // 100]
v.fam["fam"] = 1
v.fam["x0n"], v.fam["x0d"], v.fam["nn"], v.fam["nd"] = 3, 8, -1, 2
v.famslot = np.ascontiguousarray(v.fam["slot"])
v.dtless = {}
rows, want = [], {}
for i in range(5000):
    j = (i * 7919) % N
    d = struct.pack(">QQ", 2 * i, 0)
    rows.append(d + bytes(16) + bytes([0]) + struct.pack("<I", int(v.nzslot[j])))
    want[d] = g.Aff(Fraction(int(v.nzV[j]), 65536))
    k = (i * 104729) % len(v.fam)
    d = struct.pack(">QQ", 2 * i + 1, 0)
    rows.append(d + bytes(16) + bytes([1]) + struct.pack("<I", int(v.famslot[k])))
    want[d] = g.Aff(Fraction(3, 8), Fraction(-1, 2), 0)
rows.sort()
fh = tempfile.TemporaryFile()
fh.write(b"".join(rows))
fh.flush()
v.ident = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
v.ni = len(rows)
keys = sorted(want)
tracemalloc.start()
ok = all(v.value(d) == want[d] for d in keys)
cur, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
print(f"{len(keys)} lookups against {N:,} slots: values {'OK' if ok else 'WRONG'}; traced peak {peak / 1e6:.3f} MB")
sys.exit(0 if ok and peak < 10 ** 6 else 1)
