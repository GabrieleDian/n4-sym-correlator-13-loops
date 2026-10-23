"""GR-0 G0-a: the native MurmurHash3_x64_128 against the reference implementation (the mmh3 package).

    python test_hash.py <test_core binary> <rec file> <n>
Runs `test_core hash`, then recomputes every hash with mmh3.hash_bytes(code, 0, x64arch=True) (the reference
MurmurHash3_x64_128: h1 then h2, little-endian) on the 192-byte codes and on the 0..64-byte prefixes. Exit 0 iff all
agree. (mmh3 5.x's hash128() with positional arguments returns a signed value, so the raw bytes are compared.)
"""
import os
import struct
import subprocess
import sys
import tempfile

import mmh3


def ref(b):
    hb = mmh3.hash_bytes(b, 0, True)
    return int.from_bytes(hb[:8], "little"), int.from_bytes(hb[8:], "little")


def main():
    exe, rec, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "h.bin")
        subprocess.run([exe, "hash", rec, str(n), out], check=True)
        b = open(out, "rb").read()
    (n,) = struct.unpack_from("<q", b, 0)
    off, bad, codes = 8, 0, set()
    for i in range(n):
        code = b[off:off + 192]
        h1, h2 = struct.unpack_from("<QQ", b, off + 192)
        off += 208
        codes.add(code)
        if ref(code) != (h1, h2):
            bad += 1
    pat = bytes((k * 37 + 11) & 255 for k in range(64))
    badp = 0
    for ln in range(65):
        h1, h2 = struct.unpack_from("<QQ", b, off)
        off += 16
        if ref(pat[:ln]) != (h1, h2):
            badp += 1
    ok = bad == 0 and badp == 0 and n > 0
    print(f"hash: {n} codes ({len(codes)} distinct), {bad} differ from mmh3; 65 prefixes, {badp} differ -> "
          f"{'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
