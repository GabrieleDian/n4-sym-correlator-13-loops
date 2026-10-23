"""l13_memory M-5 (scientific_log/l13_memory/evidence/m5/PREREG_M5.md): the
COMPACT graph spec.

A spec is an f-graph's vertex count n and its adjacency: a solid (denominator)
edge is m = +1 on the pair, a numerator factor m = -k (k > 0 its power).
`pack(n, adj_items)` writes

    n | k | the solid-edge bitmap over the n(n-1)/2 pairs (i < j, 1-based,
    lexicographic order), little-endian, ceil(P/8) bytes | k numerator pair
    indices, non-decreasing, one per unit of multiplicity

for 1 <= n <= NMAX when every pair is solid or a numerator and k <= 255:
~24 B at L = 12 against the legacy ~139 (M-1b: 35.5 M specs round-tripped).
Anything else is the TAGGED LEGACY form 0x00 | the old `pack_spec` bytes, so
every spec has exactly ONE encoding: `pack` sorts its items, and `unpack`
refuses a tagged legacy form of a spec the compact branch can hold.

`unpack` returns (n, adj) with the adjacency in pair order -- the order every
stored legacy spec already had (its writers pass `sorted(adj.items())`) -- and
refuses (`SpecRefused`, a ValueError) every malformation of either branch.

The codec has NO magic of its own: an untagged OLD spec can parse as a compact
one. What keeps old bytes away from new readers is the version of every
container that carries specs (the task / manifest format, the closed record a
resume adopts, the K slice, the single-node checkpoint, the packed input).
"""
import struct

NMAX = 23                      # P = 253 pairs: a pair index fits one byte

_PAIRS = {}                    # n -> (pair list, {pair: index}, P, bitmap bytes)


class SpecRefused(ValueError):
    pass


def _pairs(n):
    t = _PAIRS.get(n)
    if t is None:
        lst = [(i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1)]
        P = len(lst)
        t = _PAIRS[n] = (lst, {e: p for p, e in enumerate(lst)}, P, (P + 7) // 8)
    return t


# ------------------------------------------------------------------ the legacy codec (verbatim)

def legacy_pack(n, adj_items):
    """The pre-M-5 `pipeline_prototype.pack_spec`: n, then (a, b, m) signed-byte triplets."""
    buf = bytearray([n])
    for (a, b), m in adj_items:
        buf += struct.pack("bbb", a, b, m)
    return bytes(buf)


def legacy_unpack(sp):
    """The pre-M-5 `pipeline_prototype.unpack_spec` (no validation)."""
    n = sp[0]
    adj = {}
    for off in range(1, len(sp), 3):
        a, b, m = struct.unpack_from("bbb", sp, off)
        adj[(a, b)] = m
    return n, adj


# ------------------------------------------------------------------ the compact codec

def _compact(n, items):
    """-> the compact bytes, or None when the spec needs the tagged legacy form."""
    if not 1 <= n <= NMAX or not items:
        return None
    _lst, idx, P, B = _pairs(n)
    bits, nums = 0, []
    for e, m in items:
        p = idx.get(e)
        if p is None or m == 0 or m > 1:
            return None
        if m == 1:
            bits |= 1 << p
        else:
            nums.extend([p] * (-m))
    if len(nums) > 255:
        return None
    return bytes((n, len(nums))) + bits.to_bytes(B, "little") + bytes(sorted(nums))


def pack(n, adj_items):
    items = sorted(adj_items)
    c = _compact(n, items)
    if c is not None:
        return c
    return b"\x00" + legacy_pack(n, items)


def _unpack_legacy_tagged(sp):
    """The tagged legacy branch, validated: n >= 1, whole triplets, pairs
    1 <= a < b <= n strictly increasing, m != 0, non-empty, and NOT a spec the
    compact branch can hold (one encoding per spec)."""
    if len(sp) < 4 or (len(sp) - 1) % 3:
        raise SpecRefused("tagged legacy spec: not n plus whole triplets")
    n = sp[0]
    if n == 0:
        raise SpecRefused("tagged legacy spec: n = 0")
    adj, prev = {}, None
    for off in range(1, len(sp), 3):
        a, b, m = struct.unpack_from("bbb", sp, off)
        if not 1 <= a < b <= n:
            raise SpecRefused(f"tagged legacy spec: pair ({a}, {b}) outside 1 <= a < b <= {n}")
        if m == 0:
            raise SpecRefused("tagged legacy spec: m = 0")
        if prev is not None and (a, b) <= prev:
            raise SpecRefused("tagged legacy spec: pairs not strictly increasing")
        prev = (a, b)
        adj[(a, b)] = m
    if _compact(n, list(adj.items())) is not None:
        raise SpecRefused("tagged legacy spec of a spec the compact form holds (a second encoding)")
    return n, adj


def unpack(sp):
    if len(sp) < 2:
        raise SpecRefused("spec shorter than two bytes")
    n = sp[0]
    if n == 0:
        return _unpack_legacy_tagged(bytes(sp[1:]))
    if n > NMAX:
        raise SpecRefused(f"compact spec with n = {n} > {NMAX}")
    lst, _idx, P, B = _pairs(n)
    k = sp[1]
    if len(sp) != 2 + B + k:
        raise SpecRefused(f"compact spec of {len(sp)} B, {2 + B + k} for n = {n}, k = {k}")
    bits = int.from_bytes(sp[2:2 + B], "little")
    if bits >> P:
        raise SpecRefused("compact spec: a padding bit is set")
    mult, prev = {}, -1
    for p in sp[2 + B:]:
        if p >= P:
            raise SpecRefused(f"compact spec: pair index {p} >= {P}")
        if p < prev:
            raise SpecRefused("compact spec: numerator indices decreasing")
        if (bits >> p) & 1:
            raise SpecRefused("compact spec: a numerator on a solid pair")
        mult[p] = mult.get(p, 0) + 1
        prev = p
    ps = []
    x = bits
    while x:
        low = x & -x
        ps.append(low.bit_length() - 1)
        x ^= low
    if mult:
        ps.extend(mult)
        ps.sort()
    if not ps:
        raise SpecRefused("compact spec: empty adjacency")
    return n, {lst[p]: (-mult[p] if p in mult else 1) for p in ps}
