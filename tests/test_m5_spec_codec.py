"""l13_memory M-5 (PREREG_M5.md E4): the compact spec codec, frozen with the
pre-registration, before the code.

`spec_codec.pack(n, adj_items)` writes
    n | k | the solid-edge bitmap of the n(n-1)/2 pairs (i < j, 1-based, in
    lexicographic order), little-endian, ceil(P/8) bytes | k numerator pair
    indices, non-decreasing, one per unit of multiplicity
for 1 <= n <= NMAX (23) when every pair is solid (m = 1) or a numerator
(m < 0) and k <= 255; anything else is the TAGGED LEGACY form 0x00 | the old
`pack_spec` bytes. `unpack` refuses (SpecRefused, a ValueError) every
malformation of either branch, and the non-canonical second encoding (a
tagged legacy form of a spec the compact branch can hold).

The legacy codec is kept as `legacy_pack` / `legacy_unpack` (verbatim the old
`pipeline_prototype.pack_spec` / `unpack_spec`) for the converter and here.
"""
import random
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import spec_codec as C                                                    # noqa: E402


# ------------------------------------------------------------------ the old codec, verbatim

def _old_pack_spec(n, adj_items):
    """Graph spec as compact bytes: n, then (a, b, m) signed-byte
    triplets — ~10x smaller than tuple-of-tuples in Python heap,
    which is what made the 96-proc fork COW explode at L = 11."""
    import struct
    buf = bytearray([n])
    for (a, b), m in adj_items:
        buf += struct.pack("bbb", a, b, m)
    return bytes(buf)


def _old_unpack_spec(sp):
    import struct
    n = sp[0]
    adj = {}
    for off in range(1, len(sp), 3):
        a, b, m = struct.unpack_from("bbb", sp, off)
        adj[(a, b)] = m
    return n, adj


def _graph(rng, n, n_num=3, solid_p=0.3):
    adj = {}
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            if rng.random() < solid_p:
                adj[(i, j)] = 1
    free = [(i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1) if (i, j) not in adj]
    for _ in range(n_num):
        if free:
            e = rng.choice(free)
            adj[e] = adj.get(e, 0) - 1
    if not adj:
        adj[(1, 2)] = 1
    return n, sorted(adj.items())


# ------------------------------------------------------------------ round trips

def test_the_legacy_functions_are_the_old_codec():
    rng = random.Random(1)
    for _ in range(300):
        n, items = _graph(rng, rng.randint(4, 16))
        old = _old_pack_spec(n, items)
        assert C.legacy_pack(n, items) == old
        assert C.legacy_unpack(old) == _old_unpack_spec(old)
        assert list(C.legacy_unpack(old)[1].items()) == list(_old_unpack_spec(old)[1].items())


def test_random_graphs_round_trip_and_pack_sorts_its_input():
    rng = random.Random(2)
    for _ in range(2000):
        n, items = _graph(rng, rng.randint(2, C.NMAX), n_num=rng.randint(0, 8), solid_p=rng.random())
        c = C.pack(n, items)
        rev = list(reversed(items))
        assert C.pack(n, rev) == c                                          # canonical: input order irrelevant
        n2, adj2 = C.unpack(c)
        assert n2 == n and list(adj2.items()) == items


def test_bitmaps_ending_in_zero_bytes_round_trip():
    # only low pairs solid: the bitmap's last bytes are 0x00 (the S16-trap shape)
    for n in (5, 9, 16, 23):
        items = [((1, 2), 1), ((1, 3), -2)]
        c = C.pack(n, items)
        assert c[0] == n and c[-3:] != b"" and C.unpack(c) == (n, dict(items))


@pytest.mark.parametrize("why,n,items", [
    ("n above NMAX", 24, [((1, 2), 1), ((3, 24), -1)]),
    ("a multi-edge m > 1", 6, [((1, 2), 2), ((2, 3), 1)]),
    ("more than 255 numerator units", 23, [((1, 2), -120), ((1, 3), -120), ((1, 4), -20)]),
])
def test_out_of_range_specs_take_the_tagged_legacy_form_and_round_trip(why, n, items):
    c = C.pack(n, items)
    assert c[0] == 0 and c[1:] == _old_pack_spec(n, items), why
    assert C.unpack(c) == (n, dict(items))


# ------------------------------------------------------------------ refusals: the compact branch


@pytest.mark.parametrize("mutate", [
    "truncate", "append", "n_above_nmax", "k_plus_one", "padding_bit", "index_out_of_range",
    "decreasing", "numerator_on_solid", "empty", "single_byte", "empty_bytes"])
def test_the_compact_branch_refuses(mutate):
    n, items = 13, [((1, 2), 1), ((2, 5), 1), ((3, 4), -1), ((6, 9), -2)]
    c = bytearray(C.pack(n, items))
    P = n * (n - 1) // 2
    B = (P + 7) // 8
    if mutate == "truncate":
        c = c[:-1]
    elif mutate == "append":
        c += b"\x01"
    elif mutate == "n_above_nmax":
        c[0] = C.NMAX + 1
    elif mutate == "k_plus_one":
        c[1] += 1
    elif mutate == "padding_bit":
        c[2 + B - 1] |= 0x80                          # P = 78: bits 78, 79 of the last byte are padding
    elif mutate == "index_out_of_range":
        c[-1] = P
    elif mutate == "decreasing":
        c[-3], c[-1] = c[-1], c[-3]
    elif mutate == "numerator_on_solid":
        c[-1] = 0                                     # pair index 0 = (1, 2), solid
        c[-3:] = bytes(sorted(c[-3:]))
    elif mutate == "empty":
        c = bytearray(bytes((n, 0)) + bytes(B))
    elif mutate == "single_byte":
        c = c[:1]
    elif mutate == "empty_bytes":
        c = bytearray()
    with pytest.raises(C.SpecRefused):
        C.unpack(bytes(c))


# ------------------------------------------------------------------ refusals: the tagged legacy branch

@pytest.mark.parametrize("payload,why", [
    (b"", "no payload"),
    (bytes([6]), "empty adjacency"),
    (bytes([6, 1, 2]), "a partial triplet"),
    (bytes([0, 1, 2, 1]), "n = 0"),
    (bytes([6, 2, 1, 1]), "a > b"),
    (bytes([6, 2, 2, 1]), "a = b"),
    (bytes([6, 0, 2, 1]), "a vertex 0"),
    (bytes([6, 1, 7, 1]), "b > n"),
    (bytes([6, 1, 2, 0]), "m = 0"),
    (bytes([24, 2, 3, 1, 1, 2, 1]), "pairs not increasing"),
    (bytes([24, 1, 2, 1, 1, 2, -1 & 0xFF]), "a duplicate pair"),
    (bytes([6, 1, 2, 1]), "non-canonical: the compact branch holds this spec"),
])
def test_the_tagged_legacy_branch_refuses(payload, why):
    with pytest.raises(C.SpecRefused):
        C.unpack(b"\x00" + payload)


def test_the_versions_that_keep_old_bytes_away_are_bumped():
    """The codec has no magic of its own: an untagged OLD spec can parse as a
    compact one. What keeps old bytes from new readers is the version of every
    container that carries specs -- the task / manifest format, the closed
    record a resume adopts, the K slice, the single-node checkpoint and the
    packed input -- each refused across versions."""
    import sharded as sh
    import owner_reclaim as RC
    import owner_resident as OR
    import pipeline_prototype as pp
    import packed_input as PI
    # bumped again by l13_memory M-4 (6 / 7, closed 5) and M-6a (8 / 9, closed 6, state 3)
    assert sh.FORMAT_VERSION in (10, 11) and RC.CLOSED_VERSION == 7 and OR.OWNER_STATE_VERSION == 4   # follows M-6a.1
    assert pp._CKPT_VERSION == 20 and PI.MAGIC == b"PKLOOP02"


# ------------------------------------------------------------------ the callers use the codec

def test_the_pipeline_and_the_packed_input_use_the_codec():
    import pipeline_prototype as pp
    import packed_input as PI
    rng = random.Random(6)
    for _ in range(200):
        n, items = _graph(rng, rng.randint(4, 16))
        c = C.pack(n, items)
        assert pp.pack_spec(n, items) == c == PI._pack_spec(n, items)
        assert pp.unpack_spec(c) == PI._unpack_spec(c) == C.unpack(c)


