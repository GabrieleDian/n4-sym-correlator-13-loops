"""M12-D.2 -- the sharded `P(L)` contract (`scripts/sharded.py`;
`scientific_log/loop12_campaign/M12D2_PLAN.md` v3).

The fast half: the owner function, the four run formats and their exact-EOF
readers, the three merges and their dedup rules (section 2.3.1 and the
canonical record equality of round 16 finding 10), the membership
structures against the reference `FlatDigestSet` / `set`, the durable
publish + verified open, the environment canary (round 17 finding 2), and
every refusal of the task / manifest contract -- each also under
`python -O`, because an acceptance test that is an `assert` is not one.

The slow half (marked `slow`, real f-graph data at L = 7): sharded ==
single-node under the barrier-solve contract, N = 1 no-bypass, the
shared-key positive control, the shard kill-and-requeue leg and the
coordinator kill-and-resume leg.
"""
import hashlib
import importlib.util
import os
import random
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sharded as sh  # noqa: E402
from flat_digest_set import FlatDigestSet  # noqa: E402


def digests(n, salt=""):
    return [hashlib.blake2b(f"{salt}{i}".encode(), digest_size=16).digest()
            for i in range(n)]


# ------------------------------------------------------------- owner --

@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 16, 64])
def test_owner_is_monotone_covers_every_shard_and_is_stable(n):
    ks = sorted(digests(20000, "own"))
    owners = [sh.owner(k, n) for k in ks]
    assert owners == sorted(owners), "not monotone in the key"
    assert set(owners) == set(range(n)), "some owner never receives a key"
    assert all(0 <= o < n for o in owners)
    # stability: the value is a pure function of the leading two bytes
    for k in ks[:50]:
        assert sh.owner(k, n) == sh.owner(k[:2] + b"\xff" * 14, n)
    assert sh.owner(b"\x00" * 16, n) == 0
    assert sh.owner(b"\xff" * 16, n) == n - 1


def test_owner_order_concatenates_to_the_global_order():
    ks = sorted(digests(5000, "cat"))
    n = 8
    by_owner = {o: [] for o in range(n)}
    for k in ks:
        by_owner[sh.owner(k, n)].append(k)
    cat = [k for o in range(n) for k in by_owner[o]]
    assert cat == ks


# ----------------------------------------------------------- formats --

def _spec(i):
    return bytes([5 + i % 3]) + bytes(range(i % 7 + 1)) * 3


def _entries(kind, n):
    if kind == "checked":
        return [(i % 2 == 0,) for i in range(n)]
    if kind == "proposals":
        return [(bytes([i]) * 16, bytes([255 - i]) * 16, bytes([i, 1]) * 8,
                 f"{i}/{i + 3}") for i in range(n)]
    ds = digests(n, kind)
    if kind == "records":
        return [(ds[i], b"".join(digests(1 + i % 3, f"m{i}")),
                 tuple(range(1, 2 + i % 3)), str(i) + "/7") for i in range(n)]
    if kind == "inserts":
        st = [("unknown",), ("zero",), ("inherit", "-3/2")]
        return [(ds[i], _spec(i), st[i % 3]) for i in range(n)]
    if kind == "triples":
        return [(ds[i], ds[(i + 1) % n], (1 + i % 4, 2, (3, 4 + i % 5)),
                 _spec(i)) for i in range(n)]
    return [(ds[i], _spec(i)) for i in range(n)]


@pytest.mark.parametrize("kind", ["records", "inserts", "triples", "drivers",
                                  "checked", "proposals"])
def test_run_round_trips_and_reader_is_exact(kind, tmp_path):
    ents = sorted(_entries(kind, 37), key=lambda e: sh.sort_key_of(kind, e))
    p = tmp_path / kind
    with open(p, "wb") as fh:
        sha, nb, n = sh.write_run(fh, kind, ents)
    raw = p.read_bytes()
    assert (hashlib.sha256(raw).hexdigest(), len(raw), n) == (sha, nb, 37)
    back = list(sh.iter_run(raw, kind, expect_count=37))
    assert back == ents
    # a count mismatch, a truncation and trailing bytes are each refused
    with pytest.raises(sh.ShardRefusal, match="entries"):
        list(sh.iter_run(raw, kind, expect_count=36))
    if kind != "checked":            # a 1-byte entry cannot be cut mid-entry
        with pytest.raises(sh.ShardRefusal, match="malformed"):
            list(sh.iter_run(raw[:-3], kind))
    with pytest.raises(sh.ShardRefusal):
        list(sh.iter_run(raw + (b"\x07" if kind == "checked" else b"\x01"), kind))
    # the empty run is a legitimate, explicit, zero-entry file
    assert list(sh.iter_run(b"", kind, expect_count=0)) == []


def test_record_encoding_is_the_stream_encoding():
    """`consume()` in pipeline_prototype writes key + <I n> + digs + <nQ>
    auts + <H len> + rhs. l13_memory M-6a narrowed the SHARDED record (n u8,
    counts u16), so the two layouts no longer share bytes; they share VALUES:
    the sharded mode decodes every shard record (`merge_records`) and
    `consume()` re-encodes it -- the only writer of the stream -- so the stream
    reader and content_sha see the stream's own bytes of the same record."""
    key, digs, auts, rhs = _entries("records", 1)[0]
    n = len(auts)
    rb = rhs.encode()
    stream = (key + struct.pack("<I", n) + digs + struct.pack(f"<{n}Q", *auts)
              + struct.pack("<H", len(rb)) + rb)
    k2, d2, a2, r2, _end = sh.decode_record(sh.encode_record(key, digs, auts, rhs), 0)
    assert (key + struct.pack("<I", len(a2)) + d2 + struct.pack(f"<{len(a2)}Q", *a2)
            + struct.pack("<H", len(r2.encode())) + r2.encode()) == stream and k2 == key


# ------------------------------------------------------------ merges --

def test_merge_records_dedups_by_key_and_refuses_a_canonical_difference():
    ents = _entries("records", 10)
    a = sorted(ents[:7], key=lambda e: e[0])
    b = sorted(ents[4:], key=lambda e: e[0])
    out = list(sh.merge_records([a, b]))
    assert [e[0] for e in out] == sorted(e[0] for e in ents)
    assert sh.merge_records.last_stats == {"received": 13, "accepted": 10}
    # the same key with the members in a different raw order is EQUAL
    k, digs, auts, rhs = ents[5]
    swapped = (k, digs[16:] + digs[:16], auts[1:] + auts[:1], rhs) \
        if len(auts) > 1 else ents[5]
    assert list(sh.merge_records([[ents[5]], [swapped]])) == [ents[5]]
    # a different rhs for the same key is refused
    bad = (k, digs, auts, rhs + "1")
    with pytest.raises(sh.ShardRefusal, match="differ canonically"):
        list(sh.merge_records([[ents[5]], [bad]]))


def test_merge_inserts_keeps_the_minimum_spec_and_refuses_status_conflict():
    d = digests(1, "ins")[0]
    a = [(d, b"\x07zzz", ("unknown",))]
    b = [(d, b"\x07aaa", ("unknown",))]
    c = [(d, b"\x07mmm", ("unknown",))]
    assert list(sh.merge_inserts([a, b, c])) == [(d, b"\x07aaa", ("unknown",))]
    assert sh.merge_inserts.last_stats == {"received": 3, "accepted": 1}
    # order of the runs does not matter (a function of the SET)
    assert list(sh.merge_inserts([c, a, b])) == [(d, b"\x07aaa", ("unknown",))]
    assert sh.dedup_inserts(a + b + c) == [(d, b"\x07aaa", ("unknown",))]
    with pytest.raises(sh.ShardRefusal, match="statuses"):
        list(sh.merge_inserts([a, [(d, b"\x07aaa", ("zero",))]]))


def test_merge_triples_keeps_the_smallest_key_d_dtspec():
    ents = _entries("triples", 6)
    k = ents[0][0]
    d1, d2 = sorted(digests(2, "dd"))
    cands = [(k, d2, (1, 2, (3, 4)), b"\x05x"),
             (k, d1, (2, 2, (3, 4)), b"\x05y"),
             (k, d1, (1, 2, (3, 5)), b"\x05z"),
             (k, d1, (1, 2, (3, 4)), b"\x05w")]
    runs = [sorted([c], key=lambda e: sh.sort_key_of("triples", e))
            for c in cands]
    assert list(sh.merge_triples(runs)) == [(k, d1, (1, 2, (3, 4)), b"\x05w")]
    assert sh.merge_triples.last_stats == {"received": 4, "accepted": 1}


# ------------------------------------------------------- membership --

def test_rebuild_known_matches_a_set_and_refuses_everything_else():
    """Plan section 2.2 (v4): the shard consumes the SORTED UNION of keys
    and REBUILDS its membership table from them, so no on-disk layout is
    trusted (review round 18, finding 1)."""
    ks = sorted(set(digests(3000, "rk")))
    raw = b"".join(ks)
    sha = hashlib.sha256(raw).hexdigest()
    tbl = sh.rebuild_known(raw, len(ks), sha)
    assert isinstance(tbl, FlatDigestSet) and len(tbl) == len(ks)
    for k in ks:
        assert k in tbl
    assert not any(k in tbl for k in digests(500, "absent-rk"))
    # the table the single-node run publishes is the same membership
    fs = FlatDigestSet()
    fs.update(ks)
    assert fs.sorted_keys_bytes() == raw
    with pytest.raises(sh.ShardRefusal, match="declared"):
        sh.rebuild_known(raw, len(ks) - 1, sha)
    with pytest.raises(sh.ShardRefusal, match="sha"):
        sh.rebuild_known(raw, len(ks), "0" * 64)
    with pytest.raises(sh.ShardRefusal, match="multiple of 16"):
        sh.rebuild_known(raw[:-1], len(ks), sha)
    # a different membership with the same count: refused on the sha
    other = b"".join(sorted(digests(3000, "other")))
    with pytest.raises(sh.ShardRefusal, match="sha"):
        sh.rebuild_known(other, len(ks), sha)
    # unsorted / duplicated keys are refused before any table exists
    swapped = raw[16:32] + raw[:16] + raw[32:]
    with pytest.raises(sh.ShardRefusal, match="increasing"):
        sh.rebuild_known(swapped, len(ks),
                         hashlib.sha256(swapped).hexdigest())
    dup = raw[:16] + raw[:16] + raw[32:]
    with pytest.raises(sh.ShardRefusal, match="increasing"):
        sh.rebuild_known(dup, len(ks), hashlib.sha256(dup).hexdigest())
    # the empty state is legitimate (a barrier before any graph exists)
    assert len(sh.rebuild_known(b"", 0, hashlib.sha256(b"").hexdigest())) == 0


def _known_groups(keys, n_owners, seed=0):
    """The F-4 shape: per owner, two sorted, disjoint, interleaving parts
    (`registered.keys`, `dropped.keys`) -- built the way the K step does,
    by routing each key to its owner and splitting the roles."""
    rng = random.Random(seed)
    by = {o: ([], []) for o in range(n_owners)}
    for k in keys:
        by[sh.owner(k, n_owners)][rng.randrange(2)].append(k)
    out = []
    for o in range(n_owners):
        row = []
        for part in by[o]:
            part.sort()
            row.append((b"".join(part), len(part)))
        out.append(row)
    return out


def test_known_index_bits_is_derived_from_the_state_not_configured():
    """F2S_DESIGN.md section 4 (v).1: `clip(ceil(log2 n) - 2, 10, 28)`, so the
    structure is reproducible from the state alone."""
    assert sh.known_index_bits(208_525_287) == 26        # the real L = 12 state
    assert sh.known_index_bits(9_803_721) == 22          # L = 11
    assert sh.known_index_bits(0) == 10 and sh.known_index_bits(1) == 10
    assert sh.known_index_bits(1 << 40) == 28            # clipped above
    assert sh.known_index_bits(1 << 13) == 11


def test_sorted_known_parts_answers_exactly_what_a_set_and_the_flat_table_do():
    """barrier_floor F-2S: the known set as the owners' verified sorted key
    FILES plus a bucket index derived in-process, against the two references
    -- a `set` and `rebuild_known_parts`' flat table -- at every shape the
    owner map can take.

    `N = 3, 5, 7` are not decoration: the owner map
    `int(d[:2]) * N // 65536` is bit-aligned only for a power-of-two N, and
    the bucket construction this replaced (the design's first draft: index
    the bits AFTER the owner bits) answers WRONGLY there. The gate's own
    N = 4 / 16 legs cannot expose that, so this test must (review round 7 on
    F2S_DESIGN.md, finding 1).

    N = 3 comes FIRST and the widths are ordinary ones: with random keys a
    wide `bits` makes each part's prefix interval ~2^bits entries, and the
    first version of this test (bits = 28 at N = 1) held ~5 GiB before it
    reached N = 3 (review round 8, finding 8). The wide widths have their own
    test below, on keys confined to a narrow prefix window."""
    for n_owners in (3, 5, 7, 1, 2, 4, 16, 32):
        for n_keys in (0, 1, 2, 37, 4000):
            ks = sorted(set(digests(n_keys, f"skp{n_owners}:{n_keys}")))
            groups = _known_groups(ks, n_owners)
            ref = set(ks)
            tbl = sh.rebuild_known_parts([[p for p in row] for row in groups],
                                         len(ks), n_owners)
            for bits in (None, 10, 12, 16):
                ix = sh.SortedKnownParts(groups, len(ks), n_owners, bits=bits)
                assert len(ix) == len(ks) == len(tbl)
                probe = list(ks) + digests(400, f"absent{n_owners}:{n_keys}")
                # every stored key, every near miss, and each part's ends
                for k in list(ks[:50]) + list(ks[-50:]):
                    probe += [k[:15] + bytes([(k[15] + 1) % 256]),
                              bytes([(k[0] + 1) % 256]) + k[1:]]
                for k in probe:
                    assert (k in ix) == (k in ref) == (k in tbl), \
                        (n_owners, n_keys, bits, k.hex())
                # a key of the wrong length is a miss, never an index error
                assert b"\x00" * 15 not in ix and b"\x00" * 17 not in ix
                assert b"" not in ix


def test_sorted_known_parts_is_exact_on_nul_bearing_and_bucket_boundary_keys():
    """The two places a bucket index can answer wrongly: the `S16` dtype's
    NUL-stripping comparison (which orders the array `searchsorted` walks),
    and a bucket range that is too NARROW at its own boundary. The raw
    16-byte compare decides every answer, and these check it does."""
    n_owners, bits = 4, 12
    ks = set()
    for i in range(400):
        d = hashlib.blake2b(f"nul{i}".encode(), digest_size=16).digest()
        ks.add(d[:14] + b"\x00\x00")           # trailing NULs
        ks.add(d[:12] + b"\x00\x00" + d[14:])  # interior NULs
        ks.add(d)
    ks.discard(sh.EMPTY)
    ks = sorted(ks)
    groups = _known_groups(ks, n_owners, seed=3)
    ix = sh.SortedKnownParts(groups, len(ks), n_owners, bits=bits)
    ref = set(ks)
    for k in ks:
        assert k in ix
    # every bucket boundary of the whole 32-bit prefix space, both sides
    shift = 32 - bits
    for b in range(0, 1 << bits, max(1, (1 << bits) // 256)):
        lo = (b << shift).to_bytes(4, "big") + bytes(12)
        hi = (((b + 1) << shift) - 1).to_bytes(4, "big") + b"\xff" * 12
        for k in (lo, hi):
            assert (k in ix) == (k in ref), k.hex()


def test_sorted_known_parts_refuses_what_the_insert_loop_used_to_catch():
    """The two invariants that were SIDE EFFECTS of `insert_blob` and would
    have been dropped silently (F2S_DESIGN.md section 4 (v).3), plus the
    inherited refusals, which must not become side effects either."""
    k0, k1 = bytes([0x10]) + bytes(15), bytes([0x11]) + bytes(15)   # owner 0 at N = 2
    h0 = bytes([0xD0]) + bytes(15)                                  # owner 1
    ok = sh.SortedKnownParts([[(k0, 1), (k1, 1)], [(h0, 1), (b"", 0)]], 3, 2)
    assert len(ok) == 3 and k0 in ok and k1 in ok and h0 in ok
    assert (bytes([0x12]) + bytes(15)) not in ok
    # (1) a key in BOTH of an owner's parts -- `fresh == count` caught this
    with pytest.raises(sh.ShardRefusal, match="registered AND dropped"):
        sh.SortedKnownParts([[(k0 + k1, 2), (k1, 1)], [(h0, 1), (b"", 0)]], 4, 2)
    # (2) the all-zero digest -- FlatDigestSet refuses to STORE it (its EMPTY
    #     marker); a sorted blob would hold it and then report it present
    with pytest.raises(sh.ShardRefusal, match="all-zero digest"):
        sh.SortedKnownParts([[(sh.EMPTY + k0, 2), (b"", 0)], [(h0, 1), (b"", 0)]], 3, 2)
    # the inherited ones, each on its own
    for groups, n, why in (
            ([[(k1 + k0, 2), (b"", 0)], [(h0, 1), (b"", 0)]], 3, "not strictly increasing"),
            ([[(k0 + k1, 2), (b"", 0)], [(k0, 1), (b"", 0)]], 3, "outside its range"),
            ([[(k0 + k1, 2), (b"", 0)], [(h0, 2), (b"", 0)]], 4, "1 keys, 2 declared"),
            ([[(k0[:8], 1), (b"", 0)], [(h0, 1), (b"", 0)]], 2, "not a multiple of 16"),
            ([[(k0 + k1, 2), (b"", 0)], [(h0, 1), (b"", 0)]], 4, "3 keys over the parts, 4 declared"),
            ([[(k0, 1), (b"", 0)]], 1, "1 owner groups, N = 2"),
            ([[(k0, 1)], [(h0, 1), (b"", 0)]], 2, "1 parts, 2 roles"),
    ):
        with pytest.raises(sh.ShardRefusal, match=why):
            sh.SortedKnownParts(groups, n, 2)
    with pytest.raises(sh.ShardRefusal, match=r"bucket width .* \[1, 32\]"):
        sh.SortedKnownParts([[(k0, 1), (b"", 0)], [(h0, 1), (b"", 0)]], 2, 2, bits=33)
    # the empty state is legitimate (a barrier before any graph exists)
    assert len(sh.SortedKnownParts([[(b"", 0), (b"", 0)]], 0, 1)) == 0


def test_sorted_known_parts_reports_its_memories_separately(tmp_path):
    """`sharded.py`'s attempt `components` calls `nbytes()` unconditionally
    (review round 7, finding 5). It means the ANONYMOUS bytes -- the bucket
    offsets plus every key buffer that is not a file mapping; `key_bytes()`
    is the keys (16 x n) however they are held, and `mapped_bytes()` their
    file-backed share. Since review round 8's HIGH 1 the production path
    hands in PRIVATE buffers, so there `mapped_bytes()` is 0; an mmap input
    is still reported as what it is."""
    import mmap as _mmap
    ks = sorted(set(digests(4000, "mem")))
    groups = _known_groups(ks, 4)
    ix = sh.SortedKnownParts(groups, len(ks), 4, bits=10)
    index = ix.nbytes() - 16 * len(ks)
    assert ix.key_bytes() == 16 * len(ks) and ix.mapped_bytes() == 0
    assert 0 < index <= 4 * (1 << 10) * 2 + 8 * 4 * 2
    # the same keys through file mappings: the keys move out of `nbytes()`
    maps = []
    for o, row in enumerate(groups):
        mrow = []
        for r, (raw, c) in enumerate(row):
            if not c:
                mrow.append((b"", 0))
                continue
            p = tmp_path / f"o{o}r{r}"
            p.write_bytes(raw)
            with open(p, "rb") as fh:
                mrow.append((_mmap.mmap(fh.fileno(), 0, access=_mmap.ACCESS_READ), c))
        maps.append(mrow)
    im = sh.SortedKnownParts(maps, len(ks), 4, bits=10)
    assert im.mapped_bytes() == im.key_bytes() == 16 * len(ks) and im.nbytes() == index
    tbl = sh.rebuild_known_parts([[p for p in row] for row in groups], len(ks), 4)
    assert tbl.nbytes() > 0 and not hasattr(tbl, "key_bytes")


def test_sorted_known_parts_is_exact_at_the_wide_widths():
    """bits = 28 and 32, the widths the matrix above no longer runs: keys
    confined to a narrow prefix window (their first three bytes fixed), so
    each part's prefix interval stays small and the test stays cheap, with
    enough spread in the fourth byte and beyond to put keys in many buckets
    and on their boundaries."""
    base = bytes([0x55, 0x66, 0x77])                 # owner 1 of 3 (0x5556..0xAAAA)
    ks = set()
    for i in range(3000):
        d = hashlib.blake2b(f"wide{i}".encode(), digest_size=16).digest()
        ks.add(base + d[3:])
    ks = sorted(ks)
    for n_owners in (3, 1, 4):
        groups = _known_groups(ks, n_owners, seed=5)
        ref = set(ks)
        for bits in (28, 32):
            ix = sh.SortedKnownParts(groups, len(ks), n_owners, bits=bits)
            assert ix.nbytes() - 16 * len(ks) < 4 * ((1 << (bits - 24)) + 2) * 2 + 64
            for k in ks:
                assert k in ix, (n_owners, bits, k.hex())
            for k in ks[:200]:
                for miss in (k[:15] + bytes([(k[15] + 1) % 256]), base + bytes([k[3] ^ 0x80]) + k[4:]):
                    assert (miss in ix) == (miss in ref), (n_owners, bits, miss.hex())


def test_the_bucket_offsets_are_native_and_refuse_to_wrap(monkeypatch):
    """review round 8 on F-2S, findings 4 and 7. The offsets are a NATIVE
    uint32 array (the first build stored `<u4` and read it through a native
    "I" view -- right only little-endian with a 4-byte C int), and a part
    whose key count a uint32 offset cannot address is REFUSED rather than
    wrapped. The bound is lowered through the module value, so no 64 GiB
    fixture is needed."""
    ks = sorted(set(digests(40, "native")))
    raw = b"".join(ks)
    p_lo, p_hi, off = sh._bucket_offsets(raw, 32 - 12, "t")
    assert off.dtype.isnative and off.dtype.itemsize == 4 and off.dtype.kind == "u"
    assert int(off[0]) == 0 and int(off[-1]) == len(ks) and len(off) == p_hi - p_lo + 2
    mv = memoryview(off)
    assert isinstance(mv[len(off) - 1], int) and mv[len(off) - 1] == len(ks)
    monkeypatch.setattr(sh, "KNOWN_PART_MAX_KEYS", 3)
    four = sorted(k for k in ks if sh.owner(k, 1) == 0)[:4]
    with pytest.raises(sh.ShardRefusal, match="more than the 3 a uint32 bucket offset"):
        sh.SortedKnownParts([[(b"".join(four), 4), (b"", 0)]], 4, 1)
    assert len(sh.SortedKnownParts([[(b"".join(four[:3]), 3), (b"", 0)]], 3, 1)) == 3


def test_the_known_switch_is_parsed_strictly():
    """review round 8 on F-2S, finding 5: unset, `index` and `table` are
    the only values; anything else -- a typo, an empty string -- is refused
    at import, because the launcher exports only the canonical pinned value
    to a shard and a silently-accepted typo would never be seen again."""
    import subprocess
    code = "import sharded as sh; print('mode', 'index' if sh._KNOWN_INDEX else 'table')"
    base = {k: v for k, v in os.environ.items() if k != "BOOTSTRAP_RULES_SHARD_KNOWN"}
    for val, want in ((None, "index"), ("index", "index"), ("table", "table"), ("", None), ("talbe", None)):
        env = dict(base)
        if val is not None:
            env["BOOTSTRAP_RULES_SHARD_KNOWN"] = val
        r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT / "scripts"), env=env,
                           capture_output=True, text=True, timeout=120)
        if want is None:
            assert r.returncode != 0 and "must be unset, 'index' or 'table'" in (r.stderr + r.stdout), (val, r)
        else:
            assert r.returncode == 0 and f"mode {want}" in r.stdout, (val, r.stderr[-400:])


def _child_sees_G(q):
    import pipeline_prototype as pp
    q.put(pp._G.get("f2s_fork_probe"))


def test_the_pool_context_is_fork_so_the_workers_inherit_G():
    """F-2S (review round 7, finding 6): the workers receive `_G` -- the known
    structure and its MAPPINGS -- only because `fork` hands them the parent's
    address space. Under `spawn`/`forkserver` they would start with an empty
    module. It was the resolved default and nowhere stated."""
    import multiprocessing
    import pipeline_prototype as pp
    assert sh.fork_context().get_start_method() == "fork"
    assert pp.Pool.__self__.get_start_method() == "fork"
    pp._G["f2s_fork_probe"] = b"inherited"
    try:
        ctx = multiprocessing.get_context("fork")
        q = ctx.Queue()
        p = ctx.Process(target=_child_sees_G, args=(q,))
        p.start()
        got = q.get(timeout=60)
        p.join(60)
        assert got == b"inherited", "the child did not inherit _G"
    finally:
        pp._G.pop("f2s_fork_probe", None)


def test_sorted_keys_membership_is_exact_including_nul_padded_keys():
    ks = digests(2000, "sk") + [b"a" + b"\0" * 15, b"a" + b"\0" * 14 + b"b",
                                b"a\0b" + b"\0" * 13, b"\0" * 15 + b"\x01"]
    ks = sorted(set(ks))
    raw = b"".join(ks)
    sha = hashlib.sha256(raw).hexdigest()
    sk = sh.SortedKeys(raw, len(ks), sha)
    for k in ks:
        assert k in sk
    absent = digests(300, "no") + [b"a" + b"\0" * 13 + b"bb", b"a\0" + b"\0" * 14]
    absent = [a for a in absent if a not in set(ks)]
    assert not any(a in sk for a in absent)
    assert sk.contains_many(ks[:10] + absent[:10]) == [True] * 10 + [False] * 10
    with pytest.raises(sh.ShardRefusal, match="declared"):
        sh.SortedKeys(raw, len(ks) - 1, sha)
    with pytest.raises(sh.ShardRefusal, match="sha"):
        sh.SortedKeys(raw, len(ks), "0" * 64)
    with pytest.raises(sh.ShardRefusal, match="increasing"):
        sh.SortedKeys(raw[16:32] + raw[:16], 2,
                      hashlib.sha256(raw[16:32] + raw[:16]).hexdigest())
    empty = sh.SortedKeys(b"", 0, hashlib.sha256(b"").hexdigest())
    assert ks[0] not in empty


# -------------------------------------------------- publish + verify --

def test_publish_is_atomic_never_replaces_and_open_verified_checks_the_object(
        tmp_path):
    dfd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        sha, nb = sh.publish_bytes(dfd, "x.bin", b"hello")
        assert (tmp_path / "x.bin").read_bytes() == b"hello"
        assert not [p for p in tmp_path.iterdir() if ".tmp-" in p.name]
        with pytest.raises(sh.ShardRefusal, match="never replaced"):
            sh.publish_bytes(dfd, "x.bin", b"other")
        assert (tmp_path / "x.bin").read_bytes() == b"hello"
        # round 19, finding 5: the publication is a hard LINK, which the
        # kernel refuses atomically if the name exists -- a file, or an
        # EMPTY directory (which a plain rename would silently replace);
        # nothing is moved, the temp stays for the caller to see
        (tmp_path / "emptydir").mkdir()
        (tmp_path / "srcfile").write_bytes(b"s")
        with pytest.raises(sh.ShardRefusal, match="never replaced"):
            sh.link_noreplace("srcfile", "emptydir", dfd)
        assert (tmp_path / "srcfile").exists() and (tmp_path / "emptydir").is_dir()
        sh.link_noreplace("srcfile", "moved", dfd)
        assert (tmp_path / "moved").read_bytes() == b"s" and not (tmp_path / "srcfile").exists()
        fd = sh.open_verified(dfd, "x.bin", sha, nb, "t")
        assert os.read(fd, 10) == b"hello"
        os.close(fd)
        with pytest.raises(sh.ShardRefusal, match="hashes to"):
            sh.open_verified(dfd, "x.bin", "0" * 64, nb, "t")
        with pytest.raises(sh.ShardRefusal, match="declared"):
            sh.open_verified(dfd, "x.bin", sha, nb + 1, "t")
        # a symlink in place of the file is refused (O_NOFOLLOW), and so
        # is a directory
        os.symlink("x.bin", tmp_path / "lnk")
        with pytest.raises(sh.ShardRefusal, match="cannot open"):
            sh.open_verified(dfd, "lnk", sha, nb, "t")
        (tmp_path / "d").mkdir()
        with pytest.raises(sh.ShardRefusal):
            sh.open_verified(dfd, "d", sha, nb, "t")
    finally:
        os.close(dfd)


# ------------------------------------------------------- env canary --

_ENV_RE = re.compile(r"os\.environ(?:\.get\(|\[)\s*['\"]"
                     r"((?:BOOTSTRAP_RULES|PIPELINE)_[A-Z0-9_]+)")


def test_every_pipeline_environment_control_is_classified():
    """Round 17, finding 2: `BOOTSTRAP_RULES_ROT` / `CONN` are
    import-latched kernel selectors that the sanitised shard environment
    would have stripped. Every BOOTSTRAP_RULES_* / PIPELINE_* name read
    anywhere under scripts/ or src/bootstrap_rules/ must be in exactly one
    of PINNED_ENV (exported to shards) or COORDINATOR_ONLY_ENV."""
    names = set()
    for p in list((ROOT / "src" / "bootstrap_rules").rglob("*.py")) + \
            [ROOT / "scripts" / f for f in
             ("pipeline_prototype.py", "sharded.py", "packed_input.py",
              "embedding_cusp_shim.py", "constructive_pipeline.py",
              "flat_digest_set.py", "dissect_pinned_graphs.py",
              "probe_lightport_quotient.py")]:
        names |= set(_ENV_RE.findall(p.read_text()))
    pinned, coord = set(sh.PINNED_ENV), set(sh.COORDINATOR_ONLY_ENV)
    assert not (pinned & coord)
    unclassified = names - pinned - coord
    assert not unclassified, unclassified
    # and the two the round named are on the shard side
    assert {"BOOTSTRAP_RULES_ROT", "BOOTSTRAP_RULES_CONN",
            "BOOTSTRAP_RULES_ENGINE"} <= pinned


def test_refusals_are_not_asserts():
    src = (ROOT / "scripts" / "sharded.py").read_text()
    assert "\n    assert " not in src and "\nassert " not in src, \
        "an acceptance test in sharded.py is an assert"


# ================================================== the slow half, L = 7 ==

slow = pytest.mark.slow
L7 = 7


def _have_data():
    return all((ROOT / "data" / "f_graphs" / f"f_graph_{n}.parquet").exists()
               for n in (L7 - 1, L7))


needs_data = pytest.mark.skipif(not _have_data(),
                                reason="loop 6/7 f-graph data not present")

_ENGINE = os.environ.get("BOOTSTRAP_RULES_ENGINE", "pure")


@pytest.fixture(scope="module")
def packed6(tmp_path_factory):
    """A packed loop-6 input built under THIS engine, in a directory the
    tests own (`BOOTSTRAP_RULES_PACKED_DIR`)."""
    d = tmp_path_factory.mktemp("packed")
    env = _base_env(d)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "packed_input.py"),
                        "build", str(L7 - 1)], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return d


def _base_env(packed_dir):
    env = {k: v for k, v in os.environ.items()
           if not (k.startswith("BOOTSTRAP_RULES_") or k.startswith("PIPELINE_")
                   or k == "PYTHONOPTIMIZE")}
    env.update(BOOTSTRAP_RULES_ENGINE=_ENGINE, PYTHONHASHSEED="0",
               BOOTSTRAP_RULES_PACKED_INPUT="1",
               BOOTSTRAP_RULES_PACKED_DIR=str(packed_dir))
    return env


def _env(tmp_path, packed_dir, **extra):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    env = _base_env(packed_dir)
    env.update(BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
               BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"))
    env.update(extra)
    return env


def _run(tmp_path, packed_dir, tag, *args, env_extra=None, expect=0):
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "pipeline_prototype.py"),
           str(L7), "--procs=4", f"--out-tag={tag}", "--barrier-shas",
           "--post-s-sweep", *args]
    r = subprocess.run(cmd, cwd=ROOT, env=_env(tmp_path, packed_dir,
                                               **(env_extra or {})),
                       capture_output=True, text=True)
    if expect is not None:
        assert r.returncode == expect, (r.returncode, r.stdout[-3000:],
                                        r.stderr[-3000:])
    art = None
    p = tmp_path / "artifacts" / f"prototype_L{L7}_{tag}.json"
    if p.exists():
        art = json.loads(p.read_text())
    return r, art


def _shas(a):
    return tuple(a[k] for k in ("system_sha", "content_sha", "status_sha",
                                "final_values_sha"))


def _parity(sharded, ref, **kw):
    spec = importlib.util.spec_from_file_location(
        "sharded_parity", ROOT / "scripts" / "sharded_parity.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.check(sharded, ref, **kw)


import json  # noqa: E402


@pytest.fixture(scope="module")
def reference(tmp_path_factory, packed6):
    """The single-node run with round 0's drains deferred (M12-A's F2) --
    the parity reference since M12-D.4: sharded mode is DEFER-equivalent
    by construction, and the residual-solve contract turned out not to be
    sha-preserving at L = 11 -- once per module."""
    d = tmp_path_factory.mktemp("ref")
    r, art = _run(d, packed6, "ref7",
                  env_extra={"BOOTSTRAP_RULES_DEFER_SOLVE": "1"})
    assert "P(L) EXACT" in r.stdout
    assert art["barrier_shas"] and len(art["barriers"]) >= 3
    return art


@slow
@needs_data
def test_sharded_reproduces_the_single_node_barrier_solve_run(
        tmp_path, packed6, reference):
    r, art = _run(tmp_path, packed6, "sh2", "--shards=2",
                  f"--shard-dir={tmp_path / 'shards'}", "--shard-procs=2")
    assert "P(L) EXACT" in r.stdout
    assert _shas(art) == _shas(reference)
    assert art["barriers"] == reference["barriers"]
    assert _parity(art, reference, n=2) == []
    steps = [m["step"] for m in art["sharded"]["ledger"]]
    assert steps[:3] == ["r0.pull", "s1.A", "s1.B"]
    assert all(m["merge_complete"] for m in art["sharded"]["ledger"])
    # the coordinator lock was released with the run (a closed descriptor
    # used to leave it behind)
    assert not (tmp_path / "shards" / "coordinator.lock").exists()
    assert "coordinator lock taken" in r.stdout


@slow
@needs_data
def test_n_equals_1_goes_through_the_files(tmp_path, packed6, reference):
    """Gate 2 (G4): route-to-self is the same serialization and merge."""
    r, art = _run(tmp_path, packed6, "sh1", "--shards=1",
                  f"--shard-dir={tmp_path / 'shards'}", "--shard-procs=4")
    assert _shas(art) == _shas(reference)
    assert _parity(art, reference, n=1) == []
    led = {m["step"]: m for m in art["sharded"]["ledger"]}
    assert led["r0.pull"]["counters"]["inserts_received"] == \
        led["r0.pull"]["counters"]["inserts_accepted"]
    for step in ("r0.pull", "s1.A", "s1.B"):
        byts = sum(rr["consumed"]["bytes"]
                   for a in led[step]["accepted"].values()
                   for rr in a["roles"].values())
        assert byts > 0, step


def _manifests(shard_dir):
    """{(round, step, shard): projection} over every published attempt."""
    out = {}
    for mf in sorted(Path(shard_dir).glob("round*/*/shard*/manifest.json")):
        m = json.loads(mf.read_text())
        rnd, step, att = mf.parts[-4], mf.parts[-3], mf.parts[-2]
        out.setdefault((rnd, step, m["attempt"]["shard"]), {})[att] = \
            m["projection"]
    return out


@slow
@needs_data
def test_a_killed_shard_is_requeued_and_every_projection_is_identical(
        tmp_path, packed6, reference):
    """Plan section 4.3, leg 1. The death is OBSERVED before the outcome
    is judged: the hook fired, the shard's orphan holds a non-empty file,
    merge.json lists it, and the requeued attempt's projection equals the
    clean run's."""
    clean_dir = tmp_path / "clean"
    _r, clean = _run(tmp_path, packed6, "clean", "--shards=2",
                     f"--shard-dir={clean_dir}", "--shard-procs=2")
    kill_dir = tmp_path / "kill"
    r, art = _run(tmp_path, packed6, "kill", "--shards=2",
                  f"--shard-dir={kill_dir}", "--shard-procs=2",
                  "--shard-kill=s1.B:1")
    assert "KILL HOOK fired on s1.B shard 1 attempt 0" in r.stdout
    assert "exited -9 [killed] (signal 9)" in r.stdout   # a local child: -9;
    # through srun the same death reads "exited 137 (signal 9)" (probe 3)
    orphan = kill_dir / "round001_s1" / "B" / "shard1.a0"
    assert orphan.is_dir() and not (orphan / "manifest.json").exists(), \
        "the killed attempt must be a directory WITHOUT a manifest"
    assert any(p.stat().st_size > 0 for p in orphan.iterdir()), \
        "the orphan must hold a non-empty output (the kill was after the roles)"
    merge = json.loads((kill_dir / "round001_s1" / "B" / "merge.json").read_text())
    assert merge["orphans"] == ["shard1.a0"]
    assert merge["accepted"]["1"]["attempt"] == 1
    assert merge["launches"] == 3
    assert _shas(art) == _shas(clean) == _shas(reference)
    assert art["barriers"] == reference["barriers"]
    pk, pc = _manifests(kill_dir), _manifests(clean_dir)
    assert set(pk) == set(pc)
    for k in pc:
        (proj_c,) = pc[k].values()
        for att, proj_k in pk[k].items():
            assert proj_k == proj_c, (k, att)


def _locks_of(stdout):
    return [Path(m) for m in re.findall(r"lock taken: (\S+) ", stdout)]


@slow
@needs_data
def test_a_coordinator_killed_mid_merge_resumes_from_the_barrier(
        tmp_path, packed6, reference):
    """Plan sections 3.4 and 4.3, leg 2. The coordinator dies after the
    first absorbed record of sweep 1's merge; the three locks it leaves
    are removed by hand as the refusals say; the resume reuses the
    accepted attempts without relaunching them. Two mutations first: a
    task file that differs, and an accepted attempt missing a role, must
    each be REFUSED by the resume."""
    ck = tmp_path / "ck.pkl"
    sd = tmp_path / "shards"
    base = ["--shards=2", f"--shard-dir={sd}", "--shard-procs=2",
            f"--checkpoint={ck}"]
    r, art = _run(tmp_path, packed6, "crash", *base,
                  "--shard-kill=coordinator:s1.B", expect=75)
    assert "KILL HOOK: coordinator exits" in r.stdout
    assert art is None
    assert ck.exists()
    assert (sd / "round001_s1" / "B" / "shard0.a0" / "manifest.json").exists()
    assert not (sd / "round001_s1" / "B" / "merge.json").exists()
    # the three locks a crashed run leaves
    locks = _locks_of(r.stdout)
    assert len(locks) == 3 and all(p.exists() for p in locks), locks

    def resume(tag, expect):
        return _run(tmp_path, packed6, tag, *base, f"--resume={ck}",
                    expect=expect)

    # refused while any lock stands, naming it
    r2, _ = resume("locked", expect=None)
    assert r2.returncode != 0 and "LOCKED" in r2.stderr
    for p in locks:
        p.unlink()
    # mutation 1: a task file that is not what the resume would write
    tpath = sd / "round001_s1" / "B" / "task_shard0.json"
    orig = tpath.read_bytes()
    tpath.write_bytes(orig.replace(b'"N":2', b'"N":3'))
    r3, _ = resume("mut1", expect=None)
    assert r3.returncode != 0 and "differs from what this run would write" \
        in r3.stderr
    tpath.write_bytes(orig)
    for p in _locks_of(r3.stdout):
        p.unlink(missing_ok=True)
    # mutation 2: an accepted attempt missing one of its roles
    victim = sd / "round001_s1" / "B" / "shard0.a0" / "to1.inserts"
    keep = victim.read_bytes()
    victim.unlink()
    r4, _ = resume("mut2", expect=None)
    assert r4.returncode != 0 and "cannot open to1.inserts" in r4.stderr
    victim.write_bytes(keep)
    for p in _locks_of(r4.stdout):
        p.unlink(missing_ok=True)
    # the genuine resume
    r5, art5 = resume("resumed", expect=0)
    assert "P(L) EXACT" in r5.stdout
    assert "reused (resume)" in r5.stdout
    assert _shas(art5) == _shas(reference)
    led = {m["step"]: m for m in art5["sharded"]["ledger"]}
    assert led["s1.B"]["launches"] == 0, "the accepted attempts were reused"
    assert led["r0.pull"]["merge_complete"] and led["s1.A"]["merge_complete"]
    # the barriers the resumed run computed equal the reference's tail
    tags = [b["tag"] for b in art5["barriers"]]
    ref_by = {b["tag"]: b for b in reference["barriers"]}
    assert tags and all(art5["barriers"][i] == ref_by[t]
                        for i, t in enumerate(tags))
    # and the ledger -- restored from the checkpoint for the pre-crash
    # steps, this run's own for the rest -- carries every step with its
    # accepted projections equal to a clean run's (round 19: compare
    # projections here as the shard-kill test does)
    assert [mm["step"] for mm in art5["sharded"]["ledger"]][:5] == \
        ["r0.pull", "s1.A", "s1.B", "s2.A", "s2.B"]
    _rc, clean = _run(tmp_path, packed6, "clean2", "--shards=2",
                      f"--shard-dir={tmp_path / 'clean2'}", "--shard-procs=2")
    pk, pc = _manifests(sd), _manifests(tmp_path / "clean2")
    assert set(pk) == set(pc)
    for k in pc:
        (proj_c,) = pc[k].values()
        for att, proj_k in pk[k].items():
            assert proj_k == proj_c, (k, att)


@slow
@needs_data
def test_a_resume_under_changed_code_or_kernel_control_is_refused(
        tmp_path, packed6):
    """Round 19, finding 1: a crash after a barrier checkpoint and before
    the next step's task files exist, then a resume under (a) changed
    worker-side source, (b) a changed import-latched kernel control. Both
    must be refused before any task is issued -- (a) by run.json's source
    map, (b) by run.json's pinned environment and by the checkpoint's
    config tuple (v15)."""
    ck = tmp_path / "ck.pkl"
    sd = tmp_path / "shards"
    base = ["--shards=2", f"--shard-dir={sd}", "--shard-procs=2",
            f"--checkpoint={ck}"]
    # exit right after the FIRST save: the r0-boundary checkpoint, before
    # round001 exists
    r, art = _run(tmp_path, packed6, "c1", *base, expect=None,
                  env_extra={"BOOTSTRAP_RULES_CKPT_EXIT_AFTER": "1"})
    assert "simulated crash" in r.stdout and art is None
    assert ck.exists() and not (sd / "round001_s1").exists()
    for p in _locks_of(r.stdout):
        p.unlink()

    def resume(tag, env_extra=None):
        return _run(tmp_path, packed6, tag, *base, f"--resume={ck}",
                    expect=None, env_extra=env_extra)

    # (a) changed source: a comment appended to the shard module
    src = ROOT / "scripts" / "sharded.py"
    orig = src.read_bytes()
    try:
        src.write_bytes(orig + b"\n# mutation: round 19 finding 1\n")
        ra, _ = resume("src")
    finally:
        src.write_bytes(orig)
    assert ra.returncode != 0 and "describes a different run" in ra.stderr
    for p in _locks_of(ra.stdout):
        p.unlink(missing_ok=True)
    # (b) a changed kernel control
    rb, _ = resume("rot", env_extra={"BOOTSTRAP_RULES_ROT": "nx"})
    assert rb.returncode != 0
    assert ("describes a different run" in rb.stderr
            or "config" in rb.stderr), rb.stderr[-800:]
    for p in _locks_of(rb.stdout):
        p.unlink(missing_ok=True)
    # and the genuine resume runs to the standard answer
    rc_, art_ = resume("ok")
    assert rc_.returncode == 0 and "P(L) EXACT" in rc_.stdout
    assert "merge record(s) restored" in rc_.stdout


@slow
@needs_data
def test_the_forced_productive_phase_p_runs_sharded(tmp_path, packed6,
                                                    reference):
    """`--sweep-sample=1000` truncates Phase D at L = 7 so Phase P has to
    do the closure (test_post_s_integration); sharded, it must land on the
    same four shas."""
    r, art = _run(tmp_path, packed6, "shsample", "--shards=2",
                  f"--shard-dir={tmp_path / 'shards'}", "--shard-procs=2",
                  "--sweep-sample=1000")
    assert "P(L) EXACT" in r.stdout
    assert art["post_s_sweep"]["rounds"], "Phase P was not productive"
    assert _shas(art) == _shas(reference)


@slow
@needs_data
def test_shared_key_positive_control(tmp_path, packed6, reference):
    """Plan section 2.3.1: a fibre key routed from several (driver, dtspec)
    candidates, and a graph inserted with several specs, must give the
    same canonical record / orbit keys whichever candidate is used."""
    sd = tmp_path / "shards"
    _run(tmp_path, packed6, "pc", "--shards=2", f"--shard-dir={sd}",
         "--shard-procs=2")
    by_key = {}
    for f in sorted((sd / "round001_s1" / "A").glob("shard*/to*.triples")):
        for key, d, dt, spec in sh.iter_run(f.read_bytes(), "triples"):
            by_key.setdefault(key, set()).add((d, dt, spec))
    multi = {k: v for k, v in by_key.items() if len(v) >= 2}
    assert multi, "no shared key at L = 7 -- the control would be vacuous"
    by_d = {}
    for f in sorted(sd.glob("round*/*/shard*/to*.inserts")):
        for d, spec, st in sh.iter_run(f.read_bytes(), "inserts"):
            by_d.setdefault(d, {})[spec] = st
    multi_d = {d: v for d, v in by_d.items() if len(v) >= 2}
    assert multi_d, "no graph with two specs -- the control would be vacuous"
    # open / survey every candidate in this process
    env = _env(tmp_path, packed6)
    os.environ.update({k: env[k] for k in sh.PINNED_ENV if k in env})
    pp = sys.modules.get("pipeline_prototype")
    if pp is None:
        spec = importlib.util.spec_from_file_location(
            "pipeline_prototype", ROOT / "scripts" / "pipeline_prototype.py")
        pp = importlib.util.module_from_spec(spec)
        sys.modules["pipeline_prototype"] = pp
        spec.loader.exec_module(pp)
    import packed_input
    packed_input.PACKED_DIR = Path(packed6)
    dlm1 = packed_input.PackedLoop(Path(packed6) / f"loop_{L7 - 1}.pkl0")
    pp._G["dlm1"] = dlm1
    pp._G["idx_prev"] = {dlm1.digest(i): i for i in range(len(dlm1))}
    pp._G["rulec"] = True
    pp._G["rulec_member"] = False
    pp._G["known"] = frozenset()        # materialize EVERY member
    n_keys = 0
    for key, cands in sorted(multi.items())[:60]:
        outs = []
        for d, dt, spec in sorted(cands):
            rec, _kp = pp._open_job((key, spec, dt))
            k2, digs, auts, rhs, specs, stats = rec
            assert k2 == key
            outs.append((sh.canon_record(digs, auts, rhs),
                         {m: tuple(s) for m, s in stats.items()}))
        assert all(o == outs[0] for o in outs), key.hex()
        n_keys += 1
    n_d = 0
    for d, specs in sorted(multi_d.items())[:60]:
        assert len(set(specs.values())) == 1, "statuses differ"
        keysets = []
        for spec in sorted(specs):
            _d, blob = pp._survey_job((d, spec))
            keysets.append({k for k, _dt in pp.iter_orbits(blob)})
        assert all(s == keysets[0] for s in keysets), d.hex()
        n_d += 1
    assert n_keys and n_d


# ---------------------------------------------- the runner's refusals --

def _task(tmp_path, **over):
    t = {"format_version": sh.FORMAT_VERSION, "owner_version": sh.OWNER_VERSION,
         "loop": 7, "engine": _ENGINE, "N": 2, "shard": 0, "procs": 1,
         "step": {"index": 0, "name": "r0.pull", "phase": "r0",
                  "kind": "pull"},
         "roles": sh.roles_for("pull", 2),
         "payload": {"nz_prev_slice": [0, 1], "n_nz_prev": 1},
         "state": {"known_sha": "0" * 64, "n_known": 0,
                   "opened_sha": "0" * 64, "n_opened": 0},
         "state_dir": str(tmp_path), "step_dir": str(tmp_path),
         "flags": {"rulec": True, "rulec_member": False, "r0_budget": 0,
                   "memprof": False},
         "pinned_env": {k: os.environ.get(k) for k in sh.PINNED_ENV},
         "input": {"name": "loop_6.pkl0", "sha256": "0" * 64, "bytes": 0},
         "source": sh.sha256_files(), "commit": None, "dirty": []}
    t.update(over)
    p = tmp_path / "task.json"
    p.write_text(sh.json_dumps_canonical(t))
    return p


def test_the_shard_refuses_a_version_an_environment_and_a_source_mismatch(
        tmp_path, monkeypatch):
    for k in sh.PINNED_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("BOOTSTRAP_RULES_ENGINE", _ENGINE)
    with pytest.raises(sh.ShardRefusal, match="version"):
        sh.run_task(_task(tmp_path, format_version=99), 0)
    t = _task(tmp_path)
    monkeypatch.setenv("BOOTSTRAP_RULES_ROT", "nx")
    with pytest.raises(sh.ShardRefusal, match="BOOTSTRAP_RULES_ROT"):
        sh.run_task(t, 0)
    monkeypatch.delenv("BOOTSTRAP_RULES_ROT")
    monkeypatch.setenv("BOOTSTRAP_RULES_DEFER_SOLVE", "1")
    with pytest.raises(sh.ShardRefusal, match="unpinned"):
        sh.run_task(t, 0)
    monkeypatch.delenv("BOOTSTRAP_RULES_DEFER_SOLVE")
    src = sh.sha256_files()
    src["scripts/sharded.py"] = "0" * 64
    with pytest.raises(sh.ShardRefusal, match="source differs"):
        sh.run_task(_task(tmp_path, source=src), 0)
    with pytest.raises(sh.ShardRefusal, match="role list"):
        sh.run_task(_task(tmp_path, roles=["to0.records"]), 0)


def test_the_shard_refuses_to_run_under_python_O(tmp_path):
    t = _task(tmp_path)
    r = subprocess.run([sys.executable, "-O", str(ROOT / "scripts" / "sharded.py"),
                        "run", str(t)], capture_output=True, text=True,
                       cwd=ROOT)
    assert r.returncode == 3 and "-O" in r.stderr


# ---------------------------------------------- the parity script itself --

def _parity_mod():
    spec = importlib.util.spec_from_file_location(
        "sharded_parity", ROOT / "scripts" / "sharded_parity.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _synthetic_pair(n=2):
    """A minimal sharded artifact and its reference that PASS, to mutate."""
    def bar(tag, fresh, nxt):
        return {"tag": tag, "fibres_sha": "f" + tag, "graphs_sha": "g" + tag,
                "status_sha": "s", "values_sha": "v", "blocked_sha": "b",
                "next_drivers_sha": nxt, "fresh": fresh, "new_nz": 1,
                "new_unknown": 1, "n_graphs": 3, "n_val": 2, "n_blocked": 0,
                "residual_valued": [0, 0], "n_next_drivers": 1}
    barriers = [bar("r0", 10, "d0"), bar("s1", 4, "d1"), bar("s2", 0, "d2")]
    ref = {"system_sha": "A", "content_sha": "B", "status_sha": "C",
           "final_values_sha": "D", "wrong": 0, "unmapped": 0,
           "opened_residual_failures": 0, "missing_nonzero_nondtless": 0,
           "record_stream": True, "fibres": 14,
           "opened": {"round0": 10, "sweep": 4}, "barrier_shas": True,
           "barriers": barriers}

    def role(nb):
        m = {"sha256": "x", "bytes": nb, "count": nb // 10}
        return {"accepted": dict(m), "consumed": dict(m)}

    def step(name, counters, nb):
        kind = ("pull" if name.endswith(".pull") else
                "survey" if name.endswith(".A") else "open")
        acc = {str(i): {"attempt": 0, "dir": f"shard{i}.a0",
                        "roles": {r: role(nb) for r in sh.roles_for(kind, n)},
                        "counters": {}, "kpath_counts": {},
                        "meta": {"memprof": {"clean_samples": 2,
                                             "max_private_dirty": 1000}}}
               for i in range(n)}
        return {"step": name, "tasks": {str(i): chr(97 + i) * 64
                                        for i in range(n)},
                "accepted": acc, "orphans": [], "redundant": [],
                "launches": n, "counters": counters,
                "walls": {"wait_s": 1.0}, "state_publish": {},
                "merge_complete": True}
    ledger = [step("r0.pull", {"inserts_received": 6, "inserts_accepted": 5,
                               "records_received": 10, "records_absorbed": 10,
                               "duplicate_insert_ratio": "6/5"}, 100),
              step("s1.A", {"triples_routed": 7}, 70),
              step("s1.B", {"inserts_received": 2, "inserts_accepted": 2,
                            "records_received": 4, "records_absorbed": 4,
                            "duplicate_insert_ratio": "1"}, 40),
              step("s2.A", {"triples_routed": 0}, 0),
              step("s2.B", {"inserts_received": 0, "inserts_accepted": 0,
                            "records_received": 0, "records_absorbed": 0,
                            "duplicate_insert_ratio": None}, 0)]
    sharded = json.loads(json.dumps(ref))
    sharded["sharded"] = {"N": n, "shard_procs": 1, "dir": "x",
                          # the synthetic artifact DECLARES the layout it
                          # built, exactly as a real run does: the fixture's
                          # roles come from sh.roles_for, so the checker must
                          # expect the same mode rather than its own default
                          "shard_format_version": sh.FORMAT_VERSION,
                          "step1": sh._STEP1,
                          "ledger": ledger,
                          "max_worker_private_dirty_by_step": {
                              m["step"]: 1000 for m in ledger}}
    ref["memprof_workers"] = {"worker_max_private_dirty_by_phase": {
        "r0": 2000, "s1": 2000, "s2": 2000}}
    return sharded, ref


def test_parity_passes_the_synthetic_pair_and_fails_each_mutation():
    """The gate's diff must FAIL on: a differing final sha, a differing
    barrier entry, a vanished barrier, a skipped step, a merge left
    incomplete, an accepted-but-unconsumed role, consumed != accepted, a
    productive step with no bytes (a bypass), an absorbed count that does
    not match the barrier's `fresh`, and an N = 1 duplicate ratio above 1.
    (plan section 4.4's mutation list, executable)."""
    m = _parity_mod()
    good, ref = _synthetic_pair()
    assert m.check(good, ref, n=2) == []

    def mutated(f):
        s = json.loads(json.dumps(good))
        f(s)
        return m.check(s, ref, n=2)

    assert mutated(lambda s: s.update(content_sha="Z"))
    assert mutated(lambda s: s["barriers"][1].update(values_sha="Z"))
    assert mutated(lambda s: s["barriers"].pop())
    assert mutated(lambda s: s["sharded"]["ledger"].pop(2))        # s1.B
    assert mutated(lambda s: s["sharded"]["ledger"][2].update(
        merge_complete=False))
    assert mutated(lambda s: s["sharded"]["ledger"][2]["accepted"]["0"]
                   ["roles"]["records.bin"].update(consumed=None))
    assert mutated(lambda s: s["sharded"]["ledger"][2]["accepted"]["0"]
                   ["roles"]["records.bin"]["consumed"].update(bytes=1))
    assert mutated(lambda s: [r.update(accepted={"sha256": "x", "bytes": 0,
                                                 "count": 0},
                                       consumed={"sha256": "x", "bytes": 0,
                                                 "count": 0})
                              for a in s["sharded"]["ledger"][2]["accepted"].values()
                              for r in a["roles"].values()])
    assert mutated(lambda s: s["sharded"]["ledger"][2]["counters"].update(
        records_absorbed=3))
    assert mutated(lambda s: s["sharded"]["ledger"][0]["accepted"].pop("1"))
    # round 19, finding 3: shard keys must be exactly 0..N-1, task shas
    # present, and every attempt's role set exact; memory entries for every
    # step and a clean sample per attempt
    assert mutated(lambda s: s["sharded"]["ledger"][0]["accepted"].update(
        {"2": s["sharded"]["ledger"][0]["accepted"].pop("1")}))
    assert mutated(lambda s: s["sharded"]["ledger"][0]["tasks"].pop("1"))
    assert mutated(lambda s: s["sharded"]["ledger"][0]["tasks"].update(
        {"1": "z" * 64}))          # round 20, LOW: 64 chars is not a sha
    assert mutated(lambda s: s["sharded"]["ledger"][0]["accepted"]["0"]
                   ["roles"].pop("to1.inserts"))
    assert mutated(lambda s: s["sharded"]["ledger"][2]["accepted"]["0"]
                   ["roles"].update({"extra.bin": s["sharded"]["ledger"][2]
                                     ["accepted"]["0"]["roles"]["records.bin"]}))
    mm = json.loads(json.dumps(good))
    assert m.check(mm, ref, n=2, memprof_ref=ref) == []
    assert m.check(dict(mm, sharded=dict(mm["sharded"], max_worker_private_dirty_by_step={
        "r0.pull": 1000})), ref, n=2, memprof_ref=ref)
    mm2 = json.loads(json.dumps(good))
    mm2["sharded"]["ledger"][1]["accepted"]["1"]["meta"]["memprof"]["clean_samples"] = 0
    assert m.check(mm2, ref, n=2, memprof_ref=ref)
    # N = 1: a duplicate ratio above 1 is a construction failure
    one, ref1 = _synthetic_pair(n=1)
    assert m.check(one, ref1, n=1)            # r0.pull has 6/5
    one["sharded"]["ledger"][0]["counters"].update(inserts_received=5)
    assert m.check(one, ref1, n=1) == []
    # resumed mode: a tail of the barriers, cross-bound to the reference
    res = json.loads(json.dumps(good))
    res["barriers"] = res["barriers"][1:]
    assert m.check(res, ref, n=2)
    assert m.check(res, ref, n=2, resumed=True) == []
    res["barriers"][0]["fresh"] = 5
    assert m.check(res, ref, n=2, resumed=True)
    # M12-D.4 (job 24547122): under the srun launcher the mask and no-wave
    # rules judge attempt-0 launches only; a requeued attempt that
    # started after the others finished, on a finished step's cores, is
    # named and not a failure -- while the same overlap between two
    # attempt-0 shards IS
    d4 = json.loads(json.dumps(good))
    d4["sharded"]["allocation"] = {"job_id": "J1", "coordinator_host": "node0",
                                   "R": 8, "logical_per_step": 16,
                                   "threads_per_core": 2, "shard_nodes": 1,
                                   "nodes": 2}
    for st in d4["sharded"]["ledger"]:
        st["launcher"] = "srun"
        for i, a in st["accepted"].items():
            a["meta"].update(host="nodeA", cpus_allowed=("0-7" if i == "0" else "8-15"),
                             t_start=100.0 + int(i), t_done=110.0 + int(i),
                             slurm_job="J1")
            a["launched_by"] = {"job_id": "J1", "coordinator_host": "node0"}
    assert m.check(d4, ref, n=2) == []
    rq = json.loads(json.dumps(d4))
    a1 = rq["sharded"]["ledger"][2]["accepted"]["1"]
    a1.update(attempt=1)
    a1["meta"].update(cpus_allowed="0-7", t_start=120.0, t_done=125.0)
    assert m.check(rq, ref, n=2) == []
    a0 = rq["sharded"]["ledger"][2]["accepted"]["0"]
    a1.update(attempt=0)                     # the same overlap at attempt 0
    assert m.check(rq, ref, n=2)
    # round 21 HIGH 3: the checker REQUIRES the topology -- each of these
    # is a failure on an otherwise passing srun artifact

    def bad(f):
        s = json.loads(json.dumps(d4))
        f(s)
        return m.check(s, ref, n=2)

    assert bad(lambda s: s["sharded"].pop("allocation"))
    assert bad(lambda s: s["sharded"]["ledger"][0]["accepted"]["0"]["meta"].update(cpus_allowed=""))
    assert bad(lambda s: s["sharded"]["ledger"][0]["accepted"]["0"]["meta"].update(cpus_allowed="0-3"))
    assert bad(lambda s: s["sharded"]["ledger"][0]["accepted"]["0"]["meta"].update(host="node0"))
    assert bad(lambda s: s["sharded"]["ledger"][0]["accepted"]["0"]["meta"].update(slurm_job="J2"))
    assert bad(lambda s: s["sharded"]["ledger"][0]["accepted"]["1"]["meta"].update(host="nodeB"))
    # a KILLED attempt 0 (started marker, no manifest) that overlapped an
    # accepted attempt on the same cores is judged too; one that ran before
    # is not
    # round 24 HIGH 2: every attempt is bound to its ISSUANCE record --
    # `launched_by` is derived from it, on a resume too -- so an attempt
    # without one is a failure, not a reported case
    assert bad(lambda s: s["sharded"]["ledger"][0]["accepted"]["0"].update(launched_by=None))
    # round 24 HIGH 1: the exact node the launch targeted, and the launcher
    # of every step record against the artifact's
    assert bad(lambda s: s["sharded"]["ledger"][0]["accepted"]["0"]["launched_by"].update(target_host="nodeB"))
    okn = json.loads(json.dumps(d4))
    okn["sharded"]["ledger"][0]["accepted"]["0"]["launched_by"]["target_host"] = "nodeA"
    assert m.check(okn, ref, n=2) == []
    okn["sharded"]["ledger"][0]["accepted"]["0"]["meta"]["host"] = "nodeA.desy.de"   # the FQDN vs scontrol's short name
    assert m.check(okn, ref, n=2) == []
    assert bad(lambda s: (s["sharded"].update(launcher="srun"),
                          s["sharded"]["ledger"][1].update(launcher="local")))
    killed = {"attempt": 0, "rc": 137, "class": "killed", "launch_wall": 99.0,
              "done_wall": 105.0, "job_id": "J1", "coordinator_host": "node0",
              "started": {"t_start": 99.5, "host": "nodeA",
                          "cpus_allowed": "8-15", "slurm_job": "J1"},
              "result": None}
    assert bad(lambda s: s["sharded"]["ledger"][2].update(
        attempts={"1": [killed, {"attempt": 1, "rc": 0, "class": "done"}]}))
    early = dict(killed, done_wall=99.9, started=dict(killed["started"], t_start=90.0))
    ok = json.loads(json.dumps(d4))
    ok["sharded"]["ledger"][2]["attempts"] = {"1": [early, {"attempt": 1, "rc": 0, "class": "done"}]}
    assert m.check(ok, ref, n=2) == []


# ============================================ M12-D.4: the srun launcher ==

def _executor_kwargs(tmp_path):
    return dict(shard_dir=tmp_path / "sd", n=4, procs=2, loop=7,
                engine=os.environ.get("BOOTSTRAP_RULES_ENGINE", "pure"),
                flags={"rulec": True, "rulec_member": False, "memprof": False},
                input_info={"name": "x", "sha256": "0" * 64, "bytes": 0},
                take_lock=lambda *a, **k: ("lock", None, None, None),
                release_lock=lambda *a, **k: None)


def test_srun_launcher_refuses_outside_slurm_and_oversized_configs(
        tmp_path, monkeypatch):
    """Plan v3 §1 / §8 item 1: q x R must fit the shard nodes' CPUs
    (probe 3: SLURM queues an oversized step rather than refusing it)."""
    for k in ("SLURM_JOB_NUM_NODES", "SLURM_JOB_CPUS_PER_NODE",
              "SLURM_JOB_NODELIST"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("BOOTSTRAP_RULES_ENGINE", _ENGINE)
    with pytest.raises(sh.ShardRefusal, match="outside a SLURM allocation"):
        sh.ShardExecutor(**_executor_kwargs(tmp_path), launcher="srun")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "32(x2)")
    # 4 shards on 1 shard node x 8 CPUs = 32: fits
    ex = sh.ShardExecutor(**_executor_kwargs(tmp_path), launcher="srun",
                          srun_nodes=1, srun_cpus=8)
    assert {k: ex.alloc[k] for k in ("nodes", "cpus_per_node", "q", "R",
                                      "threads_per_core", "logical_per_step",
                                      "nodelist")} == {
        "nodes": 2, "cpus_per_node": [32, 32], "q": 4, "R": 8,
        "threads_per_core": 1, "logical_per_step": 8, "nodelist": None}
    # round 21 HIGH 3: what the checker will require of every attempt
    assert ex.alloc["coordinator_host"] == os.uname().nodename
    assert ex.alloc["shard_nodes"] == 1 and "job_id" in ex.alloc
    ex.close()
    # 4 x 16 = 64 > 32: refused before any step
    with pytest.raises(sh.ShardRefusal, match="waves"):
        sh.ShardExecutor(**dict(_executor_kwargs(tmp_path),
                                shard_dir=tmp_path / "sd2"),
                         launcher="srun", srun_nodes=1, srun_cpus=16)
    # 2 shard nodes need 3 nodes
    with pytest.raises(sh.ShardRefusal, match="needs 3 nodes"):
        sh.ShardExecutor(**dict(_executor_kwargs(tmp_path),
                                shard_dir=tmp_path / "sd3"),
                         launcher="srun", srun_nodes=2, srun_cpus=8)
    # UNITS (job 24546789, leg sh9_r16): --threads-per-core=1 charges
    # cores: 4 x 8 x 2 = 64 logical on a 2-thread node fits 64, 4 x 16 x 2
    # = 128 does not -- refused, where SLURM would have queued a wave
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "64(x2)")
    monkeypatch.setenv("SHARDED_THREADS_PER_CORE", "2")
    ex = sh.ShardExecutor(**dict(_executor_kwargs(tmp_path),
                                 shard_dir=tmp_path / "sd5"),
                          launcher="srun", srun_nodes=1, srun_cpus=8,
                          srun_threads_per_core=1)
    assert ex.alloc["logical_per_step"] == 16 and ex.alloc["threads_per_core"] == 2
    ex.close()
    with pytest.raises(sh.ShardRefusal, match="charges cores"):
        sh.ShardExecutor(**dict(_executor_kwargs(tmp_path),
                                shard_dir=tmp_path / "sd6"),
                         launcher="srun", srun_nodes=1, srun_cpus=16,
                         srun_threads_per_core=1)
    monkeypatch.delenv("SHARDED_THREADS_PER_CORE")
    # the command: an exact step on node 1 + (i mod k), R CPUs
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "40,32,32")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "3")
    monkeypatch.setenv("SHARDED_THREADS_PER_CORE", "2")
    ex = sh.ShardExecutor(**dict(_executor_kwargs(tmp_path),
                                 shard_dir=tmp_path / "sd4"),
                          launcher="srun", srun_nodes=2, srun_cpus=8,
                          srun_threads_per_core=1)
    ex._round = {"name": "round001_s1"}
    cmd = ex._shard_cmd(3, "B", 0)
    # round 21 LOW: the environment and the working directory are stated
    assert cmd[:10] == ["srun", "--exact", "--nodes=1", "--ntasks=1",
                        "--cpus-per-task=8", "--relative=2",
                        "--job-name=shard3", "--export=ALL",
                        f"--chdir={sh.ROOT}", "--threads-per-core=1"]
    assert cmd[10:13] == [sys.executable, "-u", str(ROOT / "scripts" / "sharded.py")]
    assert ex._shard_cmd(0, "B", 1)[5] == "--relative=1"
    ex._round = None
    ex.close()


def test_the_pinned_environment_comes_from_the_latched_values(monkeypatch):
    """review round 20 HIGH / D.4 round 1 HIGH 7: the identity is what the
    process RUNS WITH, not what the environment says after import."""
    monkeypatch.setenv("BOOTSTRAP_RULES_ROT", "nx")     # set AFTER import
    pinned = sh.effective_pinned()
    from bootstrap_rules import sideways_embed, symmetry
    assert pinned["BOOTSTRAP_RULES_ROT"] == ("nx" if sideways_embed._ROT_NX else None)
    assert pinned["BOOTSTRAP_RULES_ENGINE"] == symmetry.ENGINE
    assert set(pinned) == set(sh.PINNED_ENV)


def test_consume_refuses_a_role_changed_after_acceptance(tmp_path):
    """review round 20 MEDIUM: the consumed (sha, bytes, count) is compared
    BEFORE anything decoded is returned."""
    ents = sorted(_entries("records", 5), key=lambda e: e[0])
    d = tmp_path / "shard0.a0"
    d.mkdir()
    with open(d / "records.bin", "wb") as fh:
        sha, nb, n = sh.write_run(fh, "records", ents)
    dfd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    fd = sh.open_verified(dfd, "records.bin", sha, nb, "t")
    mf = {"projection": {"roles": {"records.bin": {"sha256": sha, "bytes": nb,
                                                  "count": n}}}}
    acc = sh.Accepted(0, 0, "shard0.a0", dfd, {"records.bin": fd}, mf)
    ex = object.__new__(sh.ShardExecutor)
    out = ex.consume({0: acc}, "records")
    assert out[(0, "records.bin")][2] == 5
    # mutate IN PLACE after acceptance (same size): refused, nothing returned
    with open(d / "records.bin", "r+b") as fh:
        fh.seek(0)
        fh.write(b"\\xff")
    with pytest.raises(sh.ShardRefusal, match="changed after acceptance"):
        ex.consume({0: acc}, "records")
    acc.close()


def test_attempt_numbers_skip_a_stranded_log(tmp_path):
    """review round 20 MEDIUM: a launch that died between creating its log
    and its attempt directory must not have its number reallocated."""
    d = tmp_path / "B"
    d.mkdir()
    (d / "shard2.a0").mkdir()
    (d / "log_shard2.a0.txt").write_text("")
    (d / "log_shard2.a1.txt").write_text("")     # stranded: no directory
    (d / "shard1.a0").mkdir()
    sfd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    ex = object.__new__(sh.ShardExecutor)
    assert ex._next_attempt(sfd, 2) == 2
    assert ex._next_attempt(sfd, 1) == 1
    assert ex._next_attempt(sfd, 0) == 0
    os.close(sfd)


@slow
@needs_data
def test_an_invalid_checkpoint_never_touches_the_shard_directory_and_a_mismatch_leaves_the_stream(
        tmp_path, packed6):
    """Plan v3 §1.1: on resume the executor is constructed only after the
    whole checkpoint is accepted, and before the stream is acquired. So an
    invalid checkpoint takes no coordinator lock and changes nothing in
    the shard directory; a run.json mismatch refuses BEFORE the stream's
    crash suffix is truncated. Also: a concurrent resume is refused."""
    ck = tmp_path / "ck.pkl"
    sd = tmp_path / "shards"
    base = ["--shards=2", f"--shard-dir={sd}", "--shard-procs=2",
            f"--checkpoint={ck}"]
    r, art = _run(tmp_path, packed6, "c", *base,
                  "--shard-kill=coordinator:s1.B", expect=75)
    locks = _locks_of(r.stdout)
    for p in locks:
        p.unlink()
    slock = next(p for p in locks if p.name == "records.lock")
    sbin = slock.with_name("records.bin")
    sbin.write_bytes(sbin.read_bytes() + b"CRASH-SUFFIX")
    size = sbin.stat().st_size

    def snapshot():
        return sorted((str(p.relative_to(sd)), p.stat().st_size)
                      for p in sd.rglob("*") if p.is_file())
    before = snapshot()
    # (a) an invalid checkpoint: the trailer no longer matches
    bad = tmp_path / "bad.pkl"
    raw = ck.read_bytes()
    bad.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    rb, _ = _run(tmp_path, packed6, "inv", "--shards=2", f"--shard-dir={sd}",
                 "--shard-procs=2", f"--checkpoint={bad}", f"--resume={bad}",
                 expect=None)
    assert rb.returncode != 0 and "integrity" in rb.stderr
    assert "coordinator lock taken" not in rb.stdout
    assert not (sd / "coordinator.lock").exists()
    assert snapshot() == before and sbin.stat().st_size == size
    Path(str(bad) + ".lock").unlink(missing_ok=True)
    # (b) a run.json mismatch (a different N): refused before truncation
    rm, _ = _run(tmp_path, packed6, "mis", "--shards=3", f"--shard-dir={sd}",
                 "--shard-procs=2", f"--checkpoint={ck}", f"--resume={ck}",
                 expect=None)
    assert rm.returncode != 0
    assert "describes a different run" in rm.stderr or "config" in rm.stderr
    assert sbin.stat().st_size == size, "a refused resume truncated the stream"
    assert not (sd / "coordinator.lock").exists(), "a refusal left the lock"
    for p in _locks_of(rm.stdout):
        p.unlink(missing_ok=True)
    # (c) a concurrent resume: the second is refused by the coordinator lock
    import subprocess as sp
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "pipeline_prototype.py"),
           str(L7), "--procs=4", "--barrier-shas", "--post-s-sweep", *base,
           f"--resume={ck}"]
    env = _env(tmp_path, packed6)
    first = sp.Popen(cmd + ["--out-tag=r1"], cwd=ROOT, env=env,
                     stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
    import time as _t
    _t.sleep(3)
    second = sp.run(cmd + ["--out-tag=r2"], cwd=ROOT, env=env,
                    capture_output=True, text=True)
    out1 = first.communicate()[0]
    assert first.returncode == 0 and "P(L) EXACT" in out1, out1[-1500:]
    assert second.returncode != 0 and "LOCKED" in second.stderr
    assert _shas(json.loads((tmp_path / "artifacts" / f"prototype_L{L7}_r1.json").read_text()))


# ======================= step 0 of M12-D.6: review D.4 round 21, HIGH 1-5 ==

def _locking_kwargs(tmp_path, **flags):
    """An executor whose take_lock really creates coordinator.lock (O_EXCL)
    and whose release removes it, so a refusal's lock discipline is
    observable."""
    def take(path, kind, dir_fd=None, name=None):
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=dir_fd)
        os.close(fd)
        return (name, dir_fd, kind, path)

    def release(entries):
        for name, dir_fd, _k, _p in entries:
            os.unlink(name, dir_fd=dir_fd)
    kw = _executor_kwargs(tmp_path)
    kw["flags"] = dict(kw["flags"], **flags)
    kw.update(take_lock=take, release_lock=release)
    return kw


def test_run_json_binds_the_residual_solve_flag_and_is_compared_before_the_lock(
        tmp_path, monkeypatch):
    """Round 21 HIGH 1: a shard directory made under one ELIMINATE setting
    refuses a resume under the other, through run.json -- and (MEDIUM) the
    refusal happens BEFORE the coordinator lock is taken, so nothing is
    left behind for a caller that catches it."""
    monkeypatch.setenv("BOOTSTRAP_RULES_ENGINE", _ENGINE)
    ex = sh.ShardExecutor(**_locking_kwargs(tmp_path, eliminate_each_round=True))
    ex.close()
    assert not (tmp_path / "sd" / "coordinator.lock").exists()
    with pytest.raises(sh.ShardRefusal, match="flags"):
        sh.ShardExecutor(**_locking_kwargs(tmp_path, eliminate_each_round=False),
                         resume=True)
    assert not (tmp_path / "sd" / "coordinator.lock").exists()
    ex = sh.ShardExecutor(**_locking_kwargs(tmp_path, eliminate_each_round=True),
                          resume=True)
    assert (tmp_path / "sd" / "coordinator.lock").exists()
    ex.close()
    assert not (tmp_path / "sd" / "coordinator.lock").exists()


def _step_dir(ex, rname="round000_r0", step="pull"):
    ex._round = {"name": rname}
    d = ex.dir / rname / step
    d.mkdir(parents=True)
    return os.open(d, os.O_RDONLY | os.O_DIRECTORY)


def test_a_launch_failure_terminates_the_children_already_started(
        tmp_path, monkeypatch):
    """Round 21 HIGH 2: Popen failing on shard 1 must not leave shard 0's
    process running after the coordinator unwinds."""
    monkeypatch.setenv("BOOTSTRAP_RULES_ENGINE", _ENGINE)
    ex = sh.ShardExecutor(**_executor_kwargs(tmp_path))
    sfd = _step_dir(ex)
    monkeypatch.setattr(ex, "_shard_cmd", lambda i, step, a:
                        ["sleep", "60"] if i == 0 else ["/nonexistent/shard-binary"])
    with pytest.raises(FileNotFoundError):
        ex._launch(sfd, "r0.pull", [0, 1], {0: (b"", "0" * 64), 1: (b"", "1" * 64)})
    pid = ex.launch_log["r0.pull"][0][-1]["pid"]
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)                 # terminated and reaped
    os.close(sfd)
    ex._round = None
    ex.close()


def test_exit_codes_are_classified_by_the_task_markers(tmp_path, monkeypatch):
    """Round 21 HIGH 2: `false` (rc 1, no started marker) is a LAUNCH
    failure and is requeued; a task that started and refused (rc 3 with
    its result marker) is fatal; both launches are kept in the record."""
    monkeypatch.setenv("BOOTSTRAP_RULES_ENGINE", _ENGINE)
    ex = sh.ShardExecutor(**_executor_kwargs(tmp_path))
    sfd = _step_dir(ex)
    real = ex._shard_cmd
    monkeypatch.setattr(ex, "_shard_cmd", lambda i, step, a:
                        ["false"] if i == 0 else real(i, step, a))
    # shard 1's task file does not exist: the task starts, writes its
    # started marker, and refuses ("cannot open task")
    with pytest.raises(sh.ShardRefusal, match="REFUSED"):
        ex._launch(sfd, "r0.pull", [0, 1], {0: (b"", "0" * 64), 1: (b"", "1" * 64)})
    lg = ex.launch_log["r0.pull"]
    assert lg[0][-1]["class"] == "launch_failed" and lg[0][-1]["started"] is None
    assert lg[1][-1]["class"] == "refused"
    assert lg[1][-1]["started"]["host"] == os.uname().nodename
    assert lg[1][-1]["result"]["kind"] == "refusal"
    assert lg[1][-1]["result"]["rc"] == 3
    # the markers are attempt-numbered like directories and logs
    assert ex._next_attempt(sfd, 1) == 1
    os.close(sfd)
    ex._round = None
    ex.close()


def test_attempt_numbers_skip_a_started_marker(tmp_path, monkeypatch):
    monkeypatch.setenv("BOOTSTRAP_RULES_ENGINE", _ENGINE)
    ex = sh.ShardExecutor(**_executor_kwargs(tmp_path))
    sfd = _step_dir(ex)
    sh.write_marker(sfd, "started", 2, 5, {"t_start": 1.0})
    assert ex._next_attempt(sfd, 2) == 6
    assert ex._next_attempt(sfd, 3) == 0
    with pytest.raises(sh.ShardRefusal, match="never reused"):
        sh.write_marker(sfd, "started", 2, 5, {})
    os.close(sfd)
    ex._round = None
    ex.close()


def test_restored_merge_records_are_validated_against_the_directory(
        tmp_path, monkeypatch):
    """Round 21 MEDIUM: a checkpoint's merge record is bound to the shard
    directory's own merge.json before anything trusts it."""
    monkeypatch.setenv("BOOTSTRAP_RULES_ENGINE", _ENGINE)
    ex = sh.ShardExecutor(**_executor_kwargs(tmp_path))
    sfd = _step_dir(ex)
    rec = {"format_version": sh.FORMAT_VERSION, "step": "r0.pull",
           "round": "round000_r0", "merge_complete": True, "launches": 4}
    sh.publish_bytes(sfd, "merge.json", sh.json_dumps_canonical(rec).encode())
    ex.restore_merges([rec])
    assert ex.ledger() == [rec]
    with pytest.raises(sh.ShardRefusal, match="differs"):
        ex.restore_merges([dict(rec, launches=9)])
    with pytest.raises(sh.ShardRefusal, match="does not exist|step"):
        ex.restore_merges([dict(rec, step="r0.A")])
    with pytest.raises(sh.ShardRefusal, match="malformed"):
        ex.restore_merges([{"step": None}])
    os.close(sfd)
    ex._round = None
    ex.close()


def test_threads_per_core_is_checked_on_every_shard_node(tmp_path, monkeypatch):
    """Round 21 MEDIUM: a mixed-SMT allocation is judged node by node."""
    monkeypatch.setenv("BOOTSTRAP_RULES_ENGINE", _ENGINE)
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "3")
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "64(x3)")
    monkeypatch.delenv("SHARDED_THREADS_PER_CORE", raising=False)
    monkeypatch.setattr(sh.ShardExecutor, "_threads_per_core",
                        lambda self: {1: 1, 2: 2})
    ex = sh.ShardExecutor(**_executor_kwargs(tmp_path), launcher="srun",
                          srun_nodes=2, srun_cpus=8, srun_threads_per_core=1)
    assert ex.alloc["threads_per_core_by_node"] == {"1": 1, "2": 2}
    ex.close()
    monkeypatch.setattr(sh.ShardExecutor, "_threads_per_core",
                        lambda self: {1: 1, 2: 8})
    with pytest.raises(sh.ShardRefusal, match="shard node 2"):
        sh.ShardExecutor(**dict(_executor_kwargs(tmp_path), shard_dir=tmp_path / "sd2"),
                         launcher="srun", srun_nodes=2, srun_cpus=8,
                         srun_threads_per_core=1)


# ================================ M12-D.6 step 1: the shard-side first pass ==

def test_value_table_round_trips_and_looks_up_nul_padded_digests():
    """The value table: sorted digests, a code and a value per digest,
    exact lookups that do not rest on numpy's NUL-stripping comparison."""
    from fractions import Fraction
    digs = sorted({bytes([i]) + b"\x00" * 15 for i in range(0, 40, 3)}
                  | {b"\x00" * 16, b"\xff" * 15 + b"\x00", b"ab" + b"\x00" * 14})
    code = {d: [sh.VT_INHERIT, sh.VT_ZERO, sh.VT_OPEN, sh.VT_VALUED][i % 4]
            for i, d in enumerate(digs)}
    value = {d: str(Fraction(i - 5, 7)) for i, d in enumerate(digs)}
    raw = sh.encode_value_table(digs, lambda d: code[d], lambda d: value[d])
    vt = sh.ValueTable(raw, len(digs), sh.sha256_bytes(raw))
    for d in digs:
        c, v = vt.lookup(d)
        assert c == code[d]
        assert v == (value[d] if c in (sh.VT_INHERIT, sh.VT_VALUED) else None)
    assert vt.lookup(b"\x01" + b"\x00" * 15) is None
    assert vt.lookup(b"ab" + b"\x00" * 13 + b"\x01") is None
    with pytest.raises(sh.ShardRefusal, match="sha256"):
        sh.ValueTable(raw, len(digs), "0" * 64)
    with pytest.raises(sh.ShardRefusal, match="entries"):
        sh.ValueTable(raw, len(digs) + 1, sh.sha256_bytes(raw))
    empty = sh.encode_value_table([], None, None)
    assert sh.ValueTable(empty, 0, sh.sha256_bytes(empty)).lookup(digs[0]) is None


def test_classify_records_matches_an_exact_reference_and_the_lookup_rule():
    """classify_records against a Fraction reference on synthetic
    equations: C only when every member is valued and the residual is 0
    (a nonzero residual REFUSES), V with the exact value when one member
    is unvalued, O otherwise; the four-step lookup rule (own inserts, the
    table, known-but-absent = dropped zero, else invisible); local rounds
    make the shard's own proposals visible to its later records."""
    from fractions import Fraction
    D = lambda i: bytes([i]) * 16                                  # noqa: E731
    # the previous barrier: table with an inherit, a valued unknown, an
    # open unknown and a zero; a dropped zero known only to `known`
    tab_digs = sorted([D(1), D(2), D(3), D(4)])
    code = {D(1): sh.VT_INHERIT, D(2): sh.VT_VALUED, D(3): sh.VT_OPEN, D(4): sh.VT_ZERO}
    value = {D(1): "3/4", D(2): "-2"}
    raw = sh.encode_value_table(tab_digs, lambda d: code[d], lambda d: value.get(d))
    vt = sh.ValueTable(raw, 4, sh.sha256_bytes(raw))
    known = FlatDigestSet()
    known.update(tab_digs + [D(5)])                                # D(5): dropped zero
    inserts = [(D(6), b"s6", ("inherit", "1/2")), (D(7), b"s7", ("unknown",)),
               (D(8), b"s8", ("zero",))]
    # equations: rhs = sum v/a
    recs = [
        (b"k1" * 8, D(1) + D(2) + D(5), (1, 2, 1), str(Fraction(3, 4) + Fraction(-2, 2))),  # C
        (b"k2" * 8, D(1) + D(3), (1, 1), "1"),          # V: D(3) = 1 - 3/4 = 1/4
        (b"k3" * 8, D(3) + D(7) + D(9), (1, 1, 1), "0"),   # X: D(9) invisible
        (b"k4" * 8, D(6) + D(9), (2, 1), "0"),          # O: D(9) invisible
        (b"k5" * 8, D(3) + D(8), (2, 1), "1/8"),        # after D(3)=1/4 locally: C (1/4/2 = 1/8)
        (b"k6" * 8, D(7) + D(3), (1, 1), "5/4"),        # after D(3): V, D(7) = 1
    ]
    counters, by_owner, checked = sh.classify_records(recs, inserts, vt, known, 1, local_rounds=2)
    # the pass is sequential and the shard's own proposals are visible at
    # once: k1 C; k2 V (D(3) = 1/4); k3, k4 X (D(9) invisible); k5 C
    # (D(3) now valued, residual 0); k6 V (D(7) = 5/4 - 1/4 = 1). No local
    # round changes anything (the X ones stay X).
    assert counters["classes_first_pass"] == {"C": 2, "V": 2, "O": 0, "X": 2}
    assert counters["classes_after_rounds"] == {"C": 2, "V": 2, "O": 0, "X": 2}
    assert counters["local_rounds_used"] == 0
    props = {k: (d, v) for k, _c, d, v in by_owner[0]}
    assert props[b"k2" * 8] == (D(3), "1/4") and b"k5" * 8 not in props
    assert props[b"k6" * 8] == (D(7), "1")
    assert checked[b"k1" * 8] and checked[b"k5" * 8]
    assert not any(checked[k] for k in checked if k not in (b"k1" * 8, b"k5" * 8))
    # a nonzero residual with every member valued is a refusal, not a class
    with pytest.raises(sh.ShardRefusal, match="inconsistent"):
        sh.classify_records([(b"k9" * 8, D(1) + D(4), (1, 1), "1")], [], vt, known, 1)


@slow
@needs_data
def test_a_wrong_proposal_is_refused_by_the_coordinator(tmp_path, packed6):
    """Plan v3 section 3.3 step 1 (review round 2 HIGH 6): the coordinator
    recomputes every proposed value from the merged record; a shard that
    proposes a wrong one is refused before any state changes."""
    # step 1 is an OPT-IN since 2026-09-16 (v17): the proposals this test
    # corrupts exist only under it (found failing 2026-09-18; a test drift)
    r, _ = _run(tmp_path, packed6, "wrong", "--shards=2",
                f"--shard-dir={tmp_path / 'wrong'}", "--shard-procs=2",
                env_extra={"SHARDED_TEST_WRONG_PROPOSAL": "1",
                           "BOOTSTRAP_RULES_SHARD_STEP1": "1"}, expect=None)
    assert r.returncode != 0
    assert "the record gives" in r.stderr or "disagree" in r.stderr


def test_the_issuance_record_names_the_target_node_under_srun(tmp_path, monkeypatch):
    """Round 24 HIGH 2 / HIGH 1: the issuance record binds the attempt to
    its job, the launching coordinator and the EXACT node srun will place
    it on -- node_names[1 + (i mod K)] -- and to nothing under the local
    launcher (job 24647590: the first build indexed the node COUNT and
    every srun launch died before the task started)."""
    monkeypatch.setenv("BOOTSTRAP_RULES_ENGINE", _ENGINE)
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "3")
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "64(x3)")
    monkeypatch.setenv("SLURM_JOB_ID", "J7")
    monkeypatch.setenv("SHARDED_THREADS_PER_CORE", "1")
    ex = sh.ShardExecutor(**_executor_kwargs(tmp_path), launcher="srun",
                          srun_nodes=2, srun_cpus=8)
    ex.alloc["node_names"] = ["n0", "n1", "n2"]
    rec = ex._issuance(3, 1, "s1.B", "a" * 64)
    assert rec["job_id"] == "J7" and rec["coordinator_host"] == os.uname().nodename
    assert rec["target_node_index"] == 2 and rec["target_host"] == "n2"
    assert ex._issuance(0, 0, "r0.pull", "b" * 64)["target_host"] == "n1"
    ex.alloc["node_names"] = []                # scontrol gave nothing: no host, no crash
    assert ex._issuance(0, 0, "r0.pull", "b" * 64)["target_host"] is None
    ex.close()
    loc = sh.ShardExecutor(**dict(_executor_kwargs(tmp_path), shard_dir=tmp_path / "sd2"))
    rec = loc._issuance(1, 0, "r0.pull", "c" * 64)
    assert rec["launcher"] == "local" and rec["target_host"] is None and rec["target_node_index"] == 0
    loc.close()



def test_parity_never_guesses_the_mode_of_a_legacy_artifact():
    """review, T1 review (2026-09-16), MEDIUM 6: artifacts written before
    2026-09-16 declare neither `step1` nor `shard_format_version`, and they
    are NOT all step-1 -- those before 38816ec are step-0. The checker used
    to fall back to step-1, which misjudges every m12d4 artifact. Now it
    refuses without `--legacy-mode`, accepts the matching mode, rejects the
    other (the roles do not fit), and rejects a contradictory declaration."""
    m = _parity_mod()
    good, ref = _synthetic_pair()
    legacy = json.loads(json.dumps(good))
    legacy["sharded"].pop("shard_format_version", None)
    legacy["sharded"].pop("step1", None)
    assert m.check(legacy, ref, n=2)                         # refuses: no guess
    assert any("legacy-mode" in f for f in m.check(legacy, ref, n=2))
    fixture_mode = "step1" if good["sharded"].get("step1") else "step0"
    other_mode = "step0" if fixture_mode == "step1" else "step1"
    assert m.check(legacy, ref, n=2, legacy_mode=fixture_mode) == []
    assert m.check(legacy, ref, n=2, legacy_mode=other_mode)  # roles do not fit
    contradictory = json.loads(json.dumps(good))
    contradictory["sharded"]["step1"] = not good["sharded"].get("step1", False)
    assert any("shard_format_version" in f for f in m.check(contradictory, ref, n=2))


def test_begin_round_resume_reads_the_value_table_only_in_step1_mode(tmp_path, monkeypatch):
    """review, T1 review (2026-09-16), HIGH 3: the existing-round branch of
    `begin_round` read `manifest["values.tab"]` unconditionally, so a step-0
    run that crashed mid-round and resumed in the SAME mode died on a
    KeyError (reproduced at 243423a). Now: step-0 reuses a step-0 round;
    a value table in a step-0 round is a refusal; step-1 refuses a round
    without one. Third reader MEDIUM 3: the two refusals had no
    test."""
    ex = sh.ShardExecutor(**_executor_kwargs(tmp_path))
    empty = sh.sha256_bytes(b"")
    args = (1, "s1", b"", 0, empty, b"", 0, empty)
    monkeypatch.setattr(sh, "_STEP1", False)
    ex.begin_round(*args)                       # fresh, step-0: no values.tab
    ex.end_round()
    ex.begin_round(*args)                       # existing, same mode: reused
    ex.end_round()
    mf = tmp_path / "sd" / "round001_s1" / "state" / "manifest.json"
    m = json.loads(mf.read_text())
    assert "values.tab" not in m
    monkeypatch.setattr(sh, "_STEP1", True)
    with pytest.raises(sh.ShardRefusal, match="no value table"):
        ex.begin_round(*args)                   # step-1 resume of a step-0 round
    monkeypatch.setattr(sh, "_STEP1", False)
    m["values.tab"] = {"sha256": empty, "bytes": 0, "n_values": 0}
    mf.write_text(json.dumps(m))
    with pytest.raises(sh.ShardRefusal, match="carries a value table"):
        ex.begin_round(*args)                   # step-0 resume of a step-1 round


def test_a_half_published_state_is_finished_on_resume(tmp_path):
    """reclaim_transaction RC-3 (2026-09-20, the L = 9 external-kill leg): a
    coordinator killed between the round's mkdir and the state manifest leaves
    `state/` with a published file, a `.tmp-*` of the next and no manifest;
    `begin_round` on the resume must finish the publication write-or-compare
    and then verify it, not die on the missing manifest. A present file that
    differs from what this run would publish is still a refusal."""
    kw = _executor_kwargs(tmp_path)
    sh.ShardExecutor(**kw, resume=False).close()          # the run's identity (run.json)
    known = b"".join(sorted(digests(50, "hk")))
    opened = b"".join(sorted(digests(80, "ho")))
    args = (known, 50, sh.known_sha_of_sorted(known), opened, 80, sh.known_sha_of_sorted(opened))
    # the crashed run: round dir + state dir + known.keys, a temp of opened.keys, no manifest
    rd = kw["shard_dir"] / "round000_r0" / "state"
    rd.mkdir(parents=True)
    (rd / "known.keys").write_bytes(known)
    (rd / "opened.keys.tmp-host-1").write_bytes(opened[:100])
    ex = sh.ShardExecutor(**kw, resume=True)
    try:
        ex.begin_round(0, "r0", *args)
        ex.end_round()
    finally:
        ex.close()
    names = sorted(p.name for p in rd.iterdir())
    assert names == ["known.keys", "manifest.json", "opened.keys", "opened.keys.tmp-host-1"]   # the stray temp stays
    assert (rd / "opened.keys").read_bytes() == opened
    # a second begin_round (a further resume) reuses it; a mutated known.keys is refused
    ex = sh.ShardExecutor(**kw, resume=True)
    try:
        ex.begin_round(0, "r0", *args)
        ex.end_round()
        (rd / "manifest.json").unlink()
        (rd / "known.keys").write_bytes(known[:-16] + b"\xff" * 16)
        with pytest.raises(sh.ShardRefusal, match="half-published"):
            ex.begin_round(0, "r0", *args)
    finally:
        ex.close()


def test_a_half_published_state_verifies_everything_before_publishing_anything(tmp_path):
    """review round 1 (reclaim_transaction), finding 6: with known.keys absent and
    opened.keys present but wrong, the refusal must come BEFORE known.keys is
    published -- the directory is as it was found."""
    kw = _executor_kwargs(tmp_path)
    sh.ShardExecutor(**kw, resume=False).close()
    known = b"".join(sorted(digests(50, "hk2")))
    opened = b"".join(sorted(digests(80, "ho2")))
    args = (known, 50, sh.known_sha_of_sorted(known), opened, 80, sh.known_sha_of_sorted(opened))
    rd = kw["shard_dir"] / "round000_r0" / "state"
    rd.mkdir(parents=True)
    (rd / "opened.keys").write_bytes(opened[:-16] + b"\xff" * 16)
    ex = sh.ShardExecutor(**kw, resume=True)
    try:
        with pytest.raises(sh.ShardRefusal, match="half-published"):
            ex.begin_round(0, "r0", *args)
    finally:
        ex.close()
    assert sorted(p.name for p in rd.iterdir()) == ["opened.keys"]


# ---------------------------------------------------------------------------
# barrier_floor N-3 (2026-09-23): the packed file's own offset arrays, validated
# at open -- review round 3's PRE-EXISTING HIGH, the sidecar-rows class

def test_packed_loop_validates_its_offset_arrays_at_open(packed6, tmp_path):
    """`_spec_off` / `_rot_off` are what `_Specs.__getitem__` slices with, and
    the packed file's sha256 binds its bytes without saying anything about
    them. A non-monotone pair, an array that does not cover its region, a
    coefficient byte outside the alphabet and a file with trailing bytes are
    all refused at open -- before any row is served."""
    import struct
    import packed_input as PI
    src = Path(packed6) / f"loop_{L7 - 1}.pkl0"
    raw = src.read_bytes()
    n = struct.unpack_from("<Q", raw, 16)[0]
    sizes = struct.unpack_from("<6Q", raw, 24)
    base = 24 + 48
    cuts, off = [], base
    for sz in sizes:
        cuts.append((off, off + sz))
        off += sz
    assert off == len(raw) and n > 2
    bad = tmp_path / "bad.pkl0"

    def _open(b):
        bad.write_bytes(bytes(b))
        return PI.PackedLoop(bad)

    assert len(_open(raw)) == n                           # the positive control
    # (1) two spec offsets transposed: monotonicity broken, both still in range
    b = bytearray(raw)
    lo = cuts[4][0]
    a1, a2 = struct.unpack_from("<QQ", b, lo + 8)
    struct.pack_into("<QQ", b, lo + 8, a2, a1)
    with pytest.raises(ValueError, match="monotone cover"):
        _open(b)
    # (2) the last rot offset no longer equals the region length
    b = bytearray(raw)
    struct.pack_into("<Q", b, cuts[5][0] + 8 * n, sizes[1] + 1)
    with pytest.raises(ValueError, match="monotone cover"):
        _open(b)
    # (3) a coefficient byte outside the 70-value alphabet
    b = bytearray(raw)
    b[cuts[2][0]] = 255
    with pytest.raises(ValueError, match="alphabet"):
        _open(b)
    # (4) trailing bytes: the regions no longer end at the file's end
    with pytest.raises(ValueError, match="end at"):
        _open(bytearray(raw) + b"\0")
    # (5) the coefficient region the wrong length for n
    b = bytearray(raw)
    struct.pack_into("<Q", b, 24 + 16, sizes[2] - 1)
    with pytest.raises(ValueError, match="coefficient bytes|end at"):
        _open(b)
    # (6) an EMPTY packed loop still has to cover its regions from 0 (round 4, LOW 5):
    # the guard used to skip first/last when n == 0
    def _empty(spec_off, rot_off, specs=b"", rots=b""):
        body = specs + rots + b"" + b"" + struct.pack("<Q", spec_off) + struct.pack("<Q", rot_off)
        return (PI.MAGIC + struct.pack("<QQ", L7 - 1, 0)
                + struct.pack("<6Q", len(specs), len(rots), 0, 0, 8, 8) + body)
    assert len(_open(bytearray(_empty(0, 0)))) == 0                    # the valid one
    for off_s, off_r, sp, rt in ((1, 0, b"", b""), (0, 1, b"", b""), (0, 0, b"x", b"")):
        with pytest.raises(ValueError, match="monotone cover"):
            _open(bytearray(_empty(off_s, off_r, sp, rt)))


# ---------------------------------------------------------------------------
# barrier_floor F-1 (2026-09-22): `idx_prev` as the mmapped digest index

def test_packed_index_is_the_dict_it_replaces_and_refuses_a_foreign_sidecar(
        packed6, tmp_path, monkeypatch):
    """`PackedIndex` over `loop_6.idx` answers exactly what the digest -> row
    dict answered (every digest to its row, KeyError on a miss, `in`, `get`,
    `len`), `ensure_index` builds the sidecar when absent and is
    deterministic, and a sidecar bound to another packed file, a corrupt
    header or an unsorted body is refused at open."""
    import importlib
    import packed_input as PI
    monkeypatch.setattr(PI, "PACKED_DIR", Path(packed6))
    pk = PI.PackedLoop(Path(packed6) / f"loop_{L7 - 1}.pkl0")
    idx_path = PI.index_path(L7 - 1)
    if idx_path.exists():
        idx_path.unlink()
    p1 = PI.ensure_index(L7 - 1)
    assert p1 == idx_path and idx_path.exists()
    first = idx_path.read_bytes()
    idx_path.unlink()
    assert PI.ensure_index(L7 - 1).read_bytes() == first      # deterministic
    ix = PI.PackedIndex(idx_path, pk)
    ref = {pk.digest(i): i for i in range(len(pk))}
    assert len(ix) == len(ref) == len(pk)
    for d, i in ref.items():
        assert ix[d] == i and d in ix and ix.get(d) == i
    miss = bytes(15) + b"\x01"
    while miss in ref:
        miss = bytes(a ^ 0xFF for a in miss)
    assert miss not in ix and ix.get(miss) is None and ix.get(miss, -1) == -1
    with pytest.raises(KeyError):
        ix[miss]
    assert ix.find(b"short") == -1
    ix.close()
    # the binding the coordinator issues, and what the shard hashes
    b = sh.bind_index(L7 - 1)
    assert b["name"] == idx_path.name and b["bytes"] == len(first)
    assert b["sha256"] == sh.sha256_bytes(first)
    # refusals: header count / loop, digest-region sha, unsorted body
    n = len(pk)
    hdr = bytearray(first[:56])
    bad = tmp_path / "bad.idx"
    hdr2 = bytearray(hdr)
    hdr2[8:16] = (L7 + 3).to_bytes(8, "little")
    bad.write_bytes(bytes(hdr2) + first[56:])
    with pytest.raises(ValueError, match="loop"):
        PI.PackedIndex(bad, pk)
    hdr3 = bytearray(hdr)
    hdr3[24] ^= 0x01
    bad.write_bytes(bytes(hdr3) + first[56:])
    with pytest.raises(ValueError, match="digest region"):
        PI.PackedIndex(bad, pk)
    body = bytearray(first[56:56 + 16 * n])
    body[0:16], body[16:32] = body[16:32], body[0:16]        # two keys swapped
    bad.write_bytes(first[:56] + bytes(body) + first[56 + 16 * n:])
    with pytest.raises(ValueError, match="strictly increasing"):
        PI.PackedIndex(bad, pk)
    bad.write_bytes(b"NOTANIDX" + first[8:])
    with pytest.raises(ValueError, match="not a packed digest index"):
        PI.PackedIndex(bad, pk)
    bad.write_bytes(first[:-8])
    with pytest.raises(ValueError, match="expected"):
        PI.PackedIndex(bad, pk)
    # review round 1 on barrier_floor (HIGH 1): the ROWS half permuted, digests intact --
    # the task's sha256 would authenticate these bytes; the mapping is what must be checked
    rows = bytearray(first[56 + 16 * n:])
    rows[0:8], rows[8:16] = rows[8:16], rows[0:8]
    bad.write_bytes(first[:56 + 16 * n] + bytes(rows))
    with pytest.raises(ValueError, match="rows do not map"):
        PI.PackedIndex(bad, pk)
    rows = bytearray(first[56 + 16 * n:])
    rows[0:8] = n.to_bytes(8, "little")                         # out of range
    bad.write_bytes(first[:56 + 16 * n] + bytes(rows))
    with pytest.raises(ValueError, match="row index"):
        PI.PackedIndex(bad, pk)
    # the many-candidates scan (the k cap): k_max = 4 over 220 rows puts ~14 digests per
    # bucket, so every lookup walks the candidates -- the same code path as k = 28 at
    # 620 M rows, exercised without a 1 GiB table
    ix4 = PI.PackedIndex(idx_path, pk, k_max=4)
    assert ix4._k == 4
    for d, i in ref.items():
        assert ix4[d] == i
    assert miss not in ix4
    ix4.close()
    # review round 2 (HIGH 2, PRE-EXISTING): the certify's TruthIndex consumes the same
    # mapping -- same refusals (a row-only swap, an out-of-range row, a truncated file)
    tx = PI.TruthIndex(L7 - 1)
    for d, i in ref.items():
        assert tx.find(d) == i
    for mutate, why in ((lambda r: r[8:16] + r[0:8] + r[16:], "rows do not map"),
                        (lambda r: n.to_bytes(8, "little") + r[8:], "row index"),
                        (None, "expected")):
        rows = first[56 + 16 * n:]
        idx_path.write_bytes(first[:56 + 16 * n] + mutate(rows) if mutate else first[:-8])
        with pytest.raises(ValueError, match=why):
            PI.TruthIndex(L7 - 1)
    idx_path.write_bytes(first)                                # restored for the other tests


# ---------------------------------------------------------------------------
# barrier_floor F-3 (2026-09-22): the state snapshot published as a STREAM of parts

def test_a_streamed_state_round_is_byte_identical_to_the_bytes_one_and_resumes_half_published(
        tmp_path, monkeypatch):
    """`begin_round` given `StateStream`s of per-owner parts (and None for the
    semantic shas / counts) publishes the same files, manifest and round
    record as the old whole-bytes call; a second executor over the same
    directory (resume) verifies it with one hashing pass; and a round left
    half-published (known.keys present, no manifest) is finished
    write-or-compare from the streams."""
    import hashlib
    for k in sh.PINNED_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("BOOTSTRAP_RULES_ENGINE", _ENGINE)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    rng = __import__("random").Random(7)
    keys = sorted({bytes(rng.getrandbits(8) for _ in range(16)) for _ in range(300)})
    known = b"".join(keys)
    opened = b"".join(keys[::3])
    # per-owner parts in owner order = the sorted whole (owner = the leading two bytes)
    parts_k = [b"".join(k for k in keys if sh.owner(k, 4) == o) for o in range(4)]
    parts_o = [b"".join(k for k in keys[::3] if sh.owner(k, 4) == o) for o in range(4)]
    assert b"".join(parts_k) == known and b"".join(parts_o) == opened
    calls = {"k": 0, "o": 0}

    def _pk():
        calls["k"] += 1
        return iter(parts_k)

    def _po():
        calls["o"] += 1
        return iter(parts_o)
    ks, os_ = sh.StateStream(_pk), sh.StateStream(_po)
    assert sh.StateStream(lambda: iter(parts_k)).digest() == (hashlib.sha256(known).hexdigest(), len(known))
    # the bytes path
    exa = sh.ShardExecutor(**dict(_executor_kwargs(tmp_path), shard_dir=tmp_path / "a"))
    ra = exa.begin_round(0, "r0", known, len(keys), sh.known_sha_of_sorted(known),
                         opened, len(keys[::3]), sh.known_sha_of_sorted(opened))
    exa.end_round(); exa.close()
    # the stream path
    exb = sh.ShardExecutor(**dict(_executor_kwargs(tmp_path), shard_dir=tmp_path / "b"))
    rb = exb.begin_round(0, "r0", ks, None, None, os_, None, None)
    exb.end_round(); exb.close()
    # review round 1 (MEDIUM 3): "one hashing pass" asserted -- the fresh round consumed
    # each stream exactly once (the write pass IS the semantic pass)
    assert calls == {"k": 1, "o": 1}
    for k in ("known_sha", "n_known", "opened_sha", "n_opened", "publish_bytes", "fresh"):
        assert ra[k] == rb[k], k
    for f in ("known.keys", "opened.keys", "manifest.json"):
        assert (tmp_path / "a" / "round000_r0" / "state" / f).read_bytes() == \
               (tmp_path / "b" / "round000_r0" / "state" / f).read_bytes(), f
    # resume over b: verified with one hashing pass, reused
    exc = sh.ShardExecutor(**dict(_executor_kwargs(tmp_path), shard_dir=tmp_path / "b"), resume=True)
    rc = exc.begin_round(0, "r0", sh.StateStream(lambda: iter(parts_k)), None, None,
                         sh.StateStream(lambda: iter(parts_o)), None, None)
    assert rc["fresh"] is False and rc["known_sha"] == ra["known_sha"] and rc["n_opened"] == ra["n_opened"]
    exc.end_round(); exc.close()
    # half-published: known.keys present, opened.keys and the manifest absent
    d = tmp_path / "c"
    exd = sh.ShardExecutor(**dict(_executor_kwargs(tmp_path), shard_dir=d))
    exd.close()
    (d / "round000_r0" / "state").mkdir(parents=True)
    (d / "round000_r0" / "state" / "known.keys").write_bytes(known)
    exe = sh.ShardExecutor(**dict(_executor_kwargs(tmp_path), shard_dir=d), resume=True)
    re_ = exe.begin_round(0, "r0", sh.StateStream(lambda: iter(parts_k)), None, None,
                          sh.StateStream(lambda: iter(parts_o)), None, None)
    assert re_["known_sha"] == ra["known_sha"] and re_["opened_sha"] == ra["opened_sha"]
    assert (d / "round000_r0" / "state" / "manifest.json").read_bytes() == \
           (tmp_path / "a" / "round000_r0" / "state" / "manifest.json").read_bytes()
    exe.end_round(); exe.close()
    # a half-published file that is NOT what the streams would publish is refused
    d2 = tmp_path / "d"
    exf = sh.ShardExecutor(**dict(_executor_kwargs(tmp_path), shard_dir=d2)); exf.close()
    (d2 / "round000_r0" / "state").mkdir(parents=True)
    (d2 / "round000_r0" / "state" / "known.keys").write_bytes(known[:-16])
    exg = sh.ShardExecutor(**dict(_executor_kwargs(tmp_path), shard_dir=d2), resume=True)
    with pytest.raises(sh.ShardRefusal, match="half-published"):
        exg.begin_round(0, "r0", sh.StateStream(lambda: iter(parts_k)), None, None,
                        sh.StateStream(lambda: iter(parts_o)), None, None)
    exg.close()


# ---------------------------------------------------------------------------
# barrier_floor F-4 / N-2, review round 4 (MEDIUM 3): the BEHAVIOURAL negative
# tests of the task-to-state binding -- through `producer_startup` itself, not
# through `_consume_bound_state`, which never consults the task's manifest sha

def _k_slice(run, o, N_, registered, dropped, opened, barrier="closed"):
    """One owner's K slice in the standalone schema, with counts."""
    import owner_resident as OR
    d = os.path.join(run, barrier, "K", f"shard{o}.a0")
    os.makedirs(d, exist_ok=True)
    files = {}
    for name, keys in (("registered.keys", registered), ("dropped.keys", dropped),
                       ("opened.keys", opened)):
        files[name] = OR.pub(d, name, b"".join(sorted(keys)), len(keys))
    OR.publish_manifest(d, {"kind": "K", "barrier": barrier, "owner": o, "N": N_,
                            "owner_state_version": 1, "files": files, "counters": {}})
    return d


def _bindings_of(dirs, N_):
    import owner_resident as OR
    owners = []
    for d in dirs:
        f = OR.files_of(OR.load_manifest(d))
        e = {"dir": d, "manifest_sha": sh.sha256_bytes(OR.read_bytes(os.path.join(d, "manifest.json")))}
        for role in sh.StateBindings.ROLES:
            e[role] = {"sha256": f[role]["sha"], "bytes": f[role]["bytes"], "count": f[role]["count"]}
        owners.append(e)
    return sh.StateBindings(owners, N_)


def _bound_task(tmp_path, packed6, dirs, N_, state_dir=None, write=True):
    """A producer task bound to a real packed input and to an F-4 state directory
    written from `dirs`. -> (task dict, the state manifest's bytes)."""
    import owner_resident as OR
    import packed_input as PI
    owners = []
    for o, d in enumerate(dirs):
        f = OR.files_of(OR.load_manifest(d))
        e = {"dir": d, "manifest_sha": sh.sha256_bytes(OR.read_bytes(os.path.join(d, "manifest.json")))}
        for role in sh.StateBindings.ROLES:
            e[role] = {"sha256": f[role]["sha"], "bytes": f[role]["bytes"], "count": f[role]["count"]}
        owners.append(e)
    binds = sh.StateBindings(owners, N_)
    sdir = Path(state_dir or (tmp_path / "state"))
    raw = sh.json_dumps_canonical(binds.manifest()).encode()
    if write:
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "manifest.json").write_bytes(raw)
    pk = Path(packed6) / f"loop_{L7 - 1}.pkl0"
    with open(pk, "rb") as fh:
        isha, ib = sh.sha256_fd(fh.fileno())
    task = {"loop": L7, "N": N_, "shard": 0,
            "input": {"name": pk.name, "sha256": isha, "bytes": ib, "idx": sh.bind_index(L7 - 1)},
            "state": {"known_sha": binds.known_root, "n_known": binds.n_known,
                      "opened_sha": binds.opened_root, "n_opened": binds.n_opened,
                      "values_sha": None, "n_values": 0,
                      "manifest_sha": sh.sha256_bytes(raw)},
            "state_dir": str(sdir), "step_dir": str(tmp_path),
            "payload": {}, "flags": {"rulec": True, "rulec_member": False, "r0_budget": 0}}
    return task, raw


def _issued_state_block(tmp_path, binds):
    """The `state` block PRODUCTION issues for this state: `_begin_round_bound`
    publishes the manifest and `_task` builds the block from what it recorded
    (review round 5, LOW 1 -- a hand-written `manifest_sha` would keep the test
    green if the issuance stopped carrying it). -> (the block, the state dir)."""
    os.makedirs(tmp_path, exist_ok=True)
    ex = sh.ShardExecutor.__new__(sh.ShardExecutor)
    ex.dfd = os.open(str(tmp_path), os.O_RDONLY | os.O_DIRECTORY)
    ex.log = lambda *_a: None
    ex.rounds, ex._round = [], None
    ex.loop, ex.engine, ex.n, ex.procs = L7, _ENGINE, binds.n, 1
    ex.dir = Path(tmp_path)
    ex.flags = {"rulec": True, "rulec_member": False, "memprof": False}
    ex.pinned, ex.input, ex.source = {}, {}, {}
    ex.provenance, ex.kill = {}, None
    try:
        r = ex._begin_round_bound("round000_r0", 0, "r0", binds, 0.0)
        t = ex._task("A", 0, {})
        os.close(r["fd"])
        return t["state"], t["state_dir"]
    finally:
        os.close(ex.dfd)


def test_producer_startup_binds_the_state_manifest_and_every_file_behind_it(
        packed6, tmp_path, monkeypatch):
    """Condition 2, behaviourally: the task binds `state/manifest.json`, so a
    manifest replaced by a SELF-CONSISTENT other one -- binding a different K
    set, with its own correct roots -- is refused before a single binding in it
    is followed. And a bound role file mutated under a correct manifest is
    refused through `open_verified`."""
    import owner_resident as OR
    import packed_input as PI
    monkeypatch.setattr(PI, "PACKED_DIR", Path(packed6))
    for k, v in _base_env(packed6).items():
        if k in sh.PINNED_ENV:
            monkeypatch.setenv(k, v)
    N_ = 2
    lo = bytes([0x10]) + bytes(15), bytes([0x11]) + bytes(15)      # owner 0 at N = 2
    hi = bytes([0xD0]) + bytes(15), bytes([0xD1]) + bytes(15)      # owner 1
    run = str(tmp_path / "run")
    dirs = [_k_slice(run, 0, N_, [lo[0]], [lo[1]], [lo[0]]),
            _k_slice(run, 1, N_, [hi[0]], [], [hi[1]])]
    task, raw = _bound_task(tmp_path, packed6, dirs, N_)
    # the `state` block PRODUCTION would issue for exactly this state, taken from
    # `_begin_round_bound` + `_task` -- so the test fails if the issuance stops
    # carrying the manifest sha, not only if the consumer stops checking it
    issued, issued_dir = _issued_state_block(tmp_path / "issued", _bindings_of(dirs, N_))
    assert issued["manifest_sha"] == sh.sha256_bytes(raw) == task["state"]["manifest_sha"]
    assert issued["known_sha"] == task["state"]["known_sha"]
    assert sh.sha256_bytes(Path(issued_dir, "manifest.json").read_bytes()) == issued["manifest_sha"]
    task["state"] = dict(issued)
    _dlm1, _rss, step_fd, state_fd, known, opened = sh.producer_startup(task, L7)[:6]
    assert lo[0] in known and lo[1] in known and hi[0] in known and hi[1] not in known
    assert len(opened) == 2 and lo[0] in opened and hi[1] in opened
    os.close(step_fd)
    os.close(state_fd)
    # a SELF-CONSISTENT other manifest: the same shape, other K slices, correct roots
    other = [_k_slice(run, 0, N_, [lo[1]], [], [lo[1]], barrier="other"),
             _k_slice(run, 1, N_, [hi[1]], [], [hi[0]], barrier="other")]
    _t2, raw2 = _bound_task(tmp_path, packed6, other, N_, write=False)
    (Path(task["state_dir"]) / "manifest.json").write_bytes(raw2)
    assert raw2 != raw
    with pytest.raises(sh.ShardRefusal, match="manifest.json hashes to"):
        sh.producer_startup(task, L7)
    # restored, the task passes again -- the refusal is the swap's, not the setup's
    (Path(task["state_dir"]) / "manifest.json").write_bytes(raw)
    sh.producer_startup(task, L7)
    # and a bound ROLE file mutated: refused through the descriptor it is read on
    p = Path(dirs[0]) / "opened.keys"
    p.write_bytes(bytes([0x12]) + bytes(15))
    with pytest.raises(sh.ShardRefusal, match="hashes to|opened.keys"):
        sh.producer_startup(task, L7)


def test_begin_round_bound_is_write_or_compare_and_refuses_the_other_state_form(tmp_path):
    """`_begin_round_bound` on a fresh round, on a resume that finds the same
    manifest, on a resume that finds a DIFFERENT one, and on a directory of the
    pre-F-4 form (condition 8) -- without an executor, because none of it needs
    one: the method writes one file and records four values."""
    ex = sh.ShardExecutor.__new__(sh.ShardExecutor)
    ex.dfd = os.open(str(tmp_path), os.O_RDONLY | os.O_DIRECTORY)
    ex.log = lambda *_a: None
    ex.rounds = []
    ex._round = None
    owners = [{"dir": f"/x/K/shard{o}.a0", "manifest_sha": chr(97 + o) * 64,
               **{r: {"sha256": sh.sha256_bytes(f"{o}{r}".encode()), "bytes": 16, "count": 1}
                  for r in sh.StateBindings.ROLES}} for o in range(2)]
    b = sh.StateBindings(owners, 2)
    try:
        r = ex._begin_round_bound("round000_r0", 0, "r0", b, 0.0)
        assert r["fresh"] and r["known_sha"] == b.known_root and r["n_known"] == b.n_known
        sm = tmp_path / "round000_r0" / "state" / "manifest.json"
        assert sorted(os.listdir(sm.parent)) == ["manifest.json"]
        assert r["state_manifest_sha"] == sh.sha256_bytes(sm.read_bytes())
        os.close(r["fd"])
        # the same run again: write-or-compare passes, nothing is fresh
        r2 = ex._begin_round_bound("round000_r0", 0, "r0", b, 0.0)
        assert not r2["fresh"] and r2["state_manifest_sha"] == r["state_manifest_sha"]
        os.close(r2["fd"])
        # a state this run would NOT publish
        other = sh.StateBindings([dict(e, manifest_sha="f" * 64) for e in owners], 2)
        with pytest.raises(sh.ShardRefusal, match="exists and differs"):
            ex._begin_round_bound("round000_r0", 0, "r0", other, 0.0)
        # the pre-F-4 form, refused by name (condition 8)
        old = tmp_path / "round001_s1" / "state"
        old.mkdir(parents=True)
        (old / "known.keys").write_bytes(b"")
        (old / "opened.keys").write_bytes(b"")
        with pytest.raises(sh.ShardRefusal, match="written BEFORE barrier_floor F-4"):
            ex._begin_round_bound("round001_s1", 1, "s1", b, 0.0)
    finally:
        os.close(ex.dfd)
