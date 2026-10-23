"""l13_memory M-6a (PREREG_M6A.md E4): the narrowed record, frozen with the
pre-registration, before the code. MAINTAINED at M-6a.1 (n u8 -> n u16; the
length, the n refusal and the versions follow; PREREG_M6A1.md).

The record: key 16 | n u8 | n member digests 16n | n automorphism counts u16
each | rhs length u16 | rhs (UTF-8). Before M-6a: n u32 and the counts u64.
Measured: n <= 75 (L = 12, the whole run) and aut in [1, 4] (L = 10/11/12).
Every field refuses out of range, never wraps. Compared against the OLD
encoding (`_old_*`, verbatim from sharded.py at the M-4 commit `8a7d56e`):
the same decoded entries, the same canonical identity (`canon_record`, which
`content_sha` hashes as str(aut)), the same keys from the key-only walk.
"""
import hashlib
import random
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sharded as sh                                                      # noqa: E402
import owner_resident as OR                                               # noqa: E402


def _old_encode_record(key, digs, auts, rhs):
    n = len(auts)
    rb = rhs.encode()
    return (key + struct.pack("<I", n) + digs
            + struct.pack(f"<{n}Q", *auts)
            + struct.pack("<H", len(rb)) + rb)


def _recs(rng, n_rec=300):
    out = []
    for i in range(n_rec):
        key = hashlib.blake2b(f"k{i}".encode(), digest_size=16).digest()
        if i % 17 == 0:
            key = key[:10] + bytes(6)                                      # trailing NULs
        n = rng.choice([0, 1, 2, 3, 4, 7, 44, 255]) if i % 11 == 0 else rng.randint(1, 6)
        digs = b"".join(hashlib.blake2b(f"d{i}.{j}".encode(), digest_size=16).digest() for j in range(n))
        auts = tuple(rng.choice([1, 1, 1, 2, 4, 48, 65535]) for _ in range(n))
        rhs = rng.choice(["0", "1/2", "-17/4", "57/8", "12345678901234567890/3"])
        out.append((key, digs, auts, rhs))
    return out


def test_round_trip_and_the_same_canonical_identity():
    rng = random.Random(1)
    for key, digs, auts, rhs in _recs(rng):
        b = sh.encode_record(key, digs, auts, rhs)
        assert len(b) == 16 + 2 + 18 * len(auts) + 2 + len(rhs.encode())      # n u16 since M-6a.1
        k2, d2, a2, r2, end = sh.decode_record(b, 0)
        assert (k2, d2, a2, r2, end) == (key, digs, auts, rhs, len(b))
        assert sh.canon_record(d2, a2, r2) == sh.canon_record(digs, auts, rhs)
        old = _old_encode_record(key, digs, auts, rhs)
        assert len(b) == len(old) - 2 - 6 * len(auts)                         # M-6a.1: n u16


def test_a_run_decodes_to_the_same_entries_as_the_old_run_and_the_key_walk_agrees():
    rng = random.Random(2)
    recs = sorted(_recs(rng), key=lambda r: r[0])
    new = b"".join(sh.encode_record(*r) for r in recs)
    got = list(sh.iter_run(new, "records", len(recs)))
    assert [tuple(g) for g in got] == recs
    assert list(OR.iter_record_keys(new)) == [r[0] for r in recs]
    assert OR.record_keys_array(new)[1] == b"".join(r[0] for r in recs)
    # the owner tasks' pair form round-trips too (enc_records / iter_records)
    pairs = [(k, [(d[i:i + 16], a) for i, a in zip(range(0, len(d), 16), au)], rhs) for k, d, au, rhs in recs]
    assert OR.enc_records(pairs) == new
    assert list(OR.iter_records(new)) == pairs


@pytest.mark.parametrize("bad", ["n_65536", "aut_65536", "aut_negative"])     # n_256 before M-6a.1
def test_the_encoder_refuses_what_does_not_fit(bad):
    key = b"\x01" * 16
    if bad == "n_65536":
        digs, auts = bytes(16 * 65536), (1,) * 65536
    elif bad == "aut_65536":
        digs, auts = bytes(16), (65536,)
    else:
        digs, auts = bytes(16), (-1,)
    with pytest.raises((ValueError, struct.error)):
        sh.encode_record(key, digs, auts, "1")


def test_every_truncation_and_trailing_byte_is_refused():
    rng = random.Random(3)
    k, d, a, r = _recs(rng, 5)[1]
    b = sh.encode_record(k, d, a, r)
    for cut in range(len(b)):
        with pytest.raises(sh.ShardRefusal):
            list(sh.iter_run(b[:cut], "records", 1))
    with pytest.raises(sh.ShardRefusal):
        list(sh.iter_run(b + b"\x00", "records"))
    with pytest.raises(sh.ShardRefusal):
        list(OR.iter_record_keys(b[:-1]))


def test_the_versions_are_bumped():
    import owner_reclaim as RC
    assert sh.FORMAT_VERSION in (10, 11) and RC.CLOSED_VERSION == 7 and OR.OWNER_STATE_VERSION == 4   # M-6a.1
