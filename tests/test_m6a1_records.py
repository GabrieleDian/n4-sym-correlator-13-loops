"""l13_memory M-6a.1 (PREREG_M6A1.md E4): the record's member count widened to
u16, frozen with the pre-registration, before the code.

The record: key 16 | n u16 | n member digests 16n | n automorphism counts u16
each | rhs length u16 | rhs (UTF-8). M-6a had n u8 on a bound (n <= 75)
measured on the NORMALIZED segment records; the raw fibre records that R, B
and A write reached 264 members at L = 12 (M-8, job 25120412, det round 1).
n > 65535 and a count outside [0, 65535] are refused, never wrapped. Every
task logs the largest n it encoded (an instrument; no role file changes).
"""
import hashlib
import random
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import sharded as sh                                                      # noqa: E402
import owner_resident as OR                                               # noqa: E402


def _m6a_encode_record(key, digs, auts, rhs):
    """M-6a's layout (n u8), verbatim, for the length comparison."""
    n = len(auts)
    rb = rhs.encode()
    return key + struct.pack("<B", n) + digs + struct.pack(f"<{n}H", *auts) + struct.pack("<H", len(rb)) + rb


def _rec(i, n, rng):
    key = hashlib.blake2b(f"k{i}".encode(), digest_size=16).digest()
    digs = b"".join(hashlib.blake2b(f"d{i}.{j}".encode(), digest_size=16).digest() for j in range(n))
    auts = tuple(rng.choice([1, 1, 2, 4, 65535]) for _ in range(n))
    return key, digs, auts, rng.choice(["0", "-17/4", "12345678901234567890/3"])


@pytest.mark.parametrize("n", [0, 1, 75, 255, 256, 264, 1000, 4096])
def test_round_trip_at_and_beyond_255_members(n):
    rng = random.Random(n)
    key, digs, auts, rhs = _rec(n, n, rng)
    b = sh.encode_record(key, digs, auts, rhs)
    assert len(b) == 16 + 2 + 18 * n + 2 + len(rhs.encode())
    assert sh.decode_record(b, 0) == (key, digs, auts, rhs, len(b))
    if n <= 255:
        assert len(b) == len(_m6a_encode_record(key, digs, auts, rhs)) + 1
    assert list(OR.iter_record_keys(b)) == [key]


def test_the_largest_count_is_accepted_and_one_more_is_refused():
    key = b"\x02" * 16
    n = 65535
    b = sh.encode_record(key, bytes(16 * n), (1,) * n, "0")
    assert sh.decode_record(b, 0)[2] == (1,) * n
    with pytest.raises(ValueError):
        sh.encode_record(key, bytes(16 * (n + 1)), (1,) * (n + 1), "0")
    for bad in ((65536,), (-1,)):
        with pytest.raises((ValueError, struct.error)):
            sh.encode_record(key, bytes(16), bad, "1")


def test_a_run_with_large_records_walks_and_round_trips():
    rng = random.Random(7)
    recs = sorted((_rec(i, rng.choice([1, 2, 3, 300, 264, 1, 5]), rng) for i in range(60)), key=lambda r: r[0])
    new = b"".join(sh.encode_record(*r) for r in recs)
    assert [tuple(g) for g in sh.iter_run(new, "records", len(recs))] == recs
    assert list(OR.iter_record_keys(new)) == [r[0] for r in recs]
    pairs = [(k, [(d[i:i + 16], a) for i, a in zip(range(0, len(d), 16), au)], rhs) for k, d, au, rhs in recs]
    assert OR.enc_records(pairs) == new
    assert list(OR.iter_records(new)) == pairs
    for cut in (1, 17, 18, 100, len(new) - 1):
        with pytest.raises(sh.ShardRefusal):
            list(sh.iter_run(new[:cut], "records", len(recs)))


def test_the_flat_tail_handles_a_record_beyond_255_members(tmp_path):
    """The tail's record-length arithmetic (owner_resident._run_tail) on a record
    of 300 members: the same outputs as M-3's verbatim reference tail."""
    import test_m3_tail_flat as T3
    spec = T3.random_spec(11, N=2, G=1)
    for o, blob in enumerate(spec["files"]):
        recs = list(OR.iter_records(blob))
        if recs:
            k, p, r = recs[0]
            p = (p * (300 // max(1, len(p)) + 1))[:300]           # repeated members: 300 slots
            recs[0] = (k, p, r)
            spec["files"][o] = OR.enc_records(recs)
            break
    a, b = T3.both(tmp_path, spec, 2, 1)
    assert a == b


def test_every_task_logs_its_largest_record():
    sh._REC_N_MAX[0] = 0
    rng = random.Random(3)
    for n in (3, 300, 7):
        sh.encode_record(*_rec(n, n, rng))
    assert sh._REC_N_MAX[0] == 300


def test_the_versions_are_bumped():
    import owner_reclaim as RC
    assert sh.FORMAT_VERSION in (10, 11) and RC.CLOSED_VERSION == 7 and OR.OWNER_STATE_VERSION == 4
