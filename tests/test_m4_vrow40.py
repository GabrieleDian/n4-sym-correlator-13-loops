"""l13_memory M-4 (PREREG_M4.md E4): the 40-byte vrow, frozen with the
pre-registration, before the code.

The new row: key 16 | src u8 | idx u32 BIG-endian | dt 3 (u, v, w1, w2 as four
5-bit fields, big-endian) | num i32 | den i32 | the driver digest's first 8
bytes. Its first 24 bytes sort as the old 62-byte row's (key, driver digest,
dtspec) whenever (src, idx) is monotone in the driver digest -- true by
construction, since AV shard `src` surveys owner src's digest-sorted drivers
run and owners are a range partition of the digest. The digest prefix is the
check that a row's locator names its own driver (the opener does not re-derive
the key, so a locator alone would open a key through a wrong graph silently).

Compared here against the OLD encoding (`_old_*`, verbatim from the M-5 code
`f808327`): the order of the same contributions, both ways; and the new
encoder's refusals (out-of-range num / den / dt / src / idx, not reduced).
"""
import hashlib
import random
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sharded as sh                                                      # noqa: E402

OLD = struct.Struct("<16s16s4sqqHQ")


def _old_sort_cols(rows):
    """VERBATIM sharded._vrow_sort_cols at f808327 (62-byte rows)."""
    return [sh._col(rows, 0, 8, ">u8"), sh._col(rows, 8, 16, ">u8"), sh._col(rows, 16, 24, ">u8"),
            sh._col(rows, 24, 32, ">u8"), sh._col(rows, 32, 36, ">u4")]


def _world(rng, n_owners=4, n_drv=200, n_keys=60):
    """Drivers (digest-sorted per owner, owner = range partition) and their
    contributions to keys; -> list of (key, d, dt, num, den, src, idx, off)."""
    ds = sorted({hashlib.blake2b(f"d{i}".encode(), digest_size=16).digest() for i in range(n_drv)})
    ds[3] = ds[3][:9] + bytes(7)                                     # trailing NULs
    ds = sorted(set(ds))
    by_owner = {o: [d for d in ds if sh.owner(d, n_owners) == o] for o in range(n_owners)}
    keys = [hashlib.blake2b(f"k{i}".encode(), digest_size=16).digest() for i in range(n_keys)]
    rows = []
    for o, lst in by_owner.items():
        off = 0
        for idx, d in enumerate(lst):
            for _ in range(rng.randint(1, 5)):
                k = rng.choice(keys)
                dt = (rng.randint(1, 17), rng.randint(1, 17), (rng.randint(1, 17), rng.randint(1, 17)))
                num, den = rng.choice([(1, 1), (-1, 2), (3, 4), (-9, 8), (7, 1)])
                rows.append((k, d, dt, num, den, o, idx, off))
            off += 18 + rng.randint(20, 30)                             # a drivers entry's length
    seen, out = set(), []
    for r in rows:
        t = (r[0], r[1], r[2])
        if t not in seen:
            seen.add(t)
            out.append(r)
    return out


def test_the_new_rows_sort_exactly_like_the_old_ones():
    rng = random.Random(1)
    for _ in range(5):
        rows = _world(rng)
        old = np.frombuffer(b"".join(OLD.pack(k, d, bytes((u, v, w1, w2)), num, den, s, off)
                                     for k, d, (u, v, (w1, w2)), num, den, s, _i, off in rows),
                            np.uint8).reshape(-1, 62)
        new = np.frombuffer(b"".join(sh.encode_vrow(k, d, dt, num, den, s, idx)
                                     for k, d, dt, num, den, s, idx, _o in rows),
                            np.uint8).reshape(-1, sh.VROW_SIZE)
        assert sh.VROW_SIZE == 40
        po = np.lexsort(_old_sort_cols(old)[::-1])
        pn = np.lexsort(sh._vrow_sort_cols(new)[::-1])
        assert po.tolist() == pn.tolist()
        # and the byte order of the first 24 bytes IS the order
        srt = sorted(range(len(rows)), key=lambda i: bytes(new[i, :24]))
        assert srt == pn.tolist()


def test_round_trip_and_the_digest_prefix():
    rng = random.Random(2)
    for k, d, dt, num, den, s, idx, _o in _world(rng, n_drv=50):
        b = sh.encode_vrow(k, d, dt, num, den, s, idx)
        got = sh.decode_vrow(b, 0)
        assert got[:-1] == (k, d[:8], dt, num, den, s, idx) and got[-1] == 40


@pytest.mark.parametrize("bad", [
    dict(num=1 << 31, den=1), dict(num=-(1 << 31) - 1), dict(den=1 << 31), dict(den=0), dict(num=0),
    dict(num=2, den=4), dict(dt=(32, 1, (1, 1))), dict(dt=(1, 1, (1, 0x20))), dict(src=256),
    dict(idx=1 << 32), dict(idx=-1)])
def test_the_encoder_refuses_what_does_not_fit(bad):
    a = dict(key=b"\x01" * 16, d=b"\x02" * 16, dt=(1, 2, (3, 4)), num=1, den=2, src=3, idx=7)
    a.update(bad)
    with pytest.raises((ValueError, struct.error, OverflowError)):
        sh.encode_vrow(a["key"], a["d"], a["dt"], a["num"], a["den"], a["src"], a["idx"])


def _drivers_file(tmp_path, ds):
    raw = b"".join(sh.encode_driver(d, b"\x05" + bytes([i % 7 + 1])) for i, d in enumerate(ds))
    p = tmp_path / "drivers_shard0.bin"
    p.write_bytes(raw)
    return {"dir": str(tmp_path), "files": [{"name": p.name, "sha": hashlib.sha256(raw).hexdigest(),
                                             "bytes": len(raw), "count": len(ds)}]}


def test_fetch_specs_resolves_the_index_and_checks_the_prefix(tmp_path):
    ds = sorted(hashlib.blake2b(f"x{i}".encode(), digest_size=16).digest() for i in range(20))
    dv = _drivers_file(tmp_path, ds)
    rows = np.frombuffer(b"".join(sh.encode_vrow(bytes([i]) * 16, ds[i], (1, 2, (3, 4)), 1, 1, 0, i)
                                  for i in (2, 9, 19)), np.uint8).reshape(-1, sh.VROW_SIZE)
    got = sh.fetch_specs(rows, dv)
    assert [g[0] for g in got] == [bytes([i]) * 16 for i in (2, 9, 19)]
    assert [g[1] for g in got] == [b"\x05" + bytes([i % 7 + 1]) for i in (2, 9, 19)]
    # a row whose prefix names another driver
    bad = np.frombuffer(sh.encode_vrow(b"\x07" * 16, ds[4], (1, 2, (3, 4)), 1, 1, 0, 5), np.uint8).reshape(1, -1)
    with pytest.raises(sh.ShardRefusal):
        sh.fetch_specs(bad, dv)
    # an index past the file
    bad = np.frombuffer(sh.encode_vrow(b"\x07" * 16, ds[4], (1, 2, (3, 4)), 1, 1, 0, 20), np.uint8).reshape(1, -1)
    with pytest.raises(sh.ShardRefusal):
        sh.fetch_specs(bad, dv)


def test_vrows_check_refuses_disorder_a_foreign_src_and_an_index_past_the_file():
    ds = sorted(hashlib.blake2b(f"y{i}".encode(), digest_size=16).digest() for i in range(10))
    rows = [sh.encode_vrow(b"\x01" * 16, ds[i], (1, 2, (3, 4)), 1, 1, 0, i) for i in range(10)]
    ok = b"".join(rows)
    sh.vrows_check(ok, 1, 10, src_eq=0, idx_end=10)
    with pytest.raises(sh.ShardRefusal):
        sh.vrows_check(b"".join(reversed(rows)), 1, 10)
    with pytest.raises(sh.ShardRefusal):
        sh.vrows_check(ok, 1, 10, src_eq=0, idx_end=9)
    other = b"".join(sh.encode_vrow(b"\x01" * 16, ds[i], (1, 2, (3, 4)), 1, 1, 1, i) for i in range(10))
    with pytest.raises(sh.ShardRefusal):
        sh.vrows_check(other, 1, 10)


def test_the_versions_are_bumped():
    import owner_reclaim as RC
    # bumped again by l13_memory M-6a (8 / 9, closed 6): the pinned values follow the latest bump
    assert sh.FORMAT_VERSION in (10, 11) and RC.CLOSED_VERSION == 7   # follows M-6a.1
