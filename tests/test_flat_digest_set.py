"""`FlatDigestSet` must be indistinguishable from `set` for membership.

It replaces `_G["known"]` in `P(L)` (M12-P step 3) so that the pool's forks
keep sharing it instead of un-sharing a page per digest they probe. That is a
memory change, not a semantic one — membership is the only operation `known`
has — so what these tests protect is exactly that: same answers as a `set`,
including on the inputs an open-addressed table can get wrong (full collision
chains, the empty-slot marker, growth boundaries, re-inserted duplicates).

The four shas at L = 8/9/10 with the flag on and off are the other half of
the gate; these tests are what makes a failure localizable when they differ.
"""
import hashlib
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from flat_digest_set import EMPTY, FlatDigestSet  # noqa: E402


def digests(n, salt=""):
    return [hashlib.blake2b(f"{salt}{i}".encode(), digest_size=16).digest()
            for i in range(n)]


@pytest.mark.parametrize("n", [0, 1, 2, 511, 512, 513, 5000])
def test_matches_a_set_at_and_around_growth_boundaries(n):
    ks = digests(n)
    ref, fs = set(ks), FlatDigestSet()
    fs.update(ks)
    assert len(fs) == len(ref)
    assert set(fs) == ref
    for k in ks:
        assert k in fs
    for k in digests(max(n, 100), salt="absent-"):
        assert (k in fs) is (k in ref)


def test_add_and_update_agree():
    ks = digests(3000)
    a, b = FlatDigestSet(), FlatDigestSet()
    for k in ks:
        a.add(k)
    for lo in range(0, len(ks), 97):
        b.update(ks[lo:lo + 97])
    assert set(a) == set(b) == set(ks)
    assert len(a) == len(b) == len(ks)


def test_duplicates_are_idempotent():
    ks = digests(1000)
    fs = FlatDigestSet()
    fs.update(ks + ks + ks[:10])
    assert len(fs) == 1000
    fs.update(ks)
    assert len(fs) == 1000
    for k in ks:
        fs.add(k)
    assert len(fs) == 1000


def test_full_collision_chain():
    """Every key hashing to the same slot — the case linear probing gets
    wrong if a chain is broken, and the case random digests never produce."""
    fs = FlatDigestSet()
    fs.update(digests(2000))
    stride = fs._cap
    clash = [(i * stride).to_bytes(16, "little") for i in range(1, 500)]
    fs.update(clash)
    for k in clash:
        assert k in fs
    assert len(fs) == 2000 + len(clash)
    # a key in the same slot that was never inserted must still miss
    assert (500 * stride).to_bytes(16, "little") not in fs


def test_empty_marker_is_refused_not_stored():
    fs = FlatDigestSet()
    fs.update(digests(100))
    with pytest.raises(ValueError):
        fs.add(EMPTY)
    with pytest.raises(ValueError):
        fs.update([EMPTY])
    assert EMPTY not in fs


def test_wrong_length_is_refused():
    fs = FlatDigestSet()
    for bad in (b"", b"\x01" * 15, b"\x01" * 17):
        with pytest.raises(ValueError):
            fs.add(bad)
        with pytest.raises(ValueError):
            fs.update([bad])


def test_random_agreement_against_a_set():
    rng = random.Random(20260813)
    ks = [rng.getrandbits(128).to_bytes(16, "little") for _ in range(4000)]
    ks = [k for k in ks if k != EMPTY]
    ref, fs = set(ks), FlatDigestSet()
    fs.update(ks)
    for _ in range(20_000):
        k = (rng.choice(ks) if rng.random() < 0.5
             else rng.getrandbits(128).to_bytes(16, "little"))
        if k == EMPTY:
            continue
        assert (k in fs) is (k in ref)


def test_growth_keeps_every_entry():
    fs = FlatDigestSet(capacity=8)
    ks = digests(5000)
    caps = set()
    for k in ks:
        fs.add(k)
        caps.add(fs._cap)
    assert len(caps) > 5, "the table never grew — the test proves nothing"
    assert set(fs) == set(ks)
    assert fs.nbytes() == 16 * fs._cap


# ---- M-3 (2026-09-04): the CHECKPOINT export is the sorted key set, not
# the raw table. At the L = 12 round-0 boundary the raw table was 60.4 %
# of a 28.43 GB checkpoint and 43.8 % of the file was empty slots, so v8
# writes `sorted_keys_chunks()` and rebuilds with `empty_table` +
# `insert_blob` (`sweep_closure/notes.md`, M-3). What these tests protect
# is that the round trip is membership-EXACT and that the export is the
# same byte stream `system_sha` already hashes.

def test_sorted_keys_bytes_is_the_plain_sorted_join():
    for n in (0, 1, 2, 3000):
        ks = digests(n, salt="sk")
        fs = FlatDigestSet()
        fs.update(ks)
        assert fs.sorted_keys_bytes() == b"".join(sorted(set(ks)))


def test_sorted_keys_bytes_survives_nul_bearing_digests():
    # NUL-heavy keys are the adversarial case for the S16 dtype, whose
    # comparison strips trailing NULs; only EMPTY itself may vanish.
    ks = [bytes([i]) + b"\0" * 15 for i in range(1, 40)]
    ks += [b"\0" * 15 + bytes([i]) for i in range(1, 40)]
    ks += [b"\0" * 8 + bytes([i]) + b"\0" * 7 for i in range(1, 40)]
    fs = FlatDigestSet()
    fs.update(ks)
    assert fs.sorted_keys_bytes() == b"".join(sorted(set(ks)))


def test_sorted_keys_chunks_concatenate_to_sorted_keys_bytes():
    ks = digests(5000, salt="ch")
    fs = FlatDigestSet()
    fs.update(ks)
    for size in (16, 160, 1 << 28, 999):     # 999 is not a multiple of 16
        nbytes, n, chs = fs.sorted_keys_chunks(size=size)
        blob = b"".join(chs)
        assert nbytes == fs.nbytes() and n == len(fs)
        assert blob == fs.sorted_keys_bytes()
        assert len(blob) == 16 * n


def test_checkpoint_round_trip_is_membership_exact():
    ks = digests(5000, salt="rt")
    fs = FlatDigestSet()
    fs.update(ks)
    nbytes, n, chs = fs.sorted_keys_chunks(size=1024)
    back = FlatDigestSet.empty_table(nbytes)
    seen = sum(back.insert_blob(c) for c in chs)
    assert seen == n == len(back)
    assert back.nbytes() == nbytes, "capacity must be restored, not resized"
    assert set(back) == set(ks)
    assert back.sorted_keys_bytes() == fs.sorted_keys_bytes()
    # and the rebuilt table keeps working like the original
    for k in digests(500, salt="miss"):
        assert (k in back) is (k in fs)
    extra = digests(200, salt="extra")
    for k in extra:
        back.add(k)
        fs.add(k)
    assert back.sorted_keys_bytes() == fs.sorted_keys_bytes()


def test_round_trip_of_an_empty_table():
    fs = FlatDigestSet()
    nbytes, n, chs = fs.sorted_keys_chunks()
    assert n == 0
    back = FlatDigestSet.empty_table(nbytes)
    assert sum(back.insert_blob(c) for c in chs) == 0
    assert len(back) == 0 and back.nbytes() == nbytes


def test_insert_blob_is_idempotent_and_refuses_bad_input():
    ks = digests(300, salt="ib")
    fs = FlatDigestSet()
    fs.update(ks)
    nbytes, n, chs = fs.sorted_keys_chunks()
    blob = b"".join(chs)
    back = FlatDigestSet.empty_table(nbytes)
    assert back.insert_blob(blob) == n
    assert back.insert_blob(blob) == 0, "replaying a chunk must not double-count"
    assert len(back) == n
    with pytest.raises(ValueError):
        back.insert_blob(b"\x01" * 17)
    with pytest.raises(ValueError):
        back.insert_blob(EMPTY)


def test_empty_table_refuses_a_non_power_of_two():
    with pytest.raises(ValueError):
        FlatDigestSet.empty_table(16 * 3)
    with pytest.raises(ValueError):
        FlatDigestSet.empty_table(0)


def test_insert_blob_refuses_to_overfill():
    # a blob wider than the table's load factor is a corrupt checkpoint,
    # not something to silently probe forever in
    back = FlatDigestSet.empty_table(16 * 16)
    with pytest.raises(ValueError):
        back.insert_blob(b"".join(digests(9, salt="of")))


def test_insert_blob_refuses_a_blob_that_cannot_fit_at_all():
    # the termination guard: more keys than slots would leave the probe
    # walking a table with no empty slot, which is a hang, not an error
    back = FlatDigestSet.empty_table(16 * 16)
    with pytest.raises(ValueError):
        back.insert_blob(b"".join(digests(20, salt="hang")))
