"""l13_memory SP (scientific_log/l13_memory/evidence/sp/PREREG_SP.md E4): two speed-ups with unchanged
outputs, frozen with the pre-registration, before the code.

SP-1  sharded.fixed_role_check / check_role_fd: the coordinator's acceptance of the FIXED-width role
      kinds (keys 16 B, reg 28 B, blob) from the verified descriptor's size -- no copy, no per-entry
      walk -- refusing exactly what iter_run refused for them, with the same message.
SP-2  owner_resident.find_records: a C task's lookup of the records its proposals name in a sender's
      next_blocked.bin -- a framing walk over the whole file (the same truncation / EOF refusals as
      iter_records, the same messages) decoding only the named records; last occurrence wins, as in
      the dict it replaces. What it no longer re-checks (the full decode of records nobody names) is
      the coordinator's acceptance parse, which still refuses it.
"""
import inspect
import os
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import sharded as sh  # noqa: E402
import owner_resident as OR  # noqa: E402

DIG = 16


def _outcome(fn):
    try:
        fn()
    except sh.ShardRefusal as e:
        return str(e)
    return None


def _old(buf, kind, count):
    def run():
        for _ in sh.iter_run(buf, kind, count, "x"):
            pass
    return _outcome(run)


# ------------------------------------------------------------------ SP-1

@pytest.mark.parametrize("kind,width", [("keys", 16), ("reg", 28)])
def test_fixed_check_refuses_exactly_what_iter_run_refused(kind, width):
    rng = random.Random(7)
    n_cases = n_refused = 0
    for length in range(0, 4 * width + width):
        buf = bytes(rng.getrandbits(8) for _ in range(length))
        for count in {0, length // width - 1, length // width, length // width + 1}:
            if count < 0:
                continue
            old = _old(buf, kind, count)
            new = _outcome(lambda: sh.fixed_role_check(length, kind, count, "x"))
            assert new == old, (kind, length, count, old, new)
            n_cases += 1
            n_refused += old is not None
    assert n_refused > 0 and n_cases > n_refused        # both outcomes occur


def test_fixed_check_blob():
    for length in range(0, 6):
        buf = b"\x07" * length
        for count in (0, 1, 2):
            old = _old(buf, "blob", count)
            new = _outcome(lambda: sh.fixed_role_check(length, "blob", count, "x"))
            assert new == old, (length, count, old, new)


def test_accept_role_bytes_agrees_and_never_walks_a_fixed_kind(monkeypatch):
    cases = [(bytes(32), "keys", 2), (bytes(33), "keys", 2), (bytes(56), "reg", 1), (bytes(56), "reg", 2),
             (b"", "blob", 0), (b"abc", "blob", 1), (b"abc", "blob", 0)]
    expected = [_old(b, k, c) for b, k, c in cases]

    def no_walk(buf, kind, *a, **kw):
        if kind in ("keys", "reg", "blob"):
            raise AssertionError(f"iter_run walked a fixed-width {kind} role")
        return orig(buf, kind, *a, **kw)
    orig = sh.iter_run
    monkeypatch.setattr(sh, "iter_run", no_walk)
    got = [_outcome(lambda b=b, k=k, c=c: sh.accept_role_bytes(b, k, c, "x", 4, b"{}", 0)) for b, k, c in cases]
    assert got == expected


def test_check_role_fd_reads_no_fixed_role_bytes(tmp_path, monkeypatch):
    """The coordinator's per-role check from a held descriptor: a fixed-width role is judged by its size
    alone (no mmap, no copy, no walk); any other kind still goes through the full parse."""
    p = tmp_path / "x.keys"
    p.write_bytes(bytes(48))
    q = tmp_path / "x.values"
    q.write_bytes(sh.encode_value(bytes(16), "1/2"))
    calls = []
    orig_mmap = sh.mmap_ro

    def spy(fd):
        calls.append(fd)
        return orig_mmap(fd)
    monkeypatch.setattr(sh, "mmap_ro", spy)
    fd = os.open(p, os.O_RDONLY)
    try:
        sh.check_role_fd(fd, "keys", 3, "x", 4, b"{}", 0)
        with pytest.raises(sh.ShardRefusal, match="2 keys entries|declared"):
            sh.check_role_fd(fd, "keys", 2, "x", 4, b"{}", 0)
        assert calls == []
        assert os.lseek(fd, 0, os.SEEK_CUR) == 0
    finally:
        os.close(fd)
    fd = os.open(q, os.O_RDONLY)
    try:
        sh.check_role_fd(fd, "values", 1, "x", 4, b"{}", 0)
        assert calls == [fd]
        with pytest.raises(sh.ShardRefusal):
            sh.check_role_fd(fd, "values", 2, "x", 4, b"{}", 0)
    finally:
        os.close(fd)


def test_collect_uses_check_role_fd():
    src = inspect.getsource(sh.ShardExecutor._collect)
    assert "check_role_fd(" in src and "accept_role_bytes(" not in src


# ------------------------------------------------------------------ SP-2

def _records(rng, n, dup=None):
    keys = sorted({rng.getrandbits(128).to_bytes(16, "big") for _ in range(n)})
    recs = []
    for k in keys:
        m = rng.randint(1, 5)
        pairs = [(rng.getrandbits(128).to_bytes(16, "big"), rng.randint(1, 9)) for _ in range(m)]
        recs.append((k, pairs, f"{rng.randint(-9, 9)}/{rng.randint(1, 9)}"))
    if dup is not None:
        k = recs[dup][0]
        recs.insert(dup + 1, (k, [(bytes(16), 3)], "7/2"))
    return recs


def test_find_records_equals_the_dict_it_replaces():
    rng = random.Random(11)
    recs = _records(rng, 400)
    buf = OR.enc_records(recs)
    nb = {k: (p, r) for k, p, r in OR.iter_records(buf)}
    wanted = set(rng.sample(list(nb), 37)) | {b"\xff" * 16}
    got = OR.find_records(buf, wanted)
    assert got == {k: nb[k] for k in wanted if k in nb}
    assert OR.find_records(buf, set()) == {}
    assert OR.find_records(b"", wanted) == {}


def test_find_records_last_occurrence_wins_like_the_dict():
    rng = random.Random(12)
    recs = _records(rng, 30, dup=10)
    buf = OR.enc_records(recs)
    k = recs[10][0]
    nb = {kk: (p, r) for kk, p, r in OR.iter_records(buf)}
    assert OR.find_records(buf, {k}) == {k: nb[k]} and nb[k][1] == "7/2"


def test_find_records_refuses_every_framing_error_as_iter_records_did():
    rng = random.Random(13)
    recs = _records(rng, 6)
    buf = OR.enc_records(recs)
    last = len(OR.enc_records(recs[-1:]))
    # every truncation INSIDE the last record, and three tails that cannot frame (40 zero bytes would be
    # two valid empty records, so 41)
    cases = [buf[:len(buf) - j] for j in range(1, last)] + [buf + b"\x00", buf + b"\x01" * 17, buf + bytes(41)]
    n_refused = 0
    for b in cases:
        old = _outcome(lambda b=b: list(OR.iter_records(b)))
        for wanted in (set(), {recs[0][0]}, {r[0] for r in recs}):
            new = _outcome(lambda b=b, w=wanted: OR.find_records(b, w))
            assert new == old, (len(b), old, new)
        n_refused += old is not None
    assert n_refused == len(cases)


def test_an_unnamed_record_with_bad_utf8_is_refused_by_the_acceptance_parse():
    rng = random.Random(14)
    recs = _records(rng, 5)
    good = OR.enc_records(recs)
    k3 = recs[3][0]
    i = good.index(k3)
    bad_rec = sh.encode_record(k3, b"".join(d for d, _a in recs[3][1]), tuple(a for _d, a in recs[3][1]), "")
    bad_rec = bad_rec[:-2] + (2).to_bytes(2, "little") + b"\xff\xfe"
    bad = good[:i] + bad_rec + good[i + len(OR.enc_records(recs[3:4])):]
    with pytest.raises(sh.ShardRefusal):
        sh.accept_role_bytes(bad, "records", 5, "x", 4, b"{}", 0)        # the coordinator refuses the file
    assert set(OR.find_records(bad, {recs[0][0]})) == {recs[0][0]}       # unnamed: not re-decoded here
    with pytest.raises(sh.ShardRefusal):
        OR.find_records(bad, {k3})                                       # named: decoded, refused


def test_the_C_step_looks_records_up_instead_of_decoding_them_all():
    src = inspect.getsource(OR._task_C)
    assert "find_records(" in src
    assert 'iter_records(verified(cd, "next_blocked.bin"' not in src
