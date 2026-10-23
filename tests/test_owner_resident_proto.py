"""T2.1 8.1 -- the owner-resident prototype's elimination barrier
(T2_DESIGN v4 section 4.3) driven through REAL files over hand-built
slices: two owners, two unknowns x (owner 0) and y (owner 1), two blocked
rows no propagation solves (x + y = 3 at owner 0; x + y/2 = 2 at owner 1);
the elimination publishes x = 1, y = 2 with the overlay; the drain (C1)
wakes both carried records and consumes them; K turns U into V with the
elimination's values under its conservation proofs; nothing stays
undetermined. Plus the refusals: an inconsistent residual, and a
rank-deficient one that leaves a pivot."""
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import owner_resident as OR                          # noqa: E402
from sharded import encode_driver                    # noqa: E402

N = 2
X = bytes([0x10]) + bytes(15)          # owner 0 (prefix 0x1000 * 2 // 65536 = 0)
Y = bytes([0xD0]) + bytes(15)          # owner 1
K1 = bytes([0x20]) + bytes(15)         # owner 0's key
K2 = bytes([0xE0]) + bytes(15)         # owner 1's key


def _slice(run, o, rows, blocked, opened, dropped=()):
    d = os.path.join(run, "start", "K", f"owner{o}")
    os.makedirs(d)
    tab, heap = OR.enc_registry(rows)
    files = {"registry.tab": OR.publish(d, "registry.tab", tab),
             "registry.heap": OR.publish(d, "registry.heap", heap),
             "registered.keys": OR.publish(d, "registered.keys", b"".join(r[0] for r in rows)),
             "dropped.keys": OR.publish(d, "dropped.keys", b"".join(sorted(dropped))),
             "opened.keys": OR.publish(d, "opened.keys", b"".join(sorted(opened))),
             "blocked.bin": OR.publish(d, "blocked.bin", OR.enc_records(blocked)),
             "nz.run": OR.publish(d, "nz.run", b""),
             "unknown.run": OR.publish(d, "unknown.run", b"".join(encode_driver(r[0], b"") for r in rows if r[1] == OR.U)),
             "new_nz.run": OR.publish(d, "new_nz.run", b"")}
    OR.publish_manifest(d, {"kind": "K", "barrier": "start", "owner": o, "N": N, "owner_state_version": 1,
                            "files": files, "counters": {"n_registered": len(rows), "n_dropped": len(dropped), "n_opened": len(opened),
                                                         "n_blocked": len(blocked), "n_val": 0}})
    return d


def _empty_in(run, b):
    pdir = os.path.join(run, b, "in", "prod0")
    os.makedirs(pdir)
    OR.publish_manifest(pdir, {"kind": "in", "barrier": b, "producer": "elim", "N": N, "files": {}})


def _values(prev, o):
    km = OR.load_manifest(prev)
    reg = OR.Registry(OR.verified(prev, "registry.tab", km), OR.verified(prev, "registry.heap", km))
    return {reg.digest(i): reg.entry(i) for i in range(reg.n)}


def test_elimination_barrier_publishes_drains_and_compacts(tmp_path):
    run = str(tmp_path / "run")
    os.makedirs(run)
    prev = [_slice(run, 0, [(X, OR.U, 0, 0, None)], [(K1, [(X, 1), (Y, 1)], "3")], [K1]),
            _slice(run, 1, [(Y, OR.U, 0, 0, None)], [(K2, [(X, 1), (Y, 2)], "2")], [K2])]
    b = "det001_elim"
    _empty_in(run, b)
    published, stats = OR.run_elim(run, b, N, prev)
    assert published == {X: Fraction(1), Y: Fraction(2)}
    assert stats["rows"] == 2 and stats["unknowns"] == 2 and stats["pivots_left"] == 0 and stats["published"] == 2
    for o in range(N):
        OR.task_R(run, b, o, N, prev[o])
    for o in range(N):
        acc, props = OR.task_C(run, b, o, N, 1, prev)
        assert acc == 0 and props == 0           # the drain consumes; no new values, no proposals
        c = OR.load_manifest(os.path.join(run, b, "C1", f"owner{o}"))["counters"]
        assert c["n_state_in"] == 1 and c["n_consumed"] == 1 and c["n_next_blocked"] == 0
    OR.run_tail(run, b, N, 1, prev, empty=True)
    for o in range(N):
        OR.task_K(run, b, o, N, 1, prev[o], "det")
    new = [os.path.join(run, b, "K", f"owner{o}") for o in range(N)]
    assert _values(new[0], 0)[X] == (OR.V, "1") and _values(new[1], 1)[Y] == (OR.V, "2")
    for o in range(N):
        km = OR.load_manifest(new[o])
        assert km["counters"]["n_blocked"] == 0 and km["counters"]["n_val"] == 1
        assert OR.verified(new[o], "unknown.run", km) == b""
    # the consumed records are in the barrier's segments, residual 0 under the final values
    segs = [os.path.join(run, "segments", b, "C1", f"owner{o}.stream") for o in range(N)]
    recs = [r for p in segs for r in OR.records_of(OR.read_bytes(p))]
    assert sorted(k for k, _p, _r in recs) == sorted([K1, K2])
    vals = {X: Fraction(1), Y: Fraction(2)}
    for _k, pairs, rhs in recs:
        assert sum(vals[d] / a for d, a in pairs) == Fraction(rhs)


def test_elimination_refuses_an_inconsistent_residual_and_leaves_a_pivot_when_deficient(tmp_path):
    run = str(tmp_path / "bad")
    os.makedirs(run)
    prev = [_slice(run, 0, [(X, OR.U, 0, 0, None)], [(K1, [(X, 1), (Y, 1)], "3")], [K1]),
            _slice(run, 1, [(Y, OR.U, 0, 0, None)], [(K2, [(X, 1), (Y, 1)], "4")], [K2])]
    _empty_in(run, "det001_elim")
    with pytest.raises(OR.ShardRefusal, match="inconsistent residual"):
        OR.run_elim(run, "det001_elim", N, prev)
    run2 = str(tmp_path / "deficient")
    os.makedirs(run2)
    prev2 = [_slice(run2, 0, [(X, OR.U, 0, 0, None)], [(K1, [(X, 1), (Y, 1)], "3")], [K1]),
             _slice(run2, 1, [(Y, OR.U, 0, 0, None)], [], [])]
    _empty_in(run2, "det001_elim")
    published, stats = OR.run_elim(run2, "det001_elim", N, prev2)
    assert published == {} and stats["pivots_left"] == 1 and stats["unknowns"] == 2


def test_elimination_ceiling_refuses_before_the_expansion(tmp_path):
    run = str(tmp_path / "ceil")
    os.makedirs(run)
    prev = [_slice(run, 0, [(X, OR.U, 0, 0, None)], [(K1, [(X, 1), (Y, 1)], "3")], [K1]),
            _slice(run, 1, [(Y, OR.U, 0, 0, None)], [(K2, [(X, 1), (Y, 2)], "2")], [K2])]
    _empty_in(run, "det001_elim")
    with pytest.raises(OR.ShardRefusal, match="F_coef"):
        OR.run_elim(run, "det001_elim", N, prev, f_coef=0)


# ---------------------------------------------------------------------------
# pipeline_completion C-1 (2026-09-22; review round 1 on barrier_floor, MEDIUM 3): the
# inject task's four classifications, behaviourally

def _inject_payload(prev, path, text, fp=None):
    import hashlib
    raw = text.encode() if isinstance(text, str) else text
    with open(path, "wb") as fh:
        fh.write(raw)
    m, fp_ = OR.parse_inject_values(raw.decode()) if isinstance(text, str) else ({}, fp)
    return {"prev": [{"dir": d, "manifest_sha": OR.sha256_bytes(OR.read_bytes(os.path.join(d, "manifest.json")))} for d in prev],
            "file": {"name": os.path.basename(path), "path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)},
            "fingerprint": fp if fp is not None else fp_}


def test_inject_publishes_undetermined_only_and_refuses_a_conflict(tmp_path):
    """Owner 0 holds U (X), I (A = 2), Z (B); owner 1 holds V (Y = 3). An injection
    naming X, A with 2, B with 0, Y with 3 and an undiscovered digest publishes
    ONLY X, counts three equal repeats and one undiscovered skip; A with 5 is a
    refusal; a file whose bytes are not the payload's, a wrong fingerprint and
    invalid UTF-8 are refusals; nothing is published on a refusal."""
    import pytest
    from sharded import ShardRefusal
    run = str(tmp_path / "run")
    A = bytes([0x30]) + bytes(15)          # owner 0
    B = bytes([0x40]) + bytes(15)          # owner 0
    U0 = bytes([0x11]) + bytes(14) + b"\x07"   # undiscovered, owner 0
    D0 = bytes([0x50]) + bytes(15)          # DROPPED (a zero the oracle decided at discovery), owner 0
    prev = [_slice(run, 0, [(X, OR.U, 0, 0, None), (A, OR.I, 0, 0, "2"), (B, OR.Z, 0, 0, None)], [], [X], dropped=[D0]),
            _slice(run, 1, [(Y, OR.V, 0, 1, "3")], [], [Y])]
    good = f"{X.hex()}\t-7/3\n{A.hex()}\t2\n{B.hex()}\t0\n{Y.hex()}\t3\n{U0.hex()}\t1/2\n{D0.hex()}\t0\n"
    pay = _inject_payload(prev, tmp_path / "inj.tsv", good)
    published, st = OR.run_inject(run, "inj1", N, prev, pay)
    assert published == {X: OR.Fraction(-7, 3)}
    # review round 2 (HIGH 1): the dropped zero is a discovered valued zero -- an equal repeat, not a skip
    assert (st["rows"], st["published"], st["equal_repeats"], st["skipped_undiscovered"]) == (6, 1, 4, 1)
    assert st["fingerprint"] == pay["fingerprint"]
    pay = _inject_payload(prev, tmp_path / "injd.tsv", f"{D0.hex()}\t1\n")
    with pytest.raises(ShardRefusal, match="dropped \\(zero\\) graph"):
        OR.run_inject(run, "injd", N, prev, pay)
    out = os.path.join(run, "inj1", "inject")
    m = OR.load_manifest(out)
    assert list(dict(OR.dec_values(OR.verified(out, "values.tab", m)))) == [X]
    # a conflict with an inherit value: refused, nothing published
    pay = _inject_payload(prev, tmp_path / "inj2.tsv", f"{A.hex()}\t5\n")
    with pytest.raises(ShardRefusal, match="valued 2 by the run \\(inherit\\), the injection says 5"):
        OR.run_inject(run, "inj2", N, prev, pay)
    assert not os.path.exists(os.path.join(run, "inj2", "inject", "manifest.json"))
    # a conflict with a zero and with a determined value
    for d, v in ((B, "1"), (Y, "4")):
        pay = _inject_payload(prev, tmp_path / "inj3.tsv", f"{d.hex()}\t{v}\n")
        with pytest.raises(ShardRefusal, match="the injection says"):
            OR.run_inject(run, "inj3", N, prev, pay)
    # the file replaced after the coordinator hashed it: refused on the binding
    pay = _inject_payload(prev, tmp_path / "inj4.tsv", f"{X.hex()}\t1\n")
    (tmp_path / "inj4.tsv").write_text(f"{X.hex()}\t1\n\n")
    with pytest.raises(ShardRefusal, match="hashes to"):
        OR.run_inject(run, "inj4", N, prev, pay)
    # the run identity carries another fingerprint
    pay = _inject_payload(prev, tmp_path / "inj5.tsv", f"{X.hex()}\t1\n")
    pay["fingerprint"] = "0" * 16
    with pytest.raises(ShardRefusal, match="fingerprint"):
        OR.run_inject(run, "inj5", N, prev, pay)
    # not UTF-8: a named refusal (review round 1, LOW 5)
    pay = _inject_payload(prev, tmp_path / "inj6.tsv", b"\xff\xfe\x00bad", fp="x")
    with pytest.raises(ShardRefusal, match="not UTF-8"):
        OR.run_inject(run, "inj6", N, prev, pay)
