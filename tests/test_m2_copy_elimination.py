"""l13_memory M-2 (scientific_log/l13_memory/evidence/m2/PREREG_M2.md): the
copy-elimination functions must reproduce today's outputs EXACTLY. Frozen with
the pre-registration, before the code: each new function is compared with a
VERBATIM copy of the code it replaces (the `_ref_*` functions below, taken from
`scripts/sharded.py` / `scripts/owner_resident.py` at main a4aa9b4), on random
and adversarial inputs (shared key prefixes, trailing zero bytes, ties in the
sort columns, duplicate keys, empty owners), plus the refusals of the merge.
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sharded as sh                                                      # noqa: E402
import owner_resident as OR                                               # noqa: E402


# ------------------------------------------------------------------ references (verbatim, main a4aa9b4)

def _ref_vsurvey_runs(vbuf, n_sh):
    rows = np.frombuffer(bytes(vbuf), dtype=np.uint8).reshape(-1, sh.VROW_SIZE)
    own = ((rows[:, 0].astype(np.int64) * 256 + rows[:, 1]) * n_sh // 65536
           if len(rows) else np.zeros(0, np.int64))
    out = []
    for o in range(n_sh):
        sub = rows[own == o]
        if len(sub):
            sub = sub[np.lexsort(sh._vrow_sort_cols(sub)[::-1])]
        out.append(sub.tobytes())
    return out


def _ref_r0keys_runs(triples, n_sh):
    it_by_owner = {o: [] for o in range(n_sh)}
    for e in triples:
        it_by_owner[sh.owner(e[0], n_sh)].append(e)
    return [b"".join(sh.encode_r0item(*e) for e in sorted(it_by_owner[o], key=lambda e: e[0]))
            for o in range(n_sh)]


def _ref_load(inputs, width, check, cols, dup_msg):
    parts, n_ = [], 0
    for inp in inputs:
        ifd_dir = sh.open_dir(inp["dir"], what="ref")
        ifd = sh.open_verified(ifd_dir, inp["name"], inp["sha"], inp["bytes"], "ref")
        os.close(ifd_dir)
        raw = sh.read_all(ifd)
        os.close(ifd)
        parts.append(check(raw, inp["count"]))
        n_ += inp["count"]
    rows = np.concatenate(parts) if parts else np.zeros((0, width), np.uint8)
    if len(rows):
        rows = rows[np.lexsort(cols(rows)[::-1])]
        if not sh._lex_strictly_increasing(cols(rows)):
            raise sh.ShardRefusal(dup_msg)
    return rows, n_


def _ref_events(V, I, rnum, rden):
    nV, nI = len(V), len(I)
    ek = np.concatenate([np.ascontiguousarray(V[:, :16]), np.ascontiguousarray(I[:, :16])])
    # l13_memory M-4: the num / den columns of the 40-byte row, through sh.vrow_num / vrow_den
    enum = np.concatenate([sh.vrow_num(V), rnum])
    eden = np.concatenate([sh.vrow_den(V), rden])
    ekind = np.concatenate([np.zeros(nV, np.int8), np.ones(nI, np.int8)])
    eidx = np.concatenate([np.arange(nV, dtype=np.int64), np.arange(nI, dtype=np.int64)])
    order = np.lexsort([eidx, ekind] + sh._key_cols(ek)[::-1])
    return ek[order], enum[order], eden[order], ekind[order], eidx[order]


# ------------------------------------------------------------------ generators

def _keys(rng, n, shared=True):
    k = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    if shared and n >= 40:
        k[: n // 8, 8:] = 0                       # trailing zero bytes
        k[n // 8: n // 4, :12] = k[n // 8, :12]   # a shared 12-byte prefix
        k[n // 4: n // 4 + 3] = 0                 # all-zero keys (duplicates)
    return k


def _vrows(rng, n, n_src=4, keys=None):
    """l13_memory M-4: valid 40-byte rows (key | src | idx BE | dtspec 3 | num | den | prefix)."""
    rows = np.zeros((n, sh.VROW_SIZE), np.uint8)
    rows[:, :16] = _keys(rng, n) if keys is None else keys
    rows[:, 16] = rng.integers(0, n_src, n)
    rows[:, 17:21] = rng.integers(0, 1 << 20, n).astype(">u4").view(np.uint8).reshape(n, 4)
    u, v, w1, w2 = (rng.integers(0, 16, n) for _ in range(4))
    dt = (u << 15) | (v << 10) | (w1 << 5) | w2
    rows[:, 21:24] = dt.astype(">u4").view(np.uint8).reshape(n, 4)[:, 1:]
    # ties in (key, src, idx, dtspec) with different payloads: copy some sort prefixes
    if n >= 20:
        rows[1:n // 10, :24] = rows[0, :24]
    num = rng.choice([1, -1, 2, -3, 5, 7, -9], n).astype(np.int64)
    den = rng.choice([1, 2, 4, 8], n).astype(np.int64)
    g = np.gcd(np.abs(num), den)
    num, den = num // g, den // g
    rows[:, 24:28] = num.astype("<i4").view(np.uint8).reshape(n, 4)
    rows[:, 28:32] = den.astype("<i4").view(np.uint8).reshape(n, 4)
    rows[:, 32:40] = rng.integers(0, 256, (n, 8), dtype=np.uint8)
    return rows


def _sorted_unique_rows(rows, cols):
    if not len(rows):
        return rows
    rows = rows[np.lexsort(cols(rows)[::-1])]
    c = cols(rows)
    keep = np.ones(len(rows), bool)
    eq = np.ones(len(rows) - 1, bool)
    for x in c:
        eq &= x[1:] == x[:-1]
    keep[1:] = ~eq
    return np.ascontiguousarray(rows[keep])


def _write(tmp, name, data):
    p = tmp / name
    p.write_bytes(data)
    return {"dir": str(tmp), "name": name, "sha": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


# ------------------------------------------------------------------ AV / R0K: per-owner runs

@pytest.mark.parametrize("n_sh", [1, 4, 16, 32])
def test_vsurvey_owner_runs_equal_reference(n_sh):
    rng = np.random.default_rng(n_sh)
    rows = _vrows(rng, 3000)
    vbuf = bytearray(rows.tobytes())
    ref = _ref_vsurvey_runs(vbuf, n_sh)
    lazy = sh.owner_runs_lazy(np.frombuffer(vbuf, dtype=np.uint8).reshape(-1, sh.VROW_SIZE), n_sh,
                              sh._vrow_sort_cols)
    assert len(lazy) == n_sh
    for o in range(n_sh):
        got = lazy[o]()
        assert isinstance(got, np.ndarray) and got.dtype == np.uint8
        assert got.tobytes() == ref[o], o


@pytest.mark.parametrize("n_sh", [1, 4, 16])
def test_r0keys_owner_runs_equal_reference(n_sh):
    rng = np.random.default_rng(100 + n_sh)
    k = _keys(rng, 2000)
    k[5:20] = k[4]                                   # duplicate keys: insertion order must survive
    trip = [(k[i].tobytes(), int(rng.integers(0, 2**32)), int(rng.integers(1, 9)), int(rng.integers(1, 17)),
             int(rng.integers(1, 17)), int(rng.integers(1, 17))) for i in range(len(k))]
    ref = _ref_r0keys_runs(trip, n_sh)
    blob = bytearray()
    for e in trip:
        blob += sh.encode_r0item(*e)
    lazy = sh.owner_runs_lazy(np.frombuffer(blob, dtype=np.uint8).reshape(-1, sh.R0ITEM_SIZE), n_sh, sh._key_cols)
    for o in range(n_sh):
        assert lazy[o]().tobytes() == ref[o], o


def test_owner_runs_empty():
    rows = np.zeros((0, sh.VROW_SIZE), np.uint8)
    lazy = sh.owner_runs_lazy(rows, 4, sh._vrow_sort_cols)
    assert [lazy[o]().tobytes() for o in range(4)] == [b""] * 4


@pytest.mark.parametrize("kind,width", [("vrows", 40), ("r0items", 25)])        # vrows 40 B: l13_memory M-4
def test_write_run_accepts_arrays_and_callables(tmp_path, kind, width):
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, (37, width), dtype=np.uint8)
    for entries in (arr, lambda: arr):
        with open(tmp_path / "x", "wb") as fh:
            sha, n, c = sh.write_run(fh, kind, entries)
        data = (tmp_path / "x").read_bytes()
        assert data == arr.tobytes() and n == len(data) and c == 37
        assert sha == hashlib.sha256(data).hexdigest()
    with open(tmp_path / "y", "wb") as fh, pytest.raises(sh.ShardRefusal):
        sh.write_run(fh, kind, rng.integers(0, 256, (3, width + 1), dtype=np.uint8))


# ------------------------------------------------------------------ B0V / BV: the loads

def test_load_vrows_equals_reference(tmp_path):
    rng = np.random.default_rng(11)
    inputs = []
    for j in range(5):
        r = _sorted_unique_rows(_vrows(rng, 400 + 37 * j), sh._vrow_sort_cols)
        inputs.append({**_write(tmp_path, f"to{j}.vrows", r.tobytes()), "count": len(r)})
    inputs.append({**_write(tmp_path, "empty.vrows", b""), "count": 0})
    ref = _ref_load(inputs, sh.VROW_SIZE, lambda raw, c: sh.vrows_check(raw, 4, c), sh._vrow_sort_cols, "dup")
    got = sh.load_vrows(inputs, 4, "AV")
    assert got[1] == ref[1] and got[0].dtype == np.uint8 and np.array_equal(got[0], ref[0])


def test_load_vrows_refuses_a_duplicate_across_files(tmp_path):
    rng = np.random.default_rng(12)
    r = _sorted_unique_rows(_vrows(rng, 300), sh._vrow_sort_cols)
    a = {**_write(tmp_path, "a.vrows", r.tobytes()), "count": len(r)}
    b = {**_write(tmp_path, "b.vrows", r[:5].tobytes()), "count": 5}
    with pytest.raises(sh.ShardRefusal):
        sh.load_vrows([a, b], 4, "AV")


def test_load_r0items_equals_reference(tmp_path):
    rng = np.random.default_rng(13)
    inputs = []
    pool = np.unique(np.ascontiguousarray(_keys(rng, 1400)).view("V16").ravel()).view(np.uint8).reshape(-1, 16)
    pool = pool[rng.permutation(len(pool))]               # one key pool, split across the files: unique overall
    cuts = np.linspace(0, len(pool), 5).astype(int)
    for j in range(4):
        k = pool[cuts[j]:cuts[j + 1]]
        rows = np.zeros((len(k), sh.R0ITEM_SIZE), np.uint8)
        rows[:, :16] = k
        rows[:, 16:20] = rng.integers(0, 2**32, len(k), dtype=np.uint64).astype("<u4").view(np.uint8).reshape(-1, 4)
        rows[:, 20:22] = rng.integers(1, 9, len(k)).astype("<u2").view(np.uint8).reshape(-1, 2)
        rows[:, 22:25] = rng.integers(1, 17, (len(k), 3), dtype=np.uint8)
        rows = _sorted_unique_rows(rows, sh._key_cols)
        inputs.append({**_write(tmp_path, f"to{j}.r0items", rows.tobytes()), "count": len(rows)})
    ref = _ref_load(inputs, sh.R0ITEM_SIZE, lambda raw, c: sh.r0items_check(raw, c), sh._key_cols, "dup")
    got = sh.load_r0items(inputs, "R0K")
    assert got[1] == ref[1] and np.array_equal(got[0], ref[0])


# ------------------------------------------------------------------ B0V: the event merge

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_r0_events_equal_reference(seed):
    rng = np.random.default_rng(seed)
    V = _sorted_unique_rows(_vrows(rng, 1500), sh._vrow_sort_cols)
    vk = np.unique(np.ascontiguousarray(V[:, :16]).view("V16").ravel()).view(np.uint8).reshape(-1, 16)
    # items: some keys shared with V (several V rows per key), some not, all-zero key included
    ik = np.concatenate([vk[rng.choice(len(vk), len(vk) // 2, replace=False)], _keys(rng, 700)])
    ik = np.unique(ik.view("V16").ravel()).view(np.uint8).reshape(-1, 16)
    I = np.zeros((len(ik), sh.R0ITEM_SIZE), np.uint8)
    I[:, :16] = ik
    I = _sorted_unique_rows(I, sh._key_cols)
    rnum = rng.integers(-9, 10, len(I)).astype(np.int64)
    rden = rng.integers(1, 9, len(I)).astype(np.int64)
    ref = _ref_events(V, I, rnum, rden)
    got = sh.r0_events(V, I, rnum, rden)
    assert len(got) == 5
    for a, b in zip(got, ref):
        assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def test_r0_events_empty_sides():
    rng = np.random.default_rng(5)
    V = _sorted_unique_rows(_vrows(rng, 50), sh._vrow_sort_cols)
    I0 = np.zeros((0, sh.R0ITEM_SIZE), np.uint8)
    V0 = np.zeros((0, sh.VROW_SIZE), np.uint8)
    e = np.zeros(0, np.int64)
    for v, i in ((V, I0), (V0, I0)):
        ref = _ref_events(v, i, e, e)
        got = sh.r0_events(v, i, e, e)
        for a, b in zip(got, ref):
            assert a.dtype == b.dtype and np.array_equal(a, b)


# ------------------------------------------------------------------ the coordinator: dispatched

def _owner_parts(rng, n, N):
    d = np.unique(np.ascontiguousarray(_keys(rng, n, shared=True)).view("S16").ravel())
    own = np.array([sh.owner(x, N) for x in (d.view(np.uint8).reshape(-1, 16)[i].tobytes() for i in range(len(d)))])
    return [d[own == o] for o in range(N)]


@pytest.mark.parametrize("N", [1, 4, 32])
def test_merge_sorted_unique_equals_np_unique(N):
    rng = np.random.default_rng(40 + N)
    parts = _owner_parts(rng, 3000, N)
    base = np.unique(np.concatenate([parts[0][:10] if len(parts[0]) else parts[0],
                                     np.ascontiguousarray(_keys(rng, 500)).view("S16").ravel()]))
    ref = OR.sorted_unique_keys([base] + parts)
    got = OR.merge_sorted_unique(base, parts)
    assert got.dtype == ref.dtype and got.tobytes() == ref.tobytes()
    empty = np.frombuffer(b"", dtype="S16")
    assert OR.merge_sorted_unique(empty, [empty] * N).tobytes() == b""
    assert OR.merge_sorted_unique(base, [empty] * N).tobytes() == base.tobytes()


def test_merge_sorted_unique_refuses_broken_invariants():
    rng = np.random.default_rng(9)
    parts = _owner_parts(rng, 2000, 4)
    empty = np.frombuffer(b"", dtype="S16")
    bad = list(parts)
    bad[1] = bad[1][::-1].copy()                      # a part not increasing
    with pytest.raises(sh.ShardRefusal):
        OR.merge_sorted_unique(empty, bad)
    bad = [parts[1], parts[0]] + parts[2:]            # parts out of owner order
    with pytest.raises(sh.ShardRefusal):
        OR.merge_sorted_unique(empty, bad)
    bad = list(parts)
    bad[2] = np.concatenate([bad[2][:3], bad[2][2:]])  # a repeated digest inside a part
    with pytest.raises(sh.ShardRefusal):
        OR.merge_sorted_unique(empty, bad)
