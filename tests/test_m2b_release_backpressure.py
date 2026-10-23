"""l13_memory M-2b (PREREG_M2B.md E4), frozen with the pre-registration, before
the code.

(a) The loaders `load_vrows` / `load_r0items`, which now sort the union of the
inbound files from their mappings into ONE array, against `_ref_load` (VERBATIM
from tests/test_m2_copy_elimination.py, i.e. main a4aa9b4's semantics) on
sorted, interleaved and empty files and a cross-file duplicate (refused).
(c) `group_nonzero`, whose integer path now runs in blocks of groups, against a
VERBATIM copy of the M-3 code's function, at block sizes 1, 2, 7 and the
default, on both of its paths.
(b) `sharded.BoundedFeed`, the backpressure handed to `Pool.imap_unordered` in
R0K:
- the results are imap_unordered's (as a multiset), at every chunk size;
- at most `window` items are ever outstanding (pulled from the input and not
  yet consumed), while the plain form, under the same slow consumer, runs far
  past it (the test discriminates);
- an exception in the consumer ends the `with` promptly: the feeder blocked on
  a slot is released before the Pool's terminate joins it;
- a window below two chunks is refused.
"""
import hashlib
import os
import subprocess
import sys
import textwrap
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sharded as sh                                                      # noqa: E402


def _sq(x):
    return x * x


def _fast(x):
    return x


@pytest.mark.parametrize("chunksize,mult", [(1, 2), (4, 2), (16, 2), (16, 8), (7, 3)])
def test_bounded_feed_gives_imap_unordereds_results(chunksize, mult):
    items = list(range(1, 2001))
    Pool = sh.fork_context().Pool
    with Pool(4) as pool, sh.BoundedFeed(mult * chunksize, chunksize) as bf:
        got = []
        for r in pool.imap_unordered(_sq, bf.feed(items), chunksize=chunksize):
            bf.done()
            got.append(r)
    assert sorted(got) == [x * x for x in items]


def _outstanding(bounded, window=32, chunksize=4, n=1500):
    pulled = [0]

    def counting(it):
        for x in it:
            pulled[0] += 1
            yield x
    worst = 0
    Pool = sh.fork_context().Pool
    with Pool(4) as pool, sh.BoundedFeed(window, chunksize) as bf:
        src = bf.feed(counting(range(n))) if bounded else counting(range(n))
        consumed = 0
        for _r in pool.imap_unordered(_fast, src, chunksize=chunksize):
            if bounded:
                bf.done()
            consumed += 1
            worst = max(worst, pulled[0] - consumed)
            time.sleep(0.0005)                       # a consumer slower than the workers
    assert consumed == n
    return worst


def test_at_most_window_items_are_outstanding_and_the_plain_form_is_not_bounded():
    assert _outstanding(True) <= 32
    assert _outstanding(False) > 4 * 32               # the positive control: the backlog it removes


def test_a_consumer_exception_does_not_hang_the_pool():
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(ROOT / 'scripts')!r})
        import sharded as sh
        def f(x):
            return x
        Pool = sh.fork_context().Pool
        try:
            with Pool(2) as pool, sh.BoundedFeed(8, 4) as bf:
                for i, r in enumerate(pool.imap_unordered(f, bf.feed(range(100000)), chunksize=4)):
                    bf.done()
                    if i == 10:
                        raise RuntimeError("boom")
        except RuntimeError:
            print("RAISED")
    """)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "RAISED" in p.stdout, p.stderr


def test_a_window_below_two_chunks_is_refused():
    with pytest.raises(ValueError):
        sh.BoundedFeed(15, 8)


# ------------------------------------------------------------------ (a) the loaders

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


def _write(tmp, name, data):
    p = tmp / name
    p.write_bytes(data)
    return {"dir": str(tmp), "name": name, "sha": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _vrow_pool(rng, n, n_src=4):
    """l13_memory M-4: valid, sorted, unique 40-byte rows (key | src | idx BE | dtspec 3 | num | den | prefix)."""
    rows = np.zeros((n, sh.VROW_SIZE), np.uint8)
    rows[:, :16] = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    rows[: n // 6, 8:16] = 0                                   # trailing zero bytes
    rows[n // 6: n // 3, :12] = rows[n // 6, :12]              # a shared prefix
    rows[:, 16] = rng.integers(0, n_src, n)
    rows[:, 17:21] = rng.integers(0, 1 << 20, n).astype(">u4").view(np.uint8).reshape(n, 4)
    rows[: n // 5, 16:21] = rows[0, 16:21]                     # ties broken by the dtspec
    u, v, w1, w2 = (rng.integers(0, 16, n) for _ in range(4))
    rows[:, 21:24] = ((u << 15) | (v << 10) | (w1 << 5) | w2).astype(">u4").view(np.uint8).reshape(n, 4)[:, 1:]
    num = rng.choice([1, -1, 2, -3, 5, 7, -9], n).astype(np.int64)
    den = rng.choice([1, 2, 4, 8], n).astype(np.int64)
    g = np.gcd(np.abs(num), den)
    rows[:, 24:28] = (num // g).astype("<i4").view(np.uint8).reshape(n, 4)
    rows[:, 28:32] = (den // g).astype("<i4").view(np.uint8).reshape(n, 4)
    rows[:, 32:40] = rng.integers(0, 256, (n, 8), dtype=np.uint8)
    c = sh._vrow_sort_cols(rows)
    rows = rows[np.lexsort(c[::-1])]
    c = sh._vrow_sort_cols(rows)
    keep = np.ones(n, bool)
    eq = np.ones(n - 1, bool)
    for x in c:
        eq &= x[1:] == x[:-1]
    keep[1:] = ~eq
    return np.ascontiguousarray(rows[keep])


@pytest.mark.parametrize("seed,k", [(1, 1), (2, 3), (3, 16), (4, 5)])
def test_load_vrows_equals_the_reference_on_interleaved_files(tmp_path, seed, k):
    rng = np.random.default_rng(seed)
    pool = _vrow_pool(rng, 600 * k)
    owner_of_row = rng.integers(0, k, len(pool))               # each file a sorted subsequence: interleaved
    inputs = []
    for j in range(k):
        r = np.ascontiguousarray(pool[owner_of_row == j])
        inputs.append({**_write(tmp_path, f"to{j}.vrows", r.tobytes()), "count": len(r)})
    inputs.insert(k // 2, {**_write(tmp_path, "empty.vrows", b""), "count": 0})
    ref = _ref_load(inputs, sh.VROW_SIZE, lambda raw, c: sh.vrows_check(raw, 4, c), sh._vrow_sort_cols, "dup")
    got = sh.load_vrows(inputs, 4, "AV")
    assert got[1] == ref[1] and got[0].dtype == np.uint8 and got[0].flags["C_CONTIGUOUS"]
    assert np.array_equal(got[0], ref[0])


def test_load_vrows_refuses_a_row_in_two_files_as_before(tmp_path):
    rng = np.random.default_rng(7)
    pool = _vrow_pool(rng, 500)
    a = {**_write(tmp_path, "a.vrows", pool[::2].tobytes()), "count": len(pool[::2])}
    b = {**_write(tmp_path, "b.vrows", np.ascontiguousarray(pool[1::2][:9]).tobytes()), "count": 9}
    dup = np.ascontiguousarray(pool[::2][3:4])
    c = {**_write(tmp_path, "c.vrows", dup.tobytes()), "count": 1}
    with pytest.raises(sh.ShardRefusal) as e:
        sh.load_vrows([a, b, c], 4, "AV")
    assert "duplicate vrow" in str(e.value)


def test_load_vrows_refuses_a_file_that_is_not_its_declaration(tmp_path):
    rng = np.random.default_rng(8)
    pool = _vrow_pool(rng, 200)
    a = {**_write(tmp_path, "a.vrows", pool.tobytes()), "count": len(pool)}
    raw = bytearray(pool.tobytes())
    raw[100] ^= 1
    (tmp_path / "a.vrows").write_bytes(bytes(raw))
    with pytest.raises(sh.ShardRefusal):
        sh.load_vrows([a], 4, "AV")


@pytest.mark.parametrize("k", [1, 4, 9])
def test_load_r0items_equals_the_reference(tmp_path, k):
    rng = np.random.default_rng(20 + k)
    keys = np.unique(np.ascontiguousarray(rng.integers(0, 256, (900 * k, 16), dtype=np.uint8)).view("V16").ravel())
    keys = keys.view(np.uint8).reshape(-1, 16)
    which = rng.integers(0, k, len(keys))
    inputs = []
    for j in range(k):
        kk = keys[which == j]
        rows = np.zeros((len(kk), sh.R0ITEM_SIZE), np.uint8)
        rows[:, :16] = kk
        rows[:, 16:20] = rng.integers(0, 2**32, len(kk), dtype=np.uint64).astype("<u4").view(np.uint8).reshape(-1, 4)
        rows[:, 20:22] = rng.integers(1, 9, len(kk)).astype("<u2").view(np.uint8).reshape(-1, 2)
        rows[:, 22:25] = rng.integers(1, 17, (len(kk), 3), dtype=np.uint8)
        rows = rows[np.lexsort(sh._key_cols(rows)[::-1])]
        inputs.append({**_write(tmp_path, f"to{j}.r0items", rows.tobytes()), "count": len(rows)})
    ref = _ref_load(inputs, sh.R0ITEM_SIZE, lambda raw, c: sh.r0items_check(raw, c), sh._key_cols, "dup")
    got = sh.load_r0items(inputs, "R0K")
    assert got[1] == ref[1] and np.array_equal(got[0], ref[0])


def test_load_r0items_refuses_a_key_in_two_files(tmp_path):
    rows = np.zeros((3, sh.R0ITEM_SIZE), np.uint8)
    rows[:, 0] = [1, 2, 3]
    rows[:, 20] = 1
    a = {**_write(tmp_path, "a.r0items", rows.tobytes()), "count": 3}
    b = {**_write(tmp_path, "b.r0items", rows[1:2].tobytes()), "count": 1}
    with pytest.raises(sh.ShardRefusal) as e:
        sh.load_r0items([a, b], "R0K")
    assert "enumerated twice" in str(e.value)


def test_the_loaders_on_no_rows(tmp_path):
    e = {**_write(tmp_path, "e.vrows", b""), "count": 0}
    v, n = sh.load_vrows([e, e], 4, "AV")
    assert n == 0 and v.shape == (0, sh.VROW_SIZE)
    r, n = sh.load_r0items([], "R0K")
    assert n == 0 and r.shape == (0, sh.R0ITEM_SIZE)


# ------------------------------------------------------------------ (c) group_nonzero in blocks

# VERBATIM: sharded.group_nonzero at the M-3 commit ee17c64 (= M-2 a64f985)
def _ref_group_nonzero(starts, num, den):
    """B-9 plan WP-2: the EXACT per-group sums of the rationals num/den (den >
    0) over rows grouped by `starts` (group g = rows starts[g] ..
    starts[g + 1] - 1). -> bool array, True where a group's sum is NONZERO.
    Integer arithmetic on the least common denominator D of the denominators
    present -- exact rational arithmetic, no float and no modulus -- when every
    scaled term and every group sum provably fits int64 (max|num| x max(D/den)
    x the largest group < 2**62); otherwise the same test in Fraction, group
    by group. tests/test_b9_presat_owner.py checks the two paths against
    Fraction on random data."""
    import numpy as np
    from fractions import Fraction
    from math import lcm
    n = len(num)
    if n == 0:
        return np.zeros(0, bool)
    ud = np.unique(den)
    D = 1
    for d_ in ud.tolist():
        D = lcm(D, int(d_))
        if D >= 1 << 62:
            break
    sizes = np.diff(np.append(starts, n))
    # the magnitude in PYTHON integers (round 13, finding 1): np.abs(-2**63) is
    # -2**63, which passed the bound and let the int64 sum wrap; now an int64-min
    # numerator exceeds the bound and takes the Fraction path
    maxnum = max(int(num.max()), -int(num.min()))
    if D < (1 << 62) and maxnum * (D // int(ud[0])) * int(sizes.max()) < (1 << 62):
        mult = np.array([D // int(d_) for d_ in ud.tolist()], dtype=np.int64)
        return np.add.reduceat(num * mult[np.searchsorted(ud, den)], starts) != 0
    out = np.zeros(len(starts), bool)
    bounds = np.append(starts, n).tolist()
    nl, dl = num.tolist(), den.tolist()
    for g in range(len(starts)):
        t = Fraction(0)
        for i in range(bounds[g], bounds[g + 1]):
            t += Fraction(nl[i], dl[i])
        out[g] = t != 0
    return out


def _groups(rng, n, max_size):
    sizes = rng.integers(1, max_size + 1, n)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    return starts, int(sizes.sum())


@pytest.mark.parametrize("block", [1, 2, 7, 1 << 20])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_group_nonzero_in_blocks_equals_the_reference(seed, block):
    rng = np.random.default_rng(seed)
    starts, n = _groups(rng, 3000, 6)
    num = rng.choice([1, -1, 2, -2, 3, -3, 5], n).astype(np.int64)
    den = rng.choice([1, 2, 3, 4, 6, 8], n).astype(np.int64)
    # balanced groups too: x and -x in one group
    num[1::2][: n // 4] = -num[0::2][: n // 4]
    den[1::2][: n // 4] = den[0::2][: n // 4]
    ref = _ref_group_nonzero(starts, num, den)
    got = sh.group_nonzero(starts, num, den, _block=block)
    assert ref.dtype == got.dtype == bool and np.array_equal(ref, got)
    assert ref.any() and (~ref).any()                          # both outcomes occur


@pytest.mark.parametrize("block", [1, 3, 1 << 20])
def test_group_nonzero_fraction_path_unchanged(block):
    rng = np.random.default_rng(9)
    starts, n = _groups(rng, 400, 4)
    num = rng.choice([1, -1, 3], n).astype(np.int64)
    num[5] = -(1 << 62)                                        # forces the Fraction path
    den = rng.choice([1, 2, 5, 7], n).astype(np.int64)
    assert np.array_equal(_ref_group_nonzero(starts, num, den), sh.group_nonzero(starts, num, den, _block=block))


def test_group_nonzero_empty():
    z = np.zeros(0, np.int64)
    assert sh.group_nonzero(z, z, z, _block=3).shape == (0,)
