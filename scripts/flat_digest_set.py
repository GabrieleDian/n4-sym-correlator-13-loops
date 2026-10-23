#!/usr/bin/env python
"""A membership set over 16-byte digests that a `fork` can actually share.

WHY THIS EXISTS. `P(L)` publishes `_G["known"]` -- every graph digest
discovered so far, 9,776,860 of them at L = 11 -- before each `Pool`, so the
38 workers inherit it and can skip re-materializing members they already know.
They inherit it by copy-on-write, which should cost nothing. It costs
~19-23 GiB.

The reason is CPython, not the pipeline: `set_lookkey` does
Py_INCREF(startkey) / Py_DECREF around the rich compare, and the
pointer-identity fast path that would skip it is `str`-only. The refcount
lives in the object header, in the same page as the digest -- so a HIT WRITES
TO THE PAGE, and the page un-shares. Measured in
`scripts/probe_cow_setprobe.py`: over 3 M stored digests, 1.5 M hits cost a
forked child +183.9 MiB of Private_Dirty against its control, and misses cost
exactly nothing (21.9 MiB both). Third instance of the same mechanism in this
programme, after `pack_spec`'s L = 11 explosion and M12-4a's census dying at
391 GiB.

THE FIX IS TO HOLD NO PYTHON OBJECT PER ENTRY. One flat buffer, one object
header, nothing per-digest for a probe to incref. Open addressing rather than
a sorted array so that membership stays O(1) and the call sites keep their
`d not in known` shape -- a sorted array would also work for membership but
needs the whole table rebuilt (and re-sorted) every time it grows.

WHY NOT numpy. Measured in `scripts/probe_known_repr.py`, whose output is
kept in `loop12_campaign/evidence/probe_known_repr.txt`; the figures below
are that run's, at 3 M stored digests:
  - a sorted structured array costs 3.82 s to sort, and `known` is refreshed
    17 times at L = 11;
  - batch `searchsorted` over a fibre costs 2.76 us/member at batch 1024 and
    6.71 at batch 4 -- and batch 4 is the size that matters, since the
    spill-record arithmetic puts a fibre at ~2 members. That is 5-10x the
    flat table, and it forces every call site to collect its members first;
  - `dtype='S16'` is a correctness trap: numpy strips trailing NULs, so a
    digest ending in 0x00 compares equal to a shorter one. The probe
    demonstrates this rather than citing it;
  - a NON-NATIVE dtype ('>u8') is 8x slower again at 300 k stored, and the
    factor grows with the array (~30x at 3 M): byte-swapping per compare.
    Membership needs a CONSISTENT order, not a bytewise one, so this is
    free to avoid -- but only if you know to avoid it.

COST against the `frozenset` it replaces, from the committed probe run at
3 M digests (the docstring first quoted a 2 M run; these supersede it):
    probe, batch 4     0.625 us   vs   0.136   <- the size a fibre has
    probe, batch 1024  0.584 us   vs   0.146
    insert             2.42 us    (one per graph over the RUN, not one per
                                   graph per Pool -- see `update`. Rises
                                   with n: 1.65 us at 200 k, because a
                                   rehash copies more.)
    held               128 MiB    vs   204 MiB of objects + table
    Private_Dirty in
      a forked child   +0.6 MiB   vs   +184.5   <- the whole point
L = 11 probes `known` once per emitted member, and a spill record is
6 + 24n + |rhs| bytes, so 2,022,378,429 bytes over 32,299,861 records puts
n at ~2.1 members per fibre -- ~70 M probes, not the 10^9 an earlier draft of
this docstring assumed. At the measured 0.625 us that is ~44 CPU-seconds,
**~1.2 s of wall spread over 38 workers**. (1.87 / 2.05 / 2.23 members per fibre at
L = 9 / 10 / 11 from the same arithmetic, so the ratio is stable and slowly
rising.)

What it buys: ~19-23 GiB at L = 11, and at L = 12 the same term scaled by the
graph count. The measurement to scale is the probe's own 183.9 MiB over 3 M
stored digests = **61 B dirtied per stored digest** at a 50 % hit rate, so
150-200 M digests give 8.6-12.2 GiB per worker and **~330-470 GiB across 38**.
That is a PROJECTION twice over -- the graph count is extrapolated from three
points, and the dirty-per-digest figure depends on what fraction of the set a
worker actually hits. P-10 established the wall is not the binding constraint;
this is.

The hash is `int.from_bytes(digest, "little") & mask` -- NOT Python's `hash`,
which is 25 % faster but seeded per process. `hash` would be safe under
`fork` (the seed is inherited) and this repo mandates PYTHONHASHSEED=0
anyway, but a table built under one seed and probed under another gives
silent WRONG ANSWERS rather than an error, and that landmine is not worth
25 % of a term that is already negligible. blake2b output is uniform, so the
low bits are as good a hash as any.

EXACTNESS. Membership is the only operation, so nothing here can move a
coefficient: this is gated by the four shas being identical with the flag on
and off, and by `test_flat_digest_set.py` comparing against a `set` on
random and adversarial inputs.
"""
import sys

EMPTY = b"\0" * 16
_LOAD = 0.5          # grow at 50 % -- 1.5 probes average for a hit


class FlatDigestSet:
    """Monotone membership over 16-byte digests, held in one bytearray.

    Monotone is not a limitation here, it is the invariant `P(L)` already
    has: `known` is `set(graphs) - d0_unverified`, `graphs` only grows and
    `d0_unverified` is only ever `discard`ed from, so a digest that becomes
    known stays known. `add` is therefore the only mutator, and the table
    is updated with the increment between Pools rather than rebuilt from
    scratch -- which is what makes the INSERT cost amortize to one per
    graph over the whole run instead of one per graph per Pool (17 of them
    at L = 11). The caller still has to find the increment, and doing that
    by walking the prefix of an insertion-ordered dict stays O(len) per
    refresh (review, round 6); only the copying and the rebuilding go away.
    """

    __slots__ = ("_buf", "_mask", "_n", "_cap")

    def __init__(self, capacity=1024):
        cap = 1
        while cap < capacity:
            cap *= 2
        self._buf = bytearray(16 * cap)
        self._mask = cap - 1
        self._cap = cap
        self._n = 0

    def __len__(self):
        return self._n

    def __contains__(self, k):
        # EMPTY is tested BEFORE the key, and the order is load-bearing:
        # the other way round, probing for the all-zero digest itself
        # lands on an empty slot, finds `cur == k`, and answers True for
        # something that was never inserted. `add`/`update` refuse to
        # store EMPTY, so a stored slot never equals it and this order
        # costs a hit nothing that the miss path did not already pay.
        buf, mask = self._buf, self._mask
        i = int.from_bytes(k, "little") & mask
        while True:
            off = 16 * i
            cur = buf[off:off + 16]
            if cur == EMPTY:
                return False
            if cur == k:
                return True
            i = (i + 1) & mask

    def add(self, k):
        """Insert one digest. Idempotent, like `set.add`."""
        if len(k) != 16:
            raise ValueError(f"digest must be 16 bytes, got {len(k)}")
        if k == EMPTY:
            # The all-zero digest is the empty-slot marker. blake2b-128 hits
            # it with probability 2^-128, so this is an assertion about the
            # world, not a case to handle -- but it must be LOUD, because
            # silently storing it would make every later miss look like a
            # hit.
            raise ValueError("all-zero digest collides with the EMPTY marker")
        if (self._n + 1) > self._cap * _LOAD:
            self._grow()
        buf, mask = self._buf, self._mask
        i = int.from_bytes(k, "little") & mask
        while True:
            off = 16 * i
            cur = buf[off:off + 16]
            if cur == EMPTY:
                buf[off:off + 16] = k
                self._n += 1
                return
            if cur == k:
                return
            i = (i + 1) & mask

    def update(self, keys):
        """Insert a batch. Same result as `add` in a loop, ~2x faster: the
        table is grown once for the whole batch and the attribute lookups
        are hoisted out of the loop. This is the bulk path -- `P(L)` feeds
        it the graphs discovered since the previous Pool."""
        keys = keys if hasattr(keys, "__len__") else list(keys)
        need = self._n + len(keys)
        while need > self._cap * _LOAD:
            self._grow()
        buf, mask, n = self._buf, self._mask, self._n
        for k in keys:
            if len(k) != 16:
                raise ValueError(f"digest must be 16 bytes, got {len(k)}")
            i = int.from_bytes(k, "little") & mask
            while True:
                off = 16 * i
                cur = buf[off:off + 16]
                if cur == EMPTY:
                    if k == EMPTY:
                        raise ValueError(
                            "all-zero digest collides with the EMPTY marker")
                    buf[off:off + 16] = k
                    n += 1
                    break
                if cur == k:
                    break
                i = (i + 1) & mask
        self._n = n

    def _grow(self):
        old, oldcap = self._buf, self._cap
        cap = oldcap * 2
        buf = bytearray(16 * cap)
        mask = cap - 1
        for j in range(oldcap):
            off = 16 * j
            k = old[off:off + 16]
            if k == EMPTY:
                continue
            i = int.from_bytes(k, "little") & mask
            while True:
                o2 = 16 * i
                if buf[o2:o2 + 16] == EMPTY:
                    buf[o2:o2 + 16] = k
                    break
                i = (i + 1) & mask
        # Both tables are live for the whole reinsertion loop above, so
        # the rehash high-water is old + new = 1.5x the NEW table -- 3.6
        # GiB while growing into a 2.4 GiB table at a projected L = 12.
        # `del` here does not change that (it only drops the last
        # reference a few statements before the frame ends anyway); the
        # bound is structural to rehashing, and it is still well under
        # the ~18 GiB the equivalent frozenset would hold.
        self._buf, self._mask, self._cap = buf, mask, cap
        del old

    def nbytes(self):
        return len(self._buf)

    # ---- W-2 (I-5, scientific_log/sweep_closure/POST_CAMPAIGN_PLAN.md):
    # the table doubles as P(L)'s OPENED-KEY SET, replacing the `fibres`
    # dict, so it needs two more operations -- neither touches membership.

    def _sorted_array(self):
        """The stored digests as one sorted numpy `S16` array.

        numpy's fixed-width `S16` sort strips trailing NULs for
        COMPARISON, which is exactly why the module docstring rejects it
        for MEMBERSHIP; for ORDER it is harmless: NUL is the smallest
        byte, so padding never changes the relative order of two distinct
        16-byte strings, and two distinct 16-byte digests never compare
        equal after stripping (they differ at some index, and the one
        holding the non-NUL byte there keeps it). Verified byte-identical
        against `b"".join(sorted(keys))` on 2 M random digests plus
        NUL-bearing adversarial ones (notes 2026-09-02); the `EMPTY`
        marker strips to b"" and is filtered out. 0.3 s at 2 M keys.

        M-3 (2026-09-04): `np.frombuffer` takes the live bytearray
        directly. The previous `bytes(self._buf)` was a full copy of the
        table -- 17.2 GB at L = 12 -- for no gain: the mask-select below
        copies anyway, so nothing downstream aliases the buffer, and the
        sort is in place on that copy rather than into a third array.
        Peak here is now the mask (1 B/slot) plus one keys-sized array,
        against three keys-sized arrays plus the table before.
        """
        import numpy as np
        arr = np.frombuffer(self._buf, dtype="S16")
        arr = arr[arr != b""]           # a copy, by construction
        assert len(arr) == self._n, (len(arr), self._n)
        arr.sort(kind="stable")
        return arr

    def sorted_keys_bytes(self):
        """Every stored digest, sorted bytewise, as one bytes blob
        (16 B per key) -- the byte stream `fibres_sha` / `system_sha` hash."""
        return self._sorted_array().tobytes()

    def sorted_keys_chunks(self, size=1 << 28):
        """`(table_nbytes, n, chunk iterator)` over `sorted_keys_bytes()`
        -- the CHECKPOINT export since M-3 (v8).

        What this replaces and why (`sweep_closure/notes.md` M-3,
        2026-09-04): the raw table was 60.4 % of an L = 12 checkpoint and
        **43.8 % of every file was empty hash slots** at 27.6 % load, so
        writing the keys instead of the table is worth 12.4 GB per save
        at L = 12 and more at L = 13, where `loop13_programme/
        IMPROVEMENTS.md` item B prices the current policy in hundreds of
        TB. `table_nbytes` is carried so `empty_table` can restore the
        SAME capacity -- the rebuild is then insertion-order-independent
        in exactly the way the table already is, and the next `_grow`
        lands where it would have landed without the resume.

        `size` is a byte count and is rounded down to a whole number of
        digests; chunks are materialized one at a time.
        """
        per = max(1, size // 16)
        arr = self._sorted_array()

        def _gen():
            for i in range(0, len(arr), per):
                yield arr[i:i + per].tobytes()
        return len(self._buf), self._n, _gen()

    @classmethod
    def empty_table(cls, nbytes):
        """An empty table of a GIVEN capacity, for the resume path: pair
        with `insert_blob` fed the checkpointed key chunks. Allocated
        once and never held twice."""
        cap = nbytes // 16
        # An ACCEPTANCE test of a checkpoint-supplied value, so it must
        # not be an `assert` (stripped by `python -O`, which then built a
        # table whose mask did not match its capacity -- review round 22's
        # probe: `empty_table(48)` gave cap 3, mask 2).
        if not (cap and (cap & (cap - 1)) == 0 and nbytes == cap * 16):
            raise ValueError(f"table size {nbytes} B is not a power-of-two "
                             f"number of 16-byte slots")
        fs = cls.__new__(cls)
        fs._buf = bytearray(nbytes)
        fs._cap = cap
        fs._mask = cap - 1
        fs._n = 0
        return fs

    def insert_blob(self, blob):
        """Insert every 16-byte digest in `blob`; returns how many were
        NEW. Never grows -- the caller sized the table with
        `empty_table`, and a checkpoint's key count is by construction
        within its own load factor. Same probe sequence as `add`, so the
        rebuilt table is byte-identical to a table built by `add` in the
        same key order (and membership-identical in any order)."""
        if len(blob) % 16:
            raise ValueError(f"key blob is not a multiple of 16 B: {len(blob)}")
        blob = blob if isinstance(blob, bytes) else bytes(blob)
        # TERMINATION guard, and it has to be this weak one rather than
        # the load factor: `insert_blob` is idempotent, so a legitimately
        # replayed chunk has n + len(blob)/16 well above `_n` after the
        # call. What must never happen is a probe walking a table with no
        # empty slot left, which is an infinite loop, not an exception.
        if self._n + len(blob) // 16 >= self._cap:
            raise ValueError(f"insert_blob could fill the table: "
                             f"{self._n} + {len(blob) // 16} keys into "
                             f"{self._cap} slots")
        buf, mask = self._buf, self._mask
        n = self._n
        fresh = 0
        for off0 in range(0, len(blob), 16):
            k = blob[off0:off0 + 16]
            if k == EMPTY:
                raise ValueError(
                    "all-zero digest collides with the EMPTY marker")
            i = int.from_bytes(k, "little") & mask
            while True:
                off = 16 * i
                cur = buf[off:off + 16]
                if cur == EMPTY:
                    buf[off:off + 16] = k
                    n += 1
                    fresh += 1
                    break
                if cur == k:
                    break
                i = (i + 1) & mask
        if n > self._cap * _LOAD:
            raise ValueError(f"insert_blob overfilled the table: {n} keys "
                             f"in {self._cap} slots (load {_LOAD})")
        self._n = n
        return fresh

    def __iter__(self):
        """Digests in table order (arbitrary). Used only by tests."""
        buf = self._buf
        for j in range(self._cap):
            off = 16 * j
            k = buf[off:off + 16]
            if k != EMPTY:
                yield bytes(k)


def _selftest():
    import hashlib
    import random
    import time

    n = 200_000
    ks = [hashlib.blake2b(str(i).encode(), digest_size=16).digest()
          for i in range(n)]
    ref = set(ks)
    fs = FlatDigestSet()
    for k in ks:
        fs.add(k)
    assert len(fs) == n, (len(fs), n)
    assert set(fs) == ref, "iteration lost or invented entries"
    miss = [hashlib.blake2b(f"m{i}".encode(), digest_size=16).digest()
            for i in range(n)]
    for k in ks:
        assert k in fs
    for k in miss:
        assert (k in fs) == (k in ref) is False
    # adversarial: digests that AGREE in their low bits, so every one of them
    # hashes to the same slot and the whole probe chain is exercised
    stride = fs._cap
    clash = [(i * stride).to_bytes(16, "little") for i in range(1, 4000)]
    for k in clash:
        fs.add(k)
    for k in clash:
        assert k in fs, "lost an entry in a full collision chain"
    assert len(fs) == n + len(clash)
    # idempotence
    before = len(fs)
    for k in ks[:1000]:
        fs.add(k)
    assert len(fs) == before
    # the EMPTY marker must be refused, not stored
    try:
        fs.add(EMPTY)
    except ValueError:
        pass
    else:                                    # pragma: no cover
        raise AssertionError("all-zero digest was accepted")
    rng = random.Random(7)
    for _ in range(20_000):
        k = rng.getrandbits(128).to_bytes(16, "little")
        assert (k in fs) == (k in ref or k in set(clash)), k.hex()

    # `update` must be indistinguishable from `add` in a loop, including
    # when the batch straddles a growth and when it repeats entries
    fu = FlatDigestSet()
    for lo in range(0, n, 7919):
        fu.update(ks[lo:lo + 7919] + ks[max(0, lo - 100):lo])
    assert len(fu) == n and set(fu) == ref, "update disagrees with add"
    for k in miss:
        assert k not in fu

    t = time.time()
    fs2 = FlatDigestSet()
    for k in ks:
        fs2.add(k)
    ins = (time.time() - t) / n * 1e6
    t = time.time()
    fs3 = FlatDigestSet()
    for lo in range(0, n, 100_000):
        fs3.update(ks[lo:lo + 100_000])
    upd = (time.time() - t) / n * 1e6
    assert set(fs3) == ref
    t = time.time()
    for k in ks:
        k in fs2
    hit = (time.time() - t) / n * 1e6
    t = time.time()
    for k in miss:
        k in fs2
    mis = (time.time() - t) / n * 1e6
    print(f"OK  {n:,} digests   add {ins:.2f} us   update {upd:.2f} us   "
          f"hit {hit:.3f} us   miss {mis:.3f} us   "
          f"table {fs2.nbytes()/2**20:.0f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(_selftest())
