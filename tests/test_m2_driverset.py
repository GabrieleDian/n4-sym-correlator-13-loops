"""l13_memory M-2 (a): `owner_pipeline.DriverSet` against the code it replaces.

An ADDITION to the pre-registered tests (written after the M-2 pre-registration
`da85de4`, disclosed in notes.md): the fast suite does not otherwise exercise the
sampled path. Compared with
- `OwnerRun._sample` (unchanged, still in the module) for `--sweep-sample`;
- a verbatim copy of the removed `drivers_from` exclusion loop;
- the audit's drop-first test hook as it was (`raw[end_of_first:]`);
on owner-partitioned runs whose digests include trailing zero bytes.
"""
import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sharded as sh                                                      # noqa: E402
import owner_resident as OR                                               # noqa: E402
import owner_pipeline as op                                               # noqa: E402


def _digests(n):
    ds = {hashlib.blake2b(f"s{i}".encode(), digest_size=16).digest() for i in range(n)}
    ds |= {d[:10] + bytes(6) for d in list(ds)[:50]}          # trailing zero bytes
    ds |= {bytes(16), bytes(15) + b"\x01"}
    return sorted(ds)


def _runs(n_owners, ds):
    runs = []
    for o in range(n_owners):
        mine = [d for d in ds if sh.owner(d, n_owners) == o]
        runs.append((b"".join(sh.encode_driver(d, b"spec" + d[:2] * (1 + d[3] % 3)) for d in mine), len(mine)))
    return runs


def _ref_exclude(raw, exclude):
    """The removed `drivers_from` loop (main a4aa9b4), for one owner."""
    keep, n = bytearray(), 0
    ex_raw = exclude.tobytes()
    for dg, spec in sh.iter_run(raw, "drivers", what="nz.run"):
        if not OR.contains_sorted(exclude, ex_raw, dg):
            keep += sh.encode_driver(dg, spec)
            n += 1
    return bytes(keep), n


@pytest.mark.parametrize("n_owners", [1, 3, 4, 7])
@pytest.mark.parametrize("k", [1, 2, 3, 7, 1000])
def test_driverset_sample_equals__sample(n_owners, k):
    ds = _digests(2500)
    runs = _runs(n_owners, ds)
    ref, total = op.OwnerRun._sample(types.SimpleNamespace(N=n_owners), dict(enumerate(runs)), k)
    got = op.DriverSet._from_runs(runs).sample(k)
    assert got.total == total
    for o in range(n_owners):
        assert got.bytes_of(o) == ref[o][0] and got.counts[o] == ref[o][1]


@pytest.mark.parametrize("n_owners", [1, 4, 7])
def test_driverset_exclusion_equals_drivers_from(n_owners):
    ds = _digests(2000)
    runs = _runs(n_owners, ds)
    ex = np.unique(np.frombuffer(b"".join(ds[::3] + ds[-5:]), dtype="S16"))
    got = op.DriverSet._from_runs(runs, exclude=ex)
    for o in range(n_owners):
        rb, rn = _ref_exclude(runs[o][0], ex)
        assert got.bytes_of(o) == rb and got.counts[o] == rn
        # the digests kept, as raw bytes in run order
        kept = [dg for dg, _sp in sh.iter_run(rb, "drivers")]
        assert got.digs[o].tobytes() == b"".join(kept)
    none = op.DriverSet._from_runs(runs, exclude=np.frombuffer(b"", dtype="S16"))
    assert [none.bytes_of(o) for o in range(n_owners)] == [r for r, _n in runs]


def test_driverset_drop_first_equals_the_old_hook():
    ds = _digests(800)
    runs = _runs(4, ds)
    got = op.DriverSet._from_runs(runs)
    got.drop_first()
    for o in range(4):
        raw, c = runs[o]
        if c:
            _d, _sp, end = sh.decode_driver(raw, 0)
            assert got.bytes_of(o) == raw[end:] and got.counts[o] == c - 1
        else:
            assert got.bytes_of(o) == b""


def test_driverset_digests_feed_the_merge():
    ds = _digests(3000)
    runs = _runs(5, ds)
    got = op.DriverSet._from_runs(runs)
    base = np.unique(np.frombuffer(b"".join(ds[::7]), dtype="S16"))
    merged = OR.merge_sorted_unique(base, got.digs)
    ref = OR.sorted_unique_keys([base] + [np.frombuffer(b"".join(dg for dg, _sp in sh.iter_run(r, "drivers")),
                                                        dtype="S16") for r, _n in runs])
    assert merged.tobytes() == ref.tobytes()
