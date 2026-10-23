#!/usr/bin/env python
"""T2.1 deliverable 8.1 -- the owner-resident hot path on saved state
(`scientific_log/loop12_campaign/T2_DESIGN.md` v4, section 8.1), after the
8.1 review round (2026-09-18): STREAMING task kinds over DESCRIPTOR-HELD,
sha-verified, mmapped inputs.

The OWNER TASK KINDS `R`, `C<g>`, tail, `K`, `X` as functions over files:
flat tables + `searchsorted` over the registry view (numpy views of the
28-byte rows; heap strings by (offset, length)), `encode_record` segments,
no Python dict per digest, and -- since the review round -- no Python
object per RECORD of the batch either: a task holds the batch's records
only while it examines them (the records that stay blocked, the carried
ones, the woken ones are the objects; the consumed ones are written as
they are consumed).

Every file an owner task reads is bound by (sha256, bytes) in a manifest
and is opened relative to a held directory descriptor with O_NOFOLLOW,
checked to be a regular file of the declared size, hashed THROUGH that
descriptor and then mmapped from the SAME descriptor (`sharded.open_verified`'s
form, T2_DESIGN D1 after the review round) -- file-backed pages, shared
through the page cache between the q tasks of a node, never an anonymous
copy. Every file it writes is published temp -> fsync -> rename-noreplace
(streaming, hashed as written) and named in ITS manifest, written last.

owner_state_version 4 (1 before l13_memory M-5, 2 before M-6a, 3 before M-6a.1) -- the slice of owner o at barrier b, `<run>/<b>/K/owner<o>/`:
  registry.tab   28-B rows, digest order, REGISTERED digests only:
                 <16s digest><B code><B disc><H round><I heap_off><I heap_len>
                 code: 1 = Z (registered zero, --zero-registry on)
                       2 = I (inherit; heap = the value string)
                       3 = U (unknown, unvalued)
                       4 = V (unknown, valued; heap = str(Fraction))
                 disc: 0 = r0, 1..250 = s<k>, 251 = det, 252 = post_s
  registry.heap  the value strings
  registered.keys / dropped.keys / opened.keys   16-B keys, sorted
  blocked.bin    encode_record rows, key order (the owner's active records)
  nz.run / unknown.run / new_nz.run   encode_driver entries (digest + spec), digest order
  manifest.json  every file's (sha, bytes, count) + the counters

The barrier's roles (T2_DESIGN section 3, step 2 section 3):
  in/prod<j>/to<o>.records|.inserts    the producers' routed runs (from repartition)
  R/owner<o>/    records.bin (merged, key order), g0.reg + g0.heap (the new
                 registered digests, 28-B rows), g0.dropped (16-B keys),
                 g0.drivers (encode_driver for the new registered), refs.bin
                 (the sorted, deduplicated digests the merged records name,
                 grouped by digest owner; the per-owner counts in the manifest)
  C<g>/owner<o>/ values.tab (digest ‖ H len ‖ value), proposals.bin (encode_proposal,
                 sorted by (target owner, key); per-target table in the manifest),
                 consumed.keys, next_blocked.bin, refd.keys, normalized.records (C1)
  segments/<b>/C<g>/owner<o>.stream    the consumed records (encode_record), key order
  tail/          owner<o>.stream|.keys, values.tab, parked.keys, manifest.json
  K/owner<o>/    the next slice

The two-way registration binding (step 2 section 3.2; review round CRITICAL 2):
`C1` of owner o checks that every digest of its g0 delta (registered AND
dropped) is named by a merged record of this barrier -- the union over the
fibre owners of their `refs.bin` ranges for o -- else an orphan insert:
refuse; and, while it streams its own batch, that every member of every
record is in its own `R`'s `refs.bin` (the projection is complete) and is
registered in the view (the converse). A barrier may carry inserts no
record names ONLY when the driver says so explicitly (the 8.1 replay's
emit-reconcile barrier, an artefact of replaying post-W-4 dump records;
recorded in the R manifest as `unjustified_inserts_allowed`).

Exact arithmetic (Fraction); no floats. Nothing here is production code yet.
"""
import bisect
import hashlib
import heapq
import json
import mmap
import os
import stat
import struct
import sys
import time
import types
from array import array
from collections import defaultdict, deque
from fractions import Fraction
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import sharded as _shd                                                    # noqa: E402
from sharded import (DIG, encode_record, decode_record, encode_driver,      # noqa: E402
                     encode_proposal, decode_proposal, iter_run, merge_records,
                     merge_inserts, sha256_bytes, publish_bytes,
                     ShardRefusal)

OWNER_STATE_VERSION = 4        # 2: l13_memory M-5, the slices' specs in the compact codec; 3: M-6a, the narrowed record; 4: M-6a.1, n u16
REG = struct.Struct("<16sBBHII")           # 28 B
REG_DT = np.dtype([("d", "S16"), ("code", "u1"), ("disc", "u1"), ("round", "<u2"),
                   ("off", "<u4"), ("len", "<u4")])
Z, I, U, V = 1, 2, 3, 4
DISC = {"r0": 0, "det": 251, "post_s": 252, "inj": 253,  # inj: C-1's injection barrier (a drain; R registers nothing)
        "d0": 254}   # barren_fibres B-9 stage 2: the --presat D0 registration barrier
GMAX, T_ABS, T_DIV = 6, 1000, 1000
REFS_CHUNK = 1 << 22                       # member digests per np.unique chunk in R


def disc_of(tag):
    if tag in DISC:
        return DISC[tag]
    if tag.startswith("s"):
        return int(tag[1:])
    if tag.startswith("p") and tag[1:].isdigit():
        # pipeline_completion C-2: a Phase-P sweep `p<r>` registers under `post_s`
        return DISC["post_s"]
    raise ValueError(tag)


def barrier_tag(b):
    """'round000_r0' -> ('r0', 0); 'round001_s1' -> ('s1', 0);
    'det003_det' / 'det004_elim' -> ('det', 3 / 4) (the determination round in the disc tag's round field)."""
    if b.startswith("det"):
        return "det", int(b[3:6])
    return b.split("_", 1)[1], 0


def owner_of(N):
    return lambda x: _shd.owner(x, N)


def owner_bounds(o, N):
    """The 16-byte [lo, hi) of the digests/keys owner o owns (the prefix map)."""
    lo = -(-o * 65536 // N)                 # ceil
    hi = -(-(o + 1) * 65536 // N)
    return (lo.to_bytes(2, "big") + bytes(14), hi.to_bytes(2, "big") + bytes(14) if hi < 65536 else None)


def dropped_status(st):
    return st == ("zero",) or (st[0] == "inherit" and st[1] == "0")


# ------------------------------------------------------------------ files

def read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def publish(dirpath, name, data):
    fd = os.open(dirpath, os.O_RDONLY | os.O_DIRECTORY)
    try:
        sha, n = publish_bytes(fd, name, data)
    finally:
        os.close(fd)
    return {"sha": sha, "bytes": n}


class StreamOut:
    """A published file written incrementally: temp (O_EXCL, relative to the
    held directory descriptor), hashed as written, fsync, rename-noreplace,
    fsync the directory. close() -> {"sha", "bytes"}; abort() removes the temp."""

    def __init__(self, dirpath, name):
        self.dir_fd = os.open(dirpath, os.O_RDONLY | os.O_DIRECTORY)
        self.name = name
        self.tmp = f"{name}.tmp-{os.uname().nodename}-{os.getpid()}"
        fd = os.open(self.tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=self.dir_fd)
        self.fh = os.fdopen(fd, "wb", buffering=1 << 20)
        self.w = _shd.HashingWriter(self.fh)
        self.count = 0
        self._open = True

    def write(self, data, count=1):
        self.w.write(data)
        self.count += count

    def abort(self):
        if not self._open:
            return
        self._open = False
        try:
            self.fh.close()
        finally:
            try:
                os.unlink(self.tmp, dir_fd=self.dir_fd)
            except OSError:
                pass
            os.close(self.dir_fd)

    def close(self, same_ok=False):
        """`same_ok`: the target may already exist (a segment written by a
        killed attempt of the same task); it is accepted iff its bytes hash
        to what was just written, else refused."""
        if not self._open:
            raise ShardRefusal("StreamOut closed twice")
        sha = self.w.h.hexdigest()
        try:
            self.w.flush()
            os.fsync(self.fh.fileno())
            self.fh.close()
            try:
                _shd.link_noreplace(self.tmp, self.name, self.dir_fd)
            except ShardRefusal:
                if not same_ok:
                    raise
                fd = os.open(self.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=self.dir_fd)
                try:
                    got, n = _shd.sha256_fd(fd)
                finally:
                    os.close(fd)
                if (got, n) != (sha, self.w.n):
                    raise ShardRefusal(f"{self.name} exists with different bytes ({got[:16]}/{n} vs {sha[:16]}/{self.w.n}); refuse.")
                os.unlink(self.tmp, dir_fd=self.dir_fd)
            os.fsync(self.dir_fd)
        except BaseException:
            try:
                os.unlink(self.tmp, dir_fd=self.dir_fd)
            except OSError:
                pass
            raise
        finally:
            self._open = False
            os.close(self.dir_fd)
        return {"sha": sha, "bytes": self.w.n}


def publish_same_ok(dirpath, name, data):
    """publish() for a STABLE path (a segment): an existing file with the
    same bytes is accepted, a different one refused."""
    so = StreamOut(dirpath, name)
    try:
        so.write(data)
    except BaseException:
        so.abort()
        raise
    return so.close(same_ok=True)


def pub(dirpath, name, data, count):
    return {**publish(dirpath, name, data), "count": count}


def publish_manifest(dirpath, manifest):
    publish(dirpath, "manifest.json", _shd.json_dumps_canonical(manifest).encode())


def load_manifest(dirpath):
    return json.loads(read_bytes(os.path.join(dirpath, "manifest.json")))


def bound_manifest(dirpath, manifest_sha, what=None):
    """The manifest of a directory the caller already HOLDS A BINDING for,
    read once through a descriptor: the bytes that are hashed are the bytes
    that are parsed, and the sha comes from the record that accepted the
    directory (CLOSED.json, the task payload, the genesis construction) --
    never recomputed from the pathname (barrier_floor N-1, `F4_DESIGN.md`
    section 6 item 3; review round 1's PRE-EXISTING HIGH 2). A self-consistent
    replacement of a slice between the record and this read is refused here."""
    what = what or dirpath
    dfd = _shd.open_dir(dirpath, what=f"{what}: directory")
    try:
        try:
            fd = os.open("manifest.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dfd)
        except OSError as e:
            raise ShardRefusal(f"{what}: cannot open manifest.json ({e}); refuse.")
    finally:
        os.close(dfd)
    try:
        _shd.fstat_regular(fd, f"{what}: manifest.json")
        raw = _shd.read_all(fd)
    finally:
        os.close(fd)
    got = sha256_bytes(raw)
    if got != manifest_sha:
        raise ShardRefusal(f"{what}: manifest.json hashes to {got[:16]} ({len(raw)} B), the record that accepted this "
                           f"directory binds {str(manifest_sha)[:16]}: the slice was replaced after it was bound. Refuse.")
    try:
        m = json.loads(raw)
    except ValueError as e:
        raise ShardRefusal(f"{what}: manifest.json is not JSON ({e}); refuse.")
    if not isinstance(m, dict):
        raise ShardRefusal(f"{what}: manifest.json is not a JSON object; refuse.")
    return m


def files_of(m):
    """{name: {"sha", "bytes", "count"}} from either manifest schema: the
    standalone owner schema (`files`) or the executor's attempt schema
    (`projection.roles` with `sha256`)."""
    if "files" in m:
        return m["files"]
    return {r: {"sha": v["sha256"], "bytes": v["bytes"], "count": v.get("count")}
            for r, v in m["projection"]["roles"].items()}


def counters_of(m):
    return m["counters"] if "counters" in m else m["projection"]["counters"]


def extra_of(m):
    """The owner-level fields (kind, owner, generation, segment(s),
    prev_slice, unjustified_inserts_allowed, proofs, after_generation)."""
    return m if "files" in m else m["projection"].get("owner", {})


class ConvLayout:
    """The standalone driver's layout: `<run>/<b>/<step>/owner<o>/` and
    the segments under `<run>/segments/<b>/<step>/`, the ledger-bound
    segment index at `<run>/segments/index.json`; manifests in the owner
    schema, published by the task itself."""
    executor = False

    def __init__(self, run, b, N, prev=None):
        self.run, self.b, self.N = run, b, N
        self._prev = prev or {}

    def prev(self, o):
        return self._prev[o]

    def R(self, o):
        return os.path.join(self.run, self.b, "R", f"owner{o}")

    def C(self, g, o):
        return os.path.join(self.run, self.b, f"C{g}", f"owner{o}")

    def tail(self):
        return os.path.join(self.run, self.b, "tail")

    def elim(self):
        d = os.path.join(self.run, self.b, "elim")
        return d if os.path.exists(os.path.join(d, "manifest.json")) else None

    def segdir(self, step):
        return os.path.join(self.run, "segments", self.b, step)

    def segpath(self, step, o):
        return os.path.relpath(os.path.join(self.segdir(step), f"owner{o}.stream"), self.run)

    def inputs(self, o):
        """The producers' routed runs for owner o: [(dir, manifest, records_role|None, inserts_role|None)]."""
        indir = os.path.join(self.run, self.b, "in")
        out = []
        for pj in sorted(p for p in os.listdir(indir) if p.startswith("prod")):
            d = os.path.join(indir, pj)
            m = self.load(d)
            f = files_of(m)
            out.append((d, m, f"to{o}.records" if f"to{o}.records" in f else None,
                        f"to{o}.inserts" if f"to{o}.inserts" in f else None))
        return out

    def segments(self, o):
        segidx = json.loads(read_bytes(os.path.join(self.run, "segments", "index.json")))
        return [e for e in segidx["segments"] if e["owner"] == o]

    def segments_identity(self):
        return sha256_bytes(read_bytes(os.path.join(self.run, "segments", "index.json")))

    def resolve(self, e):
        return os.path.join(self.run, e["path"])

    def outdir(self, kind, o=None):
        d = os.path.join(self.run, self.b, kind, f"owner{o}" if o is not None else "")
        return d.rstrip("/")

    def load(self, dirpath):
        return load_manifest(dirpath)

    def bound_sha(self, dirpath):
        """The standalone driver binds nothing -- there is no payload to carry a
        sha -- so this reads it. The executor's layout carries it instead; the
        two differ by design, and only the executor's runs a pipeline."""
        return sha256_bytes(read_bytes(os.path.join(dirpath, "manifest.json")))

    def finish(self, outdir, kind, files, counters, extra, wall_s):
        m = {"kind": kind, "barrier": self.b, "N": self.N, "files": files, "counters": counters,
             "wall_s": round(wall_s, 3), **extra}
        publish_manifest(outdir, m)
        return m


class BoundLayout:
    """The executor's layout (T2 point 3): every input directory is named
    by the task payload and BOUND by its manifest sha; the task's outputs
    go to the attempt directory; the manifest is the executor's, written
    by `sharded.owner_task` from what `finish` returns. Payload keys:
    prev [{dir, manifest_sha}] per owner; R [..]; C {g: [..]}; tail {dir,
    manifest_sha}; elim {..} | None; in [{dir, manifest_sha, records,
    inserts}] (R's producers, for this owner); segments_dir; segments
    [entries] (X); segments_identity."""
    executor = True

    def __init__(self, payload, N, outdir):
        self.p, self.N, self._out = payload, N, outdir
        self._sha = {}
        for key in ("prev", "R"):
            for e in self.p.get(key) or []:
                if e:
                    self._sha[e["dir"]] = e["manifest_sha"]
        for g, lst in (self.p.get("C") or {}).items():
            for e in lst:
                self._sha[e["dir"]] = e["manifest_sha"]
        for key in ("tail", "elim"):
            e = self.p.get(key)
            if e:
                self._sha[e["dir"]] = e["manifest_sha"]
        for e in self.p.get("in") or []:
            self._sha[e["dir"]] = e["manifest_sha"]
        self.result = None

    def prev(self, o):
        return self.p["prev"][o]["dir"]

    def R(self, o):
        return self.p["R"][o]["dir"]

    def C(self, g, o):
        return self.p["C"][str(g)][o]["dir"]

    def tail(self):
        return self.p["tail"]["dir"]

    def elim(self):
        e = self.p.get("elim")
        return e["dir"] if e else None

    def segdir(self, step):
        return os.path.join(self.p["segments_dir"], step)

    def segpath(self, step, o):
        return os.path.relpath(os.path.join(self.segdir(step), f"owner{o}.stream"), self.p["run_dir"])

    def inputs(self, o):
        out = []
        for e in self.p.get("in") or []:
            m = self.load(e["dir"])
            out.append((e["dir"], m, e.get("records"), e.get("inserts")))
        return out

    def segments(self, o):
        return [e for e in self.p["segments"] if e["owner"] == o]

    def segments_identity(self):
        return self.p["segments_identity"]

    def resolve(self, e):
        return os.path.join(self.p["run_dir"], e["path"])

    def outdir(self, kind, o=None):
        return self._out

    def bound_sha(self, dirpath):
        """The manifest sha the TASK binds for this input -- what an output's
        metadata must report about what it consumed (round 5, LOW 3: `R` and
        `X` re-read `manifest.json` by pathname to fill `prev_slice.sha` /
        `final_slice.sha`, so a replacement after consumption made the
        accepted output claim a slice it never read)."""
        want = self._sha.get(dirpath)
        if want is None:
            raise ShardRefusal(f"owner task: {dirpath} is not an input the task binds; refuse.")
        return want

    def load(self, dirpath):
        want = self._sha.get(dirpath)
        if want is None:
            raise ShardRefusal(f"owner task: {dirpath} is not an input the task binds; refuse.")
        # N-1: ONE descriptor-held read -- the manifest that is parsed is the one that
        # was hashed (it used to be read twice, and the second read is what was verified)
        return bound_manifest(dirpath, want, what=f"owner task: {dirpath}")

    def finish(self, outdir, kind, files, counters, extra, wall_s):
        self.result = {"files": files, "counters": counters, "extra": {"kind": kind, **extra}, "wall_s": wall_s}
        return self.result


def open_mapped(dirpath, name, sha, nbytes, what=None):
    """The descriptor-held form: open `name` relative to the directory
    descriptor (O_NOFOLLOW), check a regular file of the declared size, hash
    THROUGH the descriptor, then mmap the SAME descriptor read-only.
    -> an mmap (file-backed pages) or b"" for an empty file."""
    dfd = os.open(dirpath, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fd = _shd.open_verified(dfd, name, sha, nbytes, what or f"{dirpath}/{name}")
    finally:
        os.close(dfd)
    try:
        if nbytes == 0:
            return b""
        return mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)


def read_private(dirpath, name, sha, nbytes, what=None):
    """The PRIVATE form of `open_mapped` (barrier_floor F-2S, review round 8
    HIGH 1): the file read ONCE into this process's memory with the sha
    taken over exactly the bytes read (`sharded.read_verified`). -> `bytes`,
    immutable by type. For a structure that answers out of the bytes for
    the whole task: a MAP_SHARED mapping would show an in-place write made
    after the hash."""
    dfd = os.open(dirpath, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return _shd.read_verified(dfd, name, sha, nbytes, what or f"{dirpath}/{name}")
    finally:
        os.close(dfd)


def verified(dirpath, name, manifest):
    """A file bound by the directory's manifest, mapped after verification."""
    m = files_of(manifest)[name]
    return open_mapped(dirpath, name, m["sha"], m["bytes"])


def buf_eq(a, b):
    """Byte equality of two buffers (bytes / mmap) without copying."""
    return len(a) == len(b) and memoryview(a) == memoryview(b)


def keys_array(raw):
    if len(raw) % DIG:
        raise ShardRefusal("a key file is not a multiple of 16 bytes")
    return np.frombuffer(raw, dtype="S16")


def contains_sorted(arr, raw, k):
    """Exact membership of the 16-byte key k in a sorted S16 array whose raw
    bytes are `raw` (the raw slice decides -- S16 strips trailing NULs)."""
    n = len(arr)
    if n == 0:
        return False
    i = int(np.searchsorted(arr, np.frombuffer(k, dtype="S16")[0]))
    return i < n and raw[DIG * i:DIG * i + DIG] == k


def index_sorted(arr, raw, k):
    n = len(arr)
    if n == 0:
        return -1
    i = int(np.searchsorted(arr, np.frombuffer(k, dtype="S16")[0]))
    return i if (i < n and raw[DIG * i:DIG * i + DIG] == k) else -1


def sorted_unique_keys(arrays):
    """np.unique over S16 arrays (raw-byte order for fixed 16-byte strings)."""
    parts = [a for a in arrays if len(a)]
    if not parts:
        return np.frombuffer(b"", dtype="S16")
    return np.unique(np.concatenate(parts))


def merge_sorted_unique(base, parts):
    """l13_memory M-2 (PREREG_M2.md (a)): the sorted union of `base` (sorted,
    unique S16) and `parts` (per-owner digest arrays IN OWNER ORDER, whose
    concatenation is strictly increasing: each owner's nz.run is digest-sorted
    and owners partition the digest range) -- equal to
    `sorted_unique_keys([base] + parts)`, by a searchsorted merge instead of
    np.unique's hash table (92.7 B per digest, M-1d). Both invariants are
    verified; a broken one is a refusal. (S16 comparison of equal-length
    strings is byte order: tests/test_m2_copy_elimination.py.)"""
    new_parts = [p for p in parts if len(p)]
    new = np.concatenate(new_parts) if new_parts else np.frombuffer(b"", dtype="S16")
    if len(new) > 1 and not bool((new[1:] > new[:-1]).all()):
        raise ShardRefusal("merge_sorted_unique: the parts are not strictly increasing in owner order; refuse.")
    if len(base) > 1 and not bool((base[1:] > base[:-1]).all()):
        raise ShardRefusal("merge_sorted_unique: the base is not sorted and unique; refuse.")
    if not len(new):
        return base
    if not len(base):
        return new
    pos = np.searchsorted(base, new, side="left")
    present = pos < len(base)
    present[present] = base[pos[present]] == new[present]
    keep = new[~present]
    del pos, present, new
    return np.insert(base, np.searchsorted(base, keep, side="left"), keep)


# ------------------------------------------------------------------ the view

class Registry:
    """One owner's registry.tab + heap as flat arrays, with the touched-bytes
    counters the design's K2 asks for (rows probed by searchsorted, heap
    bytes read)."""

    def __init__(self, tab_raw, heap):
        if len(tab_raw) % REG.size:
            raise ShardRefusal("registry.tab is not a multiple of 28 bytes")
        self.rows = np.frombuffer(tab_raw, dtype=REG_DT)
        self.digs = self.rows["d"]
        self.raw = tab_raw
        self.heap = heap
        self.n = len(self.rows)
        self.n_find = 0
        self.row_bytes = 0
        self.heap_bytes = 0

    def find(self, d):
        n = self.n
        if n == 0:
            return -1
        self.n_find += 1
        self.row_bytes += REG.size * (n.bit_length() + 1)
        i = int(np.searchsorted(self.digs, np.frombuffer(d, dtype="S16")[0]))
        if i < n and self.raw[REG.size * i:REG.size * i + DIG] == d:
            return i
        return -1

    def digest(self, i):
        """The 16 raw bytes (never `bytes(S16 element)`: that strips NULs)."""
        return self.raw[REG.size * i:REG.size * i + DIG]

    def entry(self, i):
        r = self.rows[i]
        code = int(r["code"])
        if code in (I, V):
            ln = int(r["len"])
            self.heap_bytes += ln
            s = self.heap[int(r["off"]):int(r["off"]) + ln].decode()
            return code, s
        return code, None

    def fields(self, i):
        r = self.rows[i]
        return int(r["code"]), int(r["disc"]), int(r["round"])


class View:
    """The coherent snapshot an owner task classifies against: every
    owner's registry (the previous slice) + the barrier's layers (g0 rows
    per owner, then the value files of generations 1..g-1), newest first.
    lookup(d) -> ('i', value_str) | ('z',) | ('u', value_str | None) | None
    (None = unregistered)."""

    def __init__(self, N):
        self.N = N
        self.owner = owner_of(N)
        self.regs = [None] * N            # Registry per owner
        self.g0 = [None] * N              # Registry per owner (the delta)
        self.values = {}                  # digest -> value str (generation layers)
        self._frac = {}

    def frac(self, s):
        f = self._frac.get(s)
        if f is None:
            f = self._frac[s] = Fraction(s)
        return f

    def lookup(self, d):
        v = self.values.get(d)
        if v is not None:
            return ("u", v)
        o = self.owner(d)
        for reg in (self.g0[o], self.regs[o]):
            if reg is None:
                continue
            i = reg.find(d)
            if i >= 0:
                code, s = reg.entry(i)
                if code == I:
                    return ("i", s)
                if code == Z:
                    return ("z",)
                return ("u", s)          # U: None; V: the string
        return None

    def value_of(self, d):
        """-> Fraction | None (None = unvalued unknown); KeyError if unregistered."""
        e = self.lookup(d)
        if e is None:
            raise KeyError(d.hex())
        if e[0] == "z":
            return Fraction(0)
        if e[1] is None:
            return None
        return self.frac(e[1])

    def stats(self):
        """The logical view deliveries: rows probed and heap bytes read."""
        regs = [r for r in self.regs + self.g0 if r is not None]
        return {"view_finds": sum(r.n_find for r in regs),
                "view_row_bytes": sum(r.row_bytes for r in regs),
                "view_heap_bytes": sum(r.heap_bytes for r in regs),
                "view_layer_values": len(self.values)}


def classify(view, pairs, rhs):
    """('C', None) | ('V', (d, value)) | ('O', None) -- solve()'s single-unknown rule."""
    acc = view.frac(rhs)
    unknown, coef, distinct = None, Fraction(0), set()
    for d, a in pairs:
        v = view.value_of(d)
        if v is not None:
            acc -= v / a
        else:
            distinct.add(d)
            if unknown is None or unknown == d:
                unknown = d
                coef += Fraction(1, a)
    if len(distinct) > 1:
        return "O", None
    if unknown is None:
        if acc != 0:
            raise ShardRefusal("inconsistent record: residual != 0 with every member valued")
        return "C", None
    return "V", (unknown, acc / coef)


# ------------------------------------------------------------------ encodings

def enc_values(items):
    """items: sorted (digest, value_str) -> bytes: digest ‖ H len ‖ value."""
    out = bytearray()
    for d, s in items:
        b = s.encode()
        out += d + struct.pack("<H", len(b)) + b
    return bytes(out)


def dec_values(buf):
    off, n = 0, len(buf)
    while off < n:
        d = bytes(buf[off:off + 16])
        ln, = struct.unpack_from("<H", buf, off + 16)
        off += 18
        yield d, bytes(buf[off:off + ln]).decode()
        off += ln
    if off != n:
        raise ShardRefusal("values.tab: trailing bytes")


def enc_registry(rows):
    """rows: sorted (digest, code, disc, round, value_str|None) -> (tab, heap)."""
    tab = bytearray()
    heap = bytearray()
    for d, code, disc, rnd, s in rows:
        if s is not None:
            b = s.encode()
            off, ln = len(heap), len(b)
            heap += b
        else:
            off, ln = 0, 0
        tab += REG.pack(d, code, disc, rnd, off, ln)
    return bytes(tab), bytes(heap)


def canon16(pairs, rhs):
    """The record's canonical identity: sha256 of the content grammar bytes
    (sorted (digest ‖ str(aut)) ‖ rhs), first 16 bytes."""
    h = hashlib.sha256()
    for d, a in sorted(pairs):
        h.update(d)
        h.update(str(a).encode())
    h.update(rhs.encode())
    return h.digest()[:16]


def iter_records(buf):
    """(key, pairs, rhs) per record, streaming; exact EOF."""
    for k, digs, auts, rhs in iter_run(buf, "records", what="records"):
        yield k, [(digs[i:i + DIG], a) for i, a in zip(range(0, len(digs), DIG), auts)], rhs


def records_of(buf):
    """The whole run as a list -- for the SMALL files only (blocked, next_blocked)."""
    return list(iter_records(buf))


def iter_record_keys(buf):
    """The keys of an encode_record run, streaming (no member objects); the
    record layout of l13_memory M-6a.1 (n u16, counts u16)."""
    off, end = 0, len(buf)
    while off < end:
        if off + 18 > end:
            raise ShardRefusal("truncated record header")
        n = buf[off + 16] | (buf[off + 17] << 8)
        p = off + 18 + 18 * n
        if p + 2 > end:
            raise ShardRefusal("truncated record body")
        ln, = struct.unpack_from("<H", buf, p)
        yield bytes(buf[off:off + 16])
        off = p + 2 + ln
    if off != end:
        raise ShardRefusal("records: trailing bytes")


def find_records(buf, wanted):
    """l13_memory SP-2 (scientific_log/l13_memory/evidence/sp/PREREG_SP.md): the records of an
    encode_record run whose key is in `wanted`, -> {key: (pairs, rhs)}, the last occurrence of a key
    winning as in the dict built over `iter_records` that it replaces. The WHOLE run's framing is
    walked and every truncation refused as `iter_records` refused it, with the same message; only the
    wanted records are decoded. The full decode of the others is the coordinator's: a `records` role is
    parsed entry by entry when its attempt is accepted, and the caller reads those bytes through
    `verified()`."""
    out = {}
    off, end, n = 0, len(buf), 0
    uf = struct.Struct("<H").unpack_from
    while off < end:
        start = off
        try:
            if off + 18 > end:
                raise ValueError("truncated record header")
            k = bytes(buf[off:off + 16])
            m = buf[off + 16] | (buf[off + 17] << 8)
            p = off + 18 + 18 * m
            if p + 2 > end:
                raise ValueError("truncated record body")
            ln, = uf(buf, p)
            nxt = p + 2 + ln
            if nxt > end:
                raise ValueError("truncated record rhs")
            if k in wanted:
                _k, digs, auts, rhs, _o = decode_record(buf, off)
                out[k] = ([(digs[i:i + DIG], a) for i, a in zip(range(0, len(digs), DIG), auts)], rhs)
        except (ValueError, struct.error) as e:
            raise ShardRefusal(f"records: malformed records entry {n} at "
                               f"offset {start} ({e}); refuse.")
        off = nxt
        n += 1
    return out


def record_keys_array(buf):
    out = bytearray()
    for k in iter_record_keys(buf):
        out += k
    return np.frombuffer(bytes(out), dtype="S16"), bytes(out)


def enc_records(recs):
    """recs: sorted (key, pairs, rhs) -> encode_record bytes (pairs in their order)."""
    out = bytearray()
    for k, pairs, rhs in recs:
        out += encode_record(k, b"".join(d for d, _a in pairs), tuple(a for _d, a in pairs), rhs)
    return bytes(out)


def enc_record(k, pairs, rhs):
    return encode_record(k, b"".join(d for d, _a in pairs), tuple(a for _d, a in pairs), rhs)


class Peek:
    """A peekable iterator over a sorted stream of (key, ...) tuples."""

    def __init__(self, it):
        self.it = iter(it)
        self.head = next(self.it, None)

    def advance_to(self, k):
        """Drop entries with key < k; -> the entry with key == k (consumed) or None."""
        while self.head is not None and self.head[0] < k:
            self.head = next(self.it, None)
        if self.head is not None and self.head[0] == k:
            e = self.head
            self.head = next(self.it, None)
            return e
        return None


# ------------------------------------------------------------------ task R

def task_R(run, b, o, N, prev_slice, allow_unjustified=False):
    """The standalone form: the convention layout of `<run>/<b>`."""
    tag, rnd = barrier_tag(b)
    return _task_R(ConvLayout(run, b, N, {o: prev_slice}), o, N, tag, rnd, allow_unjustified)


def _task_R(lay, o, N, tag, rnd, allow_unjustified=False):
    """Merge the producers' inserts and records routed to owner o
    (streaming: the merged records are written as they are merged; the refs
    projection is built as sorted-unique numpy chunks)."""
    t0 = time.time()
    owner = owner_of(N)
    ins_runs, rec_runs = [], []
    for d, pm, fr, fi in lay.inputs(o):
        if fi:
            ins_runs.append(iter_run(verified(d, fi, pm), "inserts", what=fi))
        if fr:
            rec_runs.append(iter_run(verified(d, fr, pm), "records", what=fr))
    # the previous slice's membership
    prev_slice = lay.prev(o)
    pm = lay.load(prev_slice)
    reg = Registry(verified(prev_slice, "registry.tab", pm), verified(prev_slice, "registry.heap", pm))
    dropped_raw = verified(prev_slice, "dropped.keys", pm)
    dropped = keys_array(dropped_raw)
    opened_raw = verified(prev_slice, "opened.keys", pm)
    opened = keys_array(opened_raw)
    # inserts -> g0
    g0_rows, g0_dropped, g0_drivers = [], [], []
    n_recv = n_acc = 0
    disc = disc_of(tag)
    for d, spec, st in merge_inserts(ins_runs, what=f"R inserts owner {o}"):
        n_recv += 1
        if owner(d) != o:
            raise ShardRefusal(f"R owner {o}: an insert of owner {owner(d)} in my run; refuse.")
        if reg.find(d) >= 0 or contains_sorted(dropped, dropped_raw, d):
            continue
        n_acc += 1
        st = tuple(st)
        if dropped_status(st):
            g0_dropped.append(d)
        elif st == ("zero",):
            g0_rows.append((d, Z, disc, rnd, None))
            g0_drivers.append((d, spec))
        elif st[0] == "inherit":
            g0_rows.append((d, I, disc, rnd, st[1]))
            g0_drivers.append((d, spec))
        else:
            g0_rows.append((d, U, disc, rnd, None))
            g0_drivers.append((d, spec))
    outdir = lay.outdir("R", o)
    os.makedirs(outdir, exist_ok=lay.executor)
    # records -> merged, key order, streamed out; a re-opened key is a refusal
    n_rec_recv = n_rec = 0
    ref_chunks, chunk = [], bytearray()
    last = None
    rec_out = StreamOut(outdir, "records.bin")
    try:
        for key, digs, auts, rhs in merge_records(rec_runs, what=f"R records owner {o}"):
            n_rec_recv += 1
            if owner(key) != o:
                raise ShardRefusal(f"R owner {o}: a record of owner {owner(key)} in my run; refuse.")
            if last is not None and key <= last:
                raise ShardRefusal(f"R owner {o}: merged records out of key order; refuse.")
            last = key
            if contains_sorted(opened, opened_raw, key):
                raise ShardRefusal(f"R owner {o}: key {key.hex()[:12]} already opened; stale; refuse.")
            rec_out.write(encode_record(key, digs, auts, rhs))
            n_rec += 1
            chunk += digs
            if len(chunk) >= DIG * REFS_CHUNK:
                ref_chunks.append(np.unique(np.frombuffer(bytes(chunk), dtype="S16")))
                chunk = bytearray()
        if chunk:
            ref_chunks.append(np.unique(np.frombuffer(bytes(chunk), dtype="S16")))
        rec_meta = rec_out.close()
        n_rec_recv = merge_records.last_stats["received"] if rec_runs else 0    # before the dedup by key
    except BaseException:
        rec_out.abort()
        raise
    refs = sorted_unique_keys(ref_chunks)
    refs_raw = refs.tobytes()
    # the per-owner count table over refs (owner is monotone in the prefix: contiguous ranges)
    table = {}
    for oo in range(N):
        lo, hi = owner_bounds(oo, N)
        a = int(np.searchsorted(refs, np.frombuffer(lo, dtype="S16")[0]))
        z = len(refs) if hi is None else int(np.searchsorted(refs, np.frombuffer(hi, dtype="S16")[0]))
        if z > a:
            table[str(oo)] = z - a
    tab, heap = enc_registry(g0_rows)
    files = {"records.bin": {**rec_meta, "count": n_rec},
             "g0.reg": pub(outdir, "g0.reg", tab, len(g0_rows)),
             "g0.heap": pub(outdir, "g0.heap", heap, 1 if heap else 0),
             "g0.dropped": pub(outdir, "g0.dropped", b"".join(g0_dropped), len(g0_dropped)),
             "g0.drivers": pub(outdir, "g0.drivers", b"".join(encode_driver(d, s) for d, s in g0_drivers), len(g0_drivers)),
             "refs.bin": pub(outdir, "refs.bin", refs_raw, int(len(refs)))}
    lay.finish(outdir, "R", files,
               {"inserts_received": n_recv, "inserts_accepted": n_acc,
                "records_received": n_rec_recv, "records": n_rec,
                "g0_registered": len(g0_rows), "g0_dropped": len(g0_dropped),
                "refs": int(len(refs)), "refs_by_owner": table},
               {"owner": o, "owner_state_version": OWNER_STATE_VERSION,
                "prev_slice": {"dir": prev_slice, "sha": lay.bound_sha(prev_slice)},
                "unjustified_inserts_allowed": bool(allow_unjustified)},
               time.time() - t0)
    return n_rec


# ------------------------------------------------------------------ task C<g>

def load_view(lay, N, upto_gen):
    """The coherent snapshot for generation `upto_gen`: registries of the
    previous slices, every owner's g0, the values of generations < upto_gen
    and, for a det_elim barrier, the elim layer (generation 0)."""
    view = View(N)
    for o in range(N):
        pv = lay.prev(o)
        pm = lay.load(pv)
        view.regs[o] = Registry(verified(pv, "registry.tab", pm), verified(pv, "registry.heap", pm))
        rdir = lay.R(o)
        rm = lay.load(rdir)
        view.g0[o] = Registry(verified(rdir, "g0.reg", rm), verified(rdir, "g0.heap", rm))
    elim = lay.elim()
    if elim:
        em = lay.load(elim)
        for d, s in dec_values(verified(elim, "values.tab", em)):
            view.values[d] = s
    for g in range(1, upto_gen):
        for o in range(N):
            cdir = lay.C(g, o)
            cm = lay.load(cdir)
            for d, s in dec_values(verified(cdir, "values.tab", cm)):
                view.values[d] = s
    return view


def load_dropped_all(lay, N):
    """Every owner's dropped.keys (previous slice) and g0.dropped -> (arrays, raws) per owner."""
    out = []
    for o in range(N):
        pv = lay.prev(o)
        pm = lay.load(pv)
        raw = verified(pv, "dropped.keys", pm)
        rdir = lay.R(o)
        rm = lay.load(rdir)
        g0 = verified(rdir, "g0.dropped", rm)
        out.append(((keys_array(raw), raw), (keys_array(g0), g0)))
    return out


def justified_inserts(lay, o, N):
    """The two-way binding, direction insert -> record: every digest of
    owner o's g0 delta (registered and dropped) must be named by a merged
    record of this barrier, i.e. lie in the union over the fibre owners of
    their refs.bin range for o. -> counters; refuses an orphan insert
    (unless the R manifest records the driver's explicit exemption)."""
    owner = owner_of(N)
    parts = []
    n_ranges = 0
    for oo in range(N):
        rdir = lay.R(oo)
        rm = lay.load(rdir)
        refs = keys_array(verified(rdir, "refs.bin", rm))
        counts = counters_of(rm)["refs_by_owner"]
        off = 0
        for k in range(N):
            c = int(counts.get(str(k), 0))
            if k == o and c:
                seg = refs[off:off + c]
                raw = seg.tobytes()
                if owner(raw[:DIG]) != o or owner(raw[-DIG:]) != o:
                    raise ShardRefusal(f"C1 owner {o}: owner {oo}'s refs table does not match its digests; refuse.")
                parts.append(seg)
                n_ranges += 1
            off += c
        if off != len(refs):
            raise ShardRefusal(f"C1 owner {o}: owner {oo}'s refs table does not sum to its refs.bin; refuse.")
    just = sorted_unique_keys(parts)
    just_raw = just.tobytes()
    rdir = lay.R(o)
    rm = lay.load(rdir)
    g0 = Registry(verified(rdir, "g0.reg", rm), verified(rdir, "g0.heap", rm))
    g0_dropped = verified(rdir, "g0.dropped", rm)
    exempt = bool(extra_of(rm).get("unjustified_inserts_allowed"))
    if exempt and lay.executor:
        # T2 gate round 2 (review HIGH): the exemption is the standalone replay driver's authority
        # (the emit-reconcile barrier); an R manifest carrying it inside the integrated pipeline is
        # a forgery or a misuse -- refused before any insert is judged
        raise ShardRefusal(f"C1 owner {o}: owner {o}'s R manifest claims unjustified_inserts_allowed inside the "
                           f"integrated pipeline; no exemption path exists there; refuse.")
    orphans = 0
    for i in range(g0.n):
        if not contains_sorted(just, just_raw, g0.digest(i)):
            orphans += 1
    for j in range(0, len(g0_dropped), DIG):
        if not contains_sorted(just, just_raw, g0_dropped[j:j + DIG]):
            orphans += 1
    if orphans and not exempt:
        raise ShardRefusal(f"C1 owner {o}: {orphans} inserts of my range are named by no merged record "
                           f"(orphan inserts); refuse.")
    return {"justified_digests": int(len(just)), "refs_ranges": n_ranges, "orphan_inserts": orphans,
            "unjustified_inserts_allowed": exempt}


def task_C(run, b, o, N, g, prev_slices):
    """The standalone form."""
    return _task_C(ConvLayout(run, b, N, dict(enumerate(prev_slices))), o, N, g)


def _task_C(lay, o, N, g):
    """Generation g of owner o (T2_DESIGN section 3 / step 2 section 3.3),
    streaming over the batch: the fresh records (g = 1) are examined in
    key order as they are decoded and the consumed ones written at once;
    the objects held are the records that stay blocked (and, in g >= 2,
    the state carried in), the values, the proposals and the watches."""
    t0 = time.time()
    owner = owner_of(N)
    view = load_view(lay, N, g)
    outdir = lay.outdir(f"C{g}", o)
    os.makedirs(outdir, exist_ok=lay.executor)
    active = {}                      # key -> (pairs, rhs): examined and still blocked, or carried
    watch = defaultdict(dict)        # digest -> ordered set of keys (dict keys keep insertion order)
    local = {}                       # own digests valued this generation
    proposals = []
    queue, pending = deque(), set()
    n_ver = n_dup = 0
    n_slots = n_empty = 0
    n_state_in = n_examined = n_consumed = n_fresh = 0
    two_way = None

    def enqueue(k):
        if k not in pending:
            pending.add(k)
            queue.append(k)

    if g == 1:
        rdir = lay.R(o)
        rm = lay.load(rdir)
        rbuf = verified(rdir, "records.bin", rm)
        refs_raw = verified(rdir, "refs.bin", rm)
        refs_arr = keys_array(refs_raw)
        pv = lay.prev(o)
        pm = lay.load(pv)
        for k, p, r in iter_records(verified(pv, "blocked.bin", pm)):
            active[k] = (p, r)
        n_state_in = len(active)
        dropped_all = load_dropped_all(lay, N)
        two_way = justified_inserts(lay, o, N)
        elim = lay.elim()
        elim_digs = None
        if elim:
            # the drain of an elimination barrier: the batch publisher's values
            # are the generation-0 layer; every carried record watching one of
            # them is this generation's work
            em = lay.load(elim)
            elim_digs = {d for d, _s in dec_values(verified(elim, "values.tab", em))}
        fresh = iter_records(rbuf)
    else:
        rbuf = refs_raw = refs_arr = dropped_all = None
        cprev = lay.C(g - 1, o)
        cm = lay.load(cprev)
        for k, p, r in iter_records(verified(cprev, "next_blocked.bin", cm)):
            active[k] = (p, r)
        n_state_in = len(active)
        # values published in generation g-1 by anyone: the watch wake-ups
        woken_by = set()
        for oo in range(N):
            cd = lay.C(g - 1, oo)
            m = lay.load(cd)
            for d, _s in dec_values(verified(cd, "values.tab", m)):
                woken_by.add(d)
        fresh = None
    # ---- proposals addressed to me (from every owner's C<g-1>), verified against the frozen snapshot
    if g >= 2:
        for oo in range(N):
            cd = lay.C(g - 1, oo)
            m = lay.load(cd)
            tab = counters_of(m).get("proposals_by_target", {})
            if str(o) not in tab:
                continue
            buf = verified(cd, "proposals.bin", m)
            off0, cnt = tab[str(o)]
            off = 0
            i = 0
            entries = []
            while off < len(buf):
                key, canon, d, val_s, off = decode_proposal(buf, off)
                if i >= off0 and i < off0 + cnt:
                    entries.append((key, canon, d, val_s))
                i += 1
            # the sender's next_blocked holds the authoritative record. l13_memory SP-2: only the
            # records these proposals name are decoded (the whole file's framing is still walked)
            nb = find_records(verified(cd, "next_blocked.bin", m), {e[0] for e in entries})
            for key, canon, d, val_s in entries:
                if owner(d) != o:
                    raise ShardRefusal("a proposal addressed to the wrong owner")
                rec = nb.get(key)
                if rec is None:
                    raise ShardRefusal(f"proposal for {d.hex()[:12]}: record {key.hex()[:12]} not in the sender's next_blocked; refuse.")
                pairs, rhs = rec
                if canon16(pairs, rhs) != canon:
                    raise ShardRefusal("proposal: canonical identity mismatch")
                cls, payload = classify(view, pairs, rhs)
                v = view.frac(val_s)
                if cls == "V" and payload[0] == d:
                    if payload[1] != v:
                        raise ShardRefusal("a wrong proposal")
                    if d in local:
                        if local[d] != v:
                            raise ShardRefusal("two proposals disagree")
                        n_dup += 1
                    else:
                        local[d] = v
                        n_ver += 1
                elif cls == "C":
                    if view.value_of(d) != v:
                        raise ShardRefusal("duplicate proposal disagrees with the value")
                    n_dup += 1
                else:
                    raise ShardRefusal("a proposal's record is O at its digest owner")
    # ---- the PERSISTED watch index (rebuilt from the records carried into this
    # generation); a fresh record gets its watches only when it is classified O
    # or proposes -- solve()'s and the simulator's rule, so a record still
    # waiting in the initial queue cannot be woken and examined twice.
    for k, (p, r) in active.items():
        for d, _a in p:
            if view.value_of(d) is None:          # NOT `and d not in local`: the verified
                watch[d][k] = None                # proposals' digests must find their watchers
    # ---- the initial work, in the reference's order: (g = 1) the fresh records
    # as streamed, then the elimination drain's carried records; (g >= 2) the
    # state records with a FOREIGN member valued in g-1; then the wake-ups of
    # the verified proposals. A record is queued at most once while it waits
    # (re-queued only after it has been examined): the pending rule, a
    # deterministic normalization of solve()'s duplicate-tolerant queue.
    if g == 1:
        if elim_digs is not None:
            for k in list(active):
                if any(d in elim_digs for d, _a in active[k][0]):
                    enqueue(k)
    else:
        for k, (p, r) in active.items():
            if any(d in woken_by and owner(d) != o for d, _a in p):
                enqueue(k)
    for d in list(local):
        for k in watch.pop(d, {}):
            if k in active:
                enqueue(k)

    def val_local(d):
        v = local.get(d)
        if v is not None:
            return v
        return view.value_of(d)

    lv = types.SimpleNamespace(frac=view.frac, value_of=val_local)

    def examine(key, pairs, rhs, is_fresh):
        """-> True if consumed."""
        nonlocal n_examined
        n_examined += 1
        cls, payload = classify(lv, pairs, rhs)
        if cls == "O":
            if is_fresh:
                active[key] = (pairs, rhs)
            for d, _a in pairs:
                if val_local(d) is None:
                    watch[d][key] = None
            return False
        if cls == "V":
            d, v = payload
            if owner(d) == o:
                if d in local:
                    if local[d] != v:
                        raise ShardRefusal("own value disagrees")
                else:
                    local[d] = v
                    for k2 in watch.pop(d, {}):
                        if k2 in active:
                            enqueue(k2)
            else:
                proposals.append((owner(d), key, canon16(pairs, rhs), d, str(v)))
                if is_fresh:
                    active[key] = (pairs, rhs)
                watch[d][key] = None
                return False
        # C, or V on an own digest just accepted: consume
        if not is_fresh:
            active.pop(key, None)
        return True

    # ---- phase 1 (g = 1): the fresh batch, streamed in key order; the consumed
    # fresh records go straight to a key-ordered temp run A; the W-4 filtered
    # batch (normalized.records) is streamed as well
    seg_A = None
    norm_out = None
    a_path = os.path.join(outdir, ".consumed_A")
    if g == 1:
        norm_out = StreamOut(outdir, "normalized.records")
        seg_A = open(a_path, "wb", buffering=1 << 20)
        ref_chunks, ref_chunk = [], bytearray()      # the projection of MY batch, recomputed
        try:
            for key, pairs, rhs in fresh:
                n_fresh += 1
                for d, _a in pairs:
                    ref_chunk += d
                if len(ref_chunk) >= DIG * REFS_CHUNK:
                    ref_chunks.append(np.unique(np.frombuffer(bytes(ref_chunk), dtype="S16")))
                    ref_chunk = bytearray()
                keep = []
                for d, a in pairs:
                    do = owner(d)
                    (arr, raw), (garr, graw) = dropped_all[do]
                    if contains_sorted(arr, raw, d) or contains_sorted(garr, graw, d):
                        n_slots += 1
                        continue
                    if view.lookup(d) is None:
                        raise ShardRefusal(f"C1 owner {o}: record {key.hex()[:12]} names unregistered member {d.hex()[:12]}; refuse.")
                    keep.append((d, a))
                if not keep:
                    n_empty += 1
                norm_out.write(enc_record(key, keep, rhs))
                if key in active:
                    raise ShardRefusal(f"C1 owner {o}: fresh key {key.hex()[:12]} is also carried; refuse.")
                if examine(key, keep, rhs, True):
                    seg_A.write(enc_record(key, keep, rhs))
                    n_consumed += 1
            seg_A.close()
            norm_meta = norm_out.close()
        except BaseException:
            norm_out.abort()
            seg_A.close()
            raise
        n_state_in += n_fresh
        # the two-way binding, direction record -> refs: R's refs.bin must EQUAL the sorted-unique
        # projection of the batch's members (review round 2, review HIGH 2: a re-signed refs.bin
        # with an extra digest could justify an orphan insert), and its per-owner table must match
        if ref_chunk:
            ref_chunks.append(np.unique(np.frombuffer(bytes(ref_chunk), dtype="S16")))
        proj = sorted_unique_keys(ref_chunks)
        if not buf_eq(proj.tobytes(), refs_raw):
            raise ShardRefusal(f"C1 owner {o}: my R's refs.bin ({len(refs_arr)} digests) != the projection of my "
                               f"records ({len(proj)} digests); refuse.")
        counts = counters_of(rm)["refs_by_owner"]
        for oo in range(N):
            lo, hi = owner_bounds(oo, N)
            a_ = int(np.searchsorted(proj, np.frombuffer(lo, dtype="S16")[0]))
            z_ = len(proj) if hi is None else int(np.searchsorted(proj, np.frombuffer(hi, dtype="S16")[0]))
            if int(counts.get(str(oo), 0)) != z_ - a_:
                raise ShardRefusal(f"C1 owner {o}: my R's refs table for owner {oo} says {counts.get(str(oo), 0)}, "
                                   f"the projection has {z_ - a_}; refuse.")
        del ref_chunks, proj
    # ---- phase 2: the queue (the wake-ups), consumed out of key order -> B
    consumed_B = []
    while queue:
        key = queue.popleft()
        pending.discard(key)
        rec = active.get(key)
        if rec is None:
            continue
        pairs, rhs = rec
        if examine(key, pairs, rhs, False):
            consumed_B.append((key, pairs, rhs))
            n_consumed += 1
    consumed_B.sort(key=lambda r: r[0])
    next_blocked = sorted(((k, p, r) for k, (p, r) in active.items()), key=lambda r: r[0])
    # conservation: state_in = consumed ⊎ next_blocked (counts here; the keys in K)
    if n_consumed + len(next_blocked) != n_state_in:
        raise ShardRefusal(f"C{g} owner {o}: state_in != consumed ⊎ next_blocked; refuse.")
    # ---- the segment (A ⊕ B in key order) and consumed.keys
    segdir = lay.segdir(f"C{g}")
    os.makedirs(segdir, exist_ok=True)
    seg_out = StreamOut(segdir, f"owner{o}.stream")
    keys_out = StreamOut(outdir, "consumed.keys")
    try:
        if g == 1:
            fa = open(a_path, "rb")
            try:
                a_mm = mmap.mmap(fa.fileno(), 0, access=mmap.ACCESS_READ) if os.path.getsize(a_path) else b""
            finally:
                fa.close()
            a_iter = ((k, enc_record(k, p, r)) for k, p, r in iter_records(a_mm)) if len(a_mm) else iter(())
        else:
            a_iter = iter(())
        b_iter = ((k, enc_record(k, p, r)) for k, p, r in consumed_B)
        last = None
        for k, blob in heapq.merge(a_iter, b_iter, key=lambda t: t[0]):
            if last is not None and k <= last:
                raise ShardRefusal(f"C{g} owner {o}: consumed keys not strictly increasing; refuse.")
            last = k
            seg_out.write(blob)
            keys_out.write(k)
        seg = seg_out.close(same_ok=True)
        keys_meta = keys_out.close()
    except BaseException:
        seg_out.abort()
        keys_out.abort()
        raise
    finally:
        if g == 1:
            try:
                os.unlink(a_path)
            except OSError:
                pass
    if seg_out.count != n_consumed:
        raise ShardRefusal(f"C{g} owner {o}: segment count {seg_out.count} != consumed {n_consumed}; refuse.")
    proposals.sort(key=lambda t: (t[0], t[1]))
    ptab, pbuf = {}, bytearray()
    i = 0
    for tgt, key, canon, d, vs in proposals:
        if str(tgt) not in ptab:
            ptab[str(tgt)] = [i, 0]
        ptab[str(tgt)][1] += 1
        pbuf += encode_proposal(key, canon, d, vs)
        i += 1
    refd = sorted({d for _k, p, _r in next_blocked for d, _a in p})
    files = {"values.tab": pub(outdir, "values.tab", enc_values(sorted((d, str(v)) for d, v in local.items())), len(local)),
             "proposals.bin": pub(outdir, "proposals.bin", bytes(pbuf), len(proposals)),
             "consumed.keys": {**keys_meta, "count": n_consumed},
             "next_blocked.bin": pub(outdir, "next_blocked.bin", enc_records(next_blocked), len(next_blocked)),
             "refd.keys": pub(outdir, "refd.keys", b"".join(refd), len(refd))}
    if g == 1:
        files["normalized.records"] = {**norm_meta, "count": n_fresh}
    counters = {"n_state_in": n_state_in, "n_fresh": n_fresh, "n_examined": n_examined,
                "n_consumed": n_consumed, "n_next_blocked": len(next_blocked),
                "n_accepted": len(local), "n_proposals_out": len(proposals),
                "n_proposals_verified": n_ver, "n_proposals_duplicate": n_dup,
                "dropped_slots": n_slots, "empty_records": n_empty,
                "proposals_by_target": ptab, "refd": len(refd), **view.stats()}
    if two_way is not None:
        counters["two_way"] = two_way
    lay.finish(outdir, "C", files, counters,
               {"owner": o, "generation": g,
                "segment": {"path": lay.segpath(f"C{g}", o), **seg, "count": n_consumed}},
               time.time() - t0)
    return len(local), len(proposals)


# ------------------------------------------------------------------ the tail (coordinator)

def run_tail(run, b, N, G, prev_slices, empty=False):
    """The standalone form."""
    return _run_tail(ConvLayout(run, b, N, dict(enumerate(prev_slices))), N, G, empty)


_I32 = (1 << 31) - 1


def _layer_index(buf):
    """`dec_values`' walk over one values.tab (the same refusals and the same
    exceptions), keeping only the 16-byte digests and where each value lies.
    -> (S16 array, value offsets, value lengths, entries); a later entry for a
    digest wins, as the view's dict made it."""
    off, n = 0, len(buf)
    dg, vo, vl = bytearray(), array("q"), array("q")
    while off < n:
        d = bytes(buf[off:off + 16])
        ln, = struct.unpack_from("<H", buf, off + 16)
        off += 18
        bytes(buf[off:off + ln]).decode()
        dg += d
        vo.append(off)
        vl.append(ln)
        off += ln
    if off != n:
        raise ShardRefusal("values.tab: trailing bytes")
    D = np.frombuffer(dg, dtype="S16")
    n_ent = len(D)
    vo, vl = np.frombuffer(vo, dtype=np.int64), np.frombuffer(vl, dtype=np.int64)
    if n_ent > 1 and not bool((D[1:] > D[:-1]).all()):
        order = np.argsort(D, kind="stable")
        D, vo, vl = D[order], vo[order], vl[order]
        last = np.ones(n_ent, dtype=bool)
        last[:-1] = D[1:] != D[:-1]                     # keep the LAST of equal digests
        D, vo, vl = D[last], vo[last], vl[last]
    return D, vo, vl, n_ent


def _hits(table, query):
    """Exact membership of each 16-byte `query` digest (S16) in the sorted
    S16 `table`: -> (positions in query, positions in table). The raw bytes
    decide (S16 strips trailing NULs on the way out, never in compare). The
    transient is proportional to the QUERY, so the smaller side is queried."""
    if not len(table) or not len(query):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    idx = np.searchsorted(table, query)
    idc = np.minimum(idx, len(table) - 1)
    tv = np.ascontiguousarray(table[idc]).view(np.uint8).reshape(-1, DIG)
    qv = np.ascontiguousarray(query).view(np.uint8).reshape(-1, DIG)
    hit = (idx < len(table)) & (tv == qv).all(axis=1)
    j = np.flatnonzero(hit)
    return j, idc[j]


def _run_tail(lay, N, G, empty=False):
    """Today's solve() over every owner's residue after generation G, with
    the hydrated view; per-owner segments (T2_DESIGN A5). `empty`: the
    switch rule did not fire -- publish an empty tail (K reads it).

    l13_memory M-3 (`scientific_log/l13_memory/evidence/m3/PREREG_M3.md`): the
    object form (a dict of records, a dict-of-dicts watch index, a deque of
    keys, the view's layer dict: ~1,270 B per record at L = 11) is replaced by
    flat arrays over the verified bytes. Per record: its offset, first member,
    interned rhs, state; per member: an int32 digest id and its automorphism
    count; per distinct digest: its value (an index into interned Fractions),
    resolved ONCE, in batch, with the view's precedence (layer over g0 over
    the previous registry), and a reverse index of the records naming it.
    The solve keeps the object form's examination order exactly: the records
    in file order, then the wake-ups FIFO, where a digest valued while record
    i is examined in that first pass wakes the records naming it below i
    (the ones that had registered a watch on it), and afterwards all of them,
    in ascending order (the watch dict's insertion order). So it refuses where
    the object form refused and writes the same bytes; that form is kept
    verbatim in tests/test_m3_tail_flat.py."""
    t0 = time.time()
    tdir = lay.outdir("tail")
    if empty:
        R = 0
        counters = {"records_in": 0, "consumed": 0, "parked": 0, "values": 0}
    else:
        # ---- the view's files, opened and verified in load_view's order (mmaps)
        regs, g0s, layers = [], [], []
        for o in range(N):
            pv = lay.prev(o)
            pm = lay.load(pv)
            regs.append(Registry(verified(pv, "registry.tab", pm), verified(pv, "registry.heap", pm)))
            rdir = lay.R(o)
            rm = lay.load(rdir)
            g0s.append(Registry(verified(rdir, "g0.reg", rm), verified(rdir, "g0.heap", rm)))
        elim = lay.elim()
        if elim:
            em = lay.load(elim)
            layers.append(verified(elim, "values.tab", em))
        for g in range(1, G + 1):
            for o in range(N):
                cdir = lay.C(g, o)
                cm = lay.load(cdir)
                layers.append(verified(cdir, "values.tab", cm))
        # ---- the records: verified bytes + flat per-record / per-member arrays
        bufs, rstart, roff = [], [0], array("q")
        mstart, keys, digs, auts = array("q", [0]), bytearray(), bytearray(), array("Q")
        rhs_idx, rhs_of, rhs_val = array("i"), {}, []
        for o in range(N):
            cd = lay.C(G, o)
            m = lay.load(cd)
            buf = verified(cd, "next_blocked.bin", m)
            off = 0
            for k, dg, au, rhs in iter_run(buf, "records", what="records"):
                roff.append(off)
                off += 20 + 18 * len(au) + len(rhs.encode())        # M-6a.1's record layout (n u16)
                keys += k
                digs += dg
                auts.extend(au)
                mstart.append(len(auts))
                i = rhs_of.get(rhs)
                if i is None:
                    i = rhs_of[rhs] = len(rhs_val)
                    rhs_val.append(Fraction(rhs))
                rhs_idx.append(i)
            if off != len(buf):
                raise ShardRefusal("tail: a record's length disagrees with its decoding; refuse.")
            bufs.append(buf)
            rstart.append(len(roff))
        R, M = len(roff), len(auts)
        if R > _I32 or M > _I32:
            raise ShardRefusal(f"tail: {R} records / {M} members exceed the int32 ids; refuse.")
        K = np.frombuffer(keys, dtype="S16")
        del keys
        keys_sorted = R < 2 or bool((K[1:] > K[:-1]).all())
        if not keys_sorted:
            ks = np.sort(K, kind="stable")
            if R > 1 and bool((ks[1:] == ks[:-1]).any()):
                raise ShardRefusal("tail: duplicate key across owners")
            del ks
        A = np.frombuffer(auts, dtype=np.uint64)
        amax = int(A.max()) if M else 0
        at_np = A.astype(np.uint8 if amax < 1 << 8 else np.uint16 if amax < 1 << 16
                         else np.uint32 if amax < 1 << 32 else np.uint64)
        del A, auts
        # ---- digest ids: one stable argsort; the same permutation is the reverse index
        D = np.frombuffer(digs, dtype="S16")
        perm = np.argsort(D, kind="stable")
        Ds = D[perm]
        del D, digs
        flags = np.empty(M, dtype=bool)
        if M:
            flags[0] = True
            w = Ds.view("<u8").reshape(-1, 2)
            flags[1:] = (w[1:, 0] != w[:-1, 0]) | (w[1:, 1] != w[:-1, 1])
            del w
        U = Ds[flags]
        del Ds
        nU = len(U)
        us = np.cumsum(flags, dtype=np.int32)        # M <= 2^31 - 1, checked above
        us -= 1
        del flags
        uid = np.empty(M, dtype=np.int32)
        uid[perm] = us
        rr = np.repeat(np.arange(R, dtype=np.int32), np.diff(np.frombuffer(mstart, dtype=np.int64)))[perm]
        del perm
        keep = np.ones(M, dtype=bool)
        if M:
            keep[1:] = (us[1:] != us[:-1]) | (rr[1:] != rr[:-1])     # a member repeated in one record
        rev_rec = rr[keep] if not keep.all() else rr
        rev_ptr = np.zeros(nU + 1, dtype=np.int64)
        np.cumsum(np.bincount(us[keep], minlength=nU), out=rev_ptr[1:])
        del rr, us, keep
        # ---- the view, once per distinct digest: previous registry < g0 < layers (later wins)
        uval = np.full(nU, -2, dtype=np.int32)           # -2 unregistered, -1 unvalued, >= 0 a value
        vals, val_of = [], {}

        def intern(s):
            i = val_of.get(s)
            if i is None:
                i = val_of[s] = len(vals)
                vals.append(Fraction(0) if s is None else Fraction(s))
            return i
        for o in range(N):
            lo, hi = owner_bounds(o, N)
            a = int(np.searchsorted(U, np.frombuffer(lo, dtype="S16")[0]))
            z = nU if hi is None else int(np.searchsorted(U, np.frombuffer(hi, dtype="S16")[0]))
            if a == z:
                continue
            for reg in (regs[o], g0s[o]):
                j, ti = _hits(reg.digs, U[a:z])
                codes = reg.rows["code"][ti]
                for jj, t, code in zip(j.tolist(), ti.tolist(), codes.tolist()):
                    if code == Z:
                        uval[a + jj] = intern(None)
                    elif code in (I, V):
                        r = reg.rows[t]
                        o_, l_ = int(r["off"]), int(r["len"])
                        uval[a + jj] = intern(reg.heap[o_:o_ + l_].decode())
                    else:
                        uval[a + jj] = -1
        n_layer = 0
        for lbuf in layers:
            Dl, vo, vl, n_ent = _layer_index(lbuf)
            n_layer += n_ent
            j, ti = _hits(U, Dl)                         # the layer's digests looked up in U
            for jj, t in zip(j.tolist(), ti.tolist()):
                s_ = int(vo[jj])
                uval[t] = intern(bytes(lbuf[s_:s_ + int(vl[jj])]).decode())
            del Dl, vo, vl
        del layers
        if nU and int(uval.min()) == -2:
            u0 = int(np.flatnonzero(uval == -2)[0])
            raise ShardRefusal(f"tail: member {U[u0:u0 + 1].tobytes().hex()[:12]} is registered nowhere "
                               f"(no registry, delta or layer names it); refuse.")
        # ---- the solve, in the object form's order
        st = bytearray(R)                                # 0 unexamined, 1 blocked, 2 consumed
        found = bytearray(nU)
        ud, at, uv = memoryview(uid), memoryview(at_np), memoryview(uval)
        rh, rp, rv = memoryview(rhs_idx), memoryview(rev_ptr), memoryview(rev_rec)
        rvb = memoryview(rev_rec).cast("B")
        q = array("i")
        found_of = {}
        F0 = Fraction(0)
        nwake = 0

        def examine(r, limit):
            nonlocal nwake
            acc = rhs_val[rh[r]]
            unk, coef, multi = -1, F0, False
            for m_ in range(mstart[r], mstart[r + 1]):
                u = ud[m_]
                vi = uv[u]
                if vi >= 0:
                    acc -= vals[vi] / at[m_]
                elif unk < 0 or unk == u:
                    unk = u
                    coef += Fraction(1, at[m_])
                else:
                    multi = True
            if multi:
                st[r] = 1
                return
            if unk < 0:
                if acc != 0:
                    raise ShardRefusal("inconsistent record: residual != 0 with every member valued")
            else:
                v = acc / coef
                i = found_of.get(v)
                if i is None:
                    i = found_of[v] = len(vals)
                    vals.append(v)
                uv[unk] = i
                found[unk] = 1
                s, e = rp[unk], rp[unk + 1]
                if limit < R:
                    e = bisect.bisect_left(rv, limit, s, e)
                if e > s:
                    q.frombytes(rvb[4 * s:4 * e])
                    nwake += e - s
            st[r] = 2

        for i in range(R):
            examine(i, i)
        h = 0
        while h < len(q):
            r = q[h]
            h += 1
            if st[r] == 1:
                examine(r, R)
            if h >= 1 << 20 and 2 * h >= len(q):
                del q[:h]
                h = 0
        del q, ud, at, uv, rh, rp, rv, rvb
        stv = np.frombuffer(st, dtype=np.uint8)
        cons = np.flatnonzero(stv == 2)
        park = np.flatnonzero(stv == 1)
        if not keys_sorted:
            cons = cons[np.argsort(K[cons], kind="stable")]
            park = park[np.argsort(K[park], kind="stable")]
        Kb = K.view(np.uint8).reshape(-1, DIG)
        own = (Kb[cons, 0].astype(np.int64) * 256 + Kb[cons, 1]) * N // 65536
        n_found = int(np.count_nonzero(np.frombuffer(found, dtype=np.uint8)))
        counters = {"records_in": R, "consumed": len(cons), "parked": len(park), "values": n_found,
                    "tail_members": M, "tail_digests": nU, "tail_layer_values": n_layer, "tail_wakes": nwake}
    os.makedirs(tdir, exist_ok=lay.executor)
    segdir = lay.segdir("tail")
    os.makedirs(segdir, exist_ok=True)
    files, segs = {}, {}
    for o in range(N):
        so = StreamOut(segdir, f"owner{o}.stream")
        n_o, kb = 0, b""
        try:
            if R:
                a, z = int(np.searchsorted(own, o, side="left")), int(np.searchsorted(own, o, side="right"))
                chunk = bytearray()
                for r in cons[a:z].tolist():
                    b = bisect.bisect_right(rstart, r) - 1
                    end = roff[r + 1] if r + 1 < rstart[b + 1] else len(bufs[b])
                    chunk += bufs[b][roff[r]:end]
                    if len(chunk) >= 1 << 20:
                        so.write(bytes(chunk))
                        chunk = bytearray()
                if chunk:
                    so.write(bytes(chunk))
                n_o = z - a
                kb = K[cons[a:z]].tobytes()
        except BaseException:
            so.abort()
            raise
        s = so.close(same_ok=True)
        segs[str(o)] = {"path": lay.segpath("tail", o), **s, "count": n_o}
        files[f"owner{o}.keys"] = pub(tdir, f"owner{o}.keys", kb, n_o)
    vt = bytearray()
    if R:
        Ub = U.view(np.uint8).reshape(-1, DIG)
        for u in np.flatnonzero(np.frombuffer(found, dtype=np.uint8)).tolist():
            sb = str(vals[uval[u]]).encode()
            vt += Ub[u].tobytes() + struct.pack("<H", len(sb)) + sb
    files["values.tab"] = pub(tdir, "values.tab", bytes(vt), counters["values"])
    files["parked.keys"] = pub(tdir, "parked.keys", K[park].tobytes() if R else b"", counters["parked"])
    lay.finish(tdir, "tail", files, counters,
               {"after_generation": G, "segments": segs}, time.time() - t0)
    return counters["records_in"], counters["values"], counters["parked"]


# ------------------------------------------------------------------ task K

def _iter_registry(reg):
    for i in range(reg.n):
        code, disc, rnd = reg.fields(i)
        s = None
        if code in (I, V):
            _c, s = reg.entry(i)
        yield reg.digest(i), code, disc, rnd, s


def _iter_drivers(buf, what):
    for d, spec in iter_run(buf, "drivers", what=what):
        yield d, spec


def task_K(run, b, o, N, G, prev_slice, tag):
    """The standalone form."""
    return _task_K(ConvLayout(run, b, N, {o: prev_slice}), o, N, G, tag)


def _task_K(lay, o, N, G, tag):
    """The compaction: the next slice of owner o, with the conservation
    proofs -- a multi-way MERGE in digest order over the previous registry,
    the g0 delta, the driver runs and the barrier's value files (all sorted),
    and numpy sorted-run arithmetic over the key files; no dict per digest,
    no list of rows."""
    t0 = time.time()
    owner = owner_of(N)
    prev_slice = lay.prev(o)
    pm = lay.load(prev_slice)
    reg = Registry(verified(prev_slice, "registry.tab", pm), verified(prev_slice, "registry.heap", pm))
    prev_dropped = keys_array(verified(prev_slice, "dropped.keys", pm))
    prev_opened = keys_array(verified(prev_slice, "opened.keys", pm))
    prev_blocked_keys, _pb_raw = record_keys_array(verified(prev_slice, "blocked.bin", pm))
    rdir = lay.R(o)
    rm = lay.load(rdir)
    g0 = Registry(verified(rdir, "g0.reg", rm), verified(rdir, "g0.heap", rm))
    g0_dropped = keys_array(verified(rdir, "g0.dropped", rm))
    r_keys, _rk_raw = record_keys_array(verified(rdir, "records.bin", rm))
    n_fresh = len(r_keys)
    # the spec stream: prev nz.run ⊕ prev unknown.run ⊕ g0.drivers (sorted, disjoint)
    specs = Peek(heapq.merge(_iter_drivers(verified(prev_slice, "nz.run", pm), "nz.run"),
                             _iter_drivers(verified(prev_slice, "unknown.run", pm), "unknown.run"),
                             _iter_drivers(verified(rdir, "g0.drivers", rm), "g0.drivers"),
                             key=lambda t: t[0]))
    # values accepted this barrier for my digests: C1..CG, tail, elim (each file sorted by digest)
    sources = [(lay.C(g, oo), "C", oo) for g in range(1, G + 1) for oo in range(N)]
    sources.append((lay.tail(), "tail", None))
    if lay.elim():
        sources.append((lay.elim(), "elim", None))
    val_iters = []
    consumed_parts = []
    for src, kind_, oo in sources:
        m = lay.load(src)
        if "values.tab" in files_of(m):
            val_iters.append(((d, s) for d, s in dec_values(verified(src, "values.tab", m)) if owner(d) == o))
        if kind_ == "C" and oo == o:
            consumed_parts.append(keys_array(verified(src, "consumed.keys", m)))
        if kind_ == "tail":
            consumed_parts.append(keys_array(verified(src, f"owner{o}.keys", m)))
    vals = Peek(heapq.merge(*val_iters, key=lambda t: t[0]))
    # the new blocked set: C_G's next_blocked minus the tail's consumed keys of my range
    cg = lay.C(G, o)
    cm = lay.load(cg)
    consumed_arr = np.sort(np.concatenate(consumed_parts)) if consumed_parts else np.frombuffer(b"", dtype="S16")
    consumed_raw = consumed_arr.tobytes()
    if len(np.unique(consumed_arr)) != len(consumed_arr):
        raise ShardRefusal(f"K owner {o}: a key consumed twice; refuse.")
    nb = [(k, p, r) for k, p, r in iter_records(verified(cg, "next_blocked.bin", cm))
          if not contains_sorted(consumed_arr, consumed_raw, k)]
    nb_keys = np.frombuffer(b"".join(k for k, _p, _r in nb), dtype="S16")
    # key conservation: consumed ⊎ new blocked == R keys ⊎ prev blocked (sorted-run equality, all unique)
    lhs = np.sort(np.concatenate([consumed_arr, nb_keys])) if len(consumed_arr) + len(nb_keys) else consumed_arr
    rhs_ = np.sort(np.concatenate([r_keys, prev_blocked_keys])) if n_fresh + len(prev_blocked_keys) else r_keys
    if len(lhs) != len(rhs_) or not np.array_equal(lhs, rhs_) or len(np.unique(lhs)) != len(lhs):
        raise ShardRefusal(f"K owner {o}: key conservation failed ({len(lhs)} vs {len(rhs_)}); refuse.")
    # the new registry: prev ∪ g0 in digest order, U -> V where valued; the driver runs by merge
    disc_here = disc_of(tag)
    tab, heap = bytearray(), bytearray()
    registered = bytearray()
    nz_out, unk_out, new_nz = bytearray(), bytearray(), []
    n_rows = n_val = n_nz = n_unk = n_new_values = n_new_unknown = 0
    a_it, b_it = Peek(_iter_registry(reg)), Peek(_iter_registry(g0))
    while a_it.head is not None or b_it.head is not None:
        if b_it.head is None or (a_it.head is not None and a_it.head[0] < b_it.head[0]):
            e = a_it.head
            a_it.head = next(a_it.it, None)
            was_prev = True
        elif a_it.head is None or b_it.head[0] < a_it.head[0]:
            e = b_it.head
            b_it.head = next(b_it.it, None)
            was_prev = False
        else:
            raise ShardRefusal(f"K owner {o}: digest {a_it.head[0].hex()[:12]} both in the registry and in g0; refuse.")
        d, code, disc, rnd, s = e
        if owner(d) != o:
            raise ShardRefusal(f"K owner {o}: digest {d.hex()[:12]} of owner {owner(d)} in my slice; refuse.")
        if not was_prev and code == U:
            n_new_unknown += 1              # a new registration with status unknown (the dry-round rule)
        spec_e = specs.advance_to(d)
        val_e = vals.advance_to(d)
        if val_e is not None:
            if vals.head is not None and vals.head[0] == d:
                raise ShardRefusal(f"K owner {o}: digest {d.hex()[:12]} valued twice this barrier; refuse.")
            if code != U:
                raise ShardRefusal(f"K owner {o}: a value for a non-U digest {d.hex()[:12]}; refuse.")
            code, s = V, val_e[1]
            n_new_values += 1
            if Fraction(s) != 0:
                new_nz.append(d)
        elif not was_prev and code == I and s != "0":
            new_nz.append(d)
        if s is not None:
            sb = s.encode()
            off, ln = len(heap), len(sb)
            heap += sb
        else:
            off, ln = 0, 0
        tab += REG.pack(d, code, disc, rnd, off, ln)
        registered += d
        n_rows += 1
        if code == V:
            n_val += 1
        if code in (I, V) and spec_e is not None:
            nonzero = (s != "0") if code == I else (Fraction(s) != 0)
            if nonzero:
                nz_out += encode_driver(d, spec_e[1])
                n_nz += 1
        if code == U and spec_e is not None:
            unk_out += encode_driver(d, spec_e[1])
            n_unk += 1
    if vals.head is not None:
        raise ShardRefusal(f"K owner {o}: a value for a digest not in my registry ({vals.head[0].hex()[:12]}); refuse.")
    # the spec of a new_nz digest: from the runs (a second pass over the small list)
    spec_of = {}
    if new_nz:
        want = set(new_nz)
        for buf, what in ((verified(prev_slice, "nz.run", pm), "nz.run"), (verified(prev_slice, "unknown.run", pm), "unknown.run"),
                          (verified(rdir, "g0.drivers", rm), "g0.drivers")):
            for d, spec in _iter_drivers(buf, what):
                if d in want:
                    spec_of[d] = spec
    new_nz = sorted(set(new_nz))
    dropped_arr = sorted_unique_keys([prev_dropped, g0_dropped])
    if len(dropped_arr) != len(prev_dropped) + len(g0_dropped):
        raise ShardRefusal(f"K owner {o}: a dropped key inserted twice; refuse.")
    opened_arr = np.sort(np.concatenate([prev_opened, r_keys])) if len(prev_opened) + n_fresh else prev_opened
    if len(np.unique(opened_arr)) != len(opened_arr):
        raise ShardRefusal(f"K owner {o}: an opened key opened twice; refuse.")
    outdir = lay.outdir("K", o)
    os.makedirs(outdir, exist_ok=lay.executor)
    files = {"registry.tab": pub(outdir, "registry.tab", bytes(tab), n_rows),
             "registry.heap": pub(outdir, "registry.heap", bytes(heap), 1 if heap else 0),
             "registered.keys": pub(outdir, "registered.keys", bytes(registered), n_rows),
             "dropped.keys": pub(outdir, "dropped.keys", dropped_arr.tobytes(), int(len(dropped_arr))),
             "opened.keys": pub(outdir, "opened.keys", opened_arr.tobytes(), int(len(opened_arr))),
             "blocked.bin": pub(outdir, "blocked.bin", enc_records(nb), len(nb)),
             "nz.run": pub(outdir, "nz.run", bytes(nz_out), n_nz),
             "unknown.run": pub(outdir, "unknown.run", bytes(unk_out), n_unk),
             "new_nz.run": pub(outdir, "new_nz.run", b"".join(encode_driver(d, spec_of.get(d, b"")) for d in new_nz), len(new_nz))}
    lay.finish(outdir, "K", files,
               {"n_registered": n_rows, "n_dropped": int(len(dropped_arr)),
                "n_opened": int(len(opened_arr)), "n_blocked": len(nb), "n_val": n_val,
                "n_nonzero": n_nz, "n_unknown": n_unk, "new_unknown": n_new_unknown,
                "new_nz": len(new_nz), "fresh": n_fresh, "new_values": n_new_values,
                "consumed_this_barrier": int(len(consumed_arr))},
               {"owner": o, "owner_state_version": OWNER_STATE_VERSION,
                "proofs": {"key_conservation": True, "value_conservation": True}},
               time.time() - t0)
    return n_rows, len(nb)


# ------------------------------------------------------------------ the elimination step (det_elim, T2_DESIGN v4 section 4.3)

def run_elim(run, b, N, prev_slices, f_coef=200_000_000, b_max=2 << 30):
    """The standalone form."""
    return _run_elim(ConvLayout(run, b, N, dict(enumerate(prev_slices))), N, f_coef, b_max)


def _run_elim(lay, N, f_coef=200_000_000, b_max=2 << 30):
    """The gathered elimination: every owner's blocked rows (the residual
    system), the view for the valued members, today's `_eliminate` rule
    (rows in sorted key order, smallest-digest pivot, Fraction) with a
    write-through overlay, PROSPECTIVE ceilings on the live coefficients and
    bytes checked after every 64 eliminations within a row and before the
    next expansion, and publish_value's semantics at publication (U -> V
    once; an equal repeat is a no-op; an unequal one a refusal).
    -> (published {d: Fraction}, stats). Partial against section 4.3
    (no F_bytes accounting, no headroom guard) -- an 8.2 item."""
    t0 = time.time()
    view = View(N)
    rows = {}
    for o in range(N):
        pv = lay.prev(o)
        pm = lay.load(pv)
        view.regs[o] = Registry(verified(pv, "registry.tab", pm), verified(pv, "registry.heap", pm))
        for k, p, r in iter_records(verified(pv, "blocked.bin", pm)):
            if k in rows:
                raise ShardRefusal("elim: duplicate key across owners")
            rows[k] = (p, r)
    gathered_bytes = sum(16 + 24 * len(p) + len(r) for p, r in rows.values())
    if gathered_bytes > b_max:
        raise ShardRefusal(f"elim: the residual is {gathered_bytes} B > B_max {b_max}; STOP.")
    overlay = {}

    def value_of(d):
        v = overlay.get(d)
        if v is not None:
            return v
        return view.value_of(d)
    pivot_of = {}
    live_coef = 0
    unknowns = set()
    n_checks = 0

    def _check(extra):
        nonlocal n_checks
        n_checks += 1
        if live_coef + extra > f_coef:
            raise ShardRefusal(f"elim: live coefficients {live_coef + extra} > F_coef {f_coef}; STOP.")
    for fkey in sorted(rows):
        pairs, rhs = rows[fkey]
        row = {}
        acc = view.frac(rhs)
        for d, a in pairs:
            v = value_of(d)
            if v is not None:
                acc -= v / a
            else:
                row[d] = row.get(d, Fraction(0)) + Fraction(1, a)
                unknowns.add(d)
        n_elim = 0
        for piv, (prow, prhs) in pivot_of.items():
            if piv in row:
                fac = row.pop(piv)
                _check(len(row) + len(prow))              # prospective: the expansion about to happen
                for j, c in prow.items():
                    row[j] = row.get(j, Fraction(0)) - fac * c
                    if row[j] == 0:
                        del row[j]
                acc -= fac * prhs
                n_elim += 1
                if n_elim % 64 == 0:
                    _check(len(row))
        if not row:
            if acc != 0:
                raise ShardRefusal("elim: inconsistent residual row")
            continue
        piv = min(row)
        fac = row.pop(piv)
        _check(len(row))
        pivot_of[piv] = ({j: c / fac for j, c in row.items()}, acc / fac)
        live_coef += len(row)
    changed = True
    while changed:
        changed = False
        for piv, (prow, prhs) in list(pivot_of.items()):
            if all(value_of(j) is not None for j in prow):
                v = prhs - sum(prow[j] * value_of(j) for j in prow)
                overlay[piv] = v
                live_coef -= len(prow)
                del pivot_of[piv]
                changed = True
    # publication: publish_value's semantics
    published, equal_repeats = {}, 0
    for d, v in overlay.items():
        old = view.value_of(d)
        if old is not None:
            if old != v:
                raise ShardRefusal(f"elim: {d.hex()[:12]} valued {old}, the elimination says {v}; refuse.")
            equal_repeats += 1
            continue
        published[d] = v
    outdir = lay.outdir("elim")
    os.makedirs(outdir, exist_ok=lay.executor)
    files = {"values.tab": pub(outdir, "values.tab", enc_values(sorted((d, str(v)) for d, v in published.items())), len(published))}
    stats = {"rows": len(rows), "unknowns": len(unknowns), "pivots_left": len(pivot_of), "published": len(published),
             "equal_repeats": equal_repeats, "gathered_bytes": gathered_bytes, "ceiling_checks": n_checks,
             "wall_s": round(time.time() - t0, 3)}
    lay.finish(outdir, "elim", files, stats, {}, time.time() - t0)
    return published, stats


# ------------------------------------------------------------------ the injection step (pipeline_completion C-1)

def parse_inject_values(text, where="--inject-values"):
    """The prototype's `--inject-values` parser, verbatim in its semantics
    (`pipeline_prototype.main`, review round 19): rows `<hex digest>\t<rational>`,
    blank lines skipped, a malformed row or a digest repeated with a different
    value is a refusal (never a pick); -> ({digest: Fraction}, fingerprint),
    the fingerprint being blake2b-8 of the sorted (hex, str(value)) pairs --
    the same bytes the prototype folds into its config tuple, so a file's
    identity is one string in both modes."""
    import hashlib
    m = {}
    for ln, l in enumerate(text.splitlines(), start=1):
        if not l.strip():
            continue
        try:
            hx, vs = l.split("\t")
            d, v = bytes.fromhex(hx.strip()), Fraction(vs.strip())
        except (ValueError, ZeroDivisionError) as e:      # `1/0` is a ZeroDivisionError, not a ValueError
            raise ShardRefusal(f"{where}:{ln}: malformed row ({l!r}) -- expected "
                               f"'<hex digest>\\t<rational>' ({e}); refuse.")
        if len(d) != 16:
            raise ShardRefusal(f"{where}:{ln}: digest {hx.strip()!r} is not 16 bytes; refuse.")
        if d in m and m[d] != v:
            raise ShardRefusal(f"{where}:{ln}: digest {d.hex()[:12]} appears twice with "
                               f"different values ({m[d]} then {v}) -- refuse rather than pick.")
        m[d] = v
    fp = hashlib.blake2b(repr(sorted((d.hex(), str(v)) for d, v in m.items())).encode(),
                         digest_size=8).hexdigest()
    return m, fp


def run_inject(run, b, N, prev_slices, payload):
    """The standalone form (tests): the convention layout of `<run>/<b>`."""
    return _run_inject(ConvLayout(run, b, N, dict(enumerate(prev_slices))), N, payload)


def _run_inject(lay, N, payload):
    """C-1: publish the injection file's (digest, value) pairs as a
    generation-0 value layer (`values.tab`, the elimination's role) for the
    drain barrier that follows, with the prototype's semantics at
    determination entry (`pipeline_prototype` ~4979): a digest the run has
    NOT discovered is skipped and counted (the DT-less pair lives outside the
    pipeline state); a discovered UNDETERMINED digest is published; a
    discovered digest already valued (inherit, zero, or determined) with the
    SAME value is an equal repeat, a no-op; with a DIFFERENT value it is a
    refusal -- an injection may close the free unknowns, never overrule the
    rules. The file is consumed through a descriptor opened O_NOFOLLOW,
    hashed against the payload's binding first, and its parsed fingerprint
    must be the one the coordinator put in the run identity."""
    t0 = time.time()
    fb = payload["file"]
    try:
        fd = os.open(fb["path"], os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise ShardRefusal(f"inject: cannot open {fb['path']} ({e}); refuse.")
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ShardRefusal(f"inject: {fb['path']} is not a regular file; refuse.")
        raw = b"".join(iter(lambda: os.read(fd, 1 << 22), b""))
    finally:
        os.close(fd)
    got = sha256_bytes(raw)
    if (got, len(raw)) != (fb["sha256"], fb["bytes"]):
        raise ShardRefusal(f"inject: {fb['name']} hashes to {got[:16]} ({len(raw)} B), the task binds "
                           f"{fb['sha256'][:16]} ({fb['bytes']} B); refuse.")
    try:
        text = raw.decode()
    except UnicodeDecodeError as e:          # review round 1 (LOW 5): a named refusal, not a traceback
        raise ShardRefusal(f"inject: {fb['name']} is not UTF-8 text ({e}); refuse.")
    inj, fp = parse_inject_values(text, where=f"inject {fb['name']}")
    if fp != payload["fingerprint"]:
        raise ShardRefusal(f"inject: the file parses to fingerprint {fp}, the run identity carries "
                           f"{payload['fingerprint']}; refuse.")
    view = View(N)
    dropped = []
    for o in range(N):
        pv = lay.prev(o)
        pm = lay.load(pv)
        view.regs[o] = Registry(verified(pv, "registry.tab", pm), verified(pv, "registry.heap", pm))
        # review round 2 on barrier_floor (HIGH 1): with the zero registry off, a graph
        # the ORACLE decided zero at discovery is not in the registry -- only its digest
        # in `dropped.keys` -- and it is a DISCOVERED, VALUED zero, not an undiscovered
        # digest: an injection of 0 for it is an equal repeat, anything else a conflict
        draw = verified(pv, "dropped.keys", pm)
        dropped.append((keys_array(draw), bytes(draw)))
    published, equal_repeats, skipped = {}, 0, 0
    for d, v in sorted(inj.items()):
        e = view.lookup(d)
        if e is None:
            o = view.owner(d)
            if contains_sorted(dropped[o][0], dropped[o][1], d):
                if v == 0:
                    equal_repeats += 1
                    continue
                raise ShardRefusal(f"inject: {d.hex()[:12]} is a dropped (zero) graph of the run, "
                                   f"the injection says {v}; refuse.")
            skipped += 1                       # undiscovered: outside the pipeline state
            continue
        if e[0] == "z":
            old = Fraction(0)
        elif e[1] is None:
            old = None
        else:
            old = view.frac(e[1])
        if old is None:
            published[d] = v
        elif old == v:
            equal_repeats += 1
        else:
            raise ShardRefusal(f"inject: {d.hex()[:12]} is valued {old} by the run "
                               f"({'inherit' if e[0] == 'i' else 'zero' if e[0] == 'z' else 'determined'}), "
                               f"the injection says {v}; refuse.")
    outdir = lay.outdir("inject")
    os.makedirs(outdir, exist_ok=lay.executor)
    files = {"values.tab": pub(outdir, "values.tab",
                               enc_values(sorted((d, str(v)) for d, v in published.items())), len(published))}
    stats = {"rows": len(inj), "published": len(published), "equal_repeats": equal_repeats,
             "skipped_undiscovered": skipped, "fingerprint": fp, "wall_s": round(time.time() - t0, 3)}
    lay.finish(outdir, "inject", files, stats, {}, time.time() - t0)
    return published, stats


def parked_residuals(rows, value_of):
    """l13_memory LI: the residual of every parked (blocked) record whose members are all valued under
    `value_of` (-> Fraction | None), in the elimination's convention (rhs minus the sum of v / a).
    -> [(key, residual)] over the records it closes; a record with an unvalued member is skipped."""
    out = []
    for k, pairs, rhs in rows:
        acc = Fraction(rhs)
        for d, a in pairs:
            v = value_of(d)
            if v is None:
                break
            acc -= v / a
        else:
            out.append((k, acc))
    return out


def check_injection(slices, N, inj, what="--late-inject"):
    """l13_memory LI (evidence/li/PREREG_LI.md): the late injection's DRY RUN, in the coordinator,
    before its barrier issues any task -- a task issued with a file binds the round to that file, so a
    refusal after issuance would leave a run no corrected file can resume. `slices`: [(dir, manifest)]
    per owner, the current K slices; `inj`: {digest: Fraction}. Refuses what the inject task refuses (a
    value against a valued or dropped graph) and what the drain would refuse: a parked record whose
    members are all valued once the pairs are published, with a nonzero residual (`_task_C`'s
    "inconsistent record"). -> stats."""
    view = View(N)
    dropped, rows = [], []
    for o, (pv, pm) in enumerate(slices):
        view.regs[o] = Registry(verified(pv, "registry.tab", pm), verified(pv, "registry.heap", pm))
        draw = verified(pv, "dropped.keys", pm)
        dropped.append((keys_array(draw), draw))
        rows.extend(iter_records(verified(pv, "blocked.bin", pm)))
    published, equal_repeats, skipped = {}, 0, 0
    for d, v in sorted(inj.items()):
        e = view.lookup(d)
        if e is None:
            o = view.owner(d)
            if contains_sorted(dropped[o][0], dropped[o][1], d):
                if v == 0:
                    equal_repeats += 1
                    continue
                raise ShardRefusal(f"{what}: {d.hex()[:12]} is a dropped (zero) graph of the run, the file says {v}; refuse.")
            skipped += 1
            continue
        old = Fraction(0) if e[0] == "z" else (None if e[1] is None else view.frac(e[1]))
        if old is None:
            published[d] = v
        elif old != v:
            raise ShardRefusal(f"{what}: {d.hex()[:12]} is valued {old} by the run, the file says {v}; refuse.")
        else:
            equal_repeats += 1

    def value_of(d):
        v = published.get(d)
        if v is not None:
            return v
        try:
            return view.value_of(d)
        except KeyError:
            raise ShardRefusal(f"{what}: a parked record names {d.hex()[:12]}, which no owner registers; refuse.")
    closed = parked_residuals(((k, p, view.frac(r)) for k, p, r in rows), value_of)
    bad = [(k, r) for k, r in closed if r != 0]
    if bad:
        raise ShardRefusal(f"{what}: the run's parked record {bad[0][0].hex()[:12]} would have every member valued "
                           f"with a residual of {bad[0][1]} ({len(bad)} such record(s)); the drain would refuse it. Refuse.")
    return {"rows": len(inj), "to_publish": len(published), "equal_repeats": equal_repeats,
            "skipped_undiscovered": skipped, "parked_records": len(rows), "parked_closed": len(closed)}


# ------------------------------------------------------------------ task X (certify per owner)

def segment_entries(run, o):
    """Owner o's segments from the ledger-bound index, in the index's order."""
    segidx = json.loads(read_bytes(os.path.join(run, "segments", "index.json")))
    return [e for e in segidx["segments"] if e["owner"] == o]


def open_segment(run, e):
    d, name = os.path.split(os.path.join(run, e["path"]))
    return open_mapped(d, name, e["sha"], e["bytes"], f"segment {e['path']}")


def task_X(run, o, N, final_slice, truth_loop=None):
    """The standalone form: the final slices are `<dir>/owner<oo>`."""
    base = os.path.dirname(final_slice)
    lay = ConvLayout(run, "", N, {oo: os.path.join(base, f"owner{oo}") for oo in range(N)})
    return _task_X(lay, o, N, truth_loop)


def _task_X(lay, o, N, truth_loop=None):
    """Owner o's certify: its segments k-way merged in key order (from the
    ledger-bound segment index, each opened through the descriptor-held
    verification), the residual audit, the union check against opened.keys
    in lockstep, the complete truth comparison against the packed shipped
    loop-L file (T2_DESIGN v4 section 6.1), and its emit rows -- all streaming."""
    t0 = time.time()
    owner = owner_of(N)
    view = View(N)
    regs = []
    for oo in range(N):
        sl = lay.prev(oo)
        km = lay.load(sl)
        reg = Registry(verified(sl, "registry.tab", km), verified(sl, "registry.heap", km))
        view.regs[oo] = reg
        regs.append(reg)
    final_slice = lay.prev(o)
    km = lay.load(final_slice)
    opened = verified(final_slice, "opened.keys", km)
    dropped = verified(final_slice, "dropped.keys", km)
    reg = regs[o]
    entries = lay.segments(o)
    runs = []
    for e in entries:
        d_, name = os.path.split(lay.resolve(e))
        runs.append(iter_records(open_mapped(d_, name, e["sha"], e["bytes"], f"segment {e['path']}")))
    merged = heapq.merge(*runs, key=lambda r: r[0])
    last = None
    n_rec = n_resid = 0
    n_opened = len(opened) // 16
    for key, pairs, rhs in merged:
        if key == last:
            raise ShardRefusal(f"X owner {o}: duplicate key {key.hex()[:12]} across segments; refuse.")
        last = key
        if n_rec >= n_opened or opened[16 * n_rec:16 * n_rec + 16] != key:
            raise ShardRefusal(f"X owner {o}: the union of my segments' keys != my opened.keys at record {n_rec}; refuse.")
        acc = view.frac(rhs)
        for d, a in pairs:
            v = view.value_of(d)
            if v is None:
                raise ShardRefusal(f"X owner {o}: undetermined member {d.hex()[:12]} at certification; refuse.")
            acc -= v / a
        if acc != 0:
            n_resid += 1
        n_rec += 1
    if n_rec != n_opened:
        raise ShardRefusal(f"X owner {o}: {n_rec} records in my segments, {n_opened} opened keys; refuse.")
    outdir = lay.outdir("X", o)
    os.makedirs(outdir, exist_ok=lay.executor)
    # the emit rows (today's format), registry ∪ dropped in digest order, streamed
    emit_out = StreamOut(outdir, "emit.tsv")
    n_lines = 0
    try:
        j, nd = 0, len(dropped) // 16
        for i in range(reg.n):
            d = reg.digest(i)
            code, sv = reg.entry(i)
            while j < nd and dropped[16 * j:16 * j + 16] < d:
                emit_out.write(f"{dropped[16 * j:16 * j + 16].hex()}\tzero\t0\n".encode())
                j += 1
                n_lines += 1
            if code == I:
                emit_out.write(f"{d.hex()}\tinherit\t{sv}\n".encode())
            elif code == Z:
                emit_out.write(f"{d.hex()}\tzero\t0\n".encode())
            else:
                emit_out.write(f"{d.hex()}\tunknown\t{'?' if sv is None else sv}\n".encode())
            n_lines += 1
        while j < nd:
            emit_out.write(f"{dropped[16 * j:16 * j + 16].hex()}\tzero\t0\n".encode())
            j += 1
            n_lines += 1
        emit_meta = emit_out.close()
    except BaseException:
        emit_out.abort()
        raise
    # the truth comparison
    truth = None
    if truth_loop is not None:
        from packed_input import TruthIndex
        from bootstrap_rules.highlights import highlight_orbits
        tx = TruthIndex(truth_loop)
        wrong = wrong_dropped = unmapped = 0
        for i in range(reg.n):
            d = reg.digest(i)
            code, sv = reg.entry(i)
            row = tx.find(d)
            if row < 0:
                unmapped += 1
                continue
            v = Fraction(0) if code == Z else view.frac(sv) if sv is not None else None
            if v is None or v != tx.coeff(row):
                wrong += 1
        for jj in range(len(dropped) // 16):
            d = dropped[16 * jj:16 * jj + 16]
            row = tx.find(d)
            if row < 0:
                unmapped += 1
                continue
            if tx.coeff(row) != 0:
                wrong += 1
                wrong_dropped += 1
        lo, hi = owner_bounds(o, N)
        missing_nz = []
        dr_arr = keys_array(dropped)
        for d, row in tx.range(lo, hi):
            if tx.coeff(row) == 0:
                continue
            if reg.find(d) >= 0 or contains_sorted(dr_arr, dropped, d):
                continue
            missing_nz.append((d, row))
        missing_bad = [d.hex() for d, row in missing_nz
                       if highlight_orbits(tx.pk.fgraphs[row], "double_triangle")[1]]
        truth = {"identity": tx.identity, "wrong": wrong, "wrong_dropped": wrong_dropped, "unmapped": unmapped,
                 "missing_nz": len(missing_nz), "missing_bad": len(missing_bad), "missing_bad_digests": missing_bad[:20]}
    files = {"emit.tsv": {**emit_meta, "count": n_lines}}
    lay.finish(outdir, "X", files,
               {"records": n_rec, "residual_nonzero": n_resid, "segments": len(entries), "emit_rows": n_lines, **view.stats()},
               {"owner": o, "final_slice": {"dir": final_slice, "sha": lay.bound_sha(final_slice)},
                "segment_index_sha": lay.segments_identity(), "truth": truth},
               time.time() - t0)
    return n_rec, n_resid


GENESIS_FILES = ("registry.tab", "registry.heap", "registered.keys", "dropped.keys",
                 "opened.keys", "blocked.bin", "nz.run", "unknown.run", "new_nz.run")


def genesis_manifest(o, N):
    """Owner o's genesis manifest BY CONSTRUCTION -- every file empty, every
    counter 0 -- so that its sha can be computed without reading the directory
    (barrier_floor N-1: genesis used to be trusted because it existed)."""
    # "count" too, so a genesis slice's manifest has the SAME file schema as a K
    # attempt's (F-4 reads counts from it: `files_of(...)["known.keys"]["count"]`)
    empty = {"sha": sha256_bytes(b""), "bytes": 0, "count": 0}
    return {"kind": "K", "barrier": "genesis", "owner": o, "N": N,
            "owner_state_version": OWNER_STATE_VERSION,
            "files": {n: dict(empty) for n in GENESIS_FILES},
            "counters": {"n_registered": 0, "n_dropped": 0, "n_opened": 0,
                         "n_blocked": 0, "n_val": 0}}


def genesis_manifest_sha(o, N):
    return sha256_bytes(_shd.json_dumps_canonical(genesis_manifest(o, N)).encode())


def genesis(run, N):
    """Empty slices for every owner."""
    gdir = os.path.join(run, "genesis", "K")
    for o in range(N):
        d = os.path.join(gdir, f"owner{o}")
        os.makedirs(d, exist_ok=False)
        files = {n: pub(d, n, b"", 0) for n in GENESIS_FILES}
        m = genesis_manifest(o, N)
        if files != m["files"]:
            raise ShardRefusal(f"genesis: owner {o}'s published files {sorted(files)} do not match the constructed "
                               f"manifest the coordinator binds; refuse.")
        publish_manifest(d, m)
    return gdir


# ------------------------------------------------------------------ the executor entry (T2 point 3)

def run_owner_task(kind, phase, o, N, lay, payload):
    """`sharded.owner_task`'s call: run task kind `kind` for owner o over the
    bound layout; -> {"files", "counters", "extra", "wall_s"}."""
    if kind == "R":
        if payload.get("allow_unjustified"):
            raise ShardRefusal("owner task R: allow_unjustified is not accepted inside the integrated pipeline; refuse.")
        _task_R(lay, o, N, payload["tag"], int(payload.get("round", 0)), False)
    elif kind in ("C1", "C"):
        _task_C(lay, o, N, int(payload["generation"]))
    elif kind == "tail":
        _run_tail(lay, N, int(payload["generation"]), empty=bool(payload.get("empty")))
    elif kind == "K":
        _task_K(lay, o, N, int(payload["generation"]), payload["tag"])
    elif kind == "elim":
        _run_elim(lay, N)
    elif kind == "inject":
        _run_inject(lay, N, payload)
    elif kind == "X":
        _task_X(lay, o, N, payload.get("truth"))
    else:
        raise ShardRefusal(f"unknown owner task kind {kind}")
    return lay.result


# ------------------------------------------------------------------ CLI (one task per process)

def main(argv):
    kind = argv[0]
    opt = dict((a[2:].split("=", 1) if "=" in a else (a[2:], "1")) for a in argv[1:] if a.startswith("--"))
    run, N = opt["run"], int(opt["N"])
    if kind == "R":
        n = task_R(run, opt["barrier"], int(opt["owner"]), N, opt["prev"],
                   allow_unjustified=opt.get("allow-unjustified") == "1")
        print(json.dumps({"R": n}))
    elif kind == "C":
        prev = opt["prev"].split(",")
        a, p = task_C(run, opt["barrier"], int(opt["owner"]), N, int(opt["gen"]), prev)
        print(json.dumps({"accepted": a, "proposals": p}))
    elif kind == "tail":
        prev = opt["prev"].split(",")
        print(json.dumps(dict(zip(("records_in", "values", "parked"), run_tail(run, opt["barrier"], N, int(opt["gen"]), prev, empty=opt.get("empty") == "1")))))
    elif kind == "elim":
        prev = opt["prev"].split(",")
        pub, st = run_elim(run, opt["barrier"], N, prev)
        print(json.dumps(st))
    elif kind == "X":
        n, r = task_X(run, int(opt["owner"]), N, opt["final"], int(opt["truth"]) if "truth" in opt else None)
        print(json.dumps({"records": n, "residual_nonzero": r}))
    elif kind == "K":
        r, nb = task_K(run, opt["barrier"], int(opt["owner"]), N, int(opt["gen"]), opt["prev"], opt["tag"])
        print(json.dumps({"registered": r, "blocked": nb}))
    else:
        raise SystemExit(f"unknown task kind {kind}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
