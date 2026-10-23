#!/usr/bin/env python
"""M12-P — the loop-(L-1) dataset as flat bytes instead of Python objects.

WHY. When `P(L)` forks its worker pool, Linux shares the parent's pages
copy-on-write. But CPython keeps the refcount inside the object header, so
merely READING an f-graph writes to its page and un-shares it — and f-graphs
are scattered across the heap, so one 4 KiB page carries objects belonging to
many workers at once. M12-4a's own census died of exactly this at 391 GiB
(job 23942512).

The repo already knows this failure mode. `pack_spec`'s docstring in
scripts/pipeline_prototype.py says the tuple-of-tuples representation "is what
made the 96-proc fork COW explode at L = 11", and the pipeline packs the graphs
it DISCOVERS. It never packed the graphs it READS, because `load_loop` builds
rich Python objects and at L <= 11 that costs 4.7 GiB and nobody noticed.

At L = 12 it costs ~215 GiB (M12-1, measured: 10.26 KiB per f-graph for
`dlm1` + `idx_prev`). Packed it is ~89 B.

WHAT THE PIPELINE ACTUALLY NEEDS from the dataset — checked against every use
site in pipeline_prototype.py, and it is a short list:
    dlm1.fgraphs[i]   (_d0_job, _pull_job)
    dlm1.coeffs[i]    (four sites)
    len(dlm1)
`row_of` is never touched. So the packed form has to serve exactly that.

LAYOUT. One file, mmapped, no Python objects for the bulk:
    magic | loop | n | 4 offset/array sections
    specs   : pack_spec bytes per graph (1 + 3 per edge), concatenated
    rots    : the clockwise rotation system, length-prefixed per vertex
    coeffs  : ONE BYTE per graph, the rank of its character in PACKED_COEFF_CHARS (70)
    digests : 16 B per graph, in graph order (the cert digest)
Rebuilding an FGraph from a slice allocates only that graph, in the worker's
own heap, transiently — which is what `_survey_job` and `_open_job` already do
with the pipeline's own packed specs.

Usage:
    python scripts/packed_input.py build 10        # convert loop 10
    python scripts/packed_input.py verify 10       # round-trip vs load_loop
    python scripts/packed_input.py build-index 10  # loop_10.idx, the digest -> row sidecar

The SIDECAR `loop_<L>.idx` (`build_index`: the digests sorted ‖ their rows,
bound to the packed file by the sha256 of its digest region) serves two
readers: `TruthIndex` (the certify task's loop-L truth by digest) and, since
barrier_floor F-1 (2026-09-22), `PackedIndex` = the pipeline's `idx_prev`
over loop L-1 -- a searchsorted lookup over the mmapped file in place of a
Python dict over every loop-(L-1) digest that each producer task used to
rebuild at startup (22 M entries, 2.9 GiB and ~19 s per task at L = 12;
65 GiB at L = 13). `ensure_index` builds it when absent.
"""
import mmap
import os
import struct
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
ROOT = Path(__file__).resolve().parents[1]
# M12-D.2: overridable so a test can build an ENGINE-MATCHED packed input
# under its own tmp_path (the suite runs under both engines, and a packed
# file is engine-specific). Pinned into every shard task (sharded.py
# PINNED_ENV): the shards must read the same directory the coordinator
# bound by content.
# l13_memory M-5: the packed files of the COMPACT spec codec live in their own
# directory (magic PKLOOP02); the PKLOOP01 files stay in `LEGACY_DIR`, which the
# worktrees frozen before M-5 still read (`convert` makes one from the other).
PACKED_DIR = Path(os.environ.get("BOOTSTRAP_RULES_PACKED_DIR")
                  or (ROOT / "data" / "packed_loops_c1"))
LEGACY_DIR = ROOT / "data" / "packed_loops"

MAGIC = b"PKLOOP02"            # 01: the triplet spec form, before l13_memory M-5
LEGACY_MAGIC = b"PKLOOP01"
# l13_memory NZ (evidence/nz/PREREG_NZ.md): the same layout holding only the NONZERO
# rows of a loop, in their dataset order -- the input P(L) needs, since a zero
# coefficient enters no equation. Its own directory, so `PACKED_DIR` (and the loop-L
# truth `TruthIndex` reads there) keeps the full files; pinned for the shards.
NZ_MAGIC = b"PKLNZ001"
NZ_DIR = Path(os.environ.get("BOOTSTRAP_RULES_PACKED_NZ_DIR")
              or (ROOT / "data" / "packed_loops_nz"))

# gpu_rewrite GR-12 (GR12_PREREG.md section 1): the packed coefficient table, FROZEN.
# A packed file's coefficient byte is the rank of its character in THIS string
# (= sorted(COEFF_DECODE) when it was written, 70 characters). It no longer
# reads COEFF_DECODE for the ranks, so the dataset alphabet's extension
# (fgraphs.COEFF_DECODE_EXT, the L = 13 values) cannot re-index an existing
# loop_*.pkl0; tests/test_fgraphs.py pins it.
PACKED_COEFF_CHARS = "!$'()*+-01234567ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz"

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_codec  # noqa: E402


def _pack_spec(n, adj_items):
    """Same encoding as pipeline_prototype.pack_spec (`spec_codec`)."""
    return spec_codec.pack(n, adj_items)


def _unpack_spec(sp):
    return spec_codec.unpack(sp)


def _pack_rot(rot):
    """rot = tuple of per-vertex clockwise neighbour tuples."""
    buf = bytearray([len(rot)])
    for nb in rot:
        buf.append(len(nb))
        buf.extend(nb)
    return bytes(buf)


def _unpack_rot(b):
    n = b[0]
    out = []
    off = 1
    for _ in range(n):
        k = b[off]
        off += 1
        out.append(tuple(b[off:off + k]))
        off += k
    return tuple(out)


def build(loop, data_dir=None, with_digests=True, procs=1):
    """Stream the parquet rows straight into the packed form.

    Never materializes the full Python dataset: that is the point, since at
    L = 12 materializing it is the ~215 GiB this milestone exists to remove.
    """
    from bootstrap_rules.fgraphs import COEFF_DECODE
    from bootstrap_rules.graph import fgraph_from_row
    from bootstrap_rules.datasets import iter_rows, split_numerators

    # COEFF_DECODE maps the dataset's coefficient CHARACTER to its value.
    # Index by the character's rank in the FROZEN table, so the byte written
    # here means the same thing on any later read (GR-12).
    chars = PACKED_COEFF_CHARS
    if len(chars) > 256:
        raise ValueError(f"{len(chars)} coefficient codes: the one-byte "
                         "index is unsound")
    code_of = {ch: i for i, ch in enumerate(chars)}

    specs, rots, cidx, digs = bytearray(), bytearray(), bytearray(), bytearray()
    spec_off, rot_off = [0], [0]
    n = 0
    if with_digests:
        from bootstrap_rules.canonical import cert_digest
        from bootstrap_rules.symmetry import graph_key

    for dial, coeff_str, nums_str in iter_rows(loop, data_dir):
        nums = split_numerators(nums_str)
        if len(nums) != len(coeff_str):
            raise ValueError(f"loop {loop}: {len(nums)} numerators vs "
                             f"{len(coeff_str)} coefficient chars")
        for num, ch in zip(nums, coeff_str):
            fg = fgraph_from_row(dial, num, keep_rotation=True)
            specs += _pack_spec(fg.n, sorted(fg.adj.items()))
            spec_off.append(len(specs))
            rots += _pack_rot(fg.rot)
            rot_off.append(len(rots))
            cidx.append(code_of[ch])
            if with_digests:
                digs += cert_digest(graph_key(fg)[0])
            n += 1

    PACKED_DIR.mkdir(parents=True, exist_ok=True)
    path = PACKED_DIR / f"loop_{loop}.pkl0"
    with open(path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<QQ", loop, n))
        blobs = [bytes(specs), bytes(rots), bytes(cidx), bytes(digs)]
        arrs = [struct.pack(f"<{n+1}Q", *spec_off),
                struct.pack(f"<{n+1}Q", *rot_off)]
        sizes = [len(b) for b in blobs] + [len(a) for a in arrs]
        fh.write(struct.pack("<6Q", *sizes))
        for b in blobs:
            fh.write(b)
        for a in arrs:
            fh.write(a)
    return path, n


def convert(src, dst):
    """l13_memory M-5: a PKLOOP01 file -> the same loop as a PKLOOP02 file. The
    spec region is re-encoded spec by spec (`spec_codec.legacy_unpack` ->
    `spec_codec.pack`) and its offsets recomputed; the rotations, the
    coefficient indices, the digests and the rotation offsets are copied byte
    for byte. Then VERIFIED through the reader: every graph (n, the adjacency
    in order, the rotation) and every coefficient equal to the source's, the
    digest region byte-identical (so the loop's `.idx`, which binds only that
    region, binds the new file). -> (n, {"src_bytes", "dst_bytes", "spec_src",
    "spec_dst", "fallback"}). Refuses an existing destination."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        raise SystemExit(f"{dst} exists: a packed file is never overwritten")
    with open(src, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        if mm[:8] != LEGACY_MAGIC:
            raise SystemExit(f"{src}: not a {LEGACY_MAGIC.decode()} file")
        loop, n = struct.unpack_from("<QQ", mm, 8)
        sizes = struct.unpack_from("<6Q", mm, 24)
        off, cuts = 24 + 48, []
        for s in sizes:
            cuts.append((off, off + s))
            off += s
        if off != len(mm):
            raise SystemExit(f"{src}: regions end at {off}, the file at {len(mm)}")
        so = memoryview(mm)[cuts[4][0]:cuts[4][1]].cast("Q")
        specs, new_off, fallback = bytearray(), [0], 0
        base = cuts[0][0]
        for i in range(n):
            nn, adj = spec_codec.legacy_unpack(mm[base + so[i]:base + so[i + 1]])
            c = spec_codec.pack(nn, list(adj.items()))
            fallback += c[0] == 0
            specs += c
            new_off.append(len(specs))
        so.release()
        tmp = dst.with_name(dst.name + f".tmp-{os.getpid()}")
        with open(tmp, "xb") as out:
            out.write(MAGIC)
            out.write(struct.pack("<QQ", loop, n))
            new_sizes = (len(specs), sizes[1], sizes[2], sizes[3], 8 * (n + 1), sizes[5])
            out.write(struct.pack("<6Q", *new_sizes))
            out.write(bytes(specs))
            for k in (1, 2, 3):
                out.write(mm[cuts[k][0]:cuts[k][1]])
            out.write(struct.pack(f"<{n + 1}Q", *new_off))
            out.write(mm[cuts[5][0]:cuts[5][1]])
            out.flush()
            os.fsync(out.fileno())
        # ---- verify through the reader before the name is published
        new = PackedLoop(tmp)
        old_rows = _LegacyRows(mm, cuts, n)
        try:
            if new.n != n or new.loop != loop:
                raise SystemExit(f"{tmp}: {new.n} graphs of loop {new.loop}, the source {n} of loop {loop}")
            if bytes(new._digs) != mm[cuts[3][0]:cuts[3][1]] or bytes(new._rots) != mm[cuts[1][0]:cuts[1][1]] \
                    or bytes(new._cidx) != mm[cuts[2][0]:cuts[2][1]]:
                raise SystemExit(f"{tmp}: a copied region differs from the source")
            for i in range(n):
                g = new.fgraphs[i]
                nn, adj, rot = old_rows.graph(i)
                if g.n != nn or list(g.adj.items()) != list(adj.items()) or g.rot != rot:
                    raise SystemExit(f"{tmp}: graph {i} differs from the source")
                if new.coeffs[i] != old_rows.coeff(new, i):
                    raise SystemExit(f"{tmp}: coefficient {i} differs from the source")
        except BaseException:
            os.unlink(tmp)
            raise
        finally:
            old_rows.release()
            new = None
        os.link(tmp, dst)
        os.unlink(tmp)
        return n, {"src_bytes": len(mm), "dst_bytes": dst.stat().st_size, "spec_src": sizes[0],
                   "spec_dst": len(specs), "fallback": fallback}
    finally:
        mm.close()


class _LegacyRows:
    """The source side of `convert`'s verification: a PKLOOP01 file's graphs
    decoded with the legacy codec, its coefficients by the same table."""

    def __init__(self, mm, cuts, n):
        self.mm, self.cuts, self.n = mm, cuts, n
        self.so = memoryview(mm)[cuts[4][0]:cuts[4][1]].cast("Q")
        self.ro = memoryview(mm)[cuts[5][0]:cuts[5][1]].cast("Q")

    def graph(self, i):
        b, r = self.cuts[0][0], self.cuts[1][0]
        nn, adj = spec_codec.legacy_unpack(self.mm[b + self.so[i]:b + self.so[i + 1]])
        return nn, adj, _unpack_rot(self.mm[r + self.ro[i]:r + self.ro[i + 1]])

    def coeff(self, new, i):
        return new._ctab[self.mm[self.cuts[2][0] + i]]

    def release(self):
        self.so.release()
        self.ro.release()


class _Specs:
    """dlm1.fgraphs[i] -> a freshly built FGraph, allocated in the caller."""

    def __init__(self, owner):
        self._o = owner

    def __len__(self):
        return self._o.n

    def __getitem__(self, i):
        from bootstrap_rules.graph import FGraph
        o = self._o
        if i < 0:
            i += o.n
        a, b = o._spec_off[i], o._spec_off[i + 1]
        nn, adj = _unpack_spec(o._specs[a:b])
        c, d = o._rot_off[i], o._rot_off[i + 1]
        return FGraph(nn, adj, rot=_unpack_rot(o._rots[c:d]))

    def __iter__(self):
        for i in range(self._o.n):
            yield self[i]


class _Coeffs:
    def __init__(self, owner):
        self._o = owner

    def __len__(self):
        return self._o.n

    def __getitem__(self, i):
        o = self._o
        if i < 0:
            i += o.n
        return o._ctab[o._cidx[i]]

    def __iter__(self):
        for i in range(self._o.n):
            yield self[i]


class PackedLoop:
    """A `load_loop` result whose bulk is mmapped bytes, not Python objects.

    Fork-safe by construction: reading a graph touches the mmap (no refcount
    in the mapped pages) and allocates one transient FGraph in the reader.
    """

    def __init__(self, path):
        from bootstrap_rules.fgraphs import COEFF_DECODE
        self._fh = open(path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        mm = self._mm
        if mm[:8] not in (MAGIC, NZ_MAGIC):
            raise ValueError(f"{path}: not a packed loop file")
        # l13_memory NZ: a PKLNZ001 file holds the nonzero rows only
        self.nonzero_only = mm[:8] == NZ_MAGIC
        self.loop, self.n = struct.unpack_from("<QQ", mm, 8)
        sizes = struct.unpack_from("<6Q", mm, 24)
        off = 24 + 48
        cuts = []
        for s in sizes:
            cuts.append((off, off + s))
            off += s
        self._specs = memoryview(mm)[cuts[0][0]:cuts[0][1]]
        self._rots = memoryview(mm)[cuts[1][0]:cuts[1][1]]
        self._cidx = memoryview(mm)[cuts[2][0]:cuts[2][1]]
        self._digs = memoryview(mm)[cuts[3][0]:cuts[3][1]]
        self._spec_off = memoryview(mm)[cuts[4][0]:cuts[4][1]].cast("Q")
        self._rot_off = memoryview(mm)[cuts[5][0]:cuts[5][1]].cast("Q")
        # the ONLY Python-object table, and it is 70 entries at every loop
        # order -- the frozen packed table, so this does not grow with the
        # loop. Same order as `build`.
        self._ctab = tuple(Fraction(COEFF_DECODE[ch])
                           for ch in PACKED_COEFF_CHARS)
        self._check_regions(path, sizes, off, len(mm))
        if self.nonzero_only:
            self._check_nonzero(path)
        self.fgraphs = _Specs(self)
        self.coeffs = _Coeffs(self)
        if len(self._digs):
            self._check_digest_convention(path)

    def _check_regions(self, path, sizes, end, nbytes):
        """The file's own STRUCTURE, validated at open (barrier_floor N-3;
        review round 3 on `barrier_floor`, a HIGH of the sidecar-rows class):
        the packed file's sha256 binds its BYTES to the task, and
        `verify_streaming` checks its SEMANTICS, but nothing checked that the
        two offset arrays are usable -- and `_Specs.__getitem__` slices with
        them. A non-monotone or out-of-range pair of offsets yields a slice of
        the wrong graph (or an empty one), which `_unpack_spec` may well
        decode, so the row would answer for another row. One pass over each
        array, at open, before any row is served.

        The offsets are non-decreasing rather than strictly increasing on
        purpose: it is in-boundedness that makes a slice well-formed, and
        `spec_off[i] == spec_off[i+1]` is an empty spec, not a mis-slice."""
        import numpy as np
        n = self.n
        if end != nbytes:
            raise ValueError(f"{path}: the 6 regions end at {end} B, the file is {nbytes} B; refuse.")
        if len(self._cidx) != n:
            raise ValueError(f"{path}: {len(self._cidx)} coefficient bytes for {n} rows; refuse.")
        if len(self._digs) not in (0, 16 * n):
            raise ValueError(f"{path}: the digest region is {len(self._digs)} B, not 0 or {16 * n}; refuse.")
        if n and int(np.frombuffer(self._cidx, dtype=np.uint8).max()) >= len(self._ctab):
            raise ValueError(f"{path}: a coefficient byte is not an index into the {len(self._ctab)}-value "
                             f"alphabet; refuse.")
        for name, off, region, size in (("spec", self._spec_off, self._specs, sizes[0]),
                                        ("rot", self._rot_off, self._rots, sizes[1])):
            if len(off) != n + 1:
                raise ValueError(f"{path}: the {name} offset array has {len(off)} entries, {n + 1} expected; refuse.")
            a = np.frombuffer(off, dtype="<u8")
            # round 4 (LOW 5): first and last are checked UNCONDITIONALLY -- an empty
            # packed loop still has one offset, it must be 0, and its regions must be
            # empty. Only the pairwise comparison needs n >= 1.
            if int(a[0]) != 0 or int(a[-1]) != len(region) \
                    or (n and not bool(np.all(a[1:] >= a[:-1]))):
                raise ValueError(f"{path}: the {name} offsets are not a monotone cover of their "
                                 f"{len(region)} B region (first {int(a[0])}, last {int(a[-1])}); refuse.")

    def zero_codes(self):
        """The coefficient bytes that decode to 0 (one: the alphabet's '0')."""
        return [i for i, v in enumerate(self._ctab) if v == 0]

    def _check_nonzero(self, path):
        """l13_memory NZ: a PKLNZ001 file claims the nonzero rows only; one
        vectorized pass over its coefficient bytes holds it to that, so a zero
        can never be served from it as a hit."""
        import numpy as np
        if self.n and bool(np.isin(np.frombuffer(self._cidx, dtype=np.uint8), self.zero_codes()).any()):
            raise ValueError(f"{path}: a {NZ_MAGIC.decode()} file holds a zero coefficient; refuse.")

    def _check_digest_convention(self, path):
        """The stored digests must be the ones THIS process would compute.

        They are not a property of the data alone: `cert_digest(graph_key(fg))`
        depends on the canonicalisation ENGINE, and the two engines
        (`canonical.py` and `engine_nauty.py`) agree on isomorphism and on
        |Aut| but produce DIFFERENT canonical labellings, hence different
        certs. A file built under one engine and read under the other has
        every digest wrong.

        This cost a node job. `loop_11.pkl0` was built without
        BOOTSTRAP_RULES_ENGINE=nauty, and the mismatch surfaced as a KeyError
        inside `_oracle` FOUR MINUTES into job 23954428 -- after D0 had
        already pre-generated 28.7 M graphs -- because nothing before that
        point reads a digest. Three graph_key calls at open time turn a
        five-minute node failure into an immediate, legible one.
        """
        from bootstrap_rules.symmetry import graph_key
        from bootstrap_rules.canonical import cert_digest
        import os
        for i in {0, self.n // 2, self.n - 1}:
            if self.digest(i) != cert_digest(graph_key(self.fgraphs[i])[0]):
                raise ValueError(
                    f"{path}: stored digests are not the ones this process "
                    f"computes (first mismatch at index {i}). The file was "
                    f"built under a different canonicalisation engine; this "
                    f"process has BOOTSTRAP_RULES_ENGINE="
                    f"{os.environ.get('BOOTSTRAP_RULES_ENGINE', '(default)')}"
                    f". Rebuild it with the same engine you intend to run.")

    def digest(self, i):
        return bytes(self._digs[16 * i:16 * (i + 1)])

    def __len__(self):
        return self.n


IDX_MAGIC = b"PKIDX001"


def index_path(loop, directory=None):
    return Path(directory or PACKED_DIR) / f"loop_{loop}.idx"


def build_index(loop, out=None, directory=None):
    """T2_DESIGN v4 section 6.1 (review round 3 HIGH 2): the packed file's
    digest region is in GRAPH order, so an owner's digest range cannot be
    read from it; this writes `loop_<L>.idx` = header ‖ the digests SORTED
    (16 B each) ‖ their rows (uint64 each, in sorted order), bound to the
    packed file by the sha256 of its digest region. -> path.

    Deterministic: a STABLE argsort of the digest region, so two builds of
    the same packed file are byte-identical (the digests are distinct --
    `PackedIndex` refuses a file whose sorted digests are not strictly
    increasing -- so stability only fixes the order of what cannot tie)."""
    import hashlib
    import numpy as np
    pk = PackedLoop(str(Path(directory or PACKED_DIR) / f"loop_{loop}.pkl0"))
    digs = np.frombuffer(bytes(pk._digs), dtype="S16")
    order = np.argsort(digs, kind="stable")
    sorted_digs = digs[order].tobytes()
    rows = order.astype("<u8").tobytes()
    dsha = hashlib.sha256(bytes(pk._digs)).digest()
    out = Path(out) if out is not None else index_path(loop, directory)
    with open(out, "wb") as fh:
        fh.write(IDX_MAGIC + struct.pack("<QQ", loop, len(digs)) + dsha + sorted_digs + rows)
        fh.flush()
        os.fsync(fh.fileno())
    return out


def ensure_index(loop, directory=None):
    """`loop_<L>.idx` beside the packed file, BUILT WHEN ABSENT
    (barrier_floor F-1, 2026-09-22): written under a temporary name and
    renamed into place, so a reader never sees a partial file and two
    coordinators racing on the same directory both end with the same
    bytes (the build is deterministic, so the later rename replaces a
    file with an identical one). Consumers do not trust the name: a
    shard task binds the sidecar by sha256 through the descriptor it
    mmaps, and `PackedIndex` binds it to the packed file by the digest-
    region sha in its header. -> path"""
    out = index_path(loop, directory)
    if out.exists():
        return out
    tmp = out.with_name(out.name + f".tmp-{os.uname().nodename}-{os.getpid()}")
    try:
        build_index(loop, out=tmp, directory=directory)
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out


class PackedIndex:
    """`idx_prev` over the mmapped `loop_<L>.idx` instead of a Python dict
    (barrier_floor F-1): digest -> row by `numpy.searchsorted` over the
    sorted 16-byte digests and a RAW 16-byte compare at the position (the
    S16 dtype's NUL-stripping comparison orders; the raw slice decides --
    `sharded.SortedKeys`' form). The mapping is file-backed and shared
    through the page cache, no Python object per entry, so the pool's
    forks share it clean and a task's startup does not build it at all.

    Same interface as the dict it replaces where the pipeline uses one:
    `idx[d]` (KeyError on a miss), `d in idx`, `idx.get(d)`, `len(idx)`.

    Refuses, at open: a wrong magic; a header loop or count that is not
    the packed file's; a digest-region sha that is not the packed file's
    (the sidecar was built from a different packed file -- another
    engine's, or a rebuilt one); sorted digests that are not strictly
    increasing (a corrupt or hand-edited file would answer membership
    wrongly through searchsorted). It does NOT hash the whole sidecar:
    that is the task's binding (`sharded.producer_startup`, through the
    same descriptor) in the pipeline, and `ensure_index`'s determinism
    outside it."""

    __slots__ = ("_fh", "_mm", "_digs", "_raw", "_rows", "n", "loop", "path",
                 "_k", "_shift", "_off", "_rows_mv")

    def __init__(self, path, pk, fd=None, k_max=28):
        import hashlib
        import numpy as np
        self.path = str(path)
        if fd is None:
            self._fh = open(path, "rb")
        else:
            self._fh = os.fdopen(fd, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        mm = self._mm
        if len(mm) < 56 or mm[:8] != IDX_MAGIC:
            raise ValueError(f"{path}: not a packed digest index")
        lp, n = struct.unpack_from("<QQ", mm, 8)
        dsha = bytes(mm[24:56])
        if lp != pk.loop or n != len(pk):
            raise ValueError(f"{path}: index is loop {lp} / {n} rows, the packed "
                             f"file is loop {pk.loop} / {len(pk)}; refuse.")
        if len(mm) != 56 + 24 * n:
            raise ValueError(f"{path}: {len(mm)} B, expected {56 + 24 * n} for "
                             f"{n} rows; refuse.")
        if hashlib.sha256(pk._digs).digest() != dsha:
            raise ValueError(f"{path}: the index binds a digest region "
                             f"{dsha.hex()[:16]} that is not this packed "
                             f"file's; it was built from another packed "
                             f"file (another engine's?). Rebuild it.")
        self.n, self.loop = n, lp
        self._raw = memoryview(mm)[56:56 + 16 * n]
        self._digs = np.frombuffer(self._raw, dtype="S16")
        self._rows = np.frombuffer(memoryview(mm)[56 + 16 * n:56 + 24 * n], dtype="<u8")
        if n > 1 and not bool(np.all(self._digs[1:] > self._digs[:-1])):
            raise ValueError(f"{path}: sorted digests are not strictly "
                             f"increasing; refuse.")
        # review round 1 on barrier_floor (HIGH 1): the ROWS half is what a
        # lookup returns, and the task's sha256 authenticates the bytes, not
        # the mapping -- a sidecar with its rows permuted passed every check
        # above and answered another graph's coefficient. So: every row in
        # range, and the packed digest AT that row equal to the sorted digest
        # it is filed under, checked in chunks (one gather over the packed
        # digest region; ~0.5 s at 22 M rows).
        pk_digs = np.frombuffer(pk._digs, dtype="S16")
        for off in range(0, n, 1 << 22):
            rows_c = self._rows[off:off + (1 << 22)]
            if len(rows_c) and int(rows_c.max()) >= n:
                raise ValueError(f"{path}: a row index >= {n} in the index; refuse.")
            if not np.array_equal(pk_digs[rows_c], self._digs[off:off + (1 << 22)]):
                raise ValueError(f"{path}: the rows do not map the sorted digests "
                                 f"to the packed rows carrying them (first bad "
                                 f"chunk at {off}); the sidecar is corrupt. Rebuild it.")
        # The bucket table: for the top k bits of a digest, the sorted
        # position range holding it -- one vectorised searchsorted at
        # open (~1 s at 22 M rows) so that a lookup is two offset reads
        # and a raw compare over ~1-2 candidates instead of a numpy
        # searchsorted call per key (6.6 us -> ~0.8 us measured at L = 10;
        # the workers do one per planar image, so that is the productive
        # rounds' bill, not the floor's). Sound because the S16 order and
        # the raw byte order coincide on fixed-length keys (stripping
        # trailing NULs preserves lexicographic order), so the first
        # 4 bytes as a big-endian word are monotone along the file.
        # (2^k + 1) uint32 offsets, k = ceil(log2 n) capped at 28: 134 MB at
        # L = 12, 1 GiB at L = 13 -- anonymous but built in the parent, so
        # the pool's forks share it clean (a numpy buffer, no refcounts).
        k = 0
        while (1 << k) < n and k < k_max:      # k_max: 28 in production; a test lowers it
            k += 1                             # to exercise the many-candidates scan
        self._k, self._shift = k, 32 - k
        if n:
            words = np.frombuffer(self._raw, dtype=">u4")[::4]
            pref = words >> np.uint32(self._shift) if self._shift else words
            off = np.searchsorted(pref, np.arange((1 << k) + 1, dtype=np.uint64),
                                  side="left").astype("<u4")
        else:
            off = np.zeros(2, dtype="<u4")
        # memoryview indexing returns a Python int in ~0.1 us; a numpy
        # scalar index is ~0.3 us and the lookup does two of them
        self._off = memoryview(off).cast("B").cast("I")
        self._rows_mv = memoryview(self._rows).cast("B").cast("Q")

    def find(self, d):
        """-> row or -1 (the raw 16-byte compare decides)."""
        if len(d) != 16:
            return -1
        pfx = int.from_bytes(d[:4], "big") >> self._shift
        off = self._off
        raw = self._raw
        for i in range(off[pfx], off[pfx + 1]):
            if raw[16 * i:16 * i + 16] == d:
                return self._rows_mv[i]
        return -1

    def __getitem__(self, d):
        r = self.find(d)
        if r < 0:
            raise KeyError(d)
        return r

    def get(self, d, default=None):
        r = self.find(d)
        return default if r < 0 else r

    def __contains__(self, d):
        return self.find(d) >= 0

    def __len__(self):
        return self.n

    def close(self):
        self._digs = self._rows = None
        self._off.release()
        self._off = None
        self._rows_mv.release()
        self._raw.release()
        self._mm.close()
        self._fh.close()


class TruthIndex:
    """The shipped loop-L truth by digest: coefficient lookup and range
    iteration through the sorted index; the structural graph through the
    packed file (`fgraphs[row]`)."""

    def __init__(self, loop):
        import hashlib
        import numpy as np
        self.pk = PackedLoop(str(PACKED_DIR / f"loop_{loop}.pkl0"))
        raw = open(PACKED_DIR / f"loop_{loop}.idx", "rb").read()
        if raw[:8] != IDX_MAGIC:
            raise ValueError("not a packed index")
        lp, n = struct.unpack_from("<QQ", raw, 8)
        dsha = raw[24:56]
        if lp != loop or n != len(self.pk):
            raise ValueError("index / packed file mismatch (loop or count)")
        if hashlib.sha256(bytes(self.pk._digs)).digest() != dsha:
            raise ValueError("index / packed file mismatch (digest region sha)")
        self.n = n
        if len(raw) != 56 + 24 * n:
            raise ValueError(f"index: {len(raw)} B, expected {56 + 24 * n} for {n} rows")
        self.raw = raw[56:56 + 16 * n]
        self.digs = np.frombuffer(self.raw, dtype="S16")
        self.rows = np.frombuffer(raw[56 + 16 * n:56 + 24 * n], dtype="<u8")
        # review round 2 on barrier_floor (HIGH 2, PRE-EXISTING; the class of round 1's
        # HIGH 1): the certify's truth comparison consumed this mapping unverified too
        # -- a permuted rows half would compare a run value against another graph's
        # coefficient. The same checks as PackedIndex: strictly increasing digests,
        # every row in range, the packed digest at rows[i] equal to sorted digest i.
        if n > 1 and not bool(np.all(self.digs[1:] > self.digs[:-1])):
            raise ValueError("index: sorted digests are not strictly increasing")
        pk_digs = np.frombuffer(self.pk._digs, dtype="S16")
        for off in range(0, n, 1 << 22):
            rows_c = self.rows[off:off + (1 << 22)]
            if len(rows_c) and int(rows_c.max()) >= n:
                raise ValueError(f"index: a row index >= {n}")
            if not np.array_equal(pk_digs[rows_c], self.digs[off:off + (1 << 22)]):
                raise ValueError(f"index: the rows do not map the sorted digests to the packed "
                                 f"rows carrying them (first bad chunk at {off}); rebuild it")
        # the identity binds the WHOLE packed file (hashed through the mapping
        # this index consumes: coefficient and structure regions included --
        # 8.1 review round, review HIGH 3), the index bytes, the format magic
        # and the engine, not only the digest region
        self.identity = {"loop": loop, "rows": n, "digest_region_sha256": dsha.hex(),
                         "packed_bytes": len(self.pk._mm),
                         "packed_sha256": hashlib.sha256(self.pk._mm).hexdigest(),
                         "index_bytes": len(raw), "index_sha256": hashlib.sha256(raw).hexdigest(),
                         "index_magic": IDX_MAGIC.decode(),
                         "engine": os.environ.get("BOOTSTRAP_RULES_ENGINE", "")}

    def find(self, d):
        """-> row index or -1 (raw 16-byte compare decides)."""
        import numpy as np
        i = int(np.searchsorted(self.digs, np.frombuffer(d, dtype="S16")[0]))
        if i < self.n and self.raw[16 * i:16 * i + 16] == d:
            return int(self.rows[i])
        return -1

    def coeff(self, row):
        return self.pk.coeffs[row]

    def range(self, lo, hi):
        """The (digest, row) pairs with lo <= digest < hi, in digest order."""
        import numpy as np
        a = int(np.searchsorted(self.digs, np.frombuffer(lo, dtype="S16")[0]))
        b = self.n if hi is None else int(np.searchsorted(self.digs, np.frombuffer(hi, dtype="S16")[0]))
        for i in range(a, b):
            yield self.raw[16 * i:16 * i + 16], int(self.rows[i])


def _write_packed(path, magic, loop, specs, rots, cidx, digs, spec_off, rot_off):
    """One packed file at `path` (exclusive create), the `build` layout:
    magic | loop, n | the six region sizes | specs | rots | cidx | digs |
    spec offsets | rotation offsets; flushed and fsynced."""
    n = len(cidx)
    arrs = [struct.pack(f"<{n + 1}Q", *spec_off), struct.pack(f"<{n + 1}Q", *rot_off)]
    with open(path, "xb") as fh:
        fh.write(magic)
        fh.write(struct.pack("<QQ", loop, n))
        fh.write(struct.pack("<6Q", len(specs), len(rots), len(cidx), len(digs), len(arrs[0]), len(arrs[1])))
        for b in (specs, rots, cidx, digs, *arrs):
            fh.write(b)
        fh.flush()
        os.fsync(fh.fileno())


def _rows_of(src, rows):
    """The listed rows of an open PackedLoop, as the six regions of a new file,
    copied byte for byte (spec, rotation, coefficient byte, digest)."""
    if len(src._digs) != 16 * src.n:
        raise ValueError(f"loop {src.loop}: a packed file without digests cannot be subset")
    specs, rots, cidx, digs = bytearray(), bytearray(), bytearray(), bytearray()
    so, ro = [0], [0]
    for i in rows:
        if not 0 <= i < src.n:
            raise ValueError(f"row {i} outside the {src.n} rows")
        specs += src._specs[src._spec_off[i]:src._spec_off[i + 1]]
        so.append(len(specs))
        rots += src._rots[src._rot_off[i]:src._rot_off[i + 1]]
        ro.append(len(rots))
        cidx.append(src._cidx[i])
        digs += src._digs[16 * i:16 * i + 16]
    return specs, rots, cidx, digs, so, ro


def _publish(tmp, dst):
    """Link a written and verified temporary file to its name; never overwrite."""
    try:
        os.link(tmp, dst)
    finally:
        os.unlink(tmp)


def write_subset(src_path, rows, dst_path, magic=NZ_MAGIC):
    """l13_memory NZ: the listed rows of a packed file, in the given order, as a
    new packed file with `magic` (the E-NEG controls write a corrupted nonzero
    input with it). Refuses an existing destination. -> dst_path"""
    dst = Path(dst_path)
    if dst.exists():
        raise SystemExit(f"{dst} exists: a packed file is never overwritten")
    src = PackedLoop(str(src_path))
    tmp = dst.with_name(dst.name + f".tmp-{os.getpid()}")
    _write_packed(tmp, magic, src.loop, *_rows_of(src, list(rows)))
    _publish(tmp, dst)
    return dst


def filter_nonzero(loop, src_dir=None, dst_dir=None):
    """l13_memory NZ: the nonzero rows of `<src_dir>/loop_<loop>.pkl0` (a full
    PKLOOP02 file; default PACKED_DIR), in order, as `<dst_dir>/loop_<loop>.pkl0`
    (PKLNZ001; default NZ_DIR). VERIFIED through the reader before the name is
    published: the row count equals the source's nonzero count and every row's
    spec, rotation, coefficient byte and digest equal its source row's. Then
    the digest index is built beside it and opened. Refuses an existing
    destination. -> (path, n)"""
    import numpy as np
    src_dir = Path(src_dir) if src_dir else PACKED_DIR
    dst_dir = Path(dst_dir) if dst_dir else NZ_DIR
    dst = dst_dir / f"loop_{loop}.pkl0"
    if dst.exists():
        raise SystemExit(f"{dst} exists: a packed file is never overwritten")
    src = PackedLoop(str(src_dir / f"loop_{loop}.pkl0"))
    if src.nonzero_only or src.loop != loop:
        raise SystemExit(f"{src_dir / f'loop_{loop}.pkl0'}: not the full loop-{loop} file")
    rows = np.flatnonzero(~np.isin(np.frombuffer(src._cidx, dtype=np.uint8), src.zero_codes())).tolist()
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp-{os.getpid()}")
    _write_packed(tmp, NZ_MAGIC, loop, *_rows_of(src, rows))
    try:
        new = PackedLoop(str(tmp))
        if not (new.nonzero_only and new.loop == loop and new.n == len(rows)):
            raise SystemExit(f"{tmp}: {new.n} rows of loop {new.loop}, expected {len(rows)} of loop {loop}")
        for k, i in enumerate(rows):
            if (new._specs[new._spec_off[k]:new._spec_off[k + 1]] != src._specs[src._spec_off[i]:src._spec_off[i + 1]]
                    or new._rots[new._rot_off[k]:new._rot_off[k + 1]] != src._rots[src._rot_off[i]:src._rot_off[i + 1]]
                    or new._cidx[k] != src._cidx[i] or new.digest(k) != src.digest(i)):
                raise SystemExit(f"{tmp}: row {k} differs from source row {i}")
        new = None
    except BaseException:
        os.unlink(tmp)
        raise
    _publish(tmp, dst)
    PackedIndex(ensure_index(loop, directory=dst_dir), PackedLoop(str(dst))).close()
    return dst, len(rows)


def _value_rows(values):
    """`build_nonzero`'s value vector -> (line or row number, digest bytes, Fraction), from a TSV or a released
    parquet (whose f-graphs are digested here, as `build_nonzero` digests the published ones)."""
    if str(values).endswith(".parquet"):
        import pyarrow.parquet as pq
        from bootstrap_rules.graph import fgraph_from_row
        from bootstrap_rules.canonical import cert_digest
        from bootstrap_rules.symmetry import graph_key
        cols = ["Dial", "Numerator", "coeff_num", "coeff_den"]
        pf = pq.ParquetFile(values)
        if not set(cols) <= set(pf.schema_arrow.names):
            raise SystemExit(f"{values}: not a released file (columns {', '.join(cols)})")
        ln = 0
        for batch in pf.iter_batches(batch_size=50_000, columns=cols):
            for dial, num, p, q in zip(*(batch.column(c).to_pylist() for c in cols)):
                ln += 1
                if q is None or q <= 0:
                    raise SystemExit(f"{values}:{ln}: denominator {q}")
                fg = fgraph_from_row(dial, num, keep_rotation=True)
                yield ln, cert_digest(graph_key(fg)[0]), Fraction(p, q)
        return
    with open(values) as fh:
        for ln, line in enumerate(fh, 1):
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                raise SystemExit(f"{values}:{ln}: not digest<TAB>value")
            yield ln, bytes.fromhex(parts[0]), Fraction(parts[1])


def build_nonzero(loop, data_dir=None, dst_dir=None, values=None, expect_differ=()):
    """l13_memory NZ: the NONZERO graphs of the loop-`loop` parquet, packed as
    `build` packs every graph, as `<dst_dir>/loop_<loop>.pkl0` (PKLNZ001; default
    NZ_DIR) -- no full packed file needed (loop 12 has none: 620 M graphs, 35.5 M
    nonzero).

    `values`: the coefficient vector to CARRY, either a TSV `digest<TAB>value` or a
    file of the released dataset (`*.parquet`: Dial, Numerator, coeff_num,
    coeff_den, one nonzero f-graph per row, in its own labelling; each row is
    digested here). It must name every nonzero graph of the parquet and nothing
    else, each value nonzero and in the dataset's alphabet. A value differing from
    the published one is accepted only for a digest in `expect_differ` (hex), and
    each of those must differ; any other difference, a missing or extra digest, a
    zero or an out-of-alphabet value is refused.

    Then VERIFIED by re-streaming the parquet before the name is published: every
    row's n, adjacency, rotation and coefficient (the carried value where one was
    given). The digest index is built beside it and opened. Refuses an existing
    destination. -> (path, n, report {hex: (published, carried)})"""
    from bootstrap_rules.fgraphs import COEFF_DECODE
    from bootstrap_rules.graph import fgraph_from_row
    from bootstrap_rules.datasets import iter_rows, split_numerators
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key

    chars = PACKED_COEFF_CHARS
    code_of = {ch: i for i, ch in enumerate(chars)}
    ctab = [Fraction(COEFF_DECODE[ch]) for ch in chars]
    zero = {ch for ch in chars if Fraction(COEFF_DECODE[ch]) == 0}
    dst_dir = Path(dst_dir) if dst_dir else NZ_DIR
    dst = dst_dir / f"loop_{loop}.pkl0"
    if dst.exists():
        raise SystemExit(f"{dst} exists: a packed file is never overwritten")
    vals = None
    expect = set()
    for h in expect_differ:
        b = bytes.fromhex(h)
        if len(b) != 16:
            raise SystemExit(f"--expect-differ {h!r}: not a 16-byte digest")
        expect.add(b)
    if values is not None:
        if len(set(ctab)) != len(ctab):
            raise SystemExit("the coefficient alphabet repeats a value: a carried value has no unique code")
        code_of_value = {v: i for i, v in enumerate(ctab)}
        vals = {}
        for ln, d, v in _value_rows(values):
            if len(d) != 16:
                raise SystemExit(f"{values}:{ln}: not a 16-byte digest")
            if v == 0:
                raise SystemExit(f"{values}:{ln}: a zero value; the nonzero input carries no zero")
            if v not in code_of_value:
                raise SystemExit(f"{values}:{ln}: {v} is outside the dataset's coefficient alphabet")
            if d in vals:
                raise SystemExit(f"{values}:{ln}: digest {d.hex()} given twice")
            vals[d] = v
    elif expect:
        raise SystemExit("--expect-differ without --values")
    specs, rots, cidx, digs = bytearray(), bytearray(), bytearray(), bytearray()
    spec_off, rot_off = [0], [0]
    report, seen = {}, set()
    for dial, coeff_str, nums_str in iter_rows(loop, data_dir):
        if all(ch in zero for ch in coeff_str):
            continue
        nums = split_numerators(nums_str)
        if len(nums) != len(coeff_str):
            raise SystemExit(f"loop {loop}: {len(nums)} numerators vs {len(coeff_str)} coefficient chars")
        for num, ch in zip(nums, coeff_str):
            if ch in zero:
                continue
            fg = fgraph_from_row(dial, num, keep_rotation=True)
            d = cert_digest(graph_key(fg)[0])
            code = code_of[ch]
            if vals is not None:
                v = vals.get(d)
                if v is None:
                    raise SystemExit(f"nonzero graph {d.hex()} (published {ctab[code]}) is not in {values}")
                if d in seen:
                    raise SystemExit(f"digest {d.hex()} twice in the parquet")
                seen.add(d)
                if v != ctab[code]:
                    if d not in expect:
                        raise SystemExit(f"{d.hex()}: carried {v}, published {ctab[code]}, not in --expect-differ")
                    report[d.hex()] = (str(ctab[code]), str(v))
                    code = code_of_value[v]
            specs += _pack_spec(fg.n, sorted(fg.adj.items()))
            spec_off.append(len(specs))
            rots += _pack_rot(fg.rot)
            rot_off.append(len(rots))
            cidx.append(code)
            digs += d
    if vals is not None:
        extra = len(vals) - len(seen)
        if extra:
            raise SystemExit(f"{values}: {extra} digest(s) are not nonzero graphs of the loop-{loop} parquet")
        unchanged = sorted(h.hex() for h in expect if h.hex() not in report)
        if unchanged:
            raise SystemExit(f"--expect-differ {unchanged}: the carried value equals the published one")
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp-{os.getpid()}")
    _write_packed(tmp, NZ_MAGIC, loop, specs, rots, cidx, digs, spec_off, rot_off)
    n = len(cidx)
    del specs, rots, cidx, digs, spec_off, rot_off, seen
    try:
        pk = PackedLoop(str(tmp))
        k = 0
        for dial, coeff_str, nums_str in iter_rows(loop, data_dir):
            if all(ch in zero for ch in coeff_str):
                continue
            for num, ch in zip(split_numerators(nums_str), coeff_str):
                if ch in zero:
                    continue
                if k >= pk.n:
                    raise SystemExit(f"{tmp}: fewer rows than the parquet's nonzero graphs")
                fg = fgraph_from_row(dial, num, keep_rotation=True)
                got = pk.fgraphs[k]
                if got.n != fg.n or got.adj != fg.adj or got.rot != fg.rot:
                    raise SystemExit(f"{tmp}: graph {k} differs from the parquet")
                want = vals[pk.digest(k)] if vals is not None else ctab[code_of[ch]]
                if pk.coeffs[k] != want:
                    raise SystemExit(f"{tmp}: coefficient {k}: {pk.coeffs[k]} vs {want}")
                k += 1
        if k != pk.n or pk.n != n:
            raise SystemExit(f"{tmp}: {pk.n} rows, the parquet re-stream {k}, the build {n}")
        pk = None
    except BaseException:
        os.unlink(tmp)
        raise
    _publish(tmp, dst)
    PackedIndex(ensure_index(loop, directory=dst_dir), PackedLoop(str(dst))).close()
    return dst, n, report


def verify_streaming(loop, data_dir=None, stride=1):
    """Round-trip against the PARQUET, without materializing the dataset.

    `verify` below compares against `load_loop`, which at loop 11 is ~215 GiB
    and at loop 12 far worse -- i.e. it cannot run at the two loop orders
    where the packed form actually matters, which is exactly backwards. This
    one streams the rows the same way `build` does and compares every field
    that `build` wrote: vertex count, adjacency, rotation system and
    coefficient, in order.

    Ordering is checked implicitly and that is the failure mode worth
    catching: if an offset ever drifted, every entry after it would differ,
    so even a strided pass finds it immediately.
    """
    from bootstrap_rules.fgraphs import COEFF_DECODE
    from bootstrap_rules.graph import fgraph_from_row
    from bootstrap_rules.datasets import iter_rows, split_numerators
    from bootstrap_rules.symmetry import graph_key
    from bootstrap_rules.canonical import cert_digest
    from fractions import Fraction

    path = PACKED_DIR / f"loop_{loop}.pkl0"
    if not path.exists():
        raise SystemExit(f"{path} missing -- run `build {loop}` first")
    pk = PackedLoop(path)
    i = checked = 0
    for dial, coeff_str, nums_str in iter_rows(loop, data_dir):
        nums = split_numerators(nums_str)
        if len(nums) != len(coeff_str):
            raise SystemExit(f"row {i}: {len(nums)} numerators vs "
                             f"{len(coeff_str)} coefficient chars")
        for num, ch in zip(nums, coeff_str):
            if i % stride == 0:
                fg = fgraph_from_row(dial, num, keep_rotation=True)
                got = pk.fgraphs[i]
                if got.n != fg.n or got.adj != fg.adj or got.rot != fg.rot:
                    raise SystemExit(f"graph {i} differs")
                if pk.coeffs[i] != Fraction(COEFF_DECODE[ch]):
                    raise SystemExit(f"coeff {i}: {pk.coeffs[i]} vs {ch}")
                # The digest block is a field `build` wrote too, and the open-
                # time engine guard samples only 3 indices — an isolated
                # corrupted digest passes it and surfaces later as a KeyError
                # in `_oracle`. Engine-dependent, so this compares against
                # what THIS process computes (round 9).
                if pk.digest(i) != cert_digest(graph_key(fg)[0]):
                    raise SystemExit(f"digest {i} differs")
                checked += 1
            i += 1
    if i != len(pk):
        raise SystemExit(f"length {i} in parquet vs {len(pk)} packed")
    print(f"loop {loop}: {checked:,} of {i:,} f-graphs round-trip EXACTLY "
          f"(n, adj, rot, coefficient, digest), stride {stride}")
    return 0


def verify(loop, data_dir=None, limit=None):
    """Round-trip: every graph and coefficient must match `load_loop`.

    NOT USABLE at loop >= 11 -- `load_loop` is ~215 GiB there. Use
    `verify_streaming`."""
    from bootstrap_rules.datasets import load_loop
    path = PACKED_DIR / f"loop_{loop}.pkl0"
    if not path.exists():
        raise SystemExit(f"{path} missing — run `build {loop}` first")
    pk = PackedLoop(path)
    ref = load_loop(loop, data_dir, keep_rotation=True)
    if len(pk) != len(ref):
        raise SystemExit(f"length {len(pk)} vs {len(ref)}")
    n = len(ref) if limit is None else min(limit, len(ref))
    for i in range(n):
        a, b = pk.fgraphs[i], ref.fgraphs[i]
        if a.n != b.n or a.adj != b.adj or a.rot != b.rot:
            raise SystemExit(f"graph {i} differs")
        if pk.coeffs[i] != ref.coeffs[i]:
            raise SystemExit(f"coeff {i}: {pk.coeffs[i]} vs {ref.coeffs[i]}")
    print(f"loop {loop}: {n:,} graphs round-trip EXACTLY "
          f"(n, adj, rot, coefficient)")
    return 0


if __name__ == "__main__":
    cmd, loop = sys.argv[1], int(sys.argv[2])
    if cmd == "verify-streaming":
        stride = next((int(a.split("=")[1]) for a in sys.argv
                       if a.startswith("--stride=")), 1)
        sys.exit(verify_streaming(loop, stride=stride))
    if cmd == "build-index":
        print(build_index(int(sys.argv[2])))
        sys.exit(0)
    if cmd == "build":
        import os as _os
        eng = _os.environ.get("BOOTSTRAP_RULES_ENGINE", "(default=canonical)")
        # The digests baked in here are ENGINE-SPECIFIC: the two engines
        # agree on isomorphism and |Aut| but not on the canonical labelling,
        # so a file built under one is unusable under the other. Say which
        # one, in the log, at build time -- a loop-11 build under the wrong
        # engine cost 1 h 39 min to make and a node job to discover.
        print(f"loop {loop}: building digests with engine {eng}")
        p, n = build(loop)
        mb = p.stat().st_size / 2**20
        print(f"loop {loop}: {n:,} f-graphs -> {p} "
              f"({mb:.1f} MiB, {p.stat().st_size / n:.0f} B/f-graph), "
              f"engine {eng}")
    elif cmd == "filter-nonzero":
        # l13_memory NZ: PACKED_DIR/loop_<L>.pkl0 -> NZ_DIR/loop_<L>.pkl0 (+ .idx), verified
        p, n = filter_nonzero(loop)
        print(f"loop {loop}: {n:,} nonzero rows -> {p} ({p.stat().st_size:,} B), verified row by row; index "
              f"{index_path(loop, NZ_DIR)}")
    elif cmd == "build-nonzero":
        # l13_memory NZ: the parquet's nonzero graphs -> NZ_DIR/loop_<L>.pkl0 (+ .idx), re-stream verified
        import os as _os
        vals = next((a.split("=", 1)[1] for a in sys.argv[3:] if a.startswith("--values=")), None)
        exp = next((a.split("=", 1)[1] for a in sys.argv[3:] if a.startswith("--expect-differ=")), "")
        bad = [a for a in sys.argv[3:] if not a.startswith(("--values=", "--expect-differ="))]
        if bad:
            raise SystemExit(f"build-nonzero: unknown argument(s) {bad}")
        print(f"loop {loop}: building the nonzero file with engine "
              f"{_os.environ.get('BOOTSTRAP_RULES_ENGINE', '(default=canonical)')}; values "
              f"{vals or 'published'}", flush=True)
        p, n, rep = build_nonzero(loop, values=vals, expect_differ=[h for h in exp.split(",") if h])
        print(f"loop {loop}: {n:,} nonzero graphs -> {p} ({p.stat().st_size:,} B)")
        print(f"differ: {len(rep)} digest(s)")
        for h, (a, b) in sorted(rep.items()):
            print(f"  {h}  {a} -> {b}")
        print("re-stream verification: OK")
        print(f"index {index_path(loop, NZ_DIR)}")
    elif cmd == "verify":
        sys.exit(verify(loop))
    elif cmd == "convert":
        # l13_memory M-5: LEGACY_DIR/loop_<L>.pkl0 (PKLOOP01) -> PACKED_DIR/loop_<L>.pkl0
        # (PKLOOP02), verified graph by graph; the loop's .idx copied, and bound
        import shutil
        PACKED_DIR.mkdir(parents=True, exist_ok=True)
        n, st = convert(LEGACY_DIR / f"loop_{loop}.pkl0", PACKED_DIR / f"loop_{loop}.pkl0")
        idx_src, idx_dst = LEGACY_DIR / f"loop_{loop}.idx", PACKED_DIR / f"loop_{loop}.idx"
        if idx_src.exists():
            if idx_dst.exists():
                raise SystemExit(f"{idx_dst} exists")
            shutil.copyfile(idx_src, idx_dst)
            PackedIndex(idx_dst, PackedLoop(PACKED_DIR / f"loop_{loop}.pkl0")).close()
        print(f"loop {loop}: {n:,} graphs converted and verified -> {PACKED_DIR / f'loop_{loop}.pkl0'} "
              f"({st['src_bytes']:,} -> {st['dst_bytes']:,} B; specs {st['spec_src']:,} -> "
              f"{st['spec_dst']:,} B; tagged fallbacks {st['fallback']}){'; index bound' if idx_src.exists() else ''}")
    else:
        raise SystemExit(__doc__)
