#!/usr/bin/env python
"""M12-D.2 -- the single-node sharded `P(L)` (scientific_log/loop12_campaign/
M12D2_PLAN.md v3; design M12D_DESIGN.md v2; contract BARRIER_SOLVE_PROBE.md).

What this module is. `pipeline_prototype.main()` forks one `Pool` per
phase and owns every structure. In sharded mode the BULK generation --
round 0's pulls and every sweep's surveys and opens -- runs in N separate
SHARD PROCESSES that share nothing but the packed loop-(L-1) input and
files on DUST; the coordinator (`main()` itself) publishes the barrier
state, launches the shards, verifies and merges their outputs through a
manifest contract, absorbs the merged records in sorted-key order, and
runs ONE exact solve (substitution, then the residual Gaussian solve)
before choosing the next round's drivers. Determination, Phase P and
`--diag-unswept` stay on the coordinator with the existing pool code, as
the approved design says (M12D_DESIGN.md section 2, "provisionally").

Everything here is built against ONE lesson (post_s_closure/, rounds
7-22, twenty-two instances): an action taken before, or detached from,
the thing that authorises it. So: a task file is the complete identity of
a computation (section 2.5 of the plan), every object a process consumes
is hashed and consumed through the descriptor that hashed it, directories
are held by descriptor, an attempt is published by one atomic rename and
only ever consumed against the exact task the coordinator holds, nothing
steals a lock, nothing cleans up, and every acceptance test is a refusal
(SystemExit / ShardRefusal), never an `assert`.

Layout of the shard directory (created O_EXCL by a fresh run):

    <shard-dir>/
      coordinator.lock                 O_EXCL, host/pid/job (run-lock pattern)
      run.json                         loop, N, versions, config fingerprint
      step000_r0_pull/                 one directory per STEP
        state/{manifest.json}          the OWNER-RESIDENT form (F-4): a
                                       manifest of bindings to the N K
                                       slices, which hold the keys
        state/{known.keys, opened.keys, manifest.json}   the one-file form
        task_shard<i>.json             the task, one per shard
        shard<i>.a<A>/{<roles...>}       an attempt being written (an
                                          orphan if its manifest never lands)
        shard<i>.a<A>/{<roles...>, manifest.json}   a published attempt
        merge.json                     the coordinator's durable record of
                                       what it CONSUMED (finding 5, r17)
      step001_s1_A/  (survey)  drivers.bin + tasks + attempts + merge.json
      step002_s1_B/  (open)    tasks (naming the accepted A files) + ...

Run formats (little-endian; FORMAT_VERSION rides in every task/manifest):

    records   key(16) <I n> digs(16 n) <n Q> auts <H len> rhs     (= the
              record stream's own encoding, pipeline_prototype.consume)
    inserts   d(16) <H speclen> spec <B kind> <H vlen> value
              kind 0 = ("unknown",), 1 = ("zero",), 2 = ("inherit", value)
    triples   key(16) d(16) u v w1 w2 <H speclen> spec_d
    drivers   d(16) <H speclen> spec

Owner function, VERSION 1:  owner(x) = int.from_bytes(x[:2], "big") * N // 65536
-- a range partition on the leading two bytes, so the owners' sorted runs
concatenate in owner order to the globally sorted order (F13).
"""
import hashlib
import heapq
import io
import json
import mmap
import multiprocessing as mp
import os
import stat
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

# M12-D.6 STEP 1 IS NOW AN EXPLICIT OPT-IN, DEFAULT OFF (2026-09-16).
# It was BUILT and GATED (exact on every leg) and then KILLED on cost: the
# coordinator still registers every merged record, and that loop alone costs
# more than the absorb it replaced -- measured -13.0 % against a -30 % target
# at L = 10 and +12.7 % at L = 11, N = 16, so `STATUS.md` recorded "the
# coordinator path as built is not worth keeping". It was nonetheless left as
# the UNCONDITIONAL default here, with no flag, so every sharded run on this
# branch paid for it (found by the 2026-09-16 review round). The disposition
# is now implemented: the shard-side mechanisms survive behind the flag,
# because step 2 inherits them; the coordinator path is off by default.
_STEP1 = os.environ.get("BOOTSTRAP_RULES_SHARD_STEP1", "0") == "1"

# barrier_floor F-2S: which membership structure a producer builds for the
# barrier state's `known` set. `index` (the default) reads the owners' sorted
# key files into private memory (hashed over exactly the bytes read) and
# answers through `SortedKnownParts`; `table` REBUILDS the flat
# open-addressing table from the same private reads, which is what every run
# before this flag did.
#
# WHY THE DEFAULT MOVED (F2S_DESIGN.md §4 (v)). The rebuild is a pure-Python
# insert of every key in the state, per task, per round: measured 214.9 s and
# 8.00 GiB on the REAL L = 12 state (208,525,287 keys over 32 owners x two
# roles), against 6.2 s and a 512 MiB index -- 35x -- plus, since review
# round 8's HIGH 1, the 3.34 GB of keys themselves held privately rather
# than mapped (~3.8 GiB per task against the table's 8.00); while a probe
# costs 2.61 us against 0.78, which over the run's ~1.3-1.4 G probes is ~300
# task-wall seconds against ~250,000 CPU-seconds of rebuild removed. The
# producer startup was 22.4 % of the L = 12 run's wall and `known` was ~70 %
# of it.
#
# WHY IT IS SOUND, which is the part a review has twice refused to grant
# (M12D2_PLAN.md §10, review round 18 finding 1): a table whose occupied slot
# has moved across an empty slot has the right CONTENT and answers membership
# wrongly, which is why `rebuild_known` exists -- the binding on any on-disk
# hash layout was REMOVED, not checked. The index goes one step further: no
# hash layout is consumed AND none is built. The structure is the verified
# sorted blob plus a bucket table derived from it in this process, and every
# answer is decided by a raw 16-byte compare.
#
# Membership is the only operation, so this cannot move a coefficient: the
# gate is the four shas identical in BOTH modes at L = 8/9/10.
#
# PARSED STRICTLY (review round 8, finding 5): unset or `index` selects the
# index, `table` the rebuild, and anything else -- a typo, an empty string --
# is REFUSED here, at the first read. The launcher exports only the pinned
# canonical value to a shard, so a value this line accepted silently would
# never be seen again: the W-1b class, for the one switch whose whole job is
# to tell two measurement legs apart.
_KNOWN_MODE = os.environ.get("BOOTSTRAP_RULES_SHARD_KNOWN", "index")
if _KNOWN_MODE not in ("index", "table"):
    raise SystemExit(f"BOOTSTRAP_RULES_SHARD_KNOWN={_KNOWN_MODE!r}: must be unset, "
                     f"'index' or 'table'; refuse.")
_KNOWN_INDEX = _KNOWN_MODE == "index"

# barrier_floor N-8 (F2S_DESIGN.md §6's two follow-ups; owner decision
# 2026-09-23): each producer step consumes ONLY the part of the barrier
# state it uses. The survey step (`A`) never reads `known` --
# `pipeline_prototype._survey_job` computes DT orbits and pinch images and
# the survey branch probes `opened` alone -- so it gets `UnconsumedKnown`, a
# sentinel that REFUSES any probe, and its key files are not read at all.
# The open step (`B`) only ever probes `opened` with keys routed to it by
# `owner(key, N)`, so it reads its OWN part (privately, sha over the bytes
# read) into `OwnOpenedPart`, which REFUSES a key of another owner rather
# than answering False. Every binding is still verified -- the two roots
# over the declared shas, every K manifest -- only the CONTENT of a file the
# step does not consume is no longer hashed: "bytes THIS task verified" is
# F2S_DESIGN.md §1's property as written. `all` restores reading everything.
# Measured at L = 11 (job 24880236, index legs): `A` pays 0.72 s of `known`
# of a 3.36 s startup, `B` 0.90 s of `opened` of 1.94 s.
# Parsed strictly and PINNED like the switch above: it changes what a shard
# consumes.
_SCOPE_MODE = os.environ.get("BOOTSTRAP_RULES_SHARD_SCOPE", "step")
if _SCOPE_MODE not in ("step", "all"):
    raise SystemExit(f"BOOTSTRAP_RULES_SHARD_SCOPE={_SCOPE_MODE!r}: must be unset, "
                     f"'step' or 'all'; refuse.")
_SCOPE_STEP = _SCOPE_MODE == "step"

# The role/state layout is PART OF THE FORMAT: with step 1 off, a shard emits
# no `checked`/`proposals` and the state carries no `values.tab`, so the two
# modes cannot share a shard directory. Bumping the format is what makes a
# mismatched `--shard-dir` a legible refusal instead of a silent mixed run.
FORMAT_VERSION = 10 if _STEP1 else 11   # 10 = step-1 roles; 11 = step-0 roles (2 / 3 before l13_memory M-5:
                                        # the compact spec codec; 4 / 5 before M-4: the 40-byte vrow;
                                        # 6 / 7 before M-6a: the narrowed record; 8 / 9 before M-6a.1: n u16)
OWNER_VERSION = 1
DIG = 16
EMPTY = b"\0" * DIG

# Section 2.5 of the plan: every IMPORT-LATCHED environment control the
# WORKER-SIDE code reads, pinned to the coordinator's values in the task
# and exported by the launcher after it has unset every other
# BOOTSTRAP_RULES_* / PIPELINE_* name. `tests/test_sharded.py` greps
# scripts/ and src/bootstrap_rules/ for os.environ reads and fails if a
# worker-side name is missing here (review round 17, finding 2: ROT and
# CONN were missing from v2 of the plan).
PINNED_ENV = (
    "BOOTSTRAP_RULES_ENGINE",
    "BOOTSTRAP_RULES_PACKED_INPUT",
    "BOOTSTRAP_RULES_PACKED_DIR",
    "BOOTSTRAP_RULES_FLAT_KNOWN",
    "BOOTSTRAP_RULES_VERIFY_RULEC",
    "BOOTSTRAP_RULES_ROT",
    "BOOTSTRAP_RULES_CONN",
    "PIPELINE_NO_K1",
    "PIPELINE_NO_CHORD",
    "PYTHONHASHSEED",
    # M12-D.6 step 1: PINNED, not coordinator-only -- it changes what a SHARD
    # computes and emits (classification, the checked/proposals roles), so a
    # shard running the other mode must be refused before it imports anything.
    "BOOTSTRAP_RULES_SHARD_STEP1",
    # barrier_floor F-2S: which membership structure a producer builds for
    # `known`. PINNED because it changes what a SHARD BUILDS, so a shard
    # running the other representation must be refused before it imports
    # anything (review round 7 on F2S_DESIGN.md, finding 7).
    "BOOTSTRAP_RULES_SHARD_KNOWN",
    # barrier_floor N-8: which parts of the state a producer step consumes.
    "BOOTSTRAP_RULES_SHARD_SCOPE",
    # l13_memory NZ: where a producer opens a NONZERO loop-(L-1) input (PKLNZ001);
    # pinned like PACKED_DIR -- the shards must read the directory the coordinator bound.
    "BOOTSTRAP_RULES_PACKED_NZ_DIR",
)
# Read by the coordinator side of pipeline_prototype.py (or by tooling)
# only; never exported to a shard. The canary test requires every
# BOOTSTRAP_RULES_* / PIPELINE_* name read under scripts/ or src/ to be in
# exactly one of the two tuples.
COORDINATOR_ONLY_ENV = (
    "BOOTSTRAP_RULES_OUT_DIR", "BOOTSTRAP_RULES_RECORDS_ROOT",
    "BOOTSTRAP_RULES_VERIFY_SHA16", "BOOTSTRAP_RULES_VERIFY_NZ",
    "BOOTSTRAP_RULES_DEFER_SOLVE", "BOOTSTRAP_RULES_ELIMINATE_EACH_ROUND",
    "BOOTSTRAP_RULES_MEMPROF", "BOOTSTRAP_RULES_BATCHED_SWEEP",
    "BOOTSTRAP_RULES_DELTA_DRIVERS", "BOOTSTRAP_RULES_SWEEP_GC_OFF",
    "BOOTSTRAP_RULES_VERIFY_DELTA", "BOOTSTRAP_RULES_VERIFY_FRONTIER",
    "BOOTSTRAP_RULES_CKPT_EXIT_AFTER",
    # T0.2 checkpoint cadence: only the coordinator writes checkpoints, so
    # like CKPT_EXIT_AFTER these never cross to a shard.
    "BOOTSTRAP_RULES_CKPT_MIN_INTERVAL_S", "BOOTSTRAP_RULES_CKPT_MIN_DELTA",
    # B-8b-1 (barren_fibres): --presat-d0's ORACLE check of the D0 graphs
    # and its pass-1 order test hook. --presat(-d0) is refused under
    # --shards, so neither is ever read on a shard.
    "BOOTSTRAP_RULES_VERIFY_D0", "BOOTSTRAP_RULES_TEST_R0_REVERSE",
    # B-9 WP-3: the closure audit's negative control -- the COORDINATOR leaves drivers
    # out of the audit's drivers files; no shard reads it
    "BOOTSTRAP_RULES_TEST_AUDIT_DROP",
)
# The worker-side SOURCE the task binds by content (section 2.5): the
# shard recomputes these from the files it imported.
SOURCE_FILES = (
    "scripts/sharded.py", "scripts/pipeline_prototype.py",
    "scripts/flat_digest_set.py", "scripts/embedding_cusp_shim.py",
    "scripts/constructive_pipeline.py", "scripts/packed_input.py",
    "scripts/dissect_pinned_graphs.py", "scripts/probe_lightport_quotient.py",
    # T2 point 3: the owner tasks execute these (gate round 2, review HIGH: a
    # changed owner implementation must change the task identity)
    "scripts/owner_resident.py", "scripts/owner_pipeline.py",
    # reclaim_transaction RC-2: the code that deletes a run's files is part of the run's identity
    "scripts/owner_reclaim.py",
    # barren_fibres B-9 stage 2: the D0 registration step imports the rung-parent construction
    "scripts/rung_parents.py",
    # l13_memory R2-fix F4 (review round 2): every spec a task reads or writes goes through it
    "scripts/spec_codec.py",
)
SOURCE_DIRS = ("src/bootstrap_rules",)


def effective_pinned():
    """The pinned environment derived from the LATCHED module values of
    this process -- what the code actually runs with -- not from
    `os.environ` re-read after import (review round 20 HIGH, round 1 on
    D.4 HIGH 7). Each value is the environment string that reproduces
    the latch in a fresh interpreter; the shard compares its environment
    to these BEFORE it imports anything."""
    import pipeline_prototype as pp
    import packed_input
    from bootstrap_rules import symmetry, sideways_embed, embedding_cusp
    hs = os.environ.get("PYTHONHASHSEED")
    if (hs == "0") != (sys.flags.hash_randomization == 0):
        raise ShardRefusal(f"identity: PYTHONHASHSEED={hs!r} but the "
                           f"interpreter's hash_randomization is "
                           f"{sys.flags.hash_randomization}; refuse.")
    return {
        "BOOTSTRAP_RULES_ENGINE": symmetry.ENGINE,
        "BOOTSTRAP_RULES_PACKED_INPUT": "1" if pp._PACKED_INPUT else None,
        "BOOTSTRAP_RULES_PACKED_DIR": (os.environ.get("BOOTSTRAP_RULES_PACKED_DIR")
                                       and str(packed_input.PACKED_DIR)),
        "BOOTSTRAP_RULES_FLAT_KNOWN": "1" if pp._FLAT_KNOWN else "0",
        "BOOTSTRAP_RULES_VERIFY_RULEC": "1" if pp._VERIFY_RULEC else None,
        "BOOTSTRAP_RULES_ROT": "nx" if sideways_embed._ROT_NX else None,
        "BOOTSTRAP_RULES_CONN": "nx" if embedding_cusp._CONN_NX else None,
        "PIPELINE_NO_K1": "1" if pp._K1_OFF else None,
        "PIPELINE_NO_CHORD": "1" if pp._CHORD_OFF else None,
        "PYTHONHASHSEED": hs,
        "BOOTSTRAP_RULES_SHARD_STEP1": "1" if _STEP1 else None,
        "BOOTSTRAP_RULES_SHARD_KNOWN": None if _KNOWN_INDEX else "table",
        "BOOTSTRAP_RULES_SHARD_SCOPE": None if _SCOPE_STEP else "all",
        "BOOTSTRAP_RULES_PACKED_NZ_DIR": (os.environ.get("BOOTSTRAP_RULES_PACKED_NZ_DIR")
                                          and str(packed_input.NZ_DIR)),
    }


def proc_io():
    """`/proc/self/io` as a dict of ints (rchar, wchar, read_bytes,
    write_bytes, ...) -- the process's OWN counters, labelled as such."""
    out = {}
    try:
        with open("/proc/self/io") as fh:
            for ln in fh:
                k, _, v = ln.partition(":")
                out[k.strip()] = int(v)
    except OSError:
        pass
    return out


def proc_rss():
    try:
        with open("/proc/self/status") as fh:
            for ln in fh:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) * 1024
    except OSError:
        pass
    return 0


def cpus_allowed():
    try:
        with open("/proc/self/status") as fh:
            for ln in fh:
                if ln.startswith("Cpus_allowed_list:"):
                    return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


class ShardRefusal(SystemExit):
    """Every acceptance failure in this module. A SystemExit so that a
    shard or a coordinator exits non-zero with the reason on stderr, and
    a subclass so tests can tell a refusal from any other exit."""


# ---------------------------------------------------------------- owner --

def owner(digest, n):
    """Range partition on the leading two bytes (OWNER_VERSION 1)."""
    return int.from_bytes(digest[:2], "big") * n // 65536


# ------------------------------------------------------------- hashing --

def sha256_fd(fd, chunk=1 << 22):
    """sha256 and byte count of the WHOLE file behind `fd`, read from
    offset 0 through this descriptor (the object that will be consumed,
    never a pathname)."""
    h = hashlib.sha256()
    n = 0
    os.lseek(fd, 0, os.SEEK_SET)
    while True:
        b = os.read(fd, chunk)
        if not b:
            break
        h.update(b)
        n += len(b)
    return h.hexdigest(), n


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def bind_index(loop, directory=None):
    """The coordinator's binding of the loop-`loop` digest index for the
    producer tasks (barrier_floor F-1): `loop_<loop>.idx` built when
    absent, then hashed through a descriptor opened O_NOFOLLOW -- the
    name, sha256 and byte count go into `input.idx` of run.json and of
    every producer task, and the shard verifies them through the
    descriptor it mmaps (`producer_startup`). -> {"name", "sha256",
    "bytes"}"""
    from packed_input import ensure_index
    path = ensure_index(loop, directory=directory)       # l13_memory NZ: the input's own directory
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fstat_regular(fd, "coordinator: digest index")
        sha, n = sha256_fd(fd)
    finally:
        os.close(fd)
    return {"name": path.name, "sha256": sha, "bytes": n}


def sha256_files(root=ROOT):
    """The source identity of section 2.5: one sha256 per listed file,
    and one per .py file under each listed directory (sorted)."""
    out = {}
    for rel in SOURCE_FILES:
        out[rel] = sha256_bytes((root / rel).read_bytes())
    for d in SOURCE_DIRS:
        for p in sorted((root / d).rglob("*.py")):
            out[str(p.relative_to(root))] = sha256_bytes(p.read_bytes())
    return out


def fstat_regular(fd, what):
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise ShardRefusal(f"{what}: not a regular file (mode "
                           f"{oct(st.st_mode)}); refuse.")
    return st


class HashingWriter:
    """Write-through digest of every byte on its way to `fh`."""

    __slots__ = ("_fh", "h", "n")

    def __init__(self, fh):
        self._fh, self.h, self.n = fh, hashlib.sha256(), 0

    def write(self, b):
        self.h.update(b)
        self.n += len(b)
        return self._fh.write(b)

    def flush(self):
        return self._fh.flush()

    def fileno(self):
        return self._fh.fileno()


# ------------------------------------------------------------- formats --

_REC_N_MAX = [0]          # l13_memory M-6a.1: the largest n this process encoded (logged at exit)
_REC_AUT_MAX = [0]        # l13_memory R2-fix F2: the largest automorphism count and rhs length
_REC_RHS_MAX = [0]        # (raw records; logged at exit beside n)


def encode_record(key, digs, auts, rhs):
    """l13_memory M-6a.1 (evidence/m6a1/PREREG_M6A1.md): key 16 | n u16 | the
    member digests 16n | their automorphism counts u16 each | rhs length u16 |
    rhs. (M-6a had n u8 on a bound measured on NORMALIZED records; a raw fibre
    record reached 264 members at L = 12. Before M-6a: n u32, counts u64.)
    n > 65535, a count outside [0, 65535] or an rhs longer than 65,535 bytes
    is refused (ValueError), never wrapped (R2-fix F2: the count and the rhs
    used to raise struct.error). The largest n, count and rhs length are kept
    for the task's exit log."""
    n = len(auts)
    if n > 65535 or len(digs) != 16 * n:
        raise ValueError(f"a record of {n} members ({len(digs)} digest bytes) does not fit n u16")
    if n > _REC_N_MAX[0]:
        _REC_N_MAX[0] = n
    if n:
        lo, hi = min(auts), max(auts)
        if lo < 0 or hi > 65535:
            raise ValueError(f"a record's automorphism count {lo if lo < 0 else hi} does not fit u16")
        if hi > _REC_AUT_MAX[0]:
            _REC_AUT_MAX[0] = hi
    rb = rhs.encode()
    if len(rb) > 65535:
        raise ValueError(f"a record's rhs of {len(rb)} bytes does not fit its u16 length")
    if len(rb) > _REC_RHS_MAX[0]:
        _REC_RHS_MAX[0] = len(rb)
    return (key + struct.pack("<H", n) + digs
            + struct.pack(f"<{n}H", *auts)
            + struct.pack("<H", len(rb)) + rb)


def decode_record(buf, off):
    """-> (key, digs, auts, rhs, next_off); raises on a truncated entry."""
    end = len(buf)
    if off + 18 > end:
        raise ValueError("truncated record header")
    key = bytes(buf[off:off + 16])
    n = buf[off + 16] | (buf[off + 17] << 8)
    p = off + 18
    if p + 18 * n + 2 > end:
        raise ValueError("truncated record body")
    digs = bytes(buf[p:p + 16 * n])
    auts = struct.unpack_from(f"<{n}H", buf, p + 16 * n)
    p += 18 * n
    ln, = struct.unpack_from("<H", buf, p)
    p += 2
    if p + ln > end:
        raise ValueError("truncated record rhs")
    rhs = bytes(buf[p:p + ln]).decode()
    return key, digs, auts, rhs, p + ln


_KIND = {"unknown": 0, "zero": 1, "inherit": 2}
_KIND_INV = {0: ("unknown",), 1: ("zero",)}


def encode_insert(d, spec, status):
    k = _KIND[status[0]]
    v = status[1].encode() if k == 2 else b""
    return (d + struct.pack("<H", len(spec)) + spec
            + struct.pack("<B", k) + struct.pack("<H", len(v)) + v)


def decode_insert(buf, off):
    end = len(buf)
    if off + 18 > end:
        raise ValueError("truncated insert header")
    d = bytes(buf[off:off + 16])
    sl, = struct.unpack_from("<H", buf, off + 16)
    p = off + 18
    if p + sl + 3 > end:
        raise ValueError("truncated insert spec")
    spec = bytes(buf[p:p + sl])
    p += sl
    k = buf[p]
    vl, = struct.unpack_from("<H", buf, p + 1)
    p += 3
    if p + vl > end:
        raise ValueError("truncated insert value")
    if k == 2:
        status = ("inherit", bytes(buf[p:p + vl]).decode())
    elif k in _KIND_INV:
        if vl:
            raise ValueError("value bytes on a non-inherit status")
        status = _KIND_INV[k]
    else:
        raise ValueError(f"unknown status kind {k}")
    return d, spec, status, p + vl


def encode_triple(key, d, dtspec, spec):
    u, v, (w1, w2) = dtspec
    return (key + d + bytes((u, v, w1, w2))
            + struct.pack("<H", len(spec)) + spec)


def decode_triple(buf, off):
    end = len(buf)
    if off + 38 > end:
        raise ValueError("truncated triple header")
    key = bytes(buf[off:off + 16])
    d = bytes(buf[off + 16:off + 32])
    u, v, w1, w2 = buf[off + 32:off + 36]
    sl, = struct.unpack_from("<H", buf, off + 36)
    p = off + 38
    if p + sl > end:
        raise ValueError("truncated triple spec")
    spec = bytes(buf[p:p + sl])
    return key, d, (u, v, (w1, w2)), spec, p + sl


# l13_memory M-4 (evidence/m4/PREREG_M4.md): the 40-byte vrow -- key 16 | src u8 |
# idx u32 BIG-endian | dtspec 3 B (u, v, w1, w2 as four 5-bit fields, big-endian) |
# num i32 | den i32 | the driver digest's first 8 bytes. Its first 24 bytes ARE the
# sort order (key, src, idx, dtspec) = the 62-byte row's (key, driver, dtspec): AV
# shard `src` surveys owner src's digest-sorted drivers run and owners are a range
# partition of the digest, so (src, idx) is monotone in the digest.
VROW_SIZE = 40
_VROW_ND = struct.Struct("<ii")
R0ITEM_SIZE = 25
_I32 = 1 << 31


def normalize_tpc(v):
    """l13_memory R2-fix F1 (review round 2): `--shard-threads-per-core` as an int,
    or None (SLURM's default). owner_pipeline passed the command line's STRING
    "1", so `_check_allocation`'s `srun_tpc == 1` was False and the wave guard
    counted one logical CPU per shard CPU instead of two (+2.6 h of two-wave
    steps at L = 12 on 96-CPU nodes, l13_memory notes 2026-10-03). Anything but
    a positive integer is refused."""
    if v is None:
        return None
    s = str(v)
    if isinstance(v, bool) or not s.isdigit() or int(s) < 1:
        raise ShardRefusal(f"--shard-threads-per-core={v!r}: a positive integer; refuse.")
    return int(s)


def stripe_of(key, m):
    """l13_memory M-7 (evidence/m7/PREREG_M7.md): the key stripe of a 16-byte key
    among m -- its THIRD byte scaled, independent of `owner()`, which reads the
    first two, so every owner holds ~1/m of every stripe."""
    return key[2] * m // 256


def _reduced_ok(num, den):
    from math import gcd
    return den > 0 and num != 0 and gcd(abs(num), den) == 1


def _dt_pack(dtspec):
    u, v, (w1, w2) = dtspec
    for x in (u, v, w1, w2):
        if not 0 <= x <= 31:
            raise ValueError(f"dtspec {dtspec} does not fit four 5-bit fields")
    return ((u << 15) | (v << 10) | (w1 << 5) | w2).to_bytes(3, "big")


def _dt_unpack(b):
    x = int.from_bytes(b, "big")
    if x >> 20:
        raise ValueError("dtspec bytes with a bit set above the four 5-bit fields")
    return (x >> 15) & 31, (x >> 10) & 31, ((x >> 5) & 31, x & 31)


def encode_vrow(key, d, dtspec, num, den, src, idx):
    """barren_fibres B-9 plan WP-2, narrowed by l13_memory M-4: one driver's
    CONTRIBUTION to one key, FIXED WIDTH (40 bytes) -- the key, WHERE the
    driver's spec is (the AV step's drivers file `src` and the driver's entry
    INDEX `idx` in it), its dtspec, the exact reduced contribution v(d) /
    sym(orbit) as an int32 numerator over a positive int32 denominator, and the
    first 8 bytes of the driver's digest: the check that the locator names the
    row's own driver (the opener does not re-derive the key). The spec is not
    carried; a consumer fetches it, from that sha-verified file, only for a
    key it OPENS (`fetch_specs`). Every field refuses out of range (ValueError),
    never wraps."""
    if not _reduced_ok(num, den):
        raise ValueError(f"contribution {num}/{den} is not a nonzero reduced fraction with den > 0")
    if not (-_I32 <= num < _I32 and 0 < den < _I32):
        raise ValueError(f"contribution {num}/{den} does not fit int32")
    if not 0 <= src <= 255:
        raise ValueError(f"drivers file {src} does not fit u8")
    if not 0 <= idx < 1 << 32:
        raise ValueError(f"driver index {idx} does not fit u32")
    if len(key) != 16 or len(d) != 16:
        raise ValueError("a vrow's key and driver are 16-byte digests")
    return key + bytes((src,)) + idx.to_bytes(4, "big") + _dt_pack(dtspec) + _VROW_ND.pack(num, den) + d[:8]


def decode_vrow(buf, off):
    """-> (key, the driver digest's 8-byte prefix, dtspec, num, den, src, idx, next offset)."""
    if off + VROW_SIZE > len(buf):
        raise ValueError("truncated vrow")
    key = bytes(buf[off:off + 16])
    src = buf[off + 16]
    idx = int.from_bytes(buf[off + 17:off + 21], "big")
    dt = _dt_unpack(bytes(buf[off + 21:off + 24]))
    num, den = _VROW_ND.unpack_from(buf, off + 24)
    if not _reduced_ok(num, den):
        raise ValueError(f"contribution {num}/{den} is not a nonzero reduced fraction with den > 0")
    return key, bytes(buf[off + 32:off + 40]), dt, num, den, src, idx, off + VROW_SIZE


def vrow_num(rows):
    """The (n, 40) uint8 rows' numerators / denominators as int64 (exact sums)."""
    import numpy as np
    return _col(rows, 24, 28, "<i4").astype(np.int64)


def vrow_den(rows):
    import numpy as np
    return _col(rows, 28, 32, "<i4").astype(np.int64)


def vrow_src(rows):
    return _col(rows, 16, 17, "u1")


def vrow_idx(rows):
    return _col(rows, 17, 21, ">u4")


def encode_r0item(key, gi, sym, a, w1, w2):
    """B-9 stage 2 (B9_BUILD.md): one round-0 key to be TESTED, not opened --
    the nonzero loop-(L-1) image `gi` and its cusp orbit (sym, apex, wings), as
    `_r0_orbits` lists it. The test's RHS is c(gi)/sym, computed by the
    consumer from its own verified input; the orbit is what it pulls if the
    key fails the test."""
    return key + struct.pack("<IHBBB", gi, sym, a, w1, w2)


def decode_r0item(buf, off):
    if off + 25 > len(buf):
        raise ValueError("truncated r0item")
    key = bytes(buf[off:off + 16])
    gi, sym, a, w1, w2 = struct.unpack_from("<IHBBB", buf, off + 16)
    return key, gi, sym, a, w1, w2, off + 25


def encode_driver(d, spec):
    return d + struct.pack("<H", len(spec)) + spec


def decode_driver(buf, off):
    end = len(buf)
    if off + 18 > end:
        raise ValueError("truncated driver header")
    d = bytes(buf[off:off + 16])
    sl, = struct.unpack_from("<H", buf, off + 16)
    p = off + 18
    if p + sl > end:
        raise ValueError("truncated driver spec")
    return d, bytes(buf[p:p + sl]), p + sl


def encode_checked(bit):
    """M12-D.6 step 1 (plan v3 section 3.2): one byte per record, in the
    records role's order -- 1 iff the shard computed the record's exact
    residual and found it 0 (a C attestation), else 0."""
    return b"\x01" if bit else b"\x00"


def decode_checked(buf, off):
    if off + 1 > len(buf):
        raise ValueError("truncated checked entry")
    b = buf[off]
    if b not in (0, 1):
        raise ValueError(f"checked byte {b} is not 0/1")
    return (b == 1), off + 1


def encode_proposal(key, canon, d, value):
    """A V record's proposal: the record key, the record's canonical
    identity (sha256 of its canonical bytes, 16 B), the valued digest and
    the exact value as a Fraction string."""
    vb = value.encode()
    return key + canon + d + struct.pack("<H", len(vb)) + vb


def decode_proposal(buf, off):
    end = len(buf)
    if off + 50 > end:
        raise ValueError("truncated proposal header")
    key = bytes(buf[off:off + 16])
    canon = bytes(buf[off + 16:off + 32])
    d = bytes(buf[off + 32:off + 48])
    ln, = struct.unpack_from("<H", buf, off + 48)
    p = off + 50
    if p + ln > end:
        raise ValueError("truncated proposal value")
    return key, canon, d, bytes(buf[p:p + ln]).decode(), p + ln


def encode_key16(k):
    return k


def decode_key16(buf, off):
    if off + 16 > len(buf):
        raise ValueError("truncated 16-byte key")
    return bytes(buf[off:off + 16]), off + 16


def encode_reg28(row):
    return row


def decode_reg28(buf, off):
    if off + 28 > len(buf):
        raise ValueError("truncated 28-byte registry row")
    return bytes(buf[off:off + 28]), off + 28


def encode_blob(b):
    return b


def decode_blob(buf, off):
    """One entry = the whole buffer (an opaque heap); a non-empty file
    counts 1, an empty one 0."""
    return bytes(buf[off:]), len(buf)


def encode_value(d, s):
    b = s.encode()
    return d + struct.pack("<H", len(b)) + b


def decode_value(buf, off):
    if off + 18 > len(buf):
        raise ValueError("truncated value header")
    d = bytes(buf[off:off + 16])
    ln, = struct.unpack_from("<H", buf, off + 16)
    p = off + 18
    if p + ln > len(buf):
        raise ValueError("truncated value string")
    return d, bytes(buf[p:p + ln]).decode(), p + ln


def encode_line(line):
    return line


def decode_line(buf, off):
    i = buf.find(b"\n", off)
    if i < 0:
        raise ValueError("a text file whose last line has no newline")
    return bytes(buf[off:i]), i + 1


FORMATS = {
    "records": (encode_record, decode_record),
    "inserts": (encode_insert, decode_insert),
    "triples": (encode_triple, decode_triple),
    # B-9: the owner-resident H-0 port's survey output (triple + contribution)
    "vrows": (encode_vrow, decode_vrow),
    "r0items": (encode_r0item, decode_r0item),
    "drivers": (encode_driver, decode_driver),
    "checked": (encode_checked, decode_checked),
    "proposals": (encode_proposal, decode_proposal),
    # the owner-resident roles (T2 point 3, 2026-09-18)
    "keys": (encode_key16, decode_key16),
    "reg": (encode_reg28, decode_reg28),
    "blob": (encode_blob, decode_blob),
    "values": (encode_value, decode_value),
    "text": (encode_line, decode_line),
}


def canon_sha(digs, auts, rhs):
    """The 16-byte canonical identity of a record: sha256 over what
    content_sha hashes for it (key excluded), truncated."""
    h = hashlib.sha256()
    for d, a in sorted(zip((digs[o:o + DIG] for o in range(0, len(digs), DIG)),
                           auts)):
        h.update(d)
        h.update(str(a).encode())
    h.update(rhs.encode())
    return h.digest()[:16]


# ---- the value table (plan v3 section 3.1): the registry's digests in
# sorted order, a status code per digest, the value string of the valued
# ones. Flat: <I n> | n x 16 B digests | n x 1 B codes | (n+1) x <I> heap
# offsets | heap. Codes: 0 inherit (value = its inherit string), 1 zero,
# 2 unknown and open (no value), 3 unknown and valued.
VT_INHERIT, VT_ZERO, VT_OPEN, VT_VALUED = 0, 1, 2, 3


def encode_value_table(sorted_digests, code_of, value_of):
    """`sorted_digests`: the registry's digests in ascending order;
    `code_of(d)` -> VT_*; `value_of(d)` -> the value string for codes 0/3.
    -> bytes."""
    n = len(sorted_digests)
    codes = bytearray(n)
    offs = [0]
    heap = []
    tot = 0
    for i, d in enumerate(sorted_digests):
        c = code_of(d)
        codes[i] = c
        if c in (VT_INHERIT, VT_VALUED):
            vb = value_of(d).encode()
            heap.append(vb)
            tot += len(vb)
        offs.append(tot)
    return (struct.pack("<I", n) + b"".join(sorted_digests) + bytes(codes)
            + struct.pack(f"<{n + 1}I", *offs) + b"".join(heap))


class ValueTable:
    """Read side: verified bytes -> searchsorted lookups, no Python object
    per entry (F8). `lookup(d)` -> (code, value string or None) or None
    when the digest is not in the table."""

    def __init__(self, raw, expect_n=None, expect_sha=None, what="values.tab"):
        import numpy as np
        if expect_sha is not None and sha256_bytes(raw) != expect_sha:
            raise ShardRefusal(f"{what}: sha256 differs from the task's; refuse.")
        if len(raw) < 4:
            raise ShardRefusal(f"{what}: truncated; refuse.")
        n, = struct.unpack_from("<I", raw, 0)
        if expect_n is not None and n != expect_n:
            raise ShardRefusal(f"{what}: {n} entries, the task says {expect_n}; refuse.")
        p = 4
        self.n = n
        self.digs = np.frombuffer(raw, dtype="S16", count=n, offset=p)
        p += 16 * n
        self.codes = np.frombuffer(raw, dtype="u1", count=n, offset=p)
        p += n
        self.offs = np.frombuffer(raw, dtype="<u4", count=n + 1, offset=p)
        p += 4 * (n + 1)
        self.heap_off = p
        self.raw = raw
        if p + int(self.offs[-1]) != len(raw):
            raise ShardRefusal(f"{what}: heap size mismatch; refuse.")
        if n > 1 and not bool((self.digs[1:] > self.digs[:-1]).all()):
            raise ShardRefusal(f"{what}: digests not strictly increasing; refuse.")

    def lookup(self, d):
        import numpy as np
        if self.n == 0:
            return None
        # as SortedKeys: numpy finds the position, the RAW 16-byte slice
        # decides (numpy's S16 comparison strips trailing NULs)
        i = int(np.searchsorted(self.digs, np.frombuffer(d, dtype="S16")[0]))
        if i >= self.n or bytes(self.raw[4 + DIG * i:4 + DIG * i + DIG]) != d:
            return None
        c = int(self.codes[i])
        if c in (VT_INHERIT, VT_VALUED):
            a, b = int(self.offs[i]), int(self.offs[i + 1])
            return c, self.raw[self.heap_off + a:self.heap_off + b].decode()
        return c, None


def sort_key_of(kind, entry):
    """The sort / dedup key of a decoded entry (the plan's rules): records
    and triples by fibre key, inserts and drivers by digest. Triples are
    ordered (key, d, dtspec) so the owner keeps the smallest per key."""
    if kind == "records" or kind == "proposals":
        return entry[0]
    if kind == "inserts" or kind == "drivers":
        return entry[0]
    if kind == "checked":
        return 0                    # positional: the records role's order
    if kind == "vrows":
        key, _pre, dt, _num, _den, src, idx = entry[:7]
        return (key, src, idx, _dt_pack(dt))
    if kind == "r0items":
        return entry[0]
    key, d, (u, v, (w1, w2)), _spec = entry
    return (key, d, bytes((u, v, w1, w2)))


def iter_run(buf, kind, expect_count=None, what="run"):
    """Decode a whole run from a buffer, refusing a truncated entry, a
    count mismatch, or trailing bytes (exact EOF)."""
    dec = FORMATS[kind][1]
    off, n, end = 0, 0, len(buf)
    while off < end:
        try:
            *entry, off = dec(buf, off)
        except (ValueError, struct.error) as e:
            raise ShardRefusal(f"{what}: malformed {kind} entry {n} at "
                               f"offset {off} ({e}); refuse.")
        n += 1
        yield tuple(entry)
    if off != end:
        raise ShardRefusal(f"{what}: {off - end} bytes past the last "
                           f"{kind} entry; refuse.")
    if expect_count is not None and n != expect_count:
        raise ShardRefusal(f"{what}: {n} {kind} entries, {expect_count} "
                           f"declared; refuse.")


def write_run(fh, kind, entries):
    """Write `entries` (already sorted by the caller) through a hashing
    writer; -> (sha256, bytes, count). B-9 plan WP-2: a `vrows` run is
    handed over as ONE blob of whole, sorted 62-byte rows. l13_memory M-2
    (PREREG_M2.md (b)/(d)): a `vrows` / `r0items` run may also be an (n, w)
    uint8 array, or a callable returning one (gathered here, at write time,
    and dropped after), written without a copy."""
    if kind in ("vrows", "r0items") and not isinstance(entries, (bytes, bytearray, list, tuple)):
        import numpy as np
        arr = entries() if callable(entries) else entries
        width = VROW_SIZE if kind == "vrows" else R0ITEM_SIZE
        if not isinstance(arr, np.ndarray) or arr.dtype != np.uint8 or arr.ndim != 2 or arr.shape[1] != width:
            raise ShardRefusal(f"write_run: a {kind} array must be (n, {width}) uint8; refuse.")
        arr = np.ascontiguousarray(arr)
        w = HashingWriter(fh)
        if len(arr):
            w.write(memoryview(arr).cast("B"))
        w.flush()
        return w.h.hexdigest(), w.n, len(arr)
    if kind == "vrows" and isinstance(entries, (bytes, bytearray)):
        if len(entries) % VROW_SIZE:
            raise ShardRefusal(f"write_run: a vrows blob of {len(entries)} B is not whole rows; refuse.")
        w = HashingWriter(fh)
        w.write(bytes(entries))
        w.flush()
        return w.h.hexdigest(), w.n, len(entries) // VROW_SIZE
    enc = FORMATS[kind][0]
    w = HashingWriter(fh)
    n = 0
    for e in entries:
        w.write(enc(*e))
        n += 1
    w.flush()
    return w.h.hexdigest(), w.n, n


# ------------------------------------------------------------- merges --

def canon_record(digs, auts, rhs):
    """Canonical record equality (finding 10, r16): the (member, aut)
    multiset sorted, plus the rhs -- what content_sha hashes."""
    pairs = sorted(zip((digs[o:o + DIG] for o in range(0, len(digs), DIG)),
                       auts))
    return (tuple(pairs), rhs)


def kway(runs, kind):
    """Heap-merge decoded runs (each already sorted by `sort_key_of`)."""
    return heapq.merge(*runs, key=lambda e: sort_key_of(kind, e))


def merge_records(runs, what="records"):
    """Sorted merge of record runs, dedup by key. Two records for one key
    must be canonically equal or the merge refuses (a nondeterministic
    opener). Yields (key, digs, auts, rhs); counts in `stats`."""
    stats = {"received": 0, "accepted": 0}
    last_key = None
    last_canon = None
    for key, digs, auts, rhs in kway(runs, "records"):
        stats["received"] += 1
        if key == last_key:
            c = canon_record(digs, auts, rhs)
            if c != last_canon:
                raise ShardRefusal(
                    f"{what}: two records for fibre key {key.hex()[:12]} "
                    f"differ canonically; a nondeterministic opener. "
                    f"Refuse.")
            continue
        last_key, last_canon = key, canon_record(digs, auts, rhs)
        stats["accepted"] += 1
        yield key, digs, auts, rhs
    merge_records.last_stats = stats


def merge_inserts(runs, what="inserts"):
    """Sorted merge of insert runs, dedup by digest under section 2.3.1:
    the bytewise-minimum spec survives, statuses must agree. Yields
    (d, spec, status)."""
    stats = {"received": 0, "accepted": 0}
    cur = None
    for d, spec, status in kway(runs, "inserts"):
        stats["received"] += 1
        if cur is not None and d == cur[0]:
            if status != cur[2]:
                raise ShardRefusal(
                    f"{what}: graph {d.hex()[:12]} inserted with statuses "
                    f"{cur[2]} and {status}; a nondeterministic oracle. "
                    f"Refuse.")
            if spec < cur[1]:
                cur = (d, spec, status)
            continue
        if cur is not None:
            stats["accepted"] += 1
            yield cur
        cur = (d, spec, status)
    if cur is not None:
        stats["accepted"] += 1
        yield cur
    merge_inserts.last_stats = stats


def dedup_inserts(entries):
    """The same rule, in memory, for one shard's own output buffer."""
    return list(merge_inserts([sorted(entries, key=lambda e: e[0])]))


def merge_triples(runs, what="triples"):
    """Sorted merge of triple runs, keep the smallest (key, d, dtspec)
    per key (the `unopened_pairs` / `budget_pairs` rule). Yields
    (key, d, dtspec, spec)."""
    stats = {"received": 0, "accepted": 0}
    last_key = None
    for key, d, dtspec, spec in kway(runs, "triples"):
        stats["received"] += 1
        if key == last_key:
            continue
        last_key = key
        stats["accepted"] += 1
        yield key, d, dtspec, spec
    merge_triples.last_stats = stats


# ------------------------------------------------- membership structures --

def known_sha_of_sorted(arr):
    """sha256 over a sorted blob of 16-byte keys (bytes, or a numpy S16
    array) -- the semantic `known_sha` / `opened_sha` of section 2.2."""
    h = hashlib.sha256()
    b = arr.tobytes() if hasattr(arr, "tobytes") else bytes(arr)
    for off in range(0, len(b), 1 << 26):
        h.update(b[off:off + (1 << 26)])
    return h.hexdigest()


def rebuild_known(raw, n_known, known_sha, what="known.keys"):
    """The shard's (and the resume's) verification of the known set
    (plan section 2.2, v4): the state file is the SORTED UNION
    graphs | zero_known as 16-byte keys -- its sha256 IS the semantic
    `known_sha` the task binds -- and the membership table the workers
    probe is REBUILT here from those verified keys, so no on-disk hash
    layout is ever consumed (review round 18, finding 1: a table whose
    slots had been moved across an empty slot would pass every content
    check and still answer membership wrongly). The rebuilt table holds no
    Python object per digest, so the pool's forks share it clean (F8)."""
    from flat_digest_set import FlatDigestSet
    if len(raw) % DIG:
        raise ShardRefusal(f"{what}: {len(raw)} B is not a multiple of 16; "
                           f"refuse.")
    if len(raw) // DIG != n_known:
        raise ShardRefusal(f"{what}: {len(raw) // DIG} keys, {n_known} "
                           f"declared; refuse.")
    got = known_sha_of_sorted(raw)
    if got != known_sha:
        raise ShardRefusal(f"{what}: sha {got[:16]} != the task's "
                           f"{known_sha[:16]}; the file is not the state "
                           f"this task was issued for. Refuse.")
    if n_known > 1:
        import numpy as np
        arr = np.frombuffer(raw, dtype="S16")
        if not bool(np.all(arr[1:] > arr[:-1])):
            raise ShardRefusal(f"{what}: keys are not strictly increasing; "
                               f"refuse.")
    cap = 1024
    while n_known >= cap * 0.5:
        cap *= 2
    tbl = FlatDigestSet.empty_table(cap * DIG)
    if n_known:
        fresh = tbl.insert_blob(raw)
        if fresh != n_known:
            raise ShardRefusal(f"{what}: {fresh} distinct keys of {n_known}; "
                               f"refuse.")
    return tbl


def rebuild_known_parts(groups, n_known, n_owners, what="known.keys"):
    """`rebuild_known` over the N per-owner GROUPS of files (barrier_floor
    F-4): ONE flat table, sized from the total, fed file by file in owner
    order, with the same checks per file (alignment, declared count, strict
    sorting, and `fresh == count`, which is what makes a duplicate -- inside
    one file OR between an owner's two files -- a refusal) plus the two that
    make the groups the sorted whole: every key inside its owner's range, and
    the boundary order between adjacent owners (F4_DESIGN.md section 6 item
    6).

    `groups[o]` is a list of (raw, count): `registered.keys` and
    `dropped.keys`. Each is sorted; the two INTERLEAVE, so sortedness is
    checked per file and the owner's extent is taken over the group.

    The semantic sha is NOT recomputed here: under F-4 it is the root over the
    files' raw shas, which the caller has already verified against the task
    (each was opened through `open_verified`)."""
    import numpy as np
    from flat_digest_set import FlatDigestSet
    if len(groups) != n_owners:
        raise ShardRefusal(f"{what}: {len(groups)} owner groups, N = {n_owners}; refuse.")
    cap = 1024
    while n_known >= cap * 0.5:
        cap *= 2
    tbl = FlatDigestSet.empty_table(cap * DIG)
    total = 0
    last = None
    for o, group in enumerate(groups):
        lo, hi = _owner_bounds(o, n_owners)
        o_first = o_last = None
        for raw, count in group:
            if len(raw) % DIG:
                raise ShardRefusal(f"{what}: a part of owner {o} is {len(raw)} B, not a multiple of 16; refuse.")
            if len(raw) // DIG != count:
                raise ShardRefusal(f"{what}: a part of owner {o} holds {len(raw) // DIG} keys, "
                                   f"{count} declared; refuse.")
            total += count
            if not count:
                continue
            arr = np.frombuffer(raw, dtype="S16")
            if len(arr) > 1 and not bool(np.all(arr[1:] > arr[:-1])):
                raise ShardRefusal(f"{what}: a part of owner {o} is not strictly increasing; refuse.")
            first, lastk = bytes(raw[:DIG]), bytes(raw[-DIG:])
            if first < lo or (hi is not None and lastk >= hi):
                raise ShardRefusal(f"{what}: a part of owner {o} holds a key outside its range; refuse.")
            o_first = first if o_first is None else min(o_first, first)
            o_last = lastk if o_last is None else max(o_last, lastk)
            fresh = tbl.insert_blob(raw)
            if fresh != count:
                raise ShardRefusal(f"{what}: a part of owner {o} has {fresh} distinct keys of {count} -- a key "
                                   f"repeated, or registered AND dropped; refuse.")
        if o_first is not None:
            if last is not None and o_first <= last:
                raise ShardRefusal(f"{what}: owner {o}'s keys do not start after owner {o - 1}'s end; the "
                                   f"parts are not the sorted whole. Refuse.")
            last = o_last
    if total != n_known:
        raise ShardRefusal(f"{what}: {total} keys over the parts, {n_known} declared; refuse.")
    return tbl


class SortedKeys:
    """Membership over a sorted blob of 16-byte keys (`opened.keys`):
    `numpy.searchsorted` gives the position, the raw 16-byte slice at that
    position decides -- exactness does not rest on numpy's NUL-stripping
    comparison (section 2.2)."""

    __slots__ = ("_arr", "_raw", "n")

    def __init__(self, raw, n_opened, opened_sha, what="opened.keys"):
        import numpy as np
        if len(raw) % DIG:
            raise ShardRefusal(f"{what}: {len(raw)} B is not a multiple of "
                               f"16; refuse.")
        if len(raw) // DIG != n_opened:
            raise ShardRefusal(f"{what}: {len(raw) // DIG} keys, "
                               f"{n_opened} declared; refuse.")
        got = known_sha_of_sorted(raw)
        if got != opened_sha:
            raise ShardRefusal(f"{what}: sha {got[:16]} != the task's "
                               f"{opened_sha[:16]}; refuse.")
        arr = np.frombuffer(raw, dtype="S16")
        if len(arr) > 1 and not bool(np.all(arr[1:] > arr[:-1])):
            raise ShardRefusal(f"{what}: keys are not strictly increasing; "
                               f"refuse.")
        self._arr, self._raw, self.n = arr, raw, n_opened

    def __len__(self):
        return self.n

    def __contains__(self, k):
        import numpy as np
        if self.n == 0:
            return False
        i = int(np.searchsorted(self._arr, np.frombuffer(k, dtype="S16")[0]))
        return i < self.n and bytes(self._raw[DIG * i:DIG * i + DIG]) == k

    def contains_many(self, keys):
        """Vectorized: a list of bools for a list of 16-byte keys."""
        import numpy as np
        if not keys:
            return []
        if self.n == 0:
            return [False] * len(keys)
        q = np.frombuffer(b"".join(keys), dtype="S16")
        idx = np.searchsorted(self._arr, q)
        out = []
        raw = self._raw
        for k, i in zip(keys, idx):
            i = int(i)
            out.append(i < self.n
                       and bytes(raw[DIG * i:DIG * i + DIG]) == k)
        return out


STATE_FORMAT = 2        # barrier_floor F-4: the state is N BINDINGS, not two files


def state_root(role, n, per_owner):
    """The semantic sha of an N-part state component: sha256 over the parts'
    FIXED 32-byte raw shas in owner order, domain-separated by (format tag,
    role, N, owner index, how many files make up that owner's part) --
    F4_DESIGN.md section 6 item 1.

    It replaces `known_sha_of_sorted` over the concatenation, which nobody can
    compute without streaming the whole state (12 GB per barrier at L = 12).
    It is not one of the four shas and never leaves the run: it binds a task's
    issuance to the bytes the shard consumes, and both ends compute it from
    shas they verified themselves.

    `per_owner[o]` is the TUPLE of shas of the files that make up owner o's
    part -- one for `opened.keys`, two for the known set, which is
    `registered.keys` together with `dropped.keys` and is never materialised
    as a third file (see `StateBindings`)."""
    if len(per_owner) != n:
        raise ShardRefusal(f"state root ({role}): {len(per_owner)} parts, N = {n}; refuse.")
    h = hashlib.sha256()
    h.update(b"bootstrap-rules/state-root/v1\x00")
    h.update(role.encode() + b"\x00")
    h.update(struct.pack("<Q", n))
    for o, shas in enumerate(per_owner):
        if isinstance(shas, str):
            shas = (shas,)
        h.update(struct.pack("<QQ", o, len(shas)))
        for sha in shas:
            try:
                raw = bytes.fromhex(sha)
            except (TypeError, ValueError):
                raw = b""
            if len(raw) != 32:
                raise ShardRefusal(f"state root ({role}): owner {o}'s sha is not 32 raw bytes; refuse.")
            h.update(raw)
    return h.hexdigest()


class StateBindings:
    """The state of a round as the N K slices that already hold it (F-4).

    `owners` is one entry per owner, in owner order:
        {"dir", "manifest_sha", "registered.keys": {sha256, bytes, count},
         "dropped.keys": {...}, "opened.keys": {...}}
    the three file entries copied from that owner's K manifest. The
    coordinator materialises nothing: it writes this as
    `round<i>/state/manifest.json` (kilobytes) and the producers read the
    owners' files themselves.

    **The known set is `registered.keys` TOGETHER WITH `dropped.keys`, not a
    third file.** The first build had `K` publish their union as `known.keys`;
    that was measured to cost what F-4 was removing, because the coordinator's
    verifying collect hashes every role file a step declares -- so the union
    came straight back as coordinator work proportional to the state (~150 MB
    per barrier at L = 11, ~3.3 GB at L = 12). Nothing needs it to be one
    file: the membership table is a SET, the two files are inserted into it
    one after the other, and their disjointness -- which the union silently
    relied on -- becomes a check at consumption (`fresh == count` per file)
    instead of an assumption."""

    __slots__ = ("owners", "n", "known_root", "opened_root", "n_known", "n_opened", "known_bytes", "opened_bytes")

    KNOWN_ROLES = ("registered.keys", "dropped.keys")
    ROLES = ("registered.keys", "dropped.keys", "opened.keys")

    def __init__(self, owners, n):
        if len(owners) != n:
            raise ShardRefusal(f"state bindings: {len(owners)} owners, N = {n}; refuse.")
        self.owners, self.n = [self._entry(o, e) for o, e in enumerate(owners)], n
        self.known_root = state_root("known.keys", n,
                                     [tuple(e[r]["sha256"] for r in self.KNOWN_ROLES) for e in self.owners])
        self.opened_root = state_root("opened.keys", n, [(e["opened.keys"]["sha256"],) for e in self.owners])
        self.n_known = sum(e[r]["count"] for e in self.owners for r in self.KNOWN_ROLES)
        self.n_opened = sum(e["opened.keys"]["count"] for e in self.owners)
        self.known_bytes = sum(e[r]["bytes"] for e in self.owners for r in self.KNOWN_ROLES)
        self.opened_bytes = sum(e["opened.keys"]["bytes"] for e in self.owners)

    @staticmethod
    def _entry(o, e):
        if not isinstance(e, dict) or not isinstance(e.get("dir"), str) \
                or not isinstance(e.get("manifest_sha"), str):
            raise ShardRefusal(f"state bindings: owner {o} is not bound by {{dir, manifest_sha}}; refuse.")
        out = {"dir": e["dir"], "manifest_sha": e["manifest_sha"]}
        for role in StateBindings.ROLES:
            f = e.get(role)
            if not isinstance(f, dict) or not isinstance(f.get("sha256"), str) \
                    or not isinstance(f.get("bytes"), int) or not isinstance(f.get("count"), int):
                raise ShardRefusal(f"state bindings: owner {o}'s {role} is not {{sha256, bytes, count}}; refuse.")
            if f["bytes"] != DIG * f["count"]:
                raise ShardRefusal(f"state bindings: owner {o}'s {role} declares {f['bytes']} B for "
                                   f"{f['count']} keys; refuse.")
            out[role] = {"sha256": f["sha256"], "bytes": f["bytes"], "count": f["count"]}
        return out

    def manifest(self):
        return {"format_version": FORMAT_VERSION, "state_format": STATE_FORMAT, "N": self.n,
                "owners": self.owners,
                "known": {"root": self.known_root, "n": self.n_known, "bytes": self.known_bytes},
                "opened": {"root": self.opened_root, "n": self.n_opened, "bytes": self.opened_bytes}}


def fork_context():
    """The `fork` start method, STATED (barrier_floor F-2S; review round 7 on
    `F2S_DESIGN.md`, finding 6).

    A producer's workers receive `pipeline_prototype._G` -- the known
    structure and the private key buffers it answers out of -- only because
    `fork` hands them the parent's address space; under `spawn` or
    `forkserver` they would start with an empty module and the run would be
    WRONG rather than slow. That was the resolved default on this platform
    and was written down nowhere, so an interpreter that changes the DEFAULT
    (CPython 3.14 does, on Linux) would have changed the answer silently.
    Requesting fork explicitly keeps it; a platform with no fork at all is a
    refusal (review round 8, finding 9, on the wording)."""
    try:
        return mp.get_context("fork")
    except ValueError as e:
        raise ShardRefusal(f"shard: the fork start method is unavailable "
                           f"({e}); the workers inherit `_G` by fork and "
                           f"nothing else hands it to them. Refuse.")



class BoundedFeed:
    """l13_memory M-2b (PREREG_M2B.md (b)): backpressure for `imap_unordered`.

    `Pool.imap_unordered` drains its input as fast as the workers take it, and a
    finished result waits in the parent until the loop consumes it. A parent
    that consumes more slowly than the workers produce holds a backlog: at
    L = 11 an R0K task's parent is busy 8.1 of its 8.6 s and ~5,400 of its 8,528
    images' results waited at once, which set its RssAnon peak. `feed(items)`
    hands the pool an item only while fewer than `window` items are
    outstanding; `done()`, called once per consumed result, frees a slot. The
    results are imap_unordered's; only their arrival order may differ, as it
    already may. Use it as a context manager INSIDE the Pool's `with`, so its
    exit (which unblocks a feeder waiting for a slot) runs before the Pool's
    terminate, which joins that feeder."""

    def __init__(self, window, chunksize):
        import threading
        if window < 2 * chunksize:
            raise ValueError("BoundedFeed: the window must hold at least two chunks")
        self.window, self.chunksize = window, chunksize
        self.sem = threading.Semaphore(window)
        self.stop = False

    def feed(self, items):
        it = iter(items)
        while True:
            self.sem.acquire()
            if self.stop:
                return
            try:
                x = next(it)
            except StopIteration:
                return
            yield x

    def done(self):
        self.sem.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop = True
        self.sem.release(self.window + self.chunksize)
        return False

def known_index_bits(n_known):
    """The bucket width `SortedKnownParts` derives from the state's own size
    (F2S_DESIGN.md §4 (v).1): `clip(ceil(log2 n) - 2, 10, 28)`. DERIVED, not
    configured, so the structure is reproducible from the state alone -- 26
    at L = 12's 208,525,287 keys, 22 at L = 11's 9.8 M. The constructor's
    `bits=` exists for the tests, which lower it to force the
    many-candidates scan."""
    if n_known <= 0:
        return 10
    return max(10, min(28, (n_known - 1).bit_length() - 2))


# The bucket offsets are uint32 and a part's last offset IS its key count, so
# a part may hold at most 2**32 - 1 keys (review round 8 on F-2S, finding 4).
# Not reachable today -- the largest L = 12 part is ~5 M keys -- and refused
# rather than assumed. A module value so a test can lower it.
KNOWN_PART_MAX_KEYS = (1 << 32) - 1


def _bucket_offsets(raw, shift, what):
    """`SortedKnownParts`' index over ONE sorted part (F2S_DESIGN.md §4 (v).1):
    the global prefix `P_b(k) = int(k[:4]) >> shift` along the part, then
    `off[j] = searchsorted(P_b(K), p_lo + j)` for j = 0 .. p_hi - p_lo + 1.
    -> (p_lo, p_hi, off) with `off` a NATIVE uint32 array (review round 8,
    finding 7: the first build stored `<u4` and read it back through a
    native "I" view, which is right only on a little-endian host with a
    4-byte C int; a native array needs neither)."""
    import numpy as np
    w = np.frombuffer(raw, dtype=">u4")[::4]
    pref = (w >> np.uint32(shift)) if shift else w
    p_lo, p_hi = int(pref[0]), int(pref[-1])
    off = np.searchsorted(pref, np.arange(p_lo, p_hi + 2, dtype=np.uint64),
                          side="left").astype(np.uint32)
    if int(off[-1]) != len(w) or off.dtype.itemsize != 4:
        raise ShardRefusal(f"{what}: the bucket offsets do not end at the part's "
                           f"{len(w)} keys; refuse.")
    return p_lo, p_hi, off


class SortedKnownParts:
    """The known set as the N owners' sorted key FILES, not as a rebuilt hash
    table (barrier_floor F-2S; `BOOTSTRAP_RULES_SHARD_KNOWN=table` restores
    `rebuild_known_parts`).

    WHAT IT IS. Exactly the checks `rebuild_known_parts` makes, then a
    per-part bucket index over the SAME verified bytes, and a raw 16-byte
    compare that decides every answer. Membership: `owner(k, N)` picks the
    owner (a range partition on the leading two bytes), and the owner's TWO
    parts -- `registered.keys` and `dropped.keys`, which interleave -- are
    both searched, because the known set is their union.

    THE BUCKET CONSTRUCTION, and why it is not "the bits after the owner
    bits" (F2S_DESIGN.md §4 (v).1, review round 7 finding 1). Let

        P_b(k) = int.from_bytes(k[:4], "big") >> (32 - b)

    be the GLOBAL b-bit prefix; it is monotone along any sorted array of
    16-byte keys because the raw byte order and the `S16` order agree on
    fixed-length keys (`PackedIndex`'s argument, F-1). For a part holding
    m > 0 keys, `p_lo = P_b(K[0])`, `p_hi = P_b(K[m-1])`, and
    `off[j] = searchsorted(P_b(K), p_lo + j)`; a lookup computes `p = P_b(d)`,
    returns False if `p` is outside `[p_lo, p_hi]`, and otherwise scans
    `[off[p-p_lo], off[p-p_lo+1])` with the raw compare.

    Indexing RELATIVE to the part's own prefix interval is what makes this
    independent of the owner map. `owner(d, N) = int(d[:2]) * N // 65536` is
    bit-aligned only when N is a power of two: at N = 3 owner 1 spans
    `0x5556..0xAAAA`, and stripping two leading bits makes the local prefix
    WRAP at `0x8000`, so the prefix sequence stops being monotone and
    `searchsorted` can return a range that EXCLUDES a stored key -- a false
    negative. The global prefix never wraps; the owners' prefix intervals are
    disjoint, so the whole index is ~2^b entries per role however N is
    chosen; an empty part carries no table at all; and N = 1 is the same
    code.

    THE TWO CHECKS THAT WERE SIDE EFFECTS OF INSERTION and are explicit
    here, because dropping them silently would be the regression this class
    is most exposed to:
      * `fresh == count` caught a key repeated inside one file OR present in
        BOTH of an owner's files. The strict-increase check catches the
        first; the second is a vectorised disjointness pass over the owner's
        two parts, confirmed by a raw compare before it refuses.
      * `FlatDigestSet` REFUSES to store the all-zero digest (it is that
        table's EMPTY marker). A sorted blob would hold it happily and then
        report it present, so it is refused here -- O(1) per part, because
        the parts are sorted and it could only be the first key.

    THE KEY BUFFERS, and why the production path hands in PRIVATE ones
    (review round 8 on F-2S, HIGH 1). The object answers out of the buffers
    for its whole life, so whatever they are is what membership is. A
    MAP_SHARED mapping of a published file would show an in-place write
    made after the file's sha was checked; `_consume_bound_state` therefore
    passes `owner_resident.read_private` buffers -- read once, hashed over
    exactly the bytes read, never written. The class accepts any buffer
    (the tests pass bytes) and REPORTS which kind it holds.

    Interface: `__contains__`, `__len__`, and three byte counts --
    `nbytes()` the ANONYMOUS bytes (the bucket offsets plus every key
    buffer that is not a file mapping; what `sharded.py`'s attempt
    `components` reports as `known_anon_bytes`), `key_bytes()` the key
    buffers' total (16 x n), and `mapped_bytes()` the file-backed share of
    them (0 on the production path)."""

    __slots__ = ("_parts", "n", "N", "bits", "_shift", "_ix_bytes", "_key_bytes", "_map_bytes")

    def __init__(self, groups, n_known, n_owners, bits=None, what="known.keys"):
        import numpy as np
        if len(groups) != n_owners:
            raise ShardRefusal(f"{what}: {len(groups)} owner groups, N = {n_owners}; refuse.")
        self.N, self.n = n_owners, n_known
        self.bits = known_index_bits(n_known) if bits is None else int(bits)
        if not 1 <= self.bits <= 32:
            raise ShardRefusal(f"{what}: bucket width {self.bits} is not in [1, 32]; refuse.")
        self._shift = 32 - self.bits
        self._parts, self._ix_bytes, self._key_bytes, self._map_bytes = [], 0, 0, 0
        total = 0
        last = None
        for o, group in enumerate(groups):
            if len(group) != len(StateBindings.KNOWN_ROLES):
                raise ShardRefusal(f"{what}: owner {o} has {len(group)} parts, "
                                   f"{len(StateBindings.KNOWN_ROLES)} roles; refuse.")
            lo, hi = _owner_bounds(o, n_owners)
            ent = []
            arrs = []
            o_first = o_last = None
            for raw, count in group:
                if len(raw) % DIG:
                    raise ShardRefusal(f"{what}: a part of owner {o} is {len(raw)} B, not a multiple of 16; refuse.")
                if len(raw) // DIG != count:
                    raise ShardRefusal(f"{what}: a part of owner {o} holds {len(raw) // DIG} keys, "
                                       f"{count} declared; refuse.")
                if count > KNOWN_PART_MAX_KEYS:
                    # the bucket offsets are uint32 and the last one is `count`
                    # (review round 8, finding 4): refuse before it can wrap
                    raise ShardRefusal(f"{what}: a part of owner {o} holds {count} keys, more than the "
                                       f"{KNOWN_PART_MAX_KEYS} a uint32 bucket offset can address; refuse.")
                total += count
                self._key_bytes += len(raw)
                if isinstance(raw, mmap.mmap):
                    self._map_bytes += len(raw)
                if not count:
                    ent.append(None)
                    arrs.append(None)
                    continue
                arr = np.frombuffer(raw, dtype="S16")
                if len(arr) > 1 and not bool(np.all(arr[1:] > arr[:-1])):
                    raise ShardRefusal(f"{what}: a part of owner {o} is not strictly increasing; refuse.")
                first, lastk = bytes(raw[:DIG]), bytes(raw[-DIG:])
                if first == EMPTY:
                    raise ShardRefusal(f"{what}: a part of owner {o} holds the all-zero digest; refuse.")
                if first < lo or (hi is not None and lastk >= hi):
                    raise ShardRefusal(f"{what}: a part of owner {o} holds a key outside its range; refuse.")
                o_first = first if o_first is None else min(o_first, first)
                o_last = lastk if o_last is None else max(o_last, lastk)
                p_lo, p_hi, off = _bucket_offsets(raw, self._shift, what)
                self._ix_bytes += off.nbytes
                # a memoryview over the NATIVE uint32 array indexes to plain
                # ints, which is what the per-probe loop wants
                ent.append((raw, p_lo, p_hi, memoryview(off)))
                arrs.append(arr)
            self._disjoint(o, group, arrs, what)
            if o_first is not None:
                if last is not None and o_first <= last:
                    raise ShardRefusal(f"{what}: owner {o}'s keys do not start after owner {o - 1}'s end; the "
                                       f"parts are not the sorted whole. Refuse.")
                last = o_last
            self._parts.append(ent)
        if total != n_known:
            raise ShardRefusal(f"{what}: {total} keys over the parts, {n_known} declared; refuse.")

    @staticmethod
    def _disjoint(o, group, arrs, what):
        """The `fresh == count` half that the strict-increase check does NOT
        cover: a key in BOTH of an owner's parts. Vectorised -- the needles
        are themselves sorted, which is the case `searchsorted` is fastest on
        -- and any hit is confirmed with a RAW compare before refusing, so a
        refusal can never be an artifact of the `S16` dtype."""
        import numpy as np
        live = [(raw, arr) for (raw, _c), arr in zip(group, arrs) if arr is not None and len(arr)]
        if len(live) < 2:
            return
        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                (raw_a, a), (raw_b, b) = live[i], live[j]
                if len(a) > len(b):
                    (raw_a, a), (raw_b, b) = (raw_b, b), (raw_a, a)
                pos = np.searchsorted(b, a)
                keep = pos < len(b)
                if not bool(keep.any()):
                    continue
                hit = np.flatnonzero(keep & (b[np.minimum(pos, len(b) - 1)] == a))
                for h in hit.tolist():
                    k = bytes(raw_a[DIG * h:DIG * h + DIG])
                    q = int(pos[h])
                    if bytes(raw_b[DIG * q:DIG * q + DIG]) == k:
                        raise ShardRefusal(
                            f"{what}: owner {o} holds {k.hex()[:12]} in two parts -- a key "
                            f"registered AND dropped; refuse.")

    def __len__(self):
        return self.n

    def nbytes(self):
        """The ANONYMOUS bytes: the bucket offsets plus every key buffer that
        is not a file mapping (on the production path, all of them)."""
        return self._ix_bytes + self._key_bytes - self._map_bytes

    def key_bytes(self):
        """The key buffers' total, 16 x n, private or mapped."""
        return self._key_bytes

    def mapped_bytes(self):
        """The file-backed share of `key_bytes()` (0 on the production path)."""
        return self._map_bytes

    def __contains__(self, d):
        if len(d) != DIG:
            return False
        p = int.from_bytes(d[:4], "big") >> self._shift
        for e in self._parts[owner(d, self.N)]:
            if e is None:
                continue
            raw, p_lo, p_hi, off = e
            if p < p_lo or p > p_hi:
                continue
            j = p - p_lo
            for i in range(off[j], off[j + 1]):
                if raw[DIG * i:DIG * i + DIG] == d:
                    return True
        return False


class UnconsumedKnown:
    """`known` for a producer step that does not consume it (barrier_floor
    N-8): the survey step. Its key files are never read, so there is nothing
    to answer from -- and an ABSENCE here would answer every probe False,
    i.e. silently re-materialise graphs that already have a value. So every
    membership operation is a REFUSAL; only the byte counts the attempt
    manifest records (all 0) are served."""

    __slots__ = ("n",)

    def __init__(self, n_known):
        self.n = n_known

    def _refuse(self, *_a):
        raise ShardRefusal("shard: this step does not consume `known` (barrier_floor N-8: the survey "
                           "step reads no known keys), so a probe of it is a defect, not a miss. Refuse.")

    __contains__ = _refuse
    __iter__ = _refuse
    __len__ = _refuse

    def nbytes(self):
        return 0

    def key_bytes(self):
        return 0

    def mapped_bytes(self):
        return 0


class OwnOpenedPart:
    """`opened` for the open step under the step scope (barrier_floor N-8):
    ONLY this shard's own part of the owners' sorted `opened.keys`, read
    privately. Every inbound triple of an open task is routed to it by
    `owner(key, N)`, so its own part is all it can legitimately probe; a key
    of ANOTHER owner is a refusal -- answering False from an empty part
    would be a silent wrong answer (the stale check would pass a key some
    other owner has opened). The part itself gets `SortedKeyParts`' checks
    (alignment, count, strict order, the owner's range) with every other
    part empty."""

    __slots__ = ("_p", "shard", "N", "n", "_bytes")

    def __init__(self, raw, count, shard, n_owners, what="opened.keys"):
        parts = [(b"", 0)] * n_owners
        parts[shard] = (raw, count)
        self._p = SortedKeyParts(parts, count, n_owners, what=what)
        self.shard, self.N, self.n, self._bytes = shard, n_owners, count, len(raw)

    def _own(self, k):
        if len(k) != DIG or owner(k, self.N) != self.shard:
            raise ShardRefusal(f"shard {self.shard}: a probe of `opened` for a key of owner "
                               f"{owner(k, self.N) if len(k) == DIG else '?'} -- this step holds only "
                               f"its own part (barrier_floor N-8). Refuse.")

    def __contains__(self, k):
        self._own(k)
        return k in self._p

    def contains_many(self, keys):
        for k in keys:
            self._own(k)
        return self._p.contains_many(keys)

    def contains_rows(self, q):
        """B-9 plan WP-2: `contains_many` over an (m, 16) uint8 array, every
        key's owner checked vectorized (a key of another owner refuses)."""
        import numpy as np
        if len(q):
            own = (q[:, 0].astype(np.int64) * 256 + q[:, 1]) * self.N // 65536
            if bool((own != self.shard).any()):
                raise ShardRefusal(f"shard {self.shard}: a probe of `opened` for a key of another owner -- this "
                                   f"step holds only its own part (barrier_floor N-8). Refuse.")
        return self._p.contains_rows(q)

    def __len__(self):
        return self.n

    def consumed_bytes(self):
        return self._bytes


class SortedKeyParts:
    """`opened.keys` as the N sorted per-owner parts, without the
    concatenation (F4_DESIGN.md section 3.4; 9.5 GB at L = 12).

    The parts ARE the sorted whole because the owner map is a range partition
    on the leading two bytes, so a query key can only be in its own owner's
    part: `owner(k, N)` picks it, `searchsorted` decides inside it. The
    invariants that make that true are CHECKED here, where the parts are
    consumed (F4_DESIGN section 6 item 6): each part strictly increasing,
    every key inside its owner's range, and the boundary order between
    adjacent owners."""

    __slots__ = ("_arrs", "_raws", "n", "N")

    def __init__(self, parts, n_total, n_owners, what="opened.keys"):
        import numpy as np
        if len(parts) != n_owners:
            raise ShardRefusal(f"{what}: {len(parts)} parts, N = {n_owners}; refuse.")
        self._arrs, self._raws, self.N = [], [], n_owners
        total = 0
        last = None
        for o, (raw, count) in enumerate(parts):
            if len(raw) % DIG:
                raise ShardRefusal(f"{what}: owner {o}'s part is {len(raw)} B, not a multiple of 16; refuse.")
            if len(raw) // DIG != count:
                raise ShardRefusal(f"{what}: owner {o}'s part holds {len(raw) // DIG} keys, "
                                   f"{count} declared; refuse.")
            arr = np.frombuffer(raw, dtype="S16")
            if len(arr) > 1 and not bool(np.all(arr[1:] > arr[:-1])):
                raise ShardRefusal(f"{what}: owner {o}'s part is not strictly increasing; refuse.")
            if len(arr):
                lo, hi = _owner_bounds(o, n_owners)
                first, lastk = bytes(raw[:DIG]), bytes(raw[-DIG:])
                if first < lo or (hi is not None and lastk >= hi):
                    raise ShardRefusal(f"{what}: owner {o}'s part holds a key outside its range "
                                       f"[{lo.hex()[:4]}, {'' if hi is None else hi.hex()[:4]}); refuse.")
                # round 4 (LOW 4): the FIRST key is what must be above the previous part's
                # last. Comparing `lastk` accepted a part that STRADDLES the previous end,
                # which is precisely what this check exists to catch under an owner map
                # that is not a range partition.
                if last is not None and first <= last:
                    raise ShardRefusal(f"{what}: owner {o}'s part does not start after owner "
                                       f"{o - 1}'s ends; the parts are not the sorted whole. Refuse.")
                last = lastk
            self._arrs.append(arr)
            self._raws.append(raw)
            total += count
        if total != n_total:
            raise ShardRefusal(f"{what}: {total} keys over the parts, {n_total} declared; refuse.")
        self.n = n_total

    def __len__(self):
        return self.n

    def _find(self, k):
        import numpy as np
        o = owner(k, self.N)
        arr, raw = self._arrs[o], self._raws[o]
        if not len(arr):
            return False
        i = int(np.searchsorted(arr, np.frombuffer(k, dtype="S16")[0]))
        return i < len(arr) and bytes(raw[DIG * i:DIG * i + DIG]) == k

    def __contains__(self, k):
        return self._find(k)

    def contains_many(self, keys):
        """Vectorized like the one-file form, but one `searchsorted` per
        DISTINCT owner in the batch (at most N) instead of one over the whole
        sorted array: the keys are grouped by the owner map first."""
        import numpy as np
        if not keys:
            return []
        q = np.frombuffer(b"".join(keys), dtype="S16")
        own = (np.frombuffer(b"".join(k[:2] for k in keys), dtype=">u2").astype(np.int64)
               * self.N // 65536)
        out = [False] * len(keys)
        for o in np.unique(own):
            o = int(o)
            arr, raw = self._arrs[o], self._raws[o]
            if not len(arr):
                continue
            sel = np.flatnonzero(own == o)
            idx = np.searchsorted(arr, q[sel])
            for j, i in zip(sel.tolist(), idx.tolist()):
                out[j] = i < len(arr) and bytes(raw[DIG * i:DIG * i + DIG]) == keys[j]
        return out

    def contains_rows(self, q):
        """B-9 plan WP-2: `contains_many` over an (m, 16) uint8 array, fully
        vectorized: -> bool array. Equality is decided on the 16 bytes (as
        `contains_many` does), `searchsorted` only locates."""
        import numpy as np
        m = len(q)
        out = np.zeros(m, bool)
        if m == 0:
            return out
        q = np.ascontiguousarray(q)
        qs = q.view("S16").ravel()
        own = (q[:, 0].astype(np.int64) * 256 + q[:, 1]) * self.N // 65536
        for o in np.unique(own).tolist():
            arr, raw = self._arrs[o], self._raws[o]
            if not len(arr):
                continue
            sel = np.flatnonzero(own == o)
            idx = np.searchsorted(arr, qs[sel])
            ok = np.flatnonzero(idx < len(arr))
            if not len(ok):
                continue
            part = np.frombuffer(raw, dtype=np.uint8).reshape(-1, DIG)
            eq = np.all(part[idx[ok]] == q[sel[ok]], axis=1)
            out[sel[ok[eq]]] = True
        return out


def _owner_bounds(o, n):
    """The 16-byte [lo, hi) of owner o under the range partition (the
    coordinator's `owner_resident.owner_bounds`, here to keep the check
    where the parts are consumed)."""
    lo = -(-o * 65536 // n)
    hi = -(-(o + 1) * 65536 // n)
    return (lo.to_bytes(2, "big") + bytes(14),
            hi.to_bytes(2, "big") + bytes(14) if hi < 65536 else None)


# ----------------------------------------------------- durable publish --

def link_noreplace(src, dst, dir_fd):
    """Publish `src` under the name `dst` WITHOUT replacing anything: a
    hard link, which POSIX makes fail with EEXIST if `dst` exists (a file
    or a directory), then the temp name is unlinked. This is the
    no-replace primitive DUST supports: `renameat2(RENAME_NOREPLACE)`
    returns EINVAL on GPFS (measured 2026-09-10, job 24521394), while
    `link` and `mkdir` refuse an existing name atomically (probed the same
    day). review round 19, finding 5: check-then-rename had a window, and a
    plain rename replaces an empty directory outright."""
    try:
        os.link(src, dst, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except FileExistsError:
        raise ShardRefusal(f"publish: {dst} already exists; a published "
                           f"name is never replaced. Refuse.")
    os.unlink(src, dir_fd=dir_fd)


def publish_bytes(dir_fd, name, data):
    """Write `data` to `<name>.tmp-<host>-<pid>` relative to `dir_fd`,
    fsync, rename to `name` (refusing an existing target), fsync the
    directory. -> (sha256, bytes)."""
    tmp = f"{name}.tmp-{os.uname().nodename}-{os.getpid()}"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644,
                     dir_fd=dir_fd)
    except FileExistsError:
        # a temp of THIS host and pid already exists: a killed run's leftover whose pid was
        # reused (reclaim_transaction, review round 5 finding 4) -- named, never removed here
        raise ShardRefusal(f"publish: {tmp} already exists (a temp file a killed run left behind, "
                           f"its pid reused); rm it by hand once no run holds this directory. Refuse.")
    try:
        with os.fdopen(fd, "wb") as fh:
            w = HashingWriter(fh)
            w.write(data)
            w.flush()
            os.fsync(fh.fileno())
        link_noreplace(tmp, name, dir_fd)        # atomic; never replaces
        os.fsync(dir_fd)
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    return w.h.hexdigest(), w.n


class StateStream:
    """A state file as an ITERABLE of parts instead of one bytes object
    (barrier_floor F-3, 2026-09-22): the per-owner sorted runs in owner
    order ARE the sorted whole (T2_DESIGN section 17.2), so the file's
    sha256 -- which is also its semantic `known_sha` / `opened_sha`
    (`known_sha_of_sorted` is sha256 over the same bytes) -- can be taken
    while the parts are written, and nothing ever holds the concatenation.
    `parts` is a zero-argument callable returning an iterator of bytes-like
    chunks; every pass calls it afresh (the parts are recomputed, never
    cached: the point is not to hold them). `digest()` is one hashing pass;
    `from_bytes` wraps the old bytes callers."""

    __slots__ = ("_parts", "_digest")

    def __init__(self, parts):
        self._parts = parts
        self._digest = None

    @classmethod
    def from_bytes(cls, data):
        return cls(lambda: iter((data,)))

    def chunks(self):
        return self._parts()

    def digest(self):
        """-> (sha256 hex, byte count), one pass over the parts (cached)."""
        if self._digest is None:
            h = hashlib.sha256()
            n = 0
            for c in self.chunks():
                h.update(c)
                n += len(c)
            self._digest = (h.hexdigest(), n)
        return self._digest


def as_stream(data):
    return data if isinstance(data, StateStream) else StateStream.from_bytes(data)


def publish_stream(dir_fd, name, stream):
    """`publish_bytes` over a `StateStream`: the chunks written through
    the hashing writer as they come, fsync, link into place. -> (sha256,
    bytes)."""
    tmp = f"{name}.tmp-{os.uname().nodename}-{os.getpid()}"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644,
                     dir_fd=dir_fd)
    except FileExistsError:
        raise ShardRefusal(f"publish: {tmp} already exists (a temp file a killed run left behind, "
                           f"its pid reused); rm it by hand once no run holds this directory. Refuse.")
    try:
        with os.fdopen(fd, "wb") as fh:
            w = HashingWriter(fh)
            for c in stream.chunks():
                w.write(c)
            w.flush()
            os.fsync(fh.fileno())
        link_noreplace(tmp, name, dir_fd)
        os.fsync(dir_fd)
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    return w.h.hexdigest(), w.n


def open_verified(dir_fd, name, expect_sha, expect_bytes, what):
    """Open `name` relative to `dir_fd` (O_NOFOLLOW), check it is a
    regular file of the declared size, hash it through the descriptor and
    compare; -> the descriptor, positioned at 0, for the CONSUMER to
    read through. The caller closes it."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except OSError as e:
        raise ShardRefusal(f"{what}: cannot open {name} ({e}); refuse.")
    try:
        st = fstat_regular(fd, f"{what}: {name}")
        if st.st_size != expect_bytes:
            raise ShardRefusal(f"{what}: {name} is {st.st_size} B, "
                               f"{expect_bytes} declared; refuse.")
        got, n = sha256_fd(fd)
        if n != expect_bytes or got != expect_sha:
            raise ShardRefusal(f"{what}: {name} hashes to {got[:16]} "
                               f"({n} B), declared {expect_sha[:16]} "
                               f"({expect_bytes} B); refuse.")
        os.lseek(fd, 0, os.SEEK_SET)
    except BaseException:
        os.close(fd)
        raise
    return fd


def read_verified(dir_fd, name, expect_sha, expect_bytes, what, chunk=1 << 30):
    """The PRIVATE form of `open_verified` (barrier_floor F-2S, review round 8
    HIGH 1): read `name` ONCE into this process's own memory and hash
    exactly the bytes read. -> `bytes` (immutable by type).

    Why not `open_verified` + an mmap: a published file is an ordinary
    writable inode, and a MAP_SHARED mapping shows any in-place write made
    after the hash -- so answers drawn from it are no longer computed from
    the bytes that were verified. `open_verified` + a later read has the same
    hole as a window (hash, then read). Here the hash IS over the bytes the
    caller consumes, and nothing outside this process can change them. The
    same opening checks as `open_verified`: O_NOFOLLOW, a regular file, the
    declared size, and EOF exactly at it (a file that grew is refused).

    One `os.read` per `chunk` (1 GiB), so a file below it -- every known
    part at L = 12 is ~80 MB -- becomes its `bytes` object with no second
    copy; a larger one is joined once."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except OSError as e:
        raise ShardRefusal(f"{what}: cannot open {name} ({e}); refuse.")
    try:
        st = fstat_regular(fd, f"{what}: {name}")
        if st.st_size != expect_bytes:
            raise ShardRefusal(f"{what}: {name} is {st.st_size} B, "
                               f"{expect_bytes} declared; refuse.")
        chunks = []
        got = 0
        while got < expect_bytes:
            b = os.read(fd, min(chunk, expect_bytes - got))
            if not b:
                break
            chunks.append(b)
            got += len(b)
        if got != expect_bytes or os.read(fd, 1):
            raise ShardRefusal(f"{what}: {name} read {got} B (or more), "
                               f"{expect_bytes} declared; refuse.")
    finally:
        os.close(fd)
    data = chunks[0] if len(chunks) == 1 else b"".join(chunks)
    got_sha = hashlib.sha256(data).hexdigest()
    if got_sha != expect_sha:
        raise ShardRefusal(f"{what}: {name} hashes to {got_sha[:16]} "
                           f"({got} B), declared {expect_sha[:16]} "
                           f"({expect_bytes} B); refuse.")
    return data


def read_all(fd):
    """The whole file behind `fd` from offset 0, as bytes (mmap-free; the
    callers that want an mmap take the fd instead)."""
    os.lseek(fd, 0, os.SEEK_SET)
    chunks = []
    while True:
        b = os.read(fd, 1 << 24)
        if not b:
            break
        chunks.append(b)
    return b"".join(chunks)


def mmap_ro(fd):
    st = os.fstat(fd)
    if st.st_size == 0:
        return b""
    return mmap.mmap(fd, 0, access=mmap.ACCESS_READ)


def open_dir(name, dir_fd=None, what="directory"):
    """O_DIRECTORY | O_NOFOLLOW, absolute or relative to `dir_fd`."""
    try:
        if dir_fd is None:
            return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                       dir_fd=dir_fd)
    except OSError as e:
        raise ShardRefusal(f"{what}: cannot hold {name} as a directory "
                           f"({e}); refuse.")


def json_dumps_canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True) + "\n"


# =============================================================== tasks ==

def roles_for(kind, n):
    """The EXACT output-role list of a step kind (section 3.1: every role
    is produced, empty ones as explicit zero-entry files, nothing else)."""
    if kind == "pull":
        base = ([f"to{o}.records" for o in range(n)]
                + [f"to{o}.inserts" for o in range(n)])
        if not _STEP1:
            return base
        return (base + [f"to{o}.checked" for o in range(n)]
                + [f"to{o}.proposals" for o in range(n)])
    if kind == "survey":
        return [f"to{o}.triples" for o in range(n)]
    # B-9 (B9_BUILD.md): the H-0 port's survey (contributions) and open (the
    # per-key test); never in step-1 mode, which the owner mode refuses
    if kind == "vsurvey":
        return [f"to{o}.vrows" for o in range(n)]
    if kind == "vopen":
        return ["records.bin"] + [f"to{o}.inserts" for o in range(n)]
    # B-9 stage 2: round 0 under --presat -- the D0 registration records (as
    # a pull), the round-0 keys to test, and the test's open at owner(key)
    if kind == "d0pull":
        return [f"to{o}.records" for o in range(n)] + [f"to{o}.inserts" for o in range(n)]
    if kind == "r0keys":
        return [f"to{o}.r0items" for o in range(n)]
    if kind == "r0open":
        return ["records.bin"] + [f"to{o}.inserts" for o in range(n)]
    if kind == "open":
        base = ["records.bin"] + [f"to{o}.inserts" for o in range(n)]
        if not _STEP1:
            return base
        return base + ["checked.bin", "proposals.bin"]
    if kind in OWNER_ROLES:
        return list(OWNER_ROLES[kind]) + ([f"owner{o}.keys" for o in range(n)] if kind == "tail" else [])
    raise ValueError(kind)


# The owner-resident task kinds (T2 point 3): fixed role lists, every
# file the owner_resident task publishes in its attempt directory (the
# segments live outside it, bound in the projection).
OWNER_ROLES = {
    "R": ("records.bin", "g0.reg", "g0.heap", "g0.dropped", "g0.drivers", "refs.bin"),
    "C1": ("values.tab", "proposals.bin", "consumed.keys", "next_blocked.bin", "refd.keys", "normalized.records"),
    "C": ("values.tab", "proposals.bin", "consumed.keys", "next_blocked.bin", "refd.keys"),
    "tail": ("values.tab", "parked.keys"),
    "K": ("registry.tab", "registry.heap", "registered.keys", "dropped.keys", "opened.keys", "blocked.bin",
          "nz.run", "unknown.run", "new_nz.run"),
    "X": ("emit.tsv",),
    "elim": ("values.tab",),
    # pipeline_completion C-1 (2026-09-22): the injected generation-0 value
    # layer -- the same role the elimination publishes, consumed by the same
    # drain barrier
    "inject": ("values.tab",),
}
OWNER_KINDS = frozenset(OWNER_ROLES)
_OWNER_ROLE_KIND = {
    "records.bin": "records", "next_blocked.bin": "records", "blocked.bin": "records",
    "normalized.records": "records", "g0.reg": "reg", "registry.tab": "reg",
    "g0.heap": "blob", "registry.heap": "blob", "g0.dropped": "keys", "g0.drivers": "drivers",
    "refs.bin": "keys", "values.tab": "values", "proposals.bin": "proposals",
    "consumed.keys": "keys", "refd.keys": "keys", "parked.keys": "keys",
    "registered.keys": "keys", "dropped.keys": "keys", "opened.keys": "keys",
    "nz.run": "drivers", "unknown.run": "drivers", "new_nz.run": "drivers", "emit.tsv": "text",
}


def role_kind(role):
    if role in _OWNER_ROLE_KIND:
        return _OWNER_ROLE_KIND[role]
    if role in ("records.bin", "checked.bin", "proposals.bin"):
        return role[:-4]
    return role.rsplit(".", 1)[1]


def kind_of_step(step):
    """The task kind of a step name: the producer steps by table, the
    owner steps by name (`C<g>` is `C1` for g = 1, else `C`)."""
    if step in _KIND_OF:
        return _KIND_OF[step]
    if step.startswith("C") and step[1:].isdigit():
        return "C1" if step == "C1" else "C"
    if step in OWNER_KINDS:
        return step
    raise ValueError(step)


def _attempt_dirname(shard, attempt):
    return f"shard{shard}.a{attempt}"


_ATTEMPT_RE = None


def _parse_attempt(name):
    """-> (shard, attempt, is_tmp) for an attempt directory name, else
    None."""
    global _ATTEMPT_RE
    if _ATTEMPT_RE is None:
        import re
        _ATTEMPT_RE = re.compile(r"^shard(\d+)\.a(\d+)$")
    m = _ATTEMPT_RE.match(name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), False


# ---- attempt MARKERS (review D.4 round 21, HIGH 2): the task itself
# records that it started and, when it does not publish a manifest, why
# it ended -- so the launcher can tell a scheduler/launch failure (no
# marker), a task refusal, a task error and a signal death apart.
# Written O_EXCL into the step directory the task holds; never rewritten.
_MARKER_RE = None


def _marker_name(kind, shard, attempt):
    return f"{kind}_shard{shard}.a{attempt}.json"


def _parse_marker(name):
    """-> (kind, shard, attempt) for a marker file name, else None."""
    global _MARKER_RE
    if _MARKER_RE is None:
        import re
        _MARKER_RE = re.compile(r"^(issued|started|result|done)_shard(\d+)\.a(\d+)\.json$")
    m = _MARKER_RE.match(name)
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def write_marker(step_fd, kind, shard, attempt, obj):
    """Exclusive create; a marker that already exists means the attempt
    number was reused, which is a refusal."""
    name = _marker_name(kind, shard, attempt)
    try:
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644,
                     dir_fd=step_fd)
    except FileExistsError:
        raise ShardRefusal(f"shard: {name} already exists; an attempt "
                           f"number is never reused. Refuse.")
    with os.fdopen(fd, "wb") as fh:
        fh.write(json_dumps_canonical(obj).encode())
        fh.flush()
        os.fsync(fh.fileno())


def read_marker(step_fd, kind, shard, attempt):
    """-> the marker's dict, or None when absent (unreadable is a refusal)."""
    name = _marker_name(kind, shard, attempt)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=step_fd)
    except FileNotFoundError:
        return None
    try:
        fstat_regular(fd, f"marker {name}")
        return json.loads(read_all(fd))
    except (OSError, ValueError) as e:
        raise ShardRefusal(f"marker {name} unreadable ({e}); refuse.")
    finally:
        os.close(fd)


# ------------------------------------- the shard-side first pass (step 1) --

_MISSING = object()


def _frac_pq(s, _cache={}):
    """'p/q' or 'p' -> (p, q) reduced, cached by string."""
    pq = _cache.get(s)
    if pq is None:
        from fractions import Fraction
        f = Fraction(s)
        pq = _cache[s] = (f.numerator, f.denominator)
    return pq


def classify_records(records, inserts, vtab, known, n, local_rounds=2):
    """M12-D.6 step 1 (plan v3 section 3.2). `records`: (key, digs, auts,
    rhs) of this attempt; `inserts`: (d, spec, status) it discovered;
    `vtab`: the previous barrier's ValueTable; `known`: the previous
    barrier's known-key table. The LOOKUP RULE, in order: own inserts ->
    the value table -> in `known` but not in the table = a dropped zero
    (value 0) -> invisible (a member another shard discovered this step).
    Classes: C (every member valued; the exact residual is computed and
    a nonzero one is a REFUSAL, as today's assert), V (one unvalued
    member: its exact value is proposed), O (>= 2 unvalued, or an
    invisible member). Then `local_rounds` passes in which the shard's
    own proposals are visible to its own remaining records. Exact
    integer-pair arithmetic (the certify's), no Fraction per member.
    -> (counters, {owner: [(key, canon, d, value str)] sorted by key},
        {key: checked bit})."""
    from fractions import Fraction
    from math import gcd
    own = {}
    for d, _sp, st in inserts:
        own.setdefault(d, st)
    proposals = {}        # d -> (p, q), this shard's own proposals
    cache = {}            # d -> (p, q) | None (open) | "X" (invisible)

    def pq_of(d):
        v = proposals.get(d)
        if v is not None:
            return v
        v = cache.get(d, _MISSING)
        if v is not _MISSING:
            return v
        st = own.get(d)
        if st is not None:
            v = (_frac_pq(st[1]) if st[0] == "inherit" else
                 (0, 1) if st[0] == "zero" else None)
        else:
            r = vtab.lookup(d)
            if r is not None:
                c, vs = r
                v = (_frac_pq(vs) if c in (VT_INHERIT, VT_VALUED) else
                     (0, 1) if c == VT_ZERO else None)
            elif d in known:
                v = (0, 1)                       # dropped zero (registry off)
            else:
                v = "X"
        cache[d] = v
        return v

    def _src(d):
        if d in own:
            return "own:" + own[d][0]
        r = vtab.lookup(d)
        if r is not None:
            return f"tab:{r[0]}"
        return "known" if d in known else "invisible"

    def classify(key, digs, auts, rhs):
        num, den = _frac_pq(rhs)
        unknown, cn, cd = None, 0, 1       # coefficient of the unknown: sum 1/a
        distinct = 0
        for o, a in zip(range(0, len(digs), DIG), auts):
            d = digs[o:o + DIG]
            v = pq_of(d)
            if v == "X":
                return "X", None
            if v is None:
                if unknown is None:
                    unknown = d
                    distinct = 1
                elif unknown != d:
                    distinct = 2
                    continue
                cn, cd = cn * a + cd, cd * a       # + 1/a
                g = gcd(cn, cd)
                if g > 1:
                    cn //= g
                    cd //= g
                continue
            p, q = v
            q = q * a                              # v / a
            num, den = num * q - p * den, den * q
            g = gcd(num, den)
            if g > 1:
                num //= g
                den //= g
        if distinct > 1:
            return "O", None
        if unknown is None:
            if num != 0:
                detail = "; ".join(
                    f"{digs[o:o + DIG].hex()[:8]}/{a}={pq_of(digs[o:o + DIG])}"
                    f"[{_src(digs[o:o + DIG])}]"
                    for o, a in zip(range(0, len(digs), DIG), auts))
                raise ShardRefusal(f"shard: fibre {key.hex()[:12]} is "
                                   f"inconsistent (residual {num}/{den} "
                                   f"with every member valued; rhs {rhs}; "
                                   f"members {detail}); refuse.")
            return "C", None
        # value = (num/den) / (cn/cd)
        f = Fraction(num * cd, den * cn)
        return "V", (unknown, (f.numerator, f.denominator))

    state = {}
    first = {"C": 0, "V": 0, "O": 0, "X": 0}
    for key, digs, auts, rhs in records:
        cls, payload = classify(key, digs, auts, rhs)
        first[cls] += 1
        state[key] = (cls, payload)
        if cls == "V":
            proposals.setdefault(payload[0], payload[1])
    rounds_used = 0
    for _ in range(local_rounds):
        changed = False
        for key, digs, auts, rhs in records:
            cls, _pl = state[key]
            if cls not in ("O", "X"):
                continue
            cls2, payload = classify(key, digs, auts, rhs)
            if cls2 != cls:
                changed = True
                state[key] = (cls2, payload)
                if cls2 == "V":
                    proposals.setdefault(payload[0], payload[1])
        if not changed:
            break
        rounds_used += 1
    after = {"C": 0, "V": 0, "O": 0, "X": 0}
    checked_of = {}
    by_owner = {o: [] for o in range(n)}
    for key, digs, auts, rhs in records:
        cls, payload = state[key]
        after[cls] += 1
        checked_of[key] = (cls == "C")
        if cls == "V":
            d, (pn, pd) = payload
            by_owner[owner(key, n)].append(
                (key, canon_sha(digs, auts, rhs), d,
                 str(Fraction(pn, pd))))
    for o in by_owner:
        by_owner[o].sort(key=lambda e: e[0])
    counters = {"classes_first_pass": first, "classes_after_rounds": after,
                "local_rounds_used": rounds_used, "proposals_out": len(proposals)}
    return counters, by_owner, checked_of


# ---------------------------------------------------------- the shard --

class WorkerSampler:
    """Per-worker Private_Dirty maximum over the pool's children of THIS
    process (plan section 4.4). Initialised in the MAIN thread, so the
    synchronous end-of-phase `sample()` never races the thread's first
    iteration (review round 19, finding 3). `clean_samples` counts samples
    with zero unreadable workers -- the only ones the maximum is taken
    from."""

    def __init__(self):
        self.me = os.getpid()
        self.out = {"max_private_dirty": 0, "samples": 0, "clean_samples": 0,
                    "unreadable": 0, "nproc_at_max": 0,
                    # M12-D.4 (plan v3 §8 item 3): the TREE -- this parent
                    # and its workers -- as a time series on this node's
                    # wall clock: (t, tree_pss, tree_private_dirty,
                    # max_worker_private_dirty, nproc). The gate sums the
                    # series of the shards on one node at aligned times.
                    "series": []}

    @staticmethod
    def _smaps(pid):
        pss = pd = 0
        with open(f"/proc/{pid}/smaps_rollup") as fh:
            for ln in fh:
                if ln.startswith("Pss:"):
                    pss = int(ln.split()[1]) * 1024
                elif ln.startswith("Private_Dirty:"):
                    pd = int(ln.split()[1]) * 1024
        return pss, pd

    def sample(self):
        n_bad = 0
        best = 0
        nproc = 0
        tree_pss = tree_pd = 0
        try:
            self_pss, self_pd = self._smaps(self.me)
            tree_pss += self_pss
            tree_pd += self_pd
        except OSError:
            n_bad += 1
        try:
            for d in os.listdir("/proc"):
                if not d.isdigit():
                    continue
                try:
                    with open(f"/proc/{d}/stat") as fh:
                        if int(fh.read().split()[3]) != self.me:
                            continue
                except (OSError, IndexError, ValueError):
                    continue
                nproc += 1
                try:
                    pss, pd = self._smaps(d)
                    tree_pss += pss
                    tree_pd += pd
                    best = max(best, pd)
                except OSError:
                    n_bad += 1
        except OSError:
            pass
        o = self.out
        o["samples"] += 1
        o["unreadable"] += n_bad
        if n_bad == 0 and nproc:
            o["clean_samples"] += 1
            if best > o["max_private_dirty"]:
                o["max_private_dirty"] = best
                o["nproc_at_max"] = nproc
        if n_bad == 0:
            o["series"].append((round(time.time(), 2), tree_pss, tree_pd,
                                best, nproc))
        return best

    def run(self, stop_ev):
        while not stop_ev.is_set():
            self.sample()
            stop_ev.wait(2.0)


class MemSidecar:
    """l13_memory M-2.0b (`scientific_log/l13_memory/evidence/m20b/PREREG_M20B.md`),
    OUTPUT-ONLY: this process's memory, read from OUTSIDE by a child process
    (`scripts/memwatch_sidecar.py`, stdlib only): /proc/<pid>/status every
    `period_s` (O(1)), smaps_rollup at every mark and at most `smaps_duty` of
    wall otherwise. It replaces M-2.0's in-process sampler thread, whose cost
    was mostly waiting for the GIL and whose smaps reads grew with RSS (review
    round 1). `mark(label)` writes one line and returns: the target never waits
    on a mark. `close()` collects the sidecar's record. `inline_s` is THIS
    process's own time in the spawn, the marks and the close. With `rusage=True`
    every mark also records getrusage self / children and VmHWM, read here.
    Nothing it records reaches a role file, a task or a projection."""

    def __init__(self, period_s=0.5, rusage=False, smaps_duty=0.05):
        import subprocess
        t0 = time.perf_counter()
        self.period_s, self.rusage, self.smaps_duty = period_s, rusage, smaps_duty
        self._closed = None
        self._extra = []
        self._write_errors = 0
        self._spawn_error = None
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-I", "-S", str(SCRIPTS / "memwatch_sidecar.py"), str(os.getpid()),
                 repr(float(period_s)), repr(float(smaps_duty))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, close_fds=True)
        except OSError as e:                 # R2-fix F6: the memory record is void, never the task
            self.proc = None
            self._spawn_error = repr(e)
        self.inline_s = time.perf_counter() - t0

    def mark(self, label):
        if self._closed is not None:
            raise RuntimeError(f"MemSidecar.mark({label!r}) after close")
        if not isinstance(label, str) or not label or "\t" in label or "\n" in label:
            raise ValueError(f"MemSidecar.mark: label {label!r} must be a non-empty string without tab or newline")
        t0 = time.perf_counter()
        ex = {}
        if self.rusage:
            import resource
            ex = {"ru_maxrss_self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  "ru_maxrss_children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
                  "vm_hwm_target": _vm_hwm()}
        self._extra.append(ex)
        if self.proc is None:                # R2-fix F6: never spawned; close() voids the record
            self.inline_s += time.perf_counter() - t0
            return ex
        try:
            self.proc.stdin.write(f"M\t{label}\t{time.time():.6f}\n".encode())
            self.proc.stdin.flush()
        except OSError:
            self._write_errors += 1          # a dead sidecar: its record will say so
        self.inline_s += time.perf_counter() - t0
        return ex

    def close(self, timeout=120):
        """-> the record (idempotent). A sidecar that does not answer is killed and
        the record carries failures -1: the memory claim is void, never the run."""
        if self._closed is not None:
            return self._closed
        import subprocess
        t0 = time.perf_counter()
        if self.proc is None:                # R2-fix F6
            rec = {"mechanism": "sidecar", "version": 1, "error": f"spawn failed: {self._spawn_error}",
                   "failures": {"status": -1, "smaps": -1}, "intervals": []}
            rec["inline_s"] = round(self.inline_s + (time.perf_counter() - t0), 6)
            self._closed = rec
            return rec
        try:
            self.proc.stdin.write(b"E\n")
            self.proc.stdin.flush()
        except OSError:
            self._write_errors += 1
        try:
            out, _ = self.proc.communicate(timeout=timeout)
            rec = json.loads(out.decode().strip().splitlines()[-1])
        except (subprocess.TimeoutExpired, ValueError, IndexError, OSError) as e:
            self.proc.kill()
            self.proc.wait()
            rec = {"mechanism": "sidecar", "version": 1, "error": repr(e),
                   "failures": {"status": -1, "smaps": -1}, "intervals": []}
        ivs = rec.get("intervals") or []
        if len(ivs) == len(self._extra):
            for iv, ex in zip(ivs, self._extra):
                iv.update(ex)
        else:
            rec["failures"] = {"status": -1, "smaps": -1}
            rec["error"] = f"{len(ivs)} intervals for {len(self._extra)} marks"
        if self._write_errors:
            rec["failures"] = {"status": -1, "smaps": -1}
            rec["write_errors"] = self._write_errors
        rec["inline_s"] = round(self.inline_s + (time.perf_counter() - t0), 6)
        self._closed = rec
        return rec


def _vm_hwm():
    try:
        with open("/proc/self/status") as fh:
            for ln in fh:
                if ln.startswith("VmHWM:"):
                    return int(ln.split()[1]) * 1024
    except OSError:
        pass
    return 0


# l13_memory MG (scientific_log/l13_memory/evidence/mg/PREREG_MG.md): the memory guard.
MEM_GUARD_PERIOD_S = 0.2
_MEM_GUARD = [None]          # this task's MemGuard, when its issuance arms one (MG-3)


class MemGuard:
    """MG-3: `scripts/memguard.py` started on this task (or `target_pid`), armed with its
    node's limit. It must print READY within `ready_timeout` s, or the task REFUSES. On a
    trip the guard writes this attempt's refusal marker and kills the task and its
    descendants; otherwise `close()` collects its record for the manifest. The guard's
    stderr is the task's, so a trip's final record lands in the attempt's log."""

    def __init__(self, limit_bytes, period_s, step_dir, shard, attempt, trip_after_s=None,
                 target_pid=None, ready_timeout=30):
        import select
        import subprocess
        self._closed = None
        self._rest = b""
        args = [sys.executable, "-I", "-S", str(SCRIPTS / "memguard.py"),
                str(target_pid or os.getpid()), str(int(limit_bytes)), repr(float(period_s)),
                str(step_dir), str(int(shard)), str(int(attempt))]
        if trip_after_s is not None:
            args.append(repr(float(trip_after_s)))
        try:
            self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         close_fds=True)
        except OSError as e:
            raise ShardRefusal(f"MEMORY GUARD: armed but not ready: cannot start "
                               f"memguard.py ({e!r}); refuse.")
        fd, buf, t_end = self.proc.stdout.fileno(), b"", time.monotonic() + ready_timeout
        while b"\n" not in buf:
            left = t_end - time.monotonic()
            r = select.select([fd], [], [], max(left, 0))[0] if left > 0 else []
            chunk = os.read(fd, 65536) if r else b""
            if not chunk:
                break
            buf += chunk
        line, _, self._rest = buf.partition(b"\n")
        if not line.startswith(b"READY "):
            self._stop()
            raise ShardRefusal(f"MEMORY GUARD: armed but not ready "
                               f"({line[:300].decode(errors='replace') or 'no answer'}); refuse.")
        self.ready = json.loads(line[6:])

    def _stop(self):
        try:
            self.proc.kill()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:                    # noqa: BLE001
            pass

    def close(self, timeout=60):
        """-> the guard's record (idempotent). A guard that does not answer is killed and
        the record is void: `error` set, failures -1."""
        if self._closed is not None:
            return self._closed
        import subprocess
        try:
            self.proc.stdin.write(b"E\n")
            self.proc.stdin.flush()
        except OSError:
            pass
        try:
            out, _ = self.proc.communicate(timeout=timeout)
            rec = json.loads((self._rest + out).decode().strip().splitlines()[-1])
        except (subprocess.TimeoutExpired, ValueError, IndexError, OSError) as e:
            self._stop()
            rec = {"mechanism": "memguard", "version": 1, "error": repr(e), "failures": -1}
        self._closed = rec
        return rec


def mem_guard_close():
    """MG-3: close this task's guard, if armed, -> its record (None when unarmed). A void
    record (the guard died or a read failed) is a task ERROR, retried like any crash."""
    g = _MEM_GUARD[0]
    if g is None:
        return None
    rec = g.close()
    if rec.get("mechanism") != "memguard" or rec.get("error") or rec.get("failures") != 0 \
            or rec.get("tripped") is not False:
        raise RuntimeError(f"MEMORY GUARD: the guard's record is void: {str(rec)[:300]}")
    return rec


def mem_guard_summary(metas):
    """MG-2: a step's guard records (the accepted attempts' `attempt` dicts) per host ->
    {host: {peak_used_bytes, effective_bytes, memtotal_bytes, tasks, samples}}, or None
    when no attempt carries one. Every task reads the whole node, so a host's peak is the
    largest reading of any of its tasks."""
    out = {}
    for m in metas:
        g = m.get("mem_guard")
        if not isinstance(g, dict):
            continue
        h = out.setdefault(m.get("host"), {"peak_used_bytes": 0, "effective_bytes": None,
                                           "memtotal_bytes": 0, "tasks": 0, "samples": 0})
        h["peak_used_bytes"] = max(h["peak_used_bytes"], g.get("max_used_bytes") or 0)
        e = g.get("effective_bytes")
        h["effective_bytes"] = e if h["effective_bytes"] is None else min(h["effective_bytes"], e)
        h["memtotal_bytes"] = max(h["memtotal_bytes"], g.get("memtotal_bytes") or 0)
        h["tasks"] += 1
        h["samples"] += g.get("samples") or 0
    return out or None


def mem_guard_refusal(step_name, trips):
    """MG-2: the ONE refusal of a step in which the guard stopped tasks. `trips`:
    [{shard, attempt, result (the marker)}]."""
    gib = float(1 << 30)
    parts = []
    for t in sorted(trips, key=lambda t: t["shard"]):
        r = t["result"]
        g = r.get("mem_guard") or {}
        parts.append(f"shard {t['shard']} attempt {t['attempt']} on {r.get('host')}: used "
                     f"{(g.get('max_used_bytes') or 0) / gib:.2f} GiB of "
                     f"{(g.get('effective_bytes') or 0) / gib:.2f} GiB")
    return (f"MEMORY GUARD: {step_name}: the guard stopped {len(trips)} task(s) before the "
            f"kernel's out-of-memory killer -- " + "; ".join(parts) + ". Nothing is retried. "
            f"`--resume` continues from the last closed barrier; run it on nodes with more "
            f"memory if needed (the node type and count are not part of the run's identity). "
            f"The coordinator's lock is released; remove nothing by hand (l13_memory MG). Refuse.")


def verify_task_envelope(task_path):
    """The task through ONE descriptor, then every pinned value against
    THIS process: format / owner version, the pinned environment (and no
    unpinned control), the engine, the source map. -> (task, bytes, sha).
    Shared by the producer tasks (`run_task`) and the owner tasks."""
    try:
        tfd = os.open(task_path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise ShardRefusal(f"shard: cannot open task {task_path} ({e})")
    try:
        fstat_regular(tfd, "task")
        task_bytes = read_all(tfd)
    finally:
        os.close(tfd)
    task_sha = sha256_bytes(task_bytes)
    try:
        task = json.loads(task_bytes)
    except ValueError as e:
        raise ShardRefusal(f"shard: task {task_path} is not JSON ({e})")
    if task.get("format_version") != FORMAT_VERSION or \
            task.get("owner_version") != OWNER_VERSION:
        raise ShardRefusal(f"shard: task format/owner version "
                           f"{task.get('format_version')}/"
                           f"{task.get('owner_version')} vs this binary's "
                           f"{FORMAT_VERSION}/{OWNER_VERSION}; refuse.")
    for name, want in task["pinned_env"].items():
        got = os.environ.get(name)
        if got != want:
            raise ShardRefusal(f"shard: environment {name}={got!r} but the "
                               f"task pins {want!r}; refuse.")
    extra = sorted(k for k in os.environ
                   if (k.startswith("BOOTSTRAP_RULES_")
                       or k.startswith("PIPELINE_"))
                   and k not in task["pinned_env"])
    if extra:
        raise ShardRefusal(f"shard: unpinned pipeline controls in the "
                           f"environment: {extra}; the launcher must "
                           f"sanitise. Refuse.")
    if os.environ.get("BOOTSTRAP_RULES_ENGINE", "pure") != task["engine"]:
        raise ShardRefusal(f"shard: engine "
                           f"{os.environ.get('BOOTSTRAP_RULES_ENGINE')} vs "
                           f"the task's {task['engine']}; refuse.")
    src = sha256_files()
    if src != task["source"]:
        diff = sorted(k for k in set(src) | set(task["source"])
                      if src.get(k) != task["source"].get(k))
        raise ShardRefusal(f"shard: source differs from the task's on "
                           f"{diff[:5]}{'...' if len(diff) > 5 else ''}; "
                           f"a requeued task must run the code that issued "
                           f"it. Refuse.")
    return task, task_bytes, task_sha


def owner_task(task, task_bytes, task_sha, attempt):
    """An OWNER-RESIDENT task (T2 point 3): the same envelope, attempt
    directory, kill hook, manifest schema and markers as a producer task,
    but no loop input and no `idx_prev` -- the `owner_resident` task
    function runs over the input directories the payload binds by manifest
    sha and publishes its role files into the attempt directory; this
    entry writes the executor's manifest (the commit) from what it returns."""
    import owner_resident as OR
    t_start = time.time()
    shard = task["shard"]
    n_sh = task["N"]
    kind = task["step"]["kind"]
    roles = task["roles"]
    step_fd = open_dir(task["step_dir"], what="shard: step directory")
    final = _attempt_dirname(shard, attempt)
    try:
        os.mkdir(final, 0o755, dir_fd=step_fd)
    except FileExistsError:
        raise ShardRefusal(f"shard: {final} already exists; an attempt "
                           f"number is never reused. Refuse.")
    afd = open_dir(final, dir_fd=step_fd, what="shard: attempt directory")
    outdir = os.path.join(task["step_dir"], final)
    t_ready = time.time()
    # l13_memory M-2.0b (PREREG_M20B.md): the task's memory read from OUTSIDE by a
    # sidecar (the in-task smaps thread it replaces cost 0.02-0.34 s per sample at
    # 0.5-13 GiB, review round 1); one interval `task`; the owner-schema keys keep
    # their meaning (peaks over smaps samples)
    mw = MemSidecar(period_s=0.5)
    lay = OR.BoundLayout(task["payload"], n_sh, outdir)
    try:
        res = OR.run_owner_task(kind, task["step"]["phase"], shard, n_sh, lay, task["payload"])
        mw.mark("task")
    finally:
        mem = mw.close()
    res["memory"] = mem
    files = res["files"]
    if sorted(files) != sorted(roles):
        raise ShardRefusal(f"shard: owner task {kind} produced roles {sorted(files)} "
                           f"!= the task's {sorted(roles)}; refuse.")
    proj_roles = {r: {"sha256": files[r]["sha"], "bytes": files[r]["bytes"],
                      "count": files[r]["count"]} for r in roles}
    if task.get("test_kill_attempt") == attempt:
        import signal
        print(f"shard {shard} attempt {attempt}: TEST KILL HOOK -- role "
              f"files written, manifest not; SIGKILL to self", flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
    projection = {"roles": proj_roles, "counters": res["counters"],
                  "kpath_counts": {}, "owner": res.get("extra", {})}
    mg_rec = mem_guard_close()           # l13_memory MG-3: guarded until here
    t_done = time.time()
    manifest = {
        "format_version": FORMAT_VERSION, "task_sha": task_sha,
        "projection": projection,
        "attempt": {"shard": shard, "attempt": attempt,
                    "host": os.uname().nodename, "pid": os.getpid(),
                    "slurm_job": os.environ.get("SLURM_JOB_ID"),
                    "slurm_step": os.environ.get("SLURM_STEP_ID"),
                    "cpus_allowed": cpus_allowed(),
                    "engine": task["engine"], "loop": task["loop"],
                    "t_start": round(t_start, 3), "t_ready": round(t_ready, 3),
                    "t_done": round(t_done, 3),
                    "startup_s": round(t_ready - t_start, 3),
                    "work_s": round(res.get("wall_s", t_done - t_ready), 3),
                    "wall_s": round(time.time() - t_start, 3),
                    "rss_done": proc_rss(), "memory": res.get("memory", {}),
                    # l13_memory MG-3: the guard's record; absent unarmed
                    **({"mem_guard": mg_rec} if mg_rec is not None else {}),
                    "io_pre_manifest": proc_io()}}
    publish_bytes(afd, "manifest.json",
                  json_dumps_canonical(manifest).encode())   # the commit
    post = {"rss_after_commit": proc_rss(), "t_commit": round(time.time(), 3)}
    try:
        write_marker(step_fd, "done", shard, attempt, post)
    except ShardRefusal:
        pass
    os.fsync(afd)
    os.close(afd)
    os.fsync(step_fd)
    os.close(step_fd)
    print(f"owner {shard} attempt {attempt} {task['step']['name']}: "
          f"{res['counters']} in {time.time() - t_start:.1f}s", flush=True)
    return 0


def producer_startup(task, L, phases=None, state=True):
    """A producer task's startup after the envelope, as ONE function so
    that `scripts/startup_floor.py` can replay it on a retained run
    directory and time it (barrier_floor F-0, 2026-09-22): the packed
    loop-(L-1) input hashed through the descriptor that will be consumed
    and bound to the task; `idx_prev`; the state snapshot -- manifest,
    `known.keys` verified and REBUILT into the flat table, `opened.keys`
    verified into the sorted-key index, the value table in step-1 mode.
    Every refusal is the one `run_task` raised before the extraction.
    `state=False` (the harness only, on a run directory whose state files
    were reclaimed) stops after `idx_prev` and returns None for the rest.

    `phases`, when given, receives the monotonic seconds of each term:
    `input_hash` (open + sha256 of the whole packed file), `idx_hash` (the
    same for the digest index), `idx_prev` (the index opened: header
    binding to the packed file, mmap, sortedness), `state_manifest`,
    `known` (sha through the descriptor + read + `rebuild_known`),
    `opened` (same + `SortedKeys`), `values`. Their sum is the startup
    minus the envelope.
    -> (dlm1, idx_prev RSS delta, step_fd, state_fd, known, opened, vtab)."""
    import pipeline_prototype as pp
    from packed_input import NZ_DIR, PACKED_DIR, PackedLoop, PackedIndex
    ph = phases if phases is not None else {}
    t = [time.monotonic()]

    def lap(name):
        now = time.monotonic()
        ph[name] = round(now - t[0], 3)
        t[0] = now

    # l13_memory NZ: the input's KIND picks its directory, and the file's magic must be the kind's
    kind = task["input"].get("kind", "full")
    if kind not in ("full", "nonzero"):
        raise ShardRefusal(f"shard: input kind {kind!r}; refuse.")
    in_dir = NZ_DIR if kind == "nonzero" else PACKED_DIR
    pk_path = in_dir / task["input"]["name"]
    dlm1 = PackedLoop(pk_path)
    got_sha, got_n = sha256_fd(dlm1._fh.fileno())
    if (got_sha, got_n) != (task["input"]["sha256"], task["input"]["bytes"]):
        raise ShardRefusal(f"shard: packed input {pk_path.name} hashes to "
                           f"{got_sha[:16]} ({got_n} B), the task binds "
                           f"{task['input']['sha256'][:16]} "
                           f"({task['input']['bytes']} B); refuse.")
    if dlm1.loop != L - 1:
        raise ShardRefusal(f"shard: packed input is loop {dlm1.loop}, task "
                           f"is L = {L}; refuse.")
    if dlm1.nonzero_only != (kind == "nonzero"):
        raise ShardRefusal(f"shard: packed input {pk_path} is "
                           f"{'PKLNZ001 (nonzero rows)' if dlm1.nonzero_only else 'a full file'}, "
                           f"the task's input kind is {kind}; refuse.")
    lap("input_hash")
    pp._G["dlm1"] = dlm1
    # barrier_floor F-1 (2026-09-22): `idx_prev` is the mmapped digest
    # index `loop_<L-1>.idx`, bound by the task like the packed file --
    # sha256 through the descriptor that is then mmapped -- and bound to
    # the packed file by `PackedIndex` (the digest-region sha in its
    # header). No per-task build: the dict this replaces was 22 M entries,
    # 2.9 GiB and ~19 s in every producer task at L = 12 (F-0).
    idx_b = task["input"].get("idx")
    if not idx_b:
        raise ShardRefusal("shard: the task binds no digest index "
                           "(input.idx); a coordinator of this source "
                           "always binds one. Refuse.")
    idx_path = in_dir / idx_b["name"]
    try:
        ifd = os.open(idx_path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise ShardRefusal(f"shard: cannot open the digest index "
                           f"{idx_path} ({e}); refuse.")
    try:
        fstat_regular(ifd, "shard: digest index")
        got_sha, got_n = sha256_fd(ifd)
    except BaseException:
        os.close(ifd)
        raise
    if (got_sha, got_n) != (idx_b["sha256"], idx_b["bytes"]):
        os.close(ifd)
        raise ShardRefusal(f"shard: digest index {idx_path.name} hashes to "
                           f"{got_sha[:16]} ({got_n} B), the task binds "
                           f"{idx_b['sha256'][:16]} ({idx_b['bytes']} B); "
                           f"refuse.")
    lap("idx_hash")
    _rss0 = proc_rss()
    try:
        pp._G["idx_prev"] = PackedIndex(idx_path, dlm1, fd=ifd)
    except ValueError as e:
        raise ShardRefusal(f"shard: {e}")
    _rss_idx = proc_rss() - _rss0             # component row: idx_prev
    lap("idx_prev")
    # l13_memory NZ: under the nonzero input a lookup miss reads 0 (`_prev_coeff`); the
    # audit binds the FULL loop-(L-1) file and its index like the input, and checks
    # every lookup against them
    pp._G["prev_nonzero"] = kind == "nonzero"
    pp._G["prev_audit"] = None
    aud = task["input"].get("audit")
    if aud:
        if kind != "nonzero":
            raise ShardRefusal("shard: an input audit without the nonzero input; refuse.")
        full = PackedLoop(PACKED_DIR / aud["name"])
        got_sha, got_n = sha256_fd(full._fh.fileno())
        if (got_sha, got_n) != (aud["sha256"], aud["bytes"]) or full.nonzero_only or full.loop != L - 1:
            raise ShardRefusal(f"shard: the audit's full input {aud['name']} hashes to {got_sha[:16]} "
                               f"({got_n} B, loop {full.loop}, nonzero_only {full.nonzero_only}); the task "
                               f"binds {aud['sha256'][:16]} ({aud['bytes']} B) of loop {L - 1}; refuse.")
        fpath = PACKED_DIR / aud["idx"]["name"]
        try:
            ffd = os.open(fpath, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError as e:
            raise ShardRefusal(f"shard: cannot open the audit's digest index {fpath} ({e}); refuse.")
        try:
            fstat_regular(ffd, "shard: audit digest index")
            got_sha, got_n = sha256_fd(ffd)
        except BaseException:
            os.close(ffd)
            raise
        if (got_sha, got_n) != (aud["idx"]["sha256"], aud["idx"]["bytes"]):
            os.close(ffd)
            raise ShardRefusal(f"shard: the audit's digest index {fpath.name} hashes to {got_sha[:16]} "
                               f"({got_n} B), the task binds {aud['idx']['sha256'][:16]}; refuse.")
        try:
            pp._G["prev_audit"] = (full, PackedIndex(fpath, full, fd=ffd))
        except ValueError as e:
            raise ShardRefusal(f"shard: audit index: {e}")
        lap("audit_input")
    pp._G["r0_budget"] = task["flags"]["r0_budget"]
    # B-9: the H-0 port's survey needs the per-orbit sym (`_survey_job` returns
    # it only under _G["presat"]); set for that step kind alone
    pp._G["presat"] = (task.get("step") or {}).get("kind") == "vsurvey"
    pp._G["rulec"] = bool(task["flags"]["rulec"])
    pp._G["rulec_member"] = bool(task["flags"]["rulec_member"])
    if "rulec_member" in task["payload"]:
        # a determination round's open (W-3: det drivers are UNKNOWN graphs)
        pp._G["rulec_member"] = bool(task["payload"]["rulec_member"])
    if not state:
        return dlm1, _rss_idx, None, None, None, None, None
    # ---- the step directory, held
    step_fd = open_dir(task["step_dir"], what="shard: step directory")
    state_fd = open_dir(task["state_dir"], what="shard: state directory")
    # ---- the state: manifest (raw shas) -> files -> semantic checks
    #      against the TASK (section 2.2)
    mfd = os.open("manifest.json", os.O_RDONLY | os.O_NOFOLLOW,
                  dir_fd=state_fd)
    try:
        fstat_regular(mfd, "state manifest")
        smf_raw = read_all(mfd)
    finally:
        os.close(mfd)
    # F-4 (condition 2): the state manifest is BOUND by the task, so the bindings
    # the shard is about to follow are the ones its issuance wrote
    want_m = task["state"].get("manifest_sha")
    if want_m is not None:
        got_m = sha256_bytes(smf_raw)
        if got_m != want_m:
            raise ShardRefusal(f"shard: {task['state_dir']}/manifest.json hashes to {got_m[:16]}, the "
                               f"task binds {want_m[:16]}; refuse.")
    try:
        smf = json.loads(smf_raw)
    except ValueError as e:
        raise ShardRefusal(f"shard: {task['state_dir']}/manifest.json is not JSON ({e}); refuse.")
    lap("state_manifest")
    if smf.get("state_format") == STATE_FORMAT or want_m is not None:
        if smf.get("state_format") != STATE_FORMAT:
            raise ShardRefusal(f"shard: the task binds a state manifest but {task['state_dir']} is "
                               f"state_format {smf.get('state_format')!r}, not {STATE_FORMAT}; refuse.")
        if want_m is None:
            raise ShardRefusal(f"shard: {task['state_dir']} is the F-4 state but the task binds no "
                               f"manifest sha; refuse.")
        if _STEP1:
            raise ShardRefusal("shard: the F-4 state has no value table and "
                               "BOOTSTRAP_RULES_SHARD_STEP1 is on; refuse.")
        known, opened = _consume_bound_state(task, smf, lap)
        pp._G["known"] = known
        return dlm1, _rss_idx, step_fd, state_fd, known, opened, None
    kfd = open_verified(state_fd, "known.keys", smf["known.keys"]["sha256"],
                        smf["known.keys"]["bytes"], "shard: known keys")
    known = rebuild_known(read_all(kfd), task["state"]["n_known"],
                          task["state"]["known_sha"])
    os.close(kfd)
    lap("known")
    ofd = open_verified(state_fd, "opened.keys",
                        smf["opened.keys"]["sha256"],
                        smf["opened.keys"]["bytes"], "shard: opened keys")
    opened = SortedKeys(read_all(ofd), task["state"]["n_opened"],
                        task["state"]["opened_sha"])
    os.close(ofd)
    lap("opened")
    # M12-D.6 step 1: the value table (plan v3 section 3.1), bound by the
    # task's values_sha like the known keys. Present ONLY in step-1 mode --
    # with the flag off the coordinator publishes no value table and the
    # shard classifies nothing, so there is nothing to bind.
    if _STEP1:
        vfd = open_verified(state_fd, "values.tab", smf["values.tab"]["sha256"],
                            smf["values.tab"]["bytes"], "shard: value table")
        vtab = ValueTable(read_all(vfd), task["state"]["n_values"],
                          task["state"]["values_sha"])
        os.close(vfd)
    else:
        vtab = None
    lap("values")
    pp._G["known"] = known
    return dlm1, _rss_idx, step_fd, state_fd, known, opened, vtab


def _consume_bound_state(task, smf, lap):
    """F-4's state, on the shard: the N owner slices the state manifest binds,
    each K manifest verified THROUGH A DESCRIPTOR against the sha this
    issuance accepted (never re-derived from the pathname), each of its two
    key files opened through `open_verified` and consumed through THAT
    descriptor, the two roots recomputed from the shas so verified and
    compared with the task's. -> (known table, opened index).

    The order matters: every binding is checked before one key is inserted,
    so a refusal costs nothing and cannot half-build the state."""
    import owner_resident as OR
    n = task["N"]
    if smf.get("N") != n:
        raise ShardRefusal(f"shard: the state manifest is for N = {smf.get('N')}, the task for {n}; refuse.")
    owners = smf.get("owners")
    if not isinstance(owners, list) or len(owners) != n:
        raise ShardRefusal(f"shard: the state manifest binds {len(owners) if isinstance(owners, list) else '?'} "
                           f"owners, N = {n}; refuse.")
    binds = StateBindings(owners, n)            # the shape, the sizes, the two roots
    st = task["state"]
    for role, root, want, cnt, n_want in (("known.keys", binds.known_root, st["known_sha"], binds.n_known, st["n_known"]),
                                          ("opened.keys", binds.opened_root, st["opened_sha"], binds.n_opened, st["n_opened"])):
        if root != want:
            raise ShardRefusal(f"shard: the {role} root over the manifest's bindings is {root[:16]}, the task "
                               f"binds {str(want)[:16]}; the state is not the one this task was issued for. Refuse.")
        if cnt != n_want:
            raise ShardRefusal(f"shard: {cnt} {role} over the bindings, the task declares {n_want}; refuse.")
    # every K manifest against its binding, and its own file entries against the state's copies
    for o, e in enumerate(binds.owners):
        km = OR.bound_manifest(e["dir"], e["manifest_sha"], what=f"shard: owner {o}'s K slice")
        try:
            kf = OR.files_of(km)
        except (KeyError, TypeError, AttributeError):
            raise ShardRefusal(f"shard: owner {o}'s K manifest declares no files; refuse.")
        for role in StateBindings.ROLES:
            d = kf.get(role)
            if not isinstance(d, dict):
                raise ShardRefusal(f"shard: owner {o}'s K slice publishes no {role} (a slice written before "
                                   f"barrier_floor F-4); refuse.")
            b = e[role]
            if (d.get("sha"), d.get("bytes"), d.get("count")) != (b["sha256"], b["bytes"], b["count"]):
                raise ShardRefusal(f"shard: owner {o}'s K manifest declares {role} as "
                                   f"{str(d.get('sha'))[:16]} ({d.get('bytes')} B), the state manifest binds "
                                   f"{b['sha256'][:16]} ({b['bytes']} B); refuse.")
    lap("state_bindings")
    # the files, each read ONCE into this process's own memory with the sha
    # taken over exactly the bytes read (review round 8 on F-2S, HIGH 1). An
    # mmap of the published file would show an in-place write made after
    # the hash, and `known` answers out of these bytes for the whole task in
    # index mode; in table mode the old hash-then-insert order left the same
    # hole as a window. Both modes read the same way, so the A/B compares
    # the structure and nothing else.
    # a real task always names its step (run_task reads it first); a task that does not
    # consumes everything, the behaviour before N-8
    kind = (task.get("step") or {}).get("kind")
    if _SCOPE_STEP and kind in ("survey", "vsurvey"):
        # N-8: the survey step consumes no `known`; its files are not read
        # (B-9's vsurvey is a survey)
        known = UnconsumedKnown(binds.n_known)
    else:
        kgroups = [[(OR.read_private(e["dir"], role, e[role]["sha256"], e[role]["bytes"],
                                     what=f"shard: owner {o} {role}"), e[role]["count"])
                    for role in StateBindings.KNOWN_ROLES]
                   for o, e in enumerate(binds.owners)]
        if _KNOWN_INDEX:
            # F-2S: the membership structure IS the verified private keys plus a
            # bucket index over them; the pool's forks share the pages
            # copy-on-write (they are never written) instead of each process
            # holding a rebuilt table.
            known = SortedKnownParts(kgroups, binds.n_known, n)
        else:
            known = rebuild_known_parts(kgroups, binds.n_known, n)
        del kgroups                              # table mode: the table holds the keys now
    lap("known")
    if _SCOPE_STEP and kind in ("open", "vopen", "r0open"):
        # N-8: the open step probes `opened` only with keys routed to it, so it
        # reads its OWN part -- privately, the sha over the bytes read -- and a
        # key of another owner is a refusal, not a False
        sh_ = task["shard"]
        e = binds.owners[sh_]
        raw = OR.read_private(e["dir"], "opened.keys", e["opened.keys"]["sha256"], e["opened.keys"]["bytes"],
                              what=f"shard: owner {sh_} opened.keys")
        opened = OwnOpenedPart(raw, e["opened.keys"]["count"], sh_, n)
    else:
        oparts = [(OR.open_mapped(e["dir"], "opened.keys", e["opened.keys"]["sha256"], e["opened.keys"]["bytes"],
                                  what=f"shard: owner {o} opened.keys"), e["opened.keys"]["count"])
                  for o, e in enumerate(binds.owners)]
        opened = SortedKeyParts(oparts, binds.n_opened, n)
    lap("opened")
    return known, opened


def _u8rows(buf, width, expect_count, what):
    """A run of fixed-width rows as an (n, width) uint8 view: whole rows and
    the declared count, or a refusal."""
    import numpy as np
    if isinstance(buf, np.ndarray) and buf.ndim == 2:
        if buf.shape[1] != width or buf.dtype != np.uint8:
            raise ShardRefusal(f"{what}: rows of {buf.shape[1]} B, not {width}; refuse.")
        if expect_count is not None and len(buf) != expect_count:
            raise ShardRefusal(f"{what}: {len(buf)} rows, {expect_count} declared; refuse.")
        return buf
    nb = len(buf)
    if nb % width:
        raise ShardRefusal(f"{what}: {nb} B is not a whole number of {width}-byte rows; refuse.")
    n = nb // width
    if expect_count is not None and n != expect_count:
        raise ShardRefusal(f"{what}: {n} rows, {expect_count} declared; refuse.")
    return np.frombuffer(buf, dtype=np.uint8).reshape(n, width)


def _col(rows, a, b, dt):
    """Bytes a:b of every row as one contiguous 1-D array of dtype dt."""
    import numpy as np
    return np.ascontiguousarray(rows[:, a:b]).view(dt).ravel()


def _lex_strictly_increasing(cols):
    """cols: equal-length 1-D arrays, most significant first. True iff the
    rows are STRICTLY increasing in the lexicographic order of the columns
    (so, in particular, no two rows are equal)."""
    import numpy as np
    n = len(cols[0])
    if n < 2:
        return True
    gt = np.zeros(n - 1, bool)
    eq = np.ones(n - 1, bool)
    for c in cols:
        gt |= eq & (c[1:] > c[:-1])
        eq &= c[1:] == c[:-1]
    return bool(gt.all())


def _vrow_sort_cols(rows):
    """The (key, src, idx, dtspec) order of vrows -- the (key, driver, dtspec)
    order, l13_memory M-4 -- as big-endian columns over the first 24 bytes,
    most significant first: byte order IS the order of `sort_key_of`."""
    return [_col(rows, 0, 8, ">u8"), _col(rows, 8, 16, ">u8"), _col(rows, 16, 24, ">u8")]


def _key_cols(rows):
    return [_col(rows, 0, 8, ">u8"), _col(rows, 8, 16, ">u8")]


def vrows_check(buf, n_src, expect_count=None, what="vrows", src_eq=None, idx_end=None):
    """B-9 plan WP-2: the VECTORIZED acceptance of a vrows run. Whole rows and
    the declared count (the framing and exact-EOF the per-entry decode
    checked); every contribution a NONZERO REDUCED fraction with a positive
    denominator; `src` naming one of the step's `n_src` drivers files; and,
    stricter than the round-12 decode loop, the rows STRICTLY increasing in
    (key, src, idx, dtspec) = (key, driver, dtspec) -- sorted, no duplicate;
    the dtspec bytes' unused high bits clear. The coordinator, which knows
    the producing shard and its drivers file (round 13, finding 11), also
    passes `src_eq` (every row's src) and `idx_end` (the file's entry count:
    every row's index inside it; l13_memory M-4, in place of the byte
    offset's `off_end`). -> the (n, 40) uint8 view."""
    import numpy as np
    rows = _u8rows(buf, VROW_SIZE, expect_count, what)
    if len(rows):
        num, den = vrow_num(rows), vrow_den(rows)
        src = vrow_src(rows)
        if not bool((den > 0).all()) or not bool((num != 0).all()):
            raise ShardRefusal(f"{what}: a contribution with a zero or out-of-range numerator or a non-positive "
                               f"denominator; refuse.")
        if not bool((np.gcd(np.abs(num), den) == 1).all()):
            raise ShardRefusal(f"{what}: a contribution that is not a reduced fraction; refuse.")
        if not bool((src < n_src).all()):
            raise ShardRefusal(f"{what}: a row names a drivers file outside the step's {n_src}; refuse.")
        if src_eq is not None and not bool((src == src_eq).all()):
            raise ShardRefusal(f"{what}: a row names drivers file {int(src[src != src_eq][0])}, not its "
                               f"producer's {src_eq}; refuse.")
        if idx_end is not None and not bool((vrow_idx(rows).astype(np.int64) < int(idx_end)).all()):
            raise ShardRefusal(f"{what}: a row's driver index runs past its drivers file "
                               f"({idx_end} entries); refuse.")
        if bool((_col(rows, 21, 22, "u1") >> 4).any()):
            raise ShardRefusal(f"{what}: a row's dtspec bytes set a bit above its four 5-bit fields; refuse.")
        if not _lex_strictly_increasing(_vrow_sort_cols(rows)):
            raise ShardRefusal(f"{what}: rows not strictly increasing in (key, driver, dtspec); refuse.")
    return rows


def r0items_check(buf, expect_count=None, what="r0items"):
    """B-9 plan WP-2: the VECTORIZED acceptance of an r0items run -- whole rows,
    the declared count, every orbit sym nonzero, keys STRICTLY increasing.
    -> the (n, 25) uint8 view."""
    rows = _u8rows(buf, R0ITEM_SIZE, expect_count, what)
    if len(rows):
        if not bool((_col(rows, 20, 22, "<u2") > 0).all()):
            raise ShardRefusal(f"{what}: an orbit with sym 0; refuse.")
        if not _lex_strictly_increasing(_key_cols(rows)):
            raise ShardRefusal(f"{what}: keys not strictly increasing; refuse.")
    return rows


def group_starts(rows):
    """Rows sorted by key -> the start index of every key's group."""
    import numpy as np
    n = len(rows)
    if n == 0:
        return np.zeros(0, np.int64)
    k0, k1 = _key_cols(rows)
    new = np.ones(n, bool)
    new[1:] = (k0[1:] != k0[:-1]) | (k1[1:] != k1[:-1])
    return np.flatnonzero(new)


def group_nonzero(starts, num, den, _block=1 << 20):
    """B-9 plan WP-2: the EXACT per-group sums of the rationals num/den (den >
    0) over rows grouped by `starts` (group g = rows starts[g] ..
    starts[g + 1] - 1). -> bool array, True where a group's sum is NONZERO.
    Integer arithmetic on the least common denominator D of the denominators
    present -- exact rational arithmetic, no float and no modulus -- when every
    scaled term and every group sum provably fits int64 (max|num| x max(D/den)
    x the largest group < 2**62); otherwise the same test in Fraction, group
    by group. tests/test_b9_presat_owner.py checks the two paths against
    Fraction on random data. l13_memory M-2b (PREREG_M2B.md (c)): the integer
    path runs in blocks of `_block` groups, so its temporaries are bounded by
    a block instead of every row at once; each group's sum is over the same
    rows (offsets rebased to the block), under the same bound."""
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
        G = len(starts)
        out = np.empty(G, bool)
        for g0 in range(0, G, _block):
            g1 = min(G, g0 + _block)
            a, b = int(starts[g0]), (int(starts[g1]) if g1 < G else n)
            out[g0:g1] = np.add.reduceat(num[a:b] * mult[np.searchsorted(ud, den[a:b])],
                                         starts[g0:g1] - a) != 0
        return out
    out = np.zeros(len(starts), bool)
    bounds = np.append(starts, n).tolist()
    nl, dl = num.tolist(), den.tolist()
    for g in range(len(starts)):
        t = Fraction(0)
        for i in range(bounds[g], bounds[g + 1]):
            t += Fraction(nl[i], dl[i])
        out[g] = t != 0
    return out


def _read_rows_into(inputs, width, check, what):
    """l13_memory M-2 (PREREG_M2.md (c)): every inbound file, verified through its
    descriptor (`open_verified`: regular, declared size, sha256), read DIRECTLY
    into one preallocated (n, width) array -- no per-file bytes, no
    concatenation -- and checked in place (`check(view, count, what)`).
    -> (rows, n_declared)."""
    import numpy as np
    n_ = 0
    for inp in inputs:
        c = inp["count"]
        if not isinstance(c, int) or c < 0 or inp["bytes"] != c * width:
            raise ShardRefusal(f"shard: inbound {what} {inp['name']}: {inp['bytes']} B for {c} rows of "
                               f"{width} B; refuse.")
        n_ += c
    rows = np.empty((n_, width), np.uint8)
    pos = 0
    for inp in inputs:
        c = inp["count"]
        ifd_dir = open_dir(inp["dir"], what=f"shard: {what} attempt")
        ifd = open_verified(ifd_dir, inp["name"], inp["sha"], inp["bytes"], f"shard: inbound {what}")
        os.close(ifd_dir)
        try:
            os.lseek(ifd, 0, os.SEEK_SET)
            mv = memoryview(rows[pos:pos + c]).cast("B") if c else memoryview(b"")
            got = 0
            while got < len(mv):
                k = os.readv(ifd, [mv[got:]])
                if k == 0:
                    break
                got += k
            if got != len(mv) or os.read(ifd, 1):
                raise ShardRefusal(f"shard: inbound {what} {inp['name']}: read {got} B of "
                                   f"{len(mv)} (or more than declared); refuse.")
        finally:
            os.close(ifd)
        check(rows[pos:pos + c], c, f"shard: inbound {what} {inp['name']}")
        pos += c
    return rows, n_


def _read_rows_sorted(inputs, width, check, sort_cols, what):
    """l13_memory M-2b (PREREG_M2B.md (a)): the SORTED union of the inbound
    files without a second full copy. Each file is verified through its
    descriptor (`open_verified`, as `_read_rows_into` does), MAPPED from that
    descriptor and checked in place (`check(view, count, what)`); its sort
    columns are written into preallocated full-length columns in input order;
    ONE stable lexsort of them gives the order -- today's lexsort of the
    concatenation, so the same permutation -- and the rows are gathered file
    by file from the mappings straight into their sorted positions in ONE
    preallocated array (the anonymous peak: the array, the columns and the
    permutation; not the rows twice). -> (rows, n_declared)."""
    import numpy as np
    n_ = 0
    for inp in inputs:
        c = inp["count"]
        if not isinstance(c, int) or c < 0 or inp["bytes"] != c * width:
            raise ShardRefusal(f"shard: inbound {what} {inp['name']}: {inp['bytes']} B for {c} rows of "
                               f"{width} B; refuse.")
        n_ += c
    maps, views, starts = [], [], [0]
    v = None
    try:
        for inp in inputs:
            c = inp["count"]
            ifd_dir = open_dir(inp["dir"], what=f"shard: {what} attempt")
            ifd = open_verified(ifd_dir, inp["name"], inp["sha"], inp["bytes"], f"shard: inbound {what}")
            os.close(ifd_dir)
            try:
                mm = mmap_ro(ifd)
            finally:
                os.close(ifd)
            if len(mm) != c * width:
                raise ShardRefusal(f"shard: inbound {what} {inp['name']}: mapped {len(mm)} B of "
                                   f"{c * width}; refuse.")
            maps.append(mm)
            v = np.frombuffer(mm, dtype=np.uint8).reshape(c, width) if c else np.zeros((0, width), np.uint8)
            check(v, c, f"shard: inbound {what} {inp['name']}")
            views.append(v)
            starts.append(starts[-1] + c)
        del v
        if n_ == 0:
            return np.zeros((0, width), np.uint8), n_
        cols = None
        for f, v in enumerate(views):
            if not len(v):
                continue
            cs = sort_cols(v)
            if cols is None:
                cols = [np.empty(n_, dtype=c_.dtype) for c_ in cs]
            for full, part in zip(cols, cs):
                full[starts[f]:starts[f + 1]] = part
            del cs
        perm = np.lexsort(cols[::-1])
        del cols
        rows = np.empty((n_, width), np.uint8)
        for f, v in enumerate(views):
            lo, hi = starts[f], starts[f + 1]
            if hi > lo:
                pos = np.flatnonzero((perm >= lo) & (perm < hi))
                rows[pos] = v[perm[pos] - lo]
                del pos
        del perm
        return rows, n_
    finally:
        views.clear()
        v = None
        for mm in maps:
            if not isinstance(mm, bytes):
                try:
                    mm.close()
                except BufferError:
                    pass            # a refusal's traceback still holds a view: the GC unmaps it


def load_vrows(inputs, n_src, what="AV"):
    """B-9 plan WP-2: every inbound vrows file of a test step (BV / B0V), each
    verified through its descriptor and CHECKED (`vrows_check`), merged into
    one private array sorted by (key, driver, dtspec). A row present twice --
    the same driver surveyed twice, whose contribution would count double --
    is a refusal (round-12 S10). l13_memory M-2b: sorted from the mapped
    files into one preallocated array (`_read_rows_sorted`). -> (rows, n_declared)."""
    rows, n_ = _read_rows_sorted(inputs, VROW_SIZE,
                                 lambda v, c, w: vrows_check(v, n_src, c, w), _vrow_sort_cols, what)
    if len(rows):
        if not _lex_strictly_increasing(_vrow_sort_cols(rows)):
            raise ShardRefusal("shard: duplicate vrow (the same key, driver and dtspec twice: a driver "
                               "surveyed twice); refuse.")
    return rows, n_


def load_r0items(inputs, what="R0K"):
    """B-9 plan WP-2: the inbound r0items of B0V, verified, checked, merged
    by key; a key enumerated twice is a refusal. l13_memory M-2b: sorted from
    the mapped files into one preallocated array. -> (rows, n_declared)."""
    rows, n_ = _read_rows_sorted(inputs, R0ITEM_SIZE, lambda v, c, w: r0items_check(v, c, w), _key_cols, what)
    if len(rows):
        if not _lex_strictly_increasing(_key_cols(rows)):
            raise ShardRefusal("shard: a round-0 key enumerated twice; refuse.")
    return rows, n_


def owner_runs_lazy(rows, n_sh, sort_cols):
    """l13_memory M-2 (PREREG_M2.md (b)/(d)): ONE stable lexsort of the (n, w)
    uint8 `rows` on `sort_cols` (most significant first; its first column
    holds the key's leading bytes, so owner(key) is monotone along the order
    and every owner's rows are one contiguous range of it). -> n_sh callables;
    the o-th gathers owner o's rows in that order into a fresh contiguous
    array when called (at write time). Equal to the per-owner
    `rows[own == o][lexsort(...)]`: a stable sort keeps the insertion order
    of ties in both."""
    import numpy as np
    width = rows.shape[1]
    if len(rows) == 0:
        return [(lambda: np.zeros((0, width), np.uint8)) for _ in range(n_sh)]
    order = np.lexsort(sort_cols(rows)[::-1])
    lead = (rows[order, 0].astype(np.uint32) << 8) | rows[order, 1]
    los = np.array([-(-o * 65536 // n_sh) for o in range(n_sh + 1)], dtype=np.uint32)
    bounds = np.searchsorted(lead, los, side="left")
    bounds[-1] = len(rows)
    del lead

    def gather(lo, hi):
        return lambda: np.ascontiguousarray(rows[order[lo:hi]])
    return [gather(int(bounds[o]), int(bounds[o + 1])) for o in range(n_sh)]


def r0_events(V, I, rnum, rden):
    """l13_memory M-2 (PREREG_M2.md (c)): B0V's events -- one per contribution
    row of V (sorted by (key, driver, dtspec)) and per item of I (sorted by
    key, keys unique), grouped by key with a key's rows first in their order
    and its item last -- by a searchsorted MERGE of the two key-sorted inputs
    instead of concatenating, lexsorting and gathering. -> (ek, enum, eden,
    ekind, eidx), equal to the B-9 WP-2 construction."""
    import numpy as np
    nV, nI = len(V), len(I)
    vk = np.ascontiguousarray(V[:, :16]).view("S16").ravel() if nV else np.zeros(0, "S16")
    ik = np.ascontiguousarray(I[:, :16]).view("S16").ravel() if nI else np.zeros(0, "S16")
    dV = np.arange(nV, dtype=np.int64) + np.searchsorted(ik, vk, side="left")
    dI = np.arange(nI, dtype=np.int64) + np.searchsorted(vk, ik, side="right")
    del vk, ik
    n = nV + nI
    vnum, vden = vrow_num(V), vrow_den(V)
    ek = np.empty((n, 16), np.uint8)
    ek[dV] = V[:, :16]
    ek[dI] = I[:, :16]
    enum = np.empty(n, np.result_type(vnum.dtype, rnum.dtype))
    enum[dV] = vnum
    enum[dI] = rnum
    eden = np.empty(n, np.result_type(vden.dtype, rden.dtype))
    eden[dV] = vden
    eden[dI] = rden
    ekind = np.empty(n, np.int8)
    ekind[dV] = 0
    ekind[dI] = 1
    eidx = np.empty(n, np.int64)
    eidx[dV] = np.arange(nV, dtype=np.int64)
    eidx[dI] = np.arange(nI, dtype=np.int64)
    return ek, enum, eden, ekind, eidx


# l13_memory SP-1 (scientific_log/l13_memory/evidence/sp/PREREG_SP.md): the fixed-width role kinds,
# whose decoders check LENGTH ONLY -- so their whole acceptance is the size
_FIXED_ROLE = {"keys": (16, "truncated 16-byte key"), "reg": (28, "truncated 28-byte registry row")}


def fixed_role_check(nbytes, kind, count, what):
    """SP-1: the acceptance of a `keys` / `reg` / `blob` role from its SIZE alone -- refusing exactly
    what `iter_run` refused for these kinds, with the same message: a size that is not whole entries
    (the decoder's truncation, at the first incomplete entry), then a count other than the declared."""
    if kind == "blob":
        n = 1 if nbytes else 0          # decode_blob: one entry, the whole buffer
    else:
        width, why = _FIXED_ROLE[kind]
        n, rem = divmod(nbytes, width)
        if rem:
            raise ShardRefusal(f"{what}: malformed {kind} entry {n} at "
                               f"offset {n * width} ({why}); refuse.")
    if n != count:
        raise ShardRefusal(f"{what}: {n} {kind} entries, {count} "
                           f"declared; refuse.")


def check_role_fd(fd, kind, count, what, n_src, task_bytes, shard):
    """SP-1: the coordinator's acceptance of one role through the descriptor `open_verified` has
    bound (regular, size and sha256 against the manifest). A fixed-width kind is judged by the
    descriptor's size alone -- no mmap, no copy, no walk; any other kind is read and parsed in full
    (`accept_role_bytes`), as before. The descriptor is left at offset 0."""
    if kind in _FIXED_ROLE or kind == "blob":
        fixed_role_check(os.fstat(fd).st_size, kind, count, what)
        os.lseek(fd, 0, os.SEEK_SET)    # as before: open_verified's hash may have left it at EOF
        return
    mm = mmap_ro(fd)
    raw = bytes(mm) if mm else b""
    if mm:
        mm.close()
    accept_role_bytes(raw, kind, count, what, n_src, task_bytes, shard)
    os.lseek(fd, 0, os.SEEK_SET)


def accept_role_bytes(raw, rk, count, what, n_src, task_bytes, shard):
    """The coordinator's parse of one role of an attempt it is accepting
    (`ShardExecutor._collect`): the declared count and exact EOF, every entry
    well-formed. B-9 plan WP-2: the fixed-width kinds are checked VECTORIZED
    -- framing, count, every field's validity and the order -- at least what
    the decode loop checked; an AV `vrows` role also names only its producer's
    drivers file, inside that file's bytes (round 13, finding 11: the task the
    coordinator holds, `task_bytes`, binds them). l13_memory SP-1: `keys`,
    `reg` and `blob` by their size (`fixed_role_check`)."""
    if rk == "vrows":
        drv = json.loads(task_bytes)["payload"]["drivers"]
        vrows_check(raw, n_src, count, what, src_eq=shard, idx_end=int(drv["count"]))
    elif rk == "r0items":
        r0items_check(raw, count, what)
    elif rk in _FIXED_ROLE or rk == "blob":
        fixed_role_check(len(raw), rk, count, what)
    else:
        for _ in iter_run(raw, rk, count, what):
            pass


def r0_rhs(cn, cd, inv, syms, L):
    """The round-0 RHS -c(gi)/sym of every r0 item as int64 (numerator,
    denominator) arrays: `cn`, `cd` the reduced numerator and denominator of
    each distinct image's loop-(L-1) coefficient, `inv` the item -> image
    index, `syms` the items' orbit syms. Fail-closed on range (round 13,
    finding 1): a numerator of magnitude >= 2**62 is refused -- its negation
    of -2**63 used to wrap silently -- and so is a denominator whose product
    with a u16 sym could leave int64. Measured on real data: max |numerator|
    = 14 at L = 11 and 12 (census job 25053188)."""
    import numpy as np
    if any(not -(1 << 62) < int(x) < (1 << 62) for x in cn):
        raise ShardRefusal(f"shard: a loop-{L - 1} coefficient numerator of magnitude >= 2**62; refuse.")
    if cd and max(cd) * 65535 >= (1 << 62):
        raise ShardRefusal(f"shard: a loop-{L - 1} coefficient's denominator times an orbit sym "
                           f"does not fit int64; refuse.")
    if not len(inv):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return -np.array(cn, dtype=np.int64)[inv], np.array(cd, dtype=np.int64)[inv] * syms.astype(np.int64)


def refuse_stale(opened, keys_u8, what):
    """Every offered key -- balanced or not -- must be unopened in the barrier
    state (round-12 S10): a stale key is a state / input mismatch."""
    if len(keys_u8):
        hit = opened.contains_rows(keys_u8)
        if bool(hit.any()):
            i = int(hit.argmax())
            raise ShardRefusal(f"shard: {int(hit.sum())} {what} keys are already opened in the barrier state "
                               f"(first {keys_u8[i].tobytes().hex()[:12]}, stale); refuse.")


def driver_entry_starts(buf, count, what):
    """The byte offset of every top-level entry of a drivers file, walking it
    entry by entry: exactly `count` entries, none truncated, ending at EOF.
    -> a sorted int64 array (round 13, finding 2: an offset must be one of
    these, not merely a place where a matching entry decodes)."""
    import numpy as np
    from array import array
    uf = struct.Struct("<H").unpack_from
    starts = array("q")
    ap = starts.append
    p, end, n = 0, len(buf), 0
    while p < end:
        if n == count:
            raise ShardRefusal(f"{what}: more than the {count} declared entries; refuse.")
        if p + 18 > end:
            raise ShardRefusal(f"{what}: a truncated driver header at offset {p}; refuse.")
        ap(p)
        p += 18 + uf(buf, p + 16)[0]
        n += 1
    if p != end:
        raise ShardRefusal(f"{what}: the last driver spec runs past EOF; refuse.")
    if n != count:
        raise ShardRefusal(f"{what}: {n} entries, {count} declared; refuse.")
    return np.frombuffer(starts, dtype=np.int64) if n else np.zeros(0, np.int64)


def fetch_specs(chosen, dv, what="shard: AV drivers", stats=None):
    """B-9 plan WP-2: the spec of each chosen row's driver, read from the AV
    step's drivers file `src` -- verified through its descriptor, its sha over
    the bytes -- at the entry with index `idx` (l13_memory M-4; a byte offset
    before, which had to be one of `driver_entry_starts`, round 13: an index
    always lands on an entry's start), whose digest must begin with the row's
    8-byte prefix (the check that the locator names the row's own driver). `stats` (a dict, output-only) receives the files
    and entries walked and the seconds spent. -> [(key, spec, dtspec)] in the
    rows' order."""
    import numpy as np
    if not len(chosen):
        return []
    t0 = time.monotonic()
    files = dv["files"]
    src, idx = vrow_src(chosen), vrow_idx(chosen).astype(np.int64)
    out = [None] * len(chosen)
    n_files = n_entries = 0
    dirfd = open_dir(dv["dir"], what=f"{what}: the AV step directory")
    try:
        for s_ in np.unique(src).tolist():
            if s_ >= len(files):
                raise ShardRefusal(f"{what}: a row names drivers file {s_} of {len(files)}; refuse.")
            f = files[s_]
            fd = open_verified(dirfd, f["name"], f["sha"], f["bytes"], f"{what} {f['name']}")
            try:
                buf = read_all(fd)
            finally:
                os.close(fd)
            starts = driver_entry_starts(buf, int(f["count"]), f"{what} {f['name']}")
            n_files += 1
            n_entries += len(starts)
            sel = np.flatnonzero(src == s_)
            # l13_memory M-4: the row's INDEX names the entry (an index always lands on an
            # entry's start); the entry's digest must begin with the row's 8-byte prefix
            bad = idx[sel] >= len(starts)
            if bool(bad.any()):
                raise ShardRefusal(f"{what}: driver index {int(idx[sel][bad][0])} of {f['name']} is past its "
                                   f"{len(starts)} entries ({int(bad.sum())} such rows); refuse.")
            for i in sel.tolist():
                o = int(starts[int(idx[i])])
                try:
                    d, sp, _end = decode_driver(buf, o)
                except (ValueError, struct.error) as e:
                    raise ShardRefusal(f"{what}: no driver entry at index {int(idx[i])} of {f['name']} ({e}); refuse.")
                row = chosen[i]
                if d[:8] != row[32:40].tobytes():
                    raise ShardRefusal(f"{what}: the entry at index {int(idx[i])} of {f['name']} is driver "
                                       f"{d.hex()[:12]}, the row's prefix is {row[32:40].tobytes().hex()}; refuse.")
                out[i] = (row[:16].tobytes(), sp, _dt_unpack(row[21:24].tobytes()))
    finally:
        os.close(dirfd)
    if stats is not None:
        stats.update(spec_files_scanned=n_files, spec_entries_scanned=n_entries,
                     spec_fetch_s=round(time.monotonic() - t0, 3))
    return out


def require_strict_drivers(digests, what):
    """B-9 (round-12 fix S10): a drivers run must list strictly increasing,
    hence unique, digests -- nz.run is written in digest order, and a
    duplicate would survey one driver twice."""
    prev = None
    for d in digests:
        if prev is not None and d <= prev:
            raise ShardRefusal(f"{what}: drivers not strictly increasing at "
                               f"{d.hex()[:12]} (a duplicate or a disorder); "
                               f"refuse.")
        prev = d


def _d0_register_job(gi):
    """B-9 stage 2 (B9_BUILD.md, B9_DESIGN.md section 3.2): register the D0
    graphs of nonzero loop-(L-1) image `gi` through REAL records. For each
    rung-parent F of the image (`pp._d0_job`, per-source dedup), the round-0
    keys of the image that one of F's double triangles pinches to are the
    candidates. They are pulled in key order, and the first whose record has
    F as its ONLY member is emitted: the rung rule as a one-member cusp fibre
    (arXiv:2503.15593 l. 92). A parent with no such fibre is not registered
    here, and is counted.
    -> (gi, [record tuples as `_pull_job` returns them], stats, n_parents,
        n_unregistered, n_pulled)"""
    import pipeline_prototype as pp
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.graph import FGraph
    from bootstrap_rules.highlights import highlight_orbits
    from bootstrap_rules.pinch import pinch_double_triangle

    G = pp._G["dlm1"].fgraphs[gi]
    orbs = pp._r0_orbits(G)
    by_key = {o[0]: o for o in orbs}
    n_par = n_unreg = 0
    cands_of = []                           # [(parent digest, sorted candidate keys)]
    for d, sp, _v in pp._d0_job(gi):
        n_par += 1
        n, adj = pp.unpack_spec(sp)
        F = FGraph(n, adj)
        cands = set()
        for o in highlight_orbits(F, "double_triangle")[1]:
            k = cert_digest(pinch_double_triangle(F, o.rep).cert)
            if k in by_key:
                cands.add(k)
        cands_of.append((d, sorted(cands)))
    # the SEQUENTIAL rule (each parent's candidates in key order, the first
    # one-member record wins) evaluated in ROUNDS: round r pulls, in ONE call
    # of the image (its faces and 3-connectivity computed once per round), the
    # r-th candidate of every parent not yet registered. The pulls are exactly
    # the sequential rule's; each record is what the pull of that orbit alone
    # returns.
    stats = {}
    rec_of = {}
    pos = [0] * len(cands_of)
    chosen = [None] * len(cands_of)
    while True:
        need = sorted({cands_of[i][1][pos[i]] for i in range(len(cands_of))
                       if chosen[i] is None and pos[i] < len(cands_of[i][1])} - set(rec_of))
        if need:
            recs, st = pp._pull_job(gi, orbits=[by_key[k] for k in need])
            for kk, (c, t) in st.items():
                c0, t0 = stats.get(kk, (0, 0.0))
                stats[kk] = (c0 + c, t0 + t)
            for r in recs:
                rec_of[r[0]] = r
        moved = False
        for i, (d, cands) in enumerate(cands_of):
            if chosen[i] is not None or pos[i] >= len(cands):
                continue
            digs = rec_of[cands[pos[i]]][1]
            if {digs[j:j + DIG] for j in range(0, len(digs), DIG)} == {d}:
                chosen[i] = rec_of[cands[pos[i]]]
            else:
                pos[i] += 1
            moved = True
        if not moved:
            break
    out = [c for c in chosen if c is not None]
    n_unreg = sum(1 for c in chosen if c is None)
    return gi, out, stats, n_par, n_unreg, len(rec_of)


def run_task(task_path, attempt):
    """The shard: verify the task's every binding, then generate, then
    publish one attempt. Exit codes: 0 done, 3 refusal (ShardRefusal),
    1 any other error; a signal death is the launcher's to see."""
    import subprocess  # noqa: F401  (documentation: none is spawned here)
    t_start = time.time()
    t_start_mono = time.monotonic()
    if sys.flags.optimize:
        raise ShardRefusal("shard: running under -O / PYTHONOPTIMIZE; the "
                           "acceptance tests must not be asserts. Refuse.")
    task, task_bytes, task_sha = verify_task_envelope(task_path)
    shard = task["shard"]
    n_sh = task["N"]
    kind = task["step"]["kind"]
    roles = roles_for(kind, n_sh)
    if task["roles"] != roles:
        raise ShardRefusal(f"shard: the task's role list is not the one "
                           f"this binary derives for ({kind}, {n_sh}); "
                           f"refuse.")
    if kind in OWNER_KINDS:
        return owner_task(task, task_bytes, task_sha, attempt)
    # l13_memory M-2.0b (PREREG_M20B.md): this task's OWN memory, read from
    # OUTSIDE by a sidecar process from here to the manifest, per phase
    # (output-only: it lands in `attempt.memory` and nowhere else)
    mw = MemSidecar(period_s=0.5)
    # barrier_floor F-0: the startup DECOMPOSED. `envelope` is everything
    # above (the task through its descriptor, the pinned environment, the
    # source map), `imports` the pipeline module's import; the rest is
    # `producer_startup`'s terms. Output-only:
    # the manifest carries them, nothing downstream reads them.
    phases = {"envelope": round(time.monotonic() - t_start_mono, 3)}
    # ---- the pipeline module (env is verified, so its latches are right)
    _t_imp = time.monotonic()
    import pipeline_prototype as pp
    phases["imports"] = round(time.monotonic() - _t_imp, 3)   # ~1.8 s at any L
    L = task["loop"]
    (dlm1, _rss_idx, step_fd, state_fd, known, opened,
     vtab) = producer_startup(task, L, phases)
    procs = task["procs"]
    # every binding verified: READY (plan v3 §2.4 -- startup on this clock)
    t_ready = time.time()
    t_ready_mono = time.monotonic()
    mw.mark("startup")
    # F-2S: `known_table_bytes` had one meaning while there was one
    # structure; with two it would have two, so the accounting is split
    # (review round 7 on F2S_DESIGN.md, finding 5). `known_anon_bytes` is
    # what this process allocated for `known` -- the flat table in `table`
    # mode; the private keys plus the bucket offsets in `index` mode.
    # `known_key_bytes` is the keys' share (16 x n_known in index mode, 0 in
    # table mode, whose private key buffers are dropped once the table holds
    # the keys) and is the STRUCTURAL SIGNATURE of the mode; and
    # `known_mapped_bytes` is the file-backed share, 0 in both since review
    # round 8's HIGH 1 made the keys private.
    components = {"known_anon_bytes": known.nbytes(),
                  "known_key_bytes": (known.key_bytes()
                                      if hasattr(known, "key_bytes") else 0),
                  "known_mapped_bytes": (known.mapped_bytes()
                                         if hasattr(known, "mapped_bytes") else 0),
                  "opened_keys_bytes": DIG * task["state"]["n_opened"],
                  # N-8: what this step actually read of `opened` (its own part in
                  # the open step under the step scope; all of it otherwise)
                  "opened_consumed_bytes": (opened.consumed_bytes() if hasattr(opened, "consumed_bytes")
                                            else DIG * task["state"]["n_opened"]),
                  "known_consumed": not isinstance(known, UnconsumedKnown),
                  "idx_prev_rss_delta": _rss_idx,
                  "n_prev_fgraphs": len(dlm1)}
    rss_ready = proc_rss()
    counters = {}
    kpath_counts = {}
    kpath_secs = {}
    sampler = None
    stop_ev = None
    if task["flags"].get("memprof"):
        import threading
        sampler = WorkerSampler()          # initialised HERE, not in the thread
        stop_ev = threading.Event()
        th = threading.Thread(target=sampler.run, args=(stop_ev,), daemon=True)
        th.start()

    def add_kpath(st):
        for k, (c, s) in st.items():
            kpath_counts[k] = kpath_counts.get(k, 0) + c
            kpath_secs[k] = round(kpath_secs.get(k, 0.0) + s, 3)

    Pool = fork_context().Pool
    # F8, the repo's own mitigation before every fork (`pipeline_prototype`
    # does exactly this before each Pool): collect, then freeze the heap
    # into the permanent generation so the workers' GC does not write the
    # parent's gc headers and un-share its pages. Without it a shard's
    # workers held 5-6x the single-node reference's private memory
    # (login legs, 2026-09-09).
    import gc
    gc.collect()
    gc.freeze()
    records = []      # (key, digs, auts, rhs)
    inserts = []      # (d, spec, status)  (pre-dedup)
    triples = []      # (key, d, dtspec, spec)
    classify_s = 0.0
    t_work = time.time()
    if kind == "pull":
        nz_prev = [i for i in range(len(dlm1)) if dlm1.coeffs[i] != 0]
        lo, hi = task["payload"]["nz_prev_slice"]
        if len(nz_prev) != task["payload"]["n_nz_prev"]:
            raise ShardRefusal(f"shard: {len(nz_prev)} nonzero loop-{L-1} "
                               f"images, the task says "
                               f"{task['payload']['n_nz_prev']}; refuse.")
        with Pool(procs) as pool:
            for out, st in pool.imap_unordered(pp._pull_job, nz_prev[lo:hi],
                                               chunksize=4):
                add_kpath(st)
                for key, digs, auts, rhs, specs, stats in out:
                    records.append((key, digs, auts, rhs))
                    for d, sp in specs.items():
                        inserts.append((d, sp, tuple(stats[d])))
            if sampler is not None:
                sampler.sample()          # synchronous, pool still alive
        counters["images"] = hi - lo
    elif kind == "survey":
        dv = task["payload"]["drivers"]
        dfd = open_verified(step_fd, dv["name"], dv["sha"], dv["bytes"],
                            "shard: drivers")
        drivers = list(iter_run(read_all(dfd), "drivers", dv["count"],
                                "shard: drivers"))
        os.close(dfd)
        n_orb = n_pre = 0
        with Pool(procs) as pool:
            det_budget = int(task["payload"].get("det_budget", 0))
            for d, blob in pool.imap_unordered(pp._survey_job, drivers,
                                               chunksize=16):
                orbs = list(pp.iter_orbits(blob))
                n_orb += len(orbs)
                keys = [k for k, _dt in orbs]
                present = opened.contains_many(keys)
                fresh = []
                for (k, dt), p in zip(orbs, present):
                    if p:
                        n_pre += 1
                        continue
                    fresh.append((k, d, dt, None))
                if det_budget:
                    # the determination round's `det_fresh` rule (T2 point 3;
                    # pipeline_prototype.budget_pairs): up to `budget` FRESH
                    # orbits per driver, smallest key first
                    fresh.sort(key=lambda e: (e[0], e[2]))
                    fresh = fresh[:det_budget]
                triples.extend(fresh)
            if sampler is not None:
                sampler.sample()
        spec_of = dict(drivers)
        triples = [(k, d, dt, spec_of[d]) for k, d, dt, _ in triples]
        counters.update(drivers=len(drivers), orbits=n_orb,
                        prefiltered=n_pre, triples_out=len(triples))
    elif kind == "vsurvey":
        # B-9 (B9_BUILD.md, B9_DESIGN.md section 1): the survey of the NEW
        # drivers, each unopened orbit carrying the driver's contribution
        # v(d)/sym(orbit) to its key. The values come in a second file, one
        # (digest, value string) per driver in the drivers file's order.
        from fractions import Fraction as _Fr
        from array import array as _arr
        dv = task["payload"]["drivers"]
        dfd = open_verified(step_fd, dv["name"], dv["sha"], dv["bytes"],
                            "shard: drivers")
        drivers = list(iter_run(read_all(dfd), "drivers", dv["count"],
                                "shard: drivers"))
        os.close(dfd)
        vv = task["payload"]["values"]
        vfd = open_verified(step_fd, vv["name"], vv["sha"], vv["bytes"],
                            "shard: driver values")
        vals = list(iter_run(read_all(vfd), "drivers", vv["count"],
                             "shard: driver values"))
        os.close(vfd)
        if [d for d, _ in vals] != [d for d, _ in drivers]:
            raise ShardRefusal("shard: the driver values file does not list "
                               "the drivers file's digests in its order; "
                               "refuse.")
        require_strict_drivers([d for d, _ in drivers], "shard: vsurvey")
        # B-9 plan WP-2: where each driver's entry sits in THIS shard's drivers
        # file (the row's `src` is this shard; l13_memory M-4: `idx` the entry's
        # INDEX); the entries must tile the verified file exactly
        idx_of, o_ = {}, 0
        for d, sp in drivers:
            idx_of[d] = len(idx_of)
            o_ += 18 + len(sp)
        if o_ != dv["bytes"]:
            raise ShardRefusal(f"shard: the drivers entries span {o_} B, the file "
                               f"is {dv['bytes']} B; refuse.")
        vbuf = bytearray()
        value_of = {}
        for d, vb in vals:
            try:
                v = _Fr(vb.decode())
            except (ValueError, ZeroDivisionError, UnicodeDecodeError) as e:
                raise ShardRefusal(f"shard: driver {d.hex()[:12]} has the "
                                   f"malformed value {vb!r} ({e}); refuse.")
            if v == 0:
                raise ShardRefusal(f"shard: driver {d.hex()[:12]} has value "
                                   f"0; a driver is nonzero-valued. Refuse.")
            value_of[d] = v
        n_orb = n_pre = n_off = 0
        # l13_memory M-7: a striped round-0 / audit pass emits only its stripe's keys
        stripe = task["payload"].get("stripe")
        s_on, s_m = (stripe[0], stripe[1]) if stripe else (0, 1)
        with Pool(procs) as pool:
            for out in pool.imap_unordered(pp._survey_job, drivers,
                                           chunksize=16):
                if len(out) != 3:
                    raise ShardRefusal("shard: the survey returned no sym "
                                       "array under the vsurvey step; "
                                       "refuse.")
                d, blob, symb = out
                sy = _arr("H")
                sy.frombytes(symb)
                orbs = list(pp.iter_orbits(blob))
                if len(sy) != len(orbs):
                    raise ShardRefusal(f"shard: driver {d.hex()[:12]}: "
                                       f"{len(orbs)} orbits, {len(sy)} "
                                       f"syms; refuse.")
                n_orb += len(orbs)
                keys = [k for k, _dt in orbs]
                present = opened.contains_many(keys)
                v = value_of[d]
                od = idx_of[d]
                for (k, dt), p, s_ in zip(orbs, present, sy):
                    if p:
                        n_pre += 1
                        continue
                    if stripe and stripe_of(k, s_m) != s_on:
                        n_off += 1
                        continue
                    c = v / s_
                    try:
                        vbuf += encode_vrow(k, d, dt, c.numerator, c.denominator, shard, od)
                    except (ValueError, struct.error) as e:
                        raise ShardRefusal(f"shard: driver {d.hex()[:12]} key {k.hex()[:12]}: the "
                                           f"contribution {c} does not fit a vrow ({e}); refuse.")
            if sampler is not None:
                sampler.sample()
        counters.update(drivers=len(drivers), orbits=n_orb,
                        prefiltered=n_pre, triples_out=len(vbuf) // VROW_SIZE)
        if stripe:
            counters.update(stripe=list(stripe), off_stripe=n_off)
    elif kind == "d0pull":
        # B-9 stage 2: the D0 registration records of this slice of the
        # nonzero loop-(L-1) images (`_d0_register_job`), routed like a pull
        nz_prev = [i for i in range(len(dlm1)) if dlm1.coeffs[i] != 0]
        lo, hi = task["payload"]["nz_prev_slice"]
        if len(nz_prev) != task["payload"]["n_nz_prev"]:
            raise ShardRefusal(f"shard: {len(nz_prev)} nonzero loop-{L-1} "
                               f"images, the task says "
                               f"{task['payload']['n_nz_prev']}; refuse.")
        n_par = n_unreg = n_pulled = 0
        with Pool(procs) as pool:
            for _gi, out, st, a_, b_, c_ in pool.imap_unordered(
                    _d0_register_job, nz_prev[lo:hi], chunksize=4):
                add_kpath(st)
                n_par += a_
                n_unreg += b_
                n_pulled += c_
                for key, digs, auts, rhs, specs, stats in out:
                    records.append((key, digs, auts, rhs))
                    for d, sp in specs.items():
                        inserts.append((d, sp, tuple(stats[d])))
            if sampler is not None:
                sampler.sample()
        counters.update(images=hi - lo, d0_parents=n_par,
                        d0_unregistered=n_unreg, d0_pulled=n_pulled)
    elif kind == "r0keys":
        # B-9 stage 2: ENUMERATE the round-0 keys of this slice (the one
        # enumeration, `_r0_orbits`), minus those already opened (the d0
        # registration records), routed to owner(key) to be tested
        nz_prev = [i for i in range(len(dlm1)) if dlm1.coeffs[i] != 0]
        lo, hi = task["payload"]["nz_prev_slice"]
        if len(nz_prev) != task["payload"]["n_nz_prev"]:
            raise ShardRefusal(f"shard: {len(nz_prev)} nonzero loop-{L-1} "
                               f"images, the task says "
                               f"{task['payload']['n_nz_prev']}; refuse.")
        n_keys = n_pre = n_off = 0
        r0buf = bytearray()
        stripe = task["payload"].get("stripe")                     # l13_memory M-7
        s_on, s_m = (stripe[0], stripe[1]) if stripe else (0, 1)
        # l13_memory M-2b (b): at most procs x 16 x 4 images ahead of the parent
        with Pool(procs) as pool, BoundedFeed(procs * 16 * 4, 16) as bf:
            for gi, orbs in pool.imap_unordered(pp._r0_keys_job,
                                                bf.feed(nz_prev[lo:hi]), chunksize=16):
                bf.done()
                keys = [o[0] for o in orbs]
                present = opened.contains_many(keys)
                for (key, sym, a, w1, w2), p in zip(orbs, present):
                    n_keys += 1
                    if p:
                        n_pre += 1
                        continue
                    if stripe and stripe_of(key, s_m) != s_on:
                        n_off += 1
                        continue
                    if not (0 < sym < 65536):
                        raise ShardRefusal(f"shard: image {gi} orbit sym "
                                           f"{sym} out of u16; refuse.")
                    # l13_memory M-2 (d): 25 bytes per item, not a tuple
                    r0buf += encode_r0item(key, gi, sym, a, w1, w2)
            if sampler is not None:
                sampler.sample()
        counters.update(images=hi - lo, r0_keys=n_keys, prefiltered=n_pre,
                        items_out=len(r0buf) // R0ITEM_SIZE)
        if stripe:
            counters.update(stripe=list(stripe), off_stripe=n_off)
    elif kind == "r0open":
        # B-9 stage 2: the round-0 test at owner(key) over the UNION of the D0
        # drivers' contributions (AV vrows) and the enumerated round-0 keys (R0K
        # r0items): sum(contributions) - c(gi)/sym != 0 opens the key -- a
        # round-0 key through the pull of its orbit, any other key through its
        # smallest row (B9_DESIGN.md sections 1.1, 3.2). B-9 plan WP-2: numpy
        # arrays and an exact grouped sum instead of per-contribution objects.
        import numpy as np
        from fractions import Fraction as _Fr
        V, n_v = load_vrows(task["payload"]["inputs"], n_sh, "AV")
        I, n_k = load_r0items(task["payload"]["r0inputs"], "R0K")
        # the round-0 RHS c(gi)/sym of every item, exact, per distinct image
        gis, syms = _col(I, 16, 20, "<u4"), _col(I, 20, 22, "<u2")
        ug, inv = np.unique(gis, return_inverse=True)
        cn, cd = [], []
        for g in ug.tolist():
            f = _Fr(dlm1.coeffs[g])
            cn.append(f.numerator)
            cd.append(f.denominator)
        rnum, rden = r0_rhs(cn, cd, inv, syms, L)
        del ug, inv, cn, cd
        # one event per contribution row and per item, grouped by key; within a
        # key the rows (kind 0, in their sorted order) come before the item
        nV, nI = len(V), len(I)
        # l13_memory M-2 (c): the events by a merge of the two key-sorted inputs
        ek, enum, eden, ekind, eidx = r0_events(V, I, rnum, rden)
        del rnum, rden
        n_ev = len(ek)
        st = group_starts(ek)
        refuse_stale(opened, np.ascontiguousarray(ek[st]), "round-0 test")
        del ek                     # l13_memory M-2b (c): every array released at its last use
        fail = group_nonzero(st, enum, eden)
        del enum, eden
        ends = np.append(st[1:], n_ev) if n_ev else st
        # the item of a key, if any, is its group's LAST event (kind 1 sorts after 0)
        last = ends - 1
        del ends
        has_item = ekind[last] == 1 if n_ev else np.zeros(0, bool)
        del ekind
        pull_of = {}          # gi -> [orbits]
        # B-9 WP-3, the closure audit: the same test on the final state, and NOTHING is
        # opened -- the coordinator refuses the run if any key fails
        audit = bool(task["payload"].get("audit"))
        for g in ([] if audit else np.flatnonzero(fail & has_item).tolist()):
            j = int(eidx[last[g]])
            key = I[j, :16].tobytes()
            gi, sym = int(gis[j]), int(syms[j])
            a_, w1, w2 = I[j, 22:25].tolist()
            pull_of.setdefault(gi, []).append((key, sym, a_, w1, w2))
        # a failing key without an item opens through its smallest row: its
        # group's FIRST event is that row
        chosen = V[eidx[st[fail & ~has_item]]] if nV and not audit else np.zeros((0, VROW_SIZE), np.uint8)
        n_offered, n_open = len(st), int(fail.sum())
        del V, I, gis, syms, eidx, st, fail, last, has_item
        open_v = fetch_specs(chosen, task["payload"]["drivers_av"], stats=components)
        del chosen
        with Pool(procs) as pool:
            for out, st_ in pool.imap_unordered(
                    pp._pull_job_orbits,
                    [(gi, sorted(orbs, key=lambda o: o[0]))
                     for gi, orbs in sorted(pull_of.items())], chunksize=4):
                add_kpath(st_)
                for key, digs, auts, rhs, specs, stats in out:
                    records.append((key, digs, auts, rhs))
                    for d, sp in specs.items():
                        inserts.append((d, sp, tuple(stats[d])))
            for rec, st_ in pool.imap_unordered(
                    pp._open_job, [(k, sp, dt) for k, sp, dt in open_v],
                    chunksize=8):
                add_kpath(st_)
                key, digs, auts, rhs, specs, stats = rec
                records.append((key, digs, auts, rhs))
                for d, sp in specs.items():
                    inserts.append((d, sp, tuple(stats[d])))
            if sampler is not None:
                sampler.sample()
        counters.update(vrows_received=n_v, r0items_received=n_k,
                        keys_offered=n_offered, keys_failed=n_open,
                        keys_balanced=n_offered - n_open,
                        r0_pulled=sum(len(v) for v in pull_of.values()),
                        opened_via_triple=len(open_v), stale_keys=0, audit=int(audit))
    elif kind == "vopen":
        # B-9: the per-key test at owner(key). Every inbound contribution is
        # summed per key; the key is OPENED iff the sum is nonzero, through its
        # smallest (key, driver, dtspec) row as `open` does. A balanced key
        # needs nothing kept (invariant I0, B9_DESIGN.md section 1.1). B-9 plan
        # WP-2: numpy arrays, an exact grouped sum, and the spec fetched only
        # for the keys opened.
        import numpy as np
        V, n_in = load_vrows(task["payload"]["inputs"], n_sh, "AV")
        st = group_starts(V)
        refuse_stale(opened, np.ascontiguousarray(V[st, :16]) if len(V) else V[:0, :16], "offered")
        fail = group_nonzero(st, vrow_num(V), vrow_den(V)) if len(V) else st.astype(bool)
        chosen = V[st[fail]] if len(V) else V
        n_offered = len(st)
        del V, st, fail            # l13_memory M-2b (c): released before the specs and the Pool
        to_open = fetch_specs(chosen, task["payload"]["drivers_av"], stats=components)
        del chosen
        with Pool(procs) as pool:
            for rec, st_ in pool.imap_unordered(
                    pp._open_job, [(k, sp, dt) for k, sp, dt in to_open],
                    chunksize=8):
                add_kpath(st_)
                key, digs, auts, rhs, specs, stats = rec
                records.append((key, digs, auts, rhs))
                for d, sp in specs.items():
                    inserts.append((d, sp, tuple(stats[d])))
            if sampler is not None:
                sampler.sample()
        counters.update(vrows_received=n_in, keys_offered=n_offered,
                        keys_failed=len(to_open), keys_balanced=n_offered - len(to_open),
                        stale_keys=0)
    elif kind == "open":
        runs = []
        fds = []
        n_in = 0
        for inp in task["payload"]["inputs"]:
            ifd_dir = open_dir(inp["dir"], what="shard: step-A attempt")
            ifd = open_verified(ifd_dir, inp["name"], inp["sha"],
                                inp["bytes"], "shard: inbound triples")
            os.close(ifd_dir)
            fds.append(ifd)
            n_in += inp["count"]
            runs.append(list(iter_run(mmap_ro(ifd), "triples",
                                      inp["count"], "shard: inbound")))
        for fd in fds:
            os.close(fd)
        merged = list(merge_triples(runs))
        stale = [k for k, _d, _dt, _sp in merged if k in opened]
        if stale:
            raise ShardRefusal(f"shard: {len(stale)} inbound keys are "
                               f"already opened in the barrier state "
                               f"(first {stale[0].hex()[:12]}); the "
                               f"survey step's prefilter is exact, so "
                               f"this is a stale snapshot. Refuse.")
        with Pool(procs) as pool:
            for rec, st in pool.imap_unordered(
                    pp._open_job, [(k, sp, dt) for k, _d, dt, sp in merged],
                    chunksize=8):
                add_kpath(st)
                key, digs, auts, rhs, specs, stats = rec
                records.append((key, digs, auts, rhs))
                for d, sp in specs.items():
                    inserts.append((d, sp, tuple(stats[d])))
            if sampler is not None:
                sampler.sample()
        counters.update(triples_received=n_in, keys_fresh=len(merged),
                        stale_keys=0)
    else:
        raise ShardRefusal(f"shard: unknown step kind {kind!r}")
    work_s = time.time() - t_work
    rss_after_work = proc_rss()
    mw.mark("work")
    if sampler is not None:
        sampler.sample()
    # ---- partition, sort, dedup  (the sampler keeps running through the
    # sort, the write and the manifest commit: round 21 HIGH 5)
    inserts_seen = len(inserts)
    ins_by_owner = {o: [] for o in range(n_sh)}
    for e in dedup_inserts(inserts):
        ins_by_owner[owner(e[0], n_sh)].append(e)
    out_runs = {}
    if kind in ("pull", "d0pull"):
        rec_by_owner = {o: [] for o in range(n_sh)}
        for e in records:
            rec_by_owner[owner(e[0], n_sh)].append(e)
        for o in range(n_sh):
            out_runs[f"to{o}.records"] = ("records",
                                          sorted(rec_by_owner[o],
                                                 key=lambda e: e[0]))
        for o in range(n_sh):
            out_runs[f"to{o}.inserts"] = ("inserts", ins_by_owner[o])
        counters.update(records_out=len(records), inserts_seen=inserts_seen,
                        inserts_out=sum(len(v) for v in ins_by_owner.values()))
    elif kind == "r0keys":
        # l13_memory M-2 (d): one stable sort by key, per-owner gathers at write time
        import numpy as np
        lazy = owner_runs_lazy(np.frombuffer(r0buf, dtype=np.uint8).reshape(-1, R0ITEM_SIZE), n_sh, _key_cols)
        for o in range(n_sh):
            out_runs[f"to{o}.r0items"] = ("r0items", lazy[o])
    elif kind == "survey":
        tr_by_owner = {o: [] for o in range(n_sh)}
        for e in triples:
            tr_by_owner[owner(e[0], n_sh)].append(e)
        for o in range(n_sh):
            out_runs[f"to{o}.triples"] = (
                "triples", sorted(tr_by_owner[o],
                                  key=lambda e: sort_key_of("triples", e)))
    elif kind == "vsurvey":
        # B-9 plan WP-2: the rows routed to owner(key) and sorted by (key,
        # driver, dtspec) as arrays; each owner's run is one blob
        import numpy as np
        # l13_memory M-2 (b): a zero-copy view of vbuf (never resized after this),
        # ONE stable sort, and each owner's rows gathered when its file is written
        lazy = owner_runs_lazy(np.frombuffer(vbuf, dtype=np.uint8).reshape(-1, VROW_SIZE), n_sh,
                               _vrow_sort_cols)
        for o in range(n_sh):
            out_runs[f"to{o}.vrows"] = ("vrows", lazy[o])
    else:
        for e in records:
            if owner(e[0], n_sh) != shard:
                raise ShardRefusal(f"shard {shard}: opened a key owned by "
                                   f"{owner(e[0], n_sh)}; refuse.")
        out_runs["records.bin"] = ("records", sorted(records,
                                                    key=lambda e: e[0]))
        for o in range(n_sh):
            out_runs[f"to{o}.inserts"] = ("inserts", ins_by_owner[o])
        counters.update(records_out=len(records), inserts_seen=inserts_seen,
                        inserts_out=sum(len(v) for v in ins_by_owner.values()))
    # ---- M12-D.6 step 1 (plan v3 section 3.2): classify every record of
    # this attempt against the PREVIOUS barrier's value table plus this
    # step's OWN inserts, with the four-step lookup rule; C records get
    # their exact residual checked here (nonzero = refusal), V records a
    # proposal; then R local rounds over the shard's own proposals.
    if _STEP1 and kind in ("pull", "open"):
        t_cls = time.time()
        cls_counts, prop_by_owner, checked_of = classify_records(
            records, inserts, vtab, known, n_sh, local_rounds=2)
        if os.environ.get("SHARDED_TEST_WRONG_PROPOSAL") == "1":
            # a test hook (not a pipeline control): corrupt the first
            # proposal's value so the coordinator's recomputation (plan v3
            # section 3.3 step 1, review round 2 HIGH 6) must refuse it
            for o in range(n_sh):
                if prop_by_owner[o]:
                    k_, c_, d_, v_ = prop_by_owner[o][0]
                    prop_by_owner[o][0] = (k_, c_, d_, "999")
                    break
        for o in range(n_sh):
            if kind == "pull":
                recs_o = out_runs[f"to{o}.records"][1]
                out_runs[f"to{o}.checked"] = ("checked",
                                              [(checked_of[e[0]],) for e in recs_o])
                out_runs[f"to{o}.proposals"] = ("proposals", prop_by_owner[o])
            else:
                if o == shard:
                    recs_o = out_runs["records.bin"][1]
                    out_runs["checked.bin"] = ("checked",
                                               [(checked_of[e[0]],) for e in recs_o])
                    out_runs["proposals.bin"] = ("proposals", prop_by_owner[o])
                elif prop_by_owner[o]:
                    raise ShardRefusal(f"shard {shard}: proposed for a key "
                                       f"owned by {o}; refuse.")
        # the task's role ORDER: rebuild out_runs in it
        out_runs = {r: out_runs[r] for r in roles}
        counters.update(cls_counts)
        classify_s = round(time.time() - t_cls, 3)     # attempt meta, NOT the projection
    if list(out_runs) != roles:
        raise ShardRefusal("shard: produced roles differ from the task's; "
                           "refuse.")
    rss_after_sort = proc_rss()
    mw.mark("sort")
    if sampler is not None:
        sampler.sample()
    # ---- publish the attempt (section 3.1, v5): the attempt's FINAL name
    # is claimed by an exclusive mkdir (EEXIST = the number is taken), the
    # role files are written inside it, and the manifest -- linked into
    # place last -- is the commit point. A directory without a manifest is
    # an unfinished attempt (an orphan) and is never consumed. No rename:
    # DUST/GPFS has no no-replace rename (see link_noreplace).
    final = _attempt_dirname(shard, attempt)
    try:
        os.mkdir(final, 0o755, dir_fd=step_fd)
    except FileExistsError:
        raise ShardRefusal(f"shard: {final} already exists; an attempt "
                           f"number is never reused. Refuse.")
    afd = open_dir(final, dir_fd=step_fd, what="shard: attempt directory")
    proj_roles = {}
    for role in roles:
        rk, entries = out_runs[role]
        fd = os.open(role, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644,
                     dir_fd=afd)
        with os.fdopen(fd, "wb") as fh:
            sha, nb, cnt = write_run(fh, rk, entries)
            fh.flush()
            os.fsync(fh.fileno())
        proj_roles[role] = {"sha256": sha, "bytes": nb, "count": cnt}
    if task.get("test_kill_attempt") == attempt:
        import signal
        print(f"shard {shard} attempt {attempt}: TEST KILL HOOK -- role "
              f"files written, manifest not; SIGKILL to self", flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
    projection = {"roles": proj_roles, "counters": counters,
                  "kpath_counts": kpath_counts}
    rss_after_write = proc_rss()
    mw.mark("write")
    if sampler is not None:
        sampler.sample()
    mem_out = dict(sampler.out) if sampler is not None else {}
    # the serialised size of the roles (a file quantity) and the RESIDENT
    # deltas of the stages after the pool (round 21 HIGH 5: bytes on disk
    # were reported where memory was asked)
    components["output_buffer_bytes"] = sum(r["bytes"] for r in proj_roles.values())
    components["rss_after_work"] = rss_after_work
    components["rss_after_sort"] = rss_after_sort
    components["rss_after_write"] = rss_after_write
    components["sort_resident_delta"] = rss_after_sort - rss_after_work
    components["write_resident_delta"] = rss_after_write - rss_after_sort
    rss_done = rss_after_write
    mg_rec = mem_guard_close()           # l13_memory MG-3: guarded until here
    t_done = time.time()
    manifest = {
        "format_version": FORMAT_VERSION, "task_sha": task_sha,
        "projection": projection,
        "attempt": {"shard": shard, "attempt": attempt,
                    "host": os.uname().nodename, "pid": os.getpid(),
                    "slurm_job": os.environ.get("SLURM_JOB_ID"),
                    "slurm_step": os.environ.get("SLURM_STEP_ID"),
                    "cpus_allowed": cpus_allowed(),
                    "engine": task["engine"], "loop": L,
                    # timing on THIS node's clocks (plan v3 §2.4): wall
                    # times for alignment with the other shards of this
                    # node, monotonic differences for durations
                    "t_start": round(t_start, 3), "t_ready": round(t_ready, 3),
                    "t_done": round(t_done, 3),
                    "startup_s": round(t_ready_mono - t_start_mono, 3),
                    # barrier_floor F-0: the startup's terms (output-only)
                    "startup_phases_s": phases,
                    "work_s": round(work_s, 3),
                    "classify_s": classify_s,
                    "wall_s": round(time.time() - t_start, 3),
                    "kpath_secs": kpath_secs, "memprof": mem_out,
                    "memory": mw.close(),
                    "rss_ready": rss_ready, "rss_done": rss_done,
                    "components": components,
                    # l13_memory MG-3: the guard's record; absent unarmed
                    **({"mem_guard": mg_rec} if mg_rec is not None else {}),
                    # the parent's own counters, immediately before the
                    # manifest (the workers' I/O returns through the pool)
                    "io_pre_manifest": proc_io()}}
    publish_bytes(afd, "manifest.json",
                  json_dumps_canonical(manifest).encode())   # the commit
    # round 24 HIGH 3: what the commit itself cost is recorded AFTER it,
    # in a separately committed completion record
    post = {"rss_after_commit": proc_rss(), "t_commit": round(time.time(), 3)}
    if sampler is not None:
        sampler.sample()
        post["max_private_dirty"] = sampler.out["max_private_dirty"]
        post["samples"] = sampler.out["samples"]
        stop_ev.set()
    try:
        write_marker(step_fd, "done", shard, attempt, post)
    except ShardRefusal:
        pass          # a second completion record is not a second attempt
    os.fsync(afd)
    os.close(afd)
    os.fsync(step_fd)
    os.close(step_fd)
    os.close(state_fd)
    print(f"shard {shard} attempt {attempt} {task['step']['name']}: "
          f"{counters} kpath {kpath_counts} in {time.time() - t_start:.1f}s",
          flush=True)
    return 0


# ---------------------------------------------------- the coordinator --

def sanitised_env(pinned):
    env = {k: v for k, v in os.environ.items()
           if not (k.startswith("BOOTSTRAP_RULES_")
                   or k.startswith("PIPELINE_")
                   or k == "PYTHONOPTIMIZE")}
    for k, v in pinned.items():
        if v is not None:
            env[k] = v
    return env


class ShardExecutor:
    """The coordinator side (sections 2.2, 2.3, 2.5, 3.2, 3.4)."""

    def __init__(self, shard_dir, n, procs, loop, engine, flags, input_info,
                 take_lock, release_lock, resume=False, kill=None,
                 log=print, retries=2, source=None, provenance=None,
                 launcher="local", srun_nodes=1, srun_cpus=None,
                 srun_threads_per_core=None, mem_guard=False, mem_guard_trip=None):
        self.n, self.procs, self.loop, self.engine = n, procs, loop, engine
        self.flags = dict(flags)
        self.input = dict(input_info)
        self.kill = kill            # ("<phase>.<A|B>", shard) | ("coordinator", "<phase>.B")
        self.step_kill = None       # "<tag>.<STEP>": the owner pipeline's coordinator kill (B-9 round 13)
        self.log = log
        self.retries = retries
        self.source = source if source is not None else sha256_files()
        self.provenance = provenance or {}
        # the pinned environment from the LATCHED values of this process
        self.pinned = effective_pinned()
        if self.pinned["BOOTSTRAP_RULES_ENGINE"] != engine:
            raise ShardRefusal(f"identity: the latched engine "
                               f"{self.pinned['BOOTSTRAP_RULES_ENGINE']!r} "
                               f"differs from the run's {engine!r}; refuse.")
        # M12-D.4: the launcher. "local" = D.2 (a python child per shard);
        # "srun" = one exact SLURM job step per shard on the shard nodes
        # 1..k of this allocation (plan v3 §1), R allocation CPUs each
        self.launcher = launcher
        self.srun_nodes = int(srun_nodes)
        self.srun_cpus = int(srun_cpus) if srun_cpus else int(procs)
        self.srun_tpc = normalize_tpc(srun_threads_per_core)     # R2-fix F1: never the string
        if launcher == "srun":
            self._check_allocation()
        elif launcher != "local":
            raise ShardRefusal(f"--shard-launcher={launcher!r}: local or srun")
        # l13_memory MG-2: the memory guard's per-node limits, read HERE -- before the shard
        # directory exists, so an unreadable limit leaves nothing behind
        self.mem_guard = bool(mem_guard)
        self.mem_guard_trip = mem_guard_trip      # (step name, shard, seconds): the test hook
        self._mem_trip_fired = False
        self.mem_limits, self.mem_limit_source = {}, None
        if self.mem_guard:
            self._read_mem_limits()
        self.launch_log = {}       # step name -> {shard: timing}
        self.io_marks = {}         # step name -> coordinator /proc/self/io at start
        self.dir = Path(shard_dir)
        if resume:
            self.dfd = open_dir(self.dir, what="coordinator: shard directory")
        else:
            try:
                os.mkdir(self.dir, 0o755)
            except FileExistsError:
                raise ShardRefusal(
                    f"--shard-dir {self.dir} already exists. A fresh "
                    f"sharded run needs a directory that does not exist "
                    f"yet (a resume passes --resume); nothing here is "
                    f"reused or cleaned by accident. Refuse.")
            self.dfd = open_dir(self.dir, what="coordinator: shard directory")
        # finding 1 (round 19): the run's identity binds the SOURCE map and
        # the PINNED environment too, so a resume under changed code or a
        # changed kernel control is refused before it can issue a task
        # that mixes with the earlier results
        run_json = {"format_version": FORMAT_VERSION,
                    "owner_version": OWNER_VERSION, "loop": loop,
                    "engine": engine, "N": n, "procs": procs,
                    "input": self.input, "flags": self.flags,
                    "source": self.source, "pinned_env": self.pinned}

        def _compare_run_json():
            rfd = os.open("run.json", os.O_RDONLY | os.O_NOFOLLOW,
                          dir_fd=self.dfd)
            try:
                fstat_regular(rfd, "run.json")
                old = json.loads(read_all(rfd))
            finally:
                os.close(rfd)
            if old != run_json:
                raise ShardRefusal(
                    f"--resume: {self.dir}/run.json describes a different "
                    f"run (differs on "
                    f"{sorted(k for k in set(old) | set(run_json) if old.get(k) != run_json.get(k))}); "
                    f"refuse.")
        # round 21 MEDIUM: on a resume the identity is compared BEFORE the
        # coordinator lock is taken (a mismatch leaves no lock behind for a
        # caller that catches the refusal), then taken, then compared AGAIN
        # under the lock (the copy that counts)
        self._lock_entry = None
        self._release = release_lock
        try:
            if resume:
                _compare_run_json()
            # the run-lock primitive of pipeline_prototype: O_EXCL, refuses
            # legibly, never steals; released by `close()` BEFORE the
            # directory descriptor it was taken relative to is closed
            self._lock_entry = take_lock(self.dir / "coordinator.lock",
                                         "coordinator", dir_fd=self.dfd,
                                         name="coordinator.lock")
            if resume:
                _compare_run_json()
            else:
                publish_bytes(self.dfd, "run.json",
                              json_dumps_canonical(run_json).encode())
        except BaseException:
            if self._lock_entry is not None:
                try:
                    self._release([self._lock_entry])
                except Exception:          # noqa: BLE001
                    pass
                self._lock_entry = None
            try:
                os.close(self.dfd)
            except OSError:
                pass
            raise
        self.rounds = []          # (index, tag, dir name)
        self._round = None        # (name, fd, state meta)
        self.merges = []          # in-memory copies of merge.json records

    def _check_allocation(self):
        """Plan v3 §1 / §8 item 1: q × R must fit the shard nodes' CPUs, or
        the steps run in waves (probe 3: SLURM queues an oversized step
        rather than refusing it). The allocation is read from SLURM's own
        description of this job."""
        nodes = os.environ.get("SLURM_JOB_NUM_NODES")
        per = os.environ.get("SLURM_JOB_CPUS_PER_NODE")
        if not nodes or not per:
            raise ShardRefusal("--shard-launcher=srun outside a SLURM "
                               "allocation (SLURM_JOB_NUM_NODES / "
                               "SLURM_JOB_CPUS_PER_NODE unset); refuse.")
        import re
        cpus = []
        for part in per.split(","):
            m = re.fullmatch(r"(\d+)(?:\(x(\d+)\))?", part)
            if not m:
                raise ShardRefusal(f"cannot parse SLURM_JOB_CPUS_PER_NODE="
                                   f"{per!r}; refuse.")
            cpus += [int(m.group(1))] * int(m.group(2) or 1)
        if int(nodes) < 1 + self.srun_nodes or len(cpus) < 1 + self.srun_nodes:
            raise ShardRefusal(f"--shard-nodes={self.srun_nodes} needs "
                               f"{1 + self.srun_nodes} nodes, the allocation "
                               f"has {nodes}; refuse.")
        q = -(-self.n // self.srun_nodes)
        # UNITS (review D.4 round 2 HIGH 1; measured by job 24546789): the
        # allocation is counted in logical CPUs, but a step under
        # --threads-per-core=1 consumes R CORES = R x (threads per core)
        # logical CPUs. The factor is read from SLURM's node record.
        tpc = {k: 1 for k in range(1, 1 + self.srun_nodes)}
        if self.srun_tpc == 1:
            tpc = self._threads_per_core()
        per_step = {k: self.srun_cpus * tpc[k] for k in tpc}
        for k in range(1, 1 + self.srun_nodes):
            need = q * per_step[k]
            if need > cpus[k]:
                raise ShardRefusal(
                    f"shard node {k}: {q} shards × {self.srun_cpus} CPUs"
                    + (f" × {tpc[k]} threads/core (--threads-per-core=1 "
                       f"charges cores)" if tpc[k] != 1 else "")
                    + f" = {need} > {cpus[k]} allocated logical CPUs -- the "
                    f"steps would run in waves (probe 3, job 24546789 leg "
                    f"sh9_r16), which the gate forbids. Refuse.")
        hostnames = []
        try:
            import subprocess
            hostnames = subprocess.run(
                ["scontrol", "show", "hostnames", os.environ.get("SLURM_JOB_NODELIST", "")],
                capture_output=True, text=True, timeout=30).stdout.split()
        except (OSError, subprocess.SubprocessError):
            hostnames = []
        self.alloc = {"nodes": int(nodes), "cpus_per_node": cpus,
                      # round 24 HIGH 1: the expanded node list -- shard i is
                      # expected on node_names[1 + (i mod K)]
                      "node_names": hostnames,
                      "q": q, "R": self.srun_cpus,
                      "threads_per_core": tpc[1] if len(set(tpc.values())) == 1 else dict(tpc),
                      "threads_per_core_by_node": {str(k): v for k, v in tpc.items()},
                      "logical_per_step": per_step[1] if len(set(per_step.values())) == 1 else {str(k): v for k, v in per_step.items()},
                      "nodelist": os.environ.get("SLURM_JOB_NODELIST"),
                      # round 21 HIGH 3: what the parity checker REQUIRES of
                      # every attempt: the job it ran in and the node it must
                      # not have run on
                      "job_id": os.environ.get("SLURM_JOB_ID"),
                      "coordinator_host": os.uname().nodename,
                      "shard_nodes": self.srun_nodes}

    def _read_mem_limits(self):
        """MG-2: {node index: bytes}, the memory guard's limit on each node a task runs on --
        shard nodes 1..K under srun (scontrol's RealMemory, or SLURM_MEM_PER_NODE when that is
        a positive integer and smaller), node 0 locally (this host's MemTotal), every node
        SHARDED_NODE_MEM_MIB when set (a test override, not a pipeline control). Anything
        unreadable is a refusal: an armed guard never guesses its limit."""
        import re
        import subprocess
        nodes = list(range(1, 1 + self.srun_nodes)) if self.launcher == "srun" else [0]
        ov = os.environ.get("SHARDED_NODE_MEM_MIB")
        if ov is not None:
            if not ov.isdigit() or int(ov) <= 0:
                raise ShardRefusal(f"SHARDED_NODE_MEM_MIB={ov!r}: a positive integer (MiB) or "
                                   f"unset; refuse.")
            self.mem_limits = {k: int(ov) << 20 for k in nodes}
            self.mem_limit_source = f"SHARDED_NODE_MEM_MIB={ov} (test override)"
        elif self.launcher == "srun":
            hosts = (getattr(self, "alloc", None) or {}).get("node_names") or []
            if len(hosts) <= self.srun_nodes:
                raise ShardRefusal(f"memory guard: cannot list the shard nodes (scontrol show "
                                   f"hostnames gave {hosts}); refuse rather than guess the limit.")
            smpn = os.environ.get("SLURM_MEM_PER_NODE", "")
            smpn = int(smpn) if smpn.isdigit() and int(smpn) > 0 else None
            for k in nodes:
                try:
                    rec = subprocess.run(["scontrol", "show", "node", "-o", hosts[k]],
                                         capture_output=True, text=True, timeout=30).stdout
                except (OSError, subprocess.SubprocessError):
                    rec = ""
                m = re.search(r"(?:^|\s)RealMemory=(\d+)(?:\s|$)", rec)
                if not m or int(m.group(1)) <= 0:
                    raise ShardRefusal(f"memory guard: no RealMemory for shard node {k} "
                                       f"({hosts[k]}) from scontrol; refuse rather than guess "
                                       f"the limit.")
                mib = int(m.group(1)) if smpn is None else min(int(m.group(1)), smpn)
                self.mem_limits[k] = mib << 20
            self.mem_limit_source = ("scontrol RealMemory" + (f" ^ SLURM_MEM_PER_NODE={smpn}"
                                                              if smpn is not None else ""))
        else:
            total = None
            try:
                with open("/proc/meminfo") as fh:
                    for ln in fh:
                        if ln.startswith("MemTotal:"):
                            total = int(ln.split()[1]) * 1024
            except (OSError, ValueError, IndexError):
                total = None
            if not total:
                raise ShardRefusal("memory guard: cannot read this host's MemTotal; refuse.")
            self.mem_limits = {0: total}
            self.mem_limit_source = f"MemTotal of {os.uname().nodename} (local launcher)"
        self.log(f"  memory guard: armed; limits "
                 + ", ".join(f"node {k} {v / (1 << 30):.1f} GiB" for k, v in sorted(self.mem_limits.items()))
                 + f" ({self.mem_limit_source}); poll {MEM_GUARD_PERIOD_S} s")

    def _threads_per_core(self):
        """ThreadsPerCore of EVERY shard node (round 21 MEDIUM: one value
        applied to all nodes could accept a mixed-SMT allocation), from
        `scontrol show node`, -> {k: tpc} for k = 1..srun_nodes.
        Overridable for tests through SHARDED_THREADS_PER_CORE (not a
        pipeline control; one value for all nodes)."""
        ov = os.environ.get("SHARDED_THREADS_PER_CORE")
        if ov:
            return {k: int(ov) for k in range(1, 1 + self.srun_nodes)}
        import subprocess
        out = {}
        try:
            hosts = subprocess.run(["scontrol", "show", "hostnames",
                                    os.environ.get("SLURM_JOB_NODELIST", "")],
                                   capture_output=True, text=True, timeout=30
                                   ).stdout.split()
            for k in range(1, 1 + self.srun_nodes):
                rec = subprocess.run(["scontrol", "show", "node", "-o", hosts[k]],
                                     capture_output=True, text=True, timeout=30
                                     ).stdout
                for tok in rec.split():
                    if tok.startswith("ThreadsPerCore="):
                        out[k] = int(tok.split("=", 1)[1])
                if k not in out:
                    raise ValueError(hosts[k])
            return out
        except (OSError, IndexError, ValueError, subprocess.SubprocessError):
            pass
        raise ShardRefusal("cannot determine ThreadsPerCore of every shard "
                           "node (scontrol); refuse rather than guess the units.")
        self.log(f"  shards: srun launcher, {self.srun_nodes} shard node(s) "
                 f"of {nodes}, q = {q} × R = {self.srun_cpus} CPUs per node "
                 f"(allocated {cpus}), threads-per-core "
                 f"{self.srun_tpc or 'default'}")

    # ------------------------------------------------------ rounds --
    def begin_round(self, index, tag, known_bytes=None, known_n=None, known_sha=None,
                    opened_bytes=None, opened_n=None, opened_sha=None,
                    values_bytes=b"", values_n=0, values_sha=None, bindings=None):
        """Publish (or, on resume, verify and reuse) the round's state.

        F-3: `known_bytes` / `opened_bytes` may be bytes or a `StateStream`;
        with a stream, `known_sha` / `known_n` (resp. opened) may be None
        and are then taken from the pass that publishes the file (fresh
        round) or from one hashing pass over the parts (resume) -- the
        semantic sha IS the file's sha256, so nothing is materialised.

        F-4 (`bindings`, a `StateBindings`): the state is the N K slices the
        owners already published, and this writes ONE manifest of bindings --
        no keys are read, hashed or written here, on a fresh round or on a
        resume. The two are mutually exclusive and a directory written by one
        is refused by the other (`_refuse_state_format`)."""
        name = f"round{index:03d}_{tag}"
        t0 = time.time()
        if bindings is not None:
            return self._begin_round_bound(name, index, tag, bindings, t0)
        known_s, opened_s = as_stream(known_bytes), as_stream(opened_bytes)
        if known_bytes is not None and not isinstance(known_bytes, StateStream) and known_n is None:
            known_n = len(known_bytes) // DIG
        if opened_bytes is not None and not isinstance(opened_bytes, StateStream) and opened_n is None:
            opened_n = len(opened_bytes) // DIG
        try:
            os.mkdir(name, 0o755, dir_fd=self.dfd)
            fresh = True
        except FileExistsError:
            fresh = False
        rfd = open_dir(name, dir_fd=self.dfd, what="coordinator: round")
        published = 0
        if not fresh:
            # reclaim_transaction RC-3 (2026-09-20, found by the L = 9 external-kill leg):
            # a coordinator killed between the round's mkdir and the state manifest
            # leaves `state/` half published (a file, a `.tmp-<host>-<pid>` of the
            # next, no manifest). The manifest is what makes a state PUBLISHED; without
            # it the publication is finished here, each piece write-or-compare (a
            # present file must hash to what this run would publish, a missing one is
            # published), and the verification below then runs on the whole. Stray
            # temp files are never removed by the code.
            try:
                os.mkdir("state", 0o755, dir_fd=rfd)
            except FileExistsError:
                pass
            sfd_ = open_dir("state", dir_fd=rfd, what="coordinator: state")
            try:
                try:
                    os.stat("manifest.json", dir_fd=sfd_)
                    half = False
                except FileNotFoundError:
                    half = True
            finally:
                os.close(sfd_)
            if half:
                self.log(f"  shards: round {name}/state exists without its manifest "
                         f"(a kill during its publication); finishing the publication "
                         f"write-or-compare (resume)")
        if fresh or half:
            if fresh:
                os.mkdir("state", 0o755, dir_fd=rfd)
            sfd = open_dir("state", dir_fd=rfd, what="coordinator: state")

            # review round 1 (reclaim_transaction), finding 6: EVERY present piece is
            # verified before ANY missing one is published, so a refusal here leaves
            # the directory as it was found
            pieces = [("known.keys", known_s), ("opened.keys", opened_s)]
            if _STEP1:
                if values_sha is None:
                    values_sha = sha256_bytes(values_bytes)
                pieces.append(("values.tab", as_stream(values_bytes)))
            missing = []
            for name_, data in pieces:
                try:
                    fd_ = os.open(name_, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=sfd)
                except FileNotFoundError:
                    missing.append(name_)
                    continue
                os.close(fd_)
                fd_ = open_verified(sfd, name_, *data.digest(),
                                    f"coordinator: {name}/state (half-published, resume)")
                os.close(fd_)

            def _publish_or_compare(name_, data):
                if name_ in missing:
                    return publish_stream(sfd, name_, data)
                return data.digest()
            ks, kb = _publish_or_compare("known.keys", known_s)
            if known_sha is None:
                known_sha, known_n = ks, kb // DIG          # F-3: the write pass IS the semantic pass
            elif ks != known_sha:
                raise ShardRefusal(f"coordinator: the published known keys "
                                   f"hash to {ks[:16]}, not the semantic "
                                   f"{known_sha[:16]} just computed; refuse.")
            osha, ob = _publish_or_compare("opened.keys", opened_s)
            if opened_sha is None:
                opened_sha, opened_n = osha, ob // DIG
            elif osha != opened_sha:
                raise ShardRefusal(f"coordinator: the published opened keys "
                                   f"hash to {osha[:16]}, not the semantic "
                                   f"{opened_sha[:16]} just computed; refuse.")
            smf = {"format_version": FORMAT_VERSION,
                   "known.keys": {"sha256": ks, "bytes": kb, "n_known": known_n},
                   "opened.keys": {"sha256": osha, "bytes": ob,
                                   "n_opened": opened_n,
                                   "opened_sha": opened_sha}}
            vb = 0
            if _STEP1:
                vsha, vb = _publish_or_compare("values.tab", as_stream(values_bytes))
                if vsha != values_sha:
                    raise ShardRefusal(f"coordinator: the published value table "
                                       f"hashes to {vsha[:16]}, not {values_sha[:16]}; refuse.")
                smf["values.tab"] = {"sha256": vsha, "bytes": vb,
                                     "n_values": values_n}
            publish_bytes(sfd, "manifest.json",
                          json_dumps_canonical(smf).encode())
            os.fsync(rfd)
            os.close(sfd)
            published = kb + ob + vb
        if not fresh:
            # section 3.4: the SAME verification the shard performs, then
            # the semantic shas against what would be published now
            if known_sha is None:                # F-3: one hashing pass over the parts
                known_sha, kb_ = known_s.digest()
                known_n = kb_ // DIG
            if opened_sha is None:
                opened_sha, ob_ = opened_s.digest()
                opened_n = ob_ // DIG
            sfd = open_dir("state", dir_fd=rfd, what="coordinator: state")
            mfd = os.open("manifest.json", os.O_RDONLY | os.O_NOFOLLOW,
                          dir_fd=sfd)
            try:
                smf = json.loads(read_all(mfd))
            finally:
                os.close(mfd)
            kfd = open_verified(sfd, "known.keys",
                                smf["known.keys"]["sha256"],
                                smf["known.keys"]["bytes"],
                                "coordinator: existing known keys")
            rebuild_known(read_all(kfd), known_n, known_sha,
                          what=f"{name}/state/known.keys (existing)")
            os.close(kfd)
            ofd = open_verified(sfd, "opened.keys",
                                smf["opened.keys"]["sha256"],
                                smf["opened.keys"]["bytes"],
                                "coordinator: existing opened keys")
            SortedKeys(read_all(ofd), opened_n, opened_sha,
                       what=f"{name}/state/opened.keys (existing)")
            os.close(ofd)
            # review, T1 review (2026-09-16), HIGH 3: this branch read
            # `smf["values.tab"]` UNCONDITIONALLY, so a step-0 run that
            # crashed mid-round and resumed in the SAME mode died on a
            # KeyError here -- the opt-in gate only exercised the flipped-mode
            # refusal, which fires earlier on the checkpoint tuple. The value
            # table exists in step-1 mode only; in step-0 mode its presence
            # is itself a refusal (the directory was written by the other mode
            # and the run.json/config checks upstream were somehow passed).
            if _STEP1:
                if "values.tab" not in smf:
                    raise ShardRefusal(f"--resume: {name}/state has no value "
                                       f"table but BOOTSTRAP_RULES_SHARD_STEP1=1; "
                                       f"the round was written in step-0 mode; "
                                       f"refuse.")
                if values_sha is None:
                    values_sha = sha256_bytes(values_bytes)
                vfd = open_verified(sfd, "values.tab", smf["values.tab"]["sha256"],
                                    smf["values.tab"]["bytes"],
                                    "coordinator: existing value table")
                _vraw = read_all(vfd)
                os.close(vfd)
                if sha256_bytes(_vraw) != values_sha or _vraw != values_bytes:
                    raise ShardRefusal(f"--resume: {name}/state/values.tab differs "
                                       f"from the value table this run would publish; "
                                       f"refuse.")
            elif "values.tab" in smf:
                raise ShardRefusal(f"--resume: {name}/state carries a value table "
                                   f"but BOOTSTRAP_RULES_SHARD_STEP1 is off; the "
                                   f"round was written in step-1 mode; refuse.")
            os.close(sfd)
            self.log(f"  shards: round {name} exists with the same "
                     f"membership; reused (resume)")
        self._round = {"name": name, "fd": rfd, "tag": tag, "index": index,
                       "known_sha": known_sha, "n_known": known_n,
                       "opened_sha": opened_sha, "n_opened": opened_n,
                       "values_sha": values_sha, "n_values": values_n,
                       "publish_s": round(time.time() - t0, 3),
                       "publish_bytes": published, "fresh": fresh}
        self.rounds.append((index, tag, name))
        return self._round

    def _begin_round_bound(self, name, index, tag, bindings, t0):
        """F-4's `begin_round`: the round directory, `state/manifest.json`
        write-or-compare, and nothing else. A kill during the manifest write
        leaves either no manifest (re-published here) or the whole one (the
        publish is temp + link-noreplace), so the half-published case the
        one-file form had to repair cannot arise -- the manifest IS the whole
        state."""
        try:
            os.mkdir(name, 0o755, dir_fd=self.dfd)
            fresh = True
        except FileExistsError:
            fresh = False
        rfd = open_dir(name, dir_fd=self.dfd, what="coordinator: round")
        try:
            os.mkdir("state", 0o755, dir_fd=rfd)
        except FileExistsError:
            pass
        sfd = open_dir("state", dir_fd=rfd, what="coordinator: state")
        try:
            self._refuse_state_format(sfd, name, want=STATE_FORMAT)
            data = json_dumps_canonical(bindings.manifest()).encode()
            sha, nb = self._write_or_compare(sfd, "manifest.json", data,
                                             f"coordinator: {name}/state/manifest.json")
            os.fsync(rfd)
        finally:
            os.close(sfd)
        if not fresh:
            self.log(f"  shards: round {name} exists with the same state bindings; reused (resume)")
        self._round = {"name": name, "fd": rfd, "tag": tag, "index": index,
                       "known_sha": bindings.known_root, "n_known": bindings.n_known,
                       "opened_sha": bindings.opened_root, "n_opened": bindings.n_opened,
                       "values_sha": None, "n_values": 0,
                       "state_manifest_sha": sha,
                       "publish_s": round(time.time() - t0, 3),
                       "publish_bytes": (nb if fresh else 0), "fresh": fresh}
        self.rounds.append((index, tag, name))
        return self._round

    @staticmethod
    def _refuse_state_format(sfd, name, want):
        """A state directory written by the OTHER form is refused here, by
        name, before anything is written -- not through the generic
        write-or-compare mismatch (F4_DESIGN.md section 6 item 8). Pre-F-4
        directories carry `known.keys` / `opened.keys` and a manifest without
        `state_format`; F-4 directories carry the manifest alone."""
        try:
            fd = os.open("manifest.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=sfd)
        except FileNotFoundError:
            present = sorted(n for n in os.listdir(f"/proc/self/fd/{sfd}")
                             if not n.startswith("manifest.json.tmp-"))
            if present and want == STATE_FORMAT:
                raise ShardRefusal(
                    f"--resume: {name}/state holds {present} -- a state snapshot written BEFORE "
                    f"barrier_floor F-4, when the coordinator materialised the two key files. This "
                    f"build's state is the N owner slices and one manifest of bindings; there is no "
                    f"converter. Start a new run, or resume with the build that wrote it. Refuse.")
            return
        try:
            fstat_regular(fd, f"{name}/state/manifest.json")
            old = json.loads(read_all(fd))
        except ValueError as e:
            raise ShardRefusal(f"--resume: {name}/state/manifest.json is not JSON ({e}); refuse.")
        finally:
            os.close(fd)
        got = old.get("state_format")
        if got != want:
            raise ShardRefusal(
                f"--resume: {name}/state/manifest.json is state_format {got!r}, this build writes "
                f"{want!r} ({'the N-file bindings' if want == STATE_FORMAT else 'the two materialised key files'}); "
                f"the two forms are not interchangeable and there is no converter. Refuse.")

    def end_round(self):
        if self._round is not None:
            os.close(self._round["fd"])
            self._round = None

    # ------------------------------------------------------ tasks --
    def _task(self, step, shard, payload):
        r = self._round
        return {
            "format_version": FORMAT_VERSION, "owner_version": OWNER_VERSION,
            "loop": self.loop, "engine": self.engine, "N": self.n,
            "shard": shard, "procs": self.procs,
            "step": {"index": r["index"], "name": f"{r['tag']}.{step}",
                     "phase": r["tag"], "kind": kind_of_step(step)},
            "roles": roles_for(kind_of_step(step), self.n),
            "payload": payload,
            "state": {"known_sha": r["known_sha"], "n_known": r["n_known"],
                      "opened_sha": r["opened_sha"],
                      "n_opened": r["n_opened"],
                      "values_sha": r["values_sha"], "n_values": r["n_values"],
                      # F-4 (condition 2): the task binds the state MANIFEST itself, so the
                      # bindings the shard follows to the owners' files are the ones this
                      # issuance wrote (absent in the one-file form, where the files are
                      # bound directly by their semantic shas)
                      **({"manifest_sha": r["state_manifest_sha"]} if r.get("state_manifest_sha") else {})},
            "state_dir": str(self.dir / r["name"] / "state"),
            "step_dir": str(self.dir / r["name"] / step),
            "flags": {"rulec": bool(self.flags["rulec"]),
                      "rulec_member": bool(self.flags.get("rulec_member")),
                      "r0_budget": 0,
                      "memprof": bool(self.flags.get("memprof"))},
            "pinned_env": self.pinned,
            "input": self.input, "source": self.source,
            "commit": self.provenance.get("commit"),
            "dirty": self.provenance.get("dirty_paths"),
            # plan section 4.3, the shard kill leg: attempt 0 of the target
            # shard SIGKILLs itself after its role files and before its
            # manifest (the crash between steps 1 and 2 of section 3.1);
            # the requeued attempt has another number and runs through.
            # Deterministic by construction -- an external kill raced a
            # sub-second step and lost (test session, 2026-09-09).
            "test_kill_attempt": (0 if self.kill and
                                  self.kill == (f"{r['tag']}.{step}", shard)
                                  else None),
        }

    def _step_dir(self, step):
        """Create or (resume) reopen the step directory; -> fd."""
        rfd = self._round["fd"]
        try:
            os.mkdir(step, 0o755, dir_fd=rfd)
        except FileExistsError:
            pass
        return open_dir(step, dir_fd=rfd, what="coordinator: step")

    def _write_or_compare(self, sfd, name, data, what):
        """Section 3.4: an existing file must be byte-identical to what
        would be written now; a missing one is published."""
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=sfd)
        except FileNotFoundError:
            return publish_bytes(sfd, name, data)
        try:
            fstat_regular(fd, what)
            old = read_all(fd)
        finally:
            os.close(fd)
        if old != data:
            raise ShardRefusal(f"{what}: {name} exists and differs from "
                               f"what this run would write; the shard "
                               f"directory belongs to a different state. "
                               f"Refuse.")
        return sha256_bytes(old), len(old)

    def run_step(self, step, payloads, drivers=None, shards=None, values=None):
        """Write (or compare) the tasks, launch what is missing, collect
        and verify every attempt, -> the accepted attempts
        {shard: Accepted}. `payloads[i]` is task i's payload; `drivers`
        (step A) is {shard: bytes of its drivers.bin}; `shards` (owner
        steps) the task indices to run, default all N."""
        r = self._round
        step_name = f"{r['tag']}.{step}"
        sfd = self._step_dir(step)
        t0 = time.time()
        self.io_marks[step_name] = proc_io()
        if drivers is not None:
            for i, data in drivers.items():
                sha, nb = self._write_or_compare(sfd, f"drivers_shard{i}.bin",
                                                 data, f"{step_name}: drivers")
                payloads[i]["drivers"].update(sha=sha, bytes=nb)
        if values is not None:
            # B-9 (B9_BUILD.md): the AV step's driver values, one file per
            # shard beside its drivers file, bound in the payload the same way
            for i, data in values.items():
                sha, nb = self._write_or_compare(sfd, f"values_shard{i}.bin",
                                                 data, f"{step_name}: driver values")
                payloads[i]["values"].update(sha=sha, bytes=nb)
        idx = list(range(self.n)) if shards is None else list(shards)
        tasks = {}
        for i in idx:
            tb = json_dumps_canonical(self._task(step, i, payloads[i])).encode()
            self._write_or_compare(sfd, f"task_shard{i}.json", tb,
                                   f"{step_name}: task")
            tasks[i] = (tb, sha256_bytes(tb))
        expect_roles = roles_for(kind_of_step(step), self.n)
        self._redundant = []
        t_prepared = time.time()
        accepted = self._collect(sfd, tasks, expect_roles, step_name,
                                 first=True)
        launches = 0
        tries = 0
        shards_s = collect_s = 0.0
        while len(accepted) < len(tasks):
            missing = [i for i in idx if i not in accepted]
            if tries > self.retries:
                raise ShardRefusal(f"{step_name}: shards {missing} have no "
                                   f"accepted attempt after {tries} "
                                   f"launches; refuse.")
            t_l = time.time()
            self._launch(sfd, step_name, missing, tasks)
            t_d = time.time()
            launches += len(missing)
            tries += 1
            accepted = self._collect(sfd, tasks, expect_roles, step_name)
            shards_s += t_d - t_l
            collect_s += time.time() - t_d
        self._step = {"name": step_name, "fd": sfd, "tasks": tasks,
                      "accepted": accepted, "launches": launches,
                      "t0": t0, "wait_s": round(time.time() - t0, 3),
                      # G3b: prepare (drivers + tasks written), shards
                      # (launch -> last completion seen, the coordinator
                      # idle), collect (verify + parse every role)
                      "intervals": {"prepare_s": round(t_prepared - t0, 3),
                                    "shards_s": round(shards_s, 3),
                                    "collect_s": round(collect_s, 3)},
                      "orphans": self._orphans(sfd),
                      "redundant": sorted(set(self._redundant))}
        if self.step_kill is not None and self.step_kill == step_name:
            # B-9 round 13, finding 4 (test-only): the crash between an accepted step and
            # the next one, e.g. r0 after AV / R0K and before B0V
            import signal
            print(f"  STEP KILL POINT {step_name} -- SIGKILL on the coordinator (pid {os.getpid()}) "
                  f"after every attempt was accepted", flush=True)
            sys.stdout.flush()
            os.kill(os.getpid(), signal.SIGKILL)
        return accepted

    def _next_attempt(self, sfd, shard):
        """max(every attempt directory AND every attempt log for `shard`)
        + 1, read from the held step directory under the coordinator lock
        (section 3.1; the logs joined the scan after review round 20: a
        launch that died between creating its log and its directory must
        not strand the number)."""
        import re
        best = -1
        for name in os.listdir(f"/proc/self/fd/{sfd}"):
            p = _parse_attempt(name)
            if p and p[0] == shard:
                best = max(best, p[1])
            m = re.fullmatch(rf"log_shard{shard}\.a(\d+)\.txt", name)
            if m:
                best = max(best, int(m.group(1)))
            mk = _parse_marker(name)
            if mk and mk[1] == shard:
                best = max(best, mk[2])
        return best + 1

    def _shard_cmd(self, i, step, a):
        py = [sys.executable, "-u", str(SCRIPTS / "sharded.py"), "run",
              str(self.dir / self._round["name"] / step / f"task_shard{i}.json"),
              f"--attempt={a}"]
        if self.launcher == "local":
            return py
        node = 1 + (i % self.srun_nodes)
        # round 21 LOW: the step's environment and working directory are
        # STATED, not inherited from srun's defaults
        cmd = ["srun", "--exact", "--nodes=1", "--ntasks=1",
               f"--cpus-per-task={self.srun_cpus}", f"--relative={node}",
               f"--job-name=shard{i}", "--export=ALL", f"--chdir={ROOT}"]
        if self.srun_tpc:
            cmd.append(f"--threads-per-core={self.srun_tpc}")
        return cmd + py

    def _issuance(self, i, a, step_name, task_sha):
        """The ISSUANCE record of shard i's attempt a (round 24 HIGH 2):
        what authorises its markers and its manifest, and what binds it to
        the job, the coordinator host and the target node of its launch.
        Under srun shard i runs on node 1 + (i mod K) of the allocation's
        expanded node list (`alloc["node_names"]`, when scontrol gave it)."""
        node = (1 + (i % self.srun_nodes)) if self.launcher == "srun" else 0
        names = (getattr(self, "alloc", None) or {}).get("node_names") or []
        return {"attempt": a, "shard": i, "step": step_name,
                "task_sha": task_sha, "job_id": os.environ.get("SLURM_JOB_ID"),
                "coordinator_host": os.uname().nodename,
                "launcher": self.launcher, "target_node_index": node,
                "target_host": (names[node] if self.launcher == "srun"
                                and len(names) > node else None),
                "t_issued": round(time.time(), 3),
                # l13_memory MG-2: the guard's limit on the attempt's node; absent unarmed
                **({"mem_guard": self._mem_guard_issue(i, node, step_name)} if self.mem_guard else {})}

    def _mem_guard_issue(self, i, node, step_name):
        mg = {"limit_bytes": self.mem_limits[node], "period_s": MEM_GUARD_PERIOD_S,
              "source": self.mem_limit_source}
        t = self.mem_guard_trip
        if t is not None and not self._mem_trip_fired and t[0] == step_name and t[1] == i:
            mg["trip_after_s"] = float(t[2])     # the test hook: once, on its first launch
            self._mem_trip_fired = True
        return mg

    def _launch(self, sfd, step_name, shards, tasks):
        import subprocess
        env = sanitised_env(self.pinned)
        step = step_name.split(".")[1]
        procs = {}
        attempts = {}
        timing = self.launch_log.setdefault(step_name, {})
        # round 21 HIGH 2: EVERY launch of a shard is kept (a list per
        # shard), and a failure while launching shard k terminates and
        # waits every child already started, so nothing keeps running
        # after the coordinator unwinds and releases its locks
        try:
            for i in shards:
                a = self._next_attempt(sfd, i)
                attempts[i] = a
                # round 24 HIGH 2: the ISSUANCE record, durable before the
                # launch -- what authorises the attempt's markers and its
                # manifest, and what a resume rebuilds the attempt list from
                write_marker(sfd, "issued", i, a,
                             self._issuance(i, a, step_name, tasks[i][1]))
                logfd = os.open(f"log_shard{i}.a{a}.txt",
                                os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644,
                                dir_fd=sfd)
                try:
                    t_launch = time.monotonic()
                    procs[i] = subprocess.Popen(
                        self._shard_cmd(i, step, a), env=env, cwd=str(ROOT),
                        stdin=subprocess.DEVNULL, stdout=logfd,
                        stderr=subprocess.STDOUT)
                finally:
                    os.close(logfd)
                rec = {"attempt": a, "launch_mono": t_launch,
                       "launch_wall": round(time.time(), 3), "pid": procs[i].pid,
                       # the attempt is bound to the JOB and the coordinator
                       # host that launched it (a resume in a second
                       # allocation launches under another job id)
                       "job_id": os.environ.get("SLURM_JOB_ID"),
                       "coordinator_host": os.uname().nodename}
                timing.setdefault(i, []).append(rec)
                self.log(f"  shards: {step_name} shard {i} attempt {a} launched "
                         f"(pid {procs[i].pid}, {self.launcher})")
        except BaseException:
            for i, pr in procs.items():
                try:
                    pr.terminate()
                except OSError:
                    pass
            for i, pr in procs.items():
                try:
                    pr.wait(timeout=30)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        pr.kill()
                        pr.wait(timeout=10)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                self.log(f"  shards: {step_name} shard {i} attempt "
                         f"{attempts.get(i)} terminated after a launch failure")
            raise
        # the kill hook lives in the TASK (see _task): the launcher only
        # observes the death and requeues. Completions are POLLED so each
        # one is stamped the instant it is seen (plan v3 §8 item 4) --
        # an ordered wait() would give late shards the same timestamp.
        pending = dict(procs)
        rcs = {}
        while pending:
            for i in list(pending):
                rc = pending[i].poll()
                if rc is None:
                    continue
                rec = timing[i][-1]
                rec["done_mono"] = time.monotonic()
                rec["done_wall"] = round(time.time(), 3)
                rec["rc"] = rc
                rcs[i] = rc
                del pending[i]
            if pending:
                time.sleep(0.05)
        # l13_memory MG-2: a step in which the memory guard stopped any task is refused AS
        # ONE, with every trip named, and nothing is retried -- before any other reading
        mg_trips = []
        for i in rcs:
            res = read_marker(sfd, "result", i, attempts[i])
            if res is not None and str(res.get("reason", "")).startswith("MEMORY GUARD:"):
                mg_trips.append({"shard": i, "attempt": attempts[i], "result": res})
        if mg_trips:
            for t in mg_trips:
                rec = timing[t["shard"]][-1]
                rec.update(started=read_marker(sfd, "started", t["shard"], t["attempt"]),
                           result=t["result"], **{"class": "refused"})
            msg = mem_guard_refusal(step_name, mg_trips)
            self.log("  shards: " + msg)
            raise ShardRefusal(msg)
        for i, rc in rcs.items():
            rec = timing[i][-1]
            # round 21 HIGH 2: the task's own markers decide what the exit
            # code means. No started marker: the process never reached the
            # task (a scheduler / launch failure -- srun's own exit code).
            started = read_marker(sfd, "started", i, attempts[i])
            res = read_marker(sfd, "result", i, attempts[i])
            rec["started"] = started
            rec["result"] = res
            sig = -rc if rc < 0 else (rc - 128 if rc > 128 else None)
            if rc == 0:
                cls = "done"
            elif started is None:
                cls = "launch_failed"
            elif res is not None and res.get("kind") == "refusal":
                cls = "refused"
            elif sig:
                cls = "killed"
            else:
                cls = "crashed"
            rec["class"] = cls
            if cls == "refused" or (rc == 3 and started is not None):
                raise ShardRefusal(f"{step_name}: shard {i} attempt "
                                   f"{attempts[i]} REFUSED its task (see "
                                   f"log_shard{i}.a{attempts[i]}.txt"
                                   + (f": {res.get('reason', '')[:200]}" if res else "")
                                   + "); the coordinator does not retry a "
                                   f"refusal.")
            if rc != 0:
                self.log(f"  shards: {step_name} shard {i} attempt "
                         f"{attempts[i]} exited {rc} [{cls}]"
                         + (f" (signal {sig})" if sig else "")
                         + " -- will requeue if retries remain")
                if sig and self.kill == (step_name, i):
                    self.log(f"  shards: KILL HOOK fired on {step_name} shard "
                             f"{i} attempt {attempts[i]} (signal {sig})")

    def _orphans(self, sfd):
        """Attempt directories WITHOUT a manifest: unfinished (or killed)
        attempts, never consumed, listed in merge.json."""
        out = []
        for name in sorted(os.listdir(f"/proc/self/fd/{sfd}")):
            if not _parse_attempt(name):
                continue
            try:
                afd = open_dir(name, dir_fd=sfd, what="orphan scan")
            except ShardRefusal:
                continue
            try:
                os.stat("manifest.json", dir_fd=afd)
            except FileNotFoundError:
                out.append(name)
            finally:
                os.close(afd)
        return out

    def _collect(self, sfd, tasks, expect_roles, step_name, first=False):
        """Section 3.2: accept an attempt only against the task held in
        memory, with the exact role set, every role opened once, checked
        regular/size/sha through its descriptor, positioned at 0."""
        found = {}
        for name in sorted(os.listdir(f"/proc/self/fd/{sfd}")):
            p = _parse_attempt(name)
            if not p or p[2]:
                continue
            shard, attempt, _ = p
            if shard not in tasks:
                continue
            afd = open_dir(name, dir_fd=sfd, what=f"{step_name}: attempt")
            try:
                mfd = os.open("manifest.json", os.O_RDONLY | os.O_NOFOLLOW,
                              dir_fd=afd)
            except FileNotFoundError:
                os.close(afd)
                continue          # unfinished: an orphan, listed, never read
            except OSError as e:
                os.close(afd)
                raise ShardRefusal(f"{step_name}: attempt {name}: manifest "
                                   f"unreadable ({e}); refuse.")
            try:
                fstat_regular(mfd, f"{step_name}: {name}/manifest.json")
                m_raw = read_all(mfd)
                mf = json.loads(m_raw)
                m_sha = sha256_bytes(m_raw)      # the bytes ACCEPTED here, for every later binding
            except (OSError, ValueError) as e:
                os.close(afd)
                raise ShardRefusal(f"{step_name}: {name}/manifest.json is "
                                   f"unreadable ({e}); a published attempt "
                                   f"must carry a manifest. Refuse.")
            finally:
                os.close(mfd)
            if mf.get("task_sha") != tasks[shard][1]:
                os.close(afd)
                raise ShardRefusal(f"{step_name}: {name} was produced for "
                                   f"task {str(mf.get('task_sha'))[:16]}, "
                                   f"this run holds {tasks[shard][1][:16]}; "
                                   f"refuse.")
            # round 24 HIGH 2: the manifest is accepted only against the
            # issuance record of its attempt number (same shard, same task
            # sha) -- a published directory nobody issued is refused
            issued = read_marker(sfd, "issued", shard, attempt)
            if issued is None or issued.get("task_sha") != tasks[shard][1] \
                    or issued.get("shard") != shard or issued.get("attempt") != attempt:
                os.close(afd)
                raise ShardRefusal(f"{step_name}: {name} has no matching "
                                   f"issuance record (issued_shard{shard}.a"
                                   f"{attempt}.json); refuse.")
            mf["attempt"]["issued_by"] = {"job_id": issued.get("job_id"),
                                          "coordinator_host": issued.get("coordinator_host"),
                                          "target_node_index": issued.get("target_node_index"),
                                          "target_host": issued.get("target_host")}
            done = read_marker(sfd, "done", shard, attempt)
            if done is not None:
                mf["attempt"]["completion"] = done
            if mf.get("format_version") != FORMAT_VERSION:
                os.close(afd)
                raise ShardRefusal(f"{step_name}: {name} format version "
                                   f"{mf.get('format_version')}; refuse.")
            roles = mf["projection"]["roles"]
            # exact SET equality (the canonical JSON sorts the keys)
            if sorted(roles) != sorted(expect_roles):
                os.close(afd)
                raise ShardRefusal(f"{step_name}: {name} manifest roles "
                                   f"{sorted(roles)} != expected "
                                   f"{sorted(expect_roles)}; refuse.")
            if mf["attempt"].get("engine") != self.engine or \
                    mf["attempt"].get("loop") != self.loop:
                os.close(afd)
                raise ShardRefusal(f"{step_name}: {name} was produced under "
                                   f"engine {mf['attempt'].get('engine')} "
                                   f"L = {mf['attempt'].get('loop')}; refuse.")
            extra = sorted(set(os.listdir(f"/proc/self/fd/{afd}"))
                           - set(expect_roles) - {"manifest.json"})
            if extra:
                os.close(afd)
                raise ShardRefusal(f"{step_name}: {name} holds unexpected "
                                   f"files {extra}; refuse.")
            fds = {}
            try:
                for role in expect_roles:
                    fds[role] = open_verified(afd, role, roles[role]["sha256"],
                                              roles[role]["bytes"],
                                              f"{step_name}: {name}")
                    # finding 4 (round 19): PARSE every role -- entry count
                    # and exact EOF -- before the attempt counts as valid,
                    # including the triples the coordinator never merges
                    # itself; a malformed file is refused here, not by the
                    # next step's shard. l13_memory SP-1: a fixed-width role
                    # by its size, through the same verified descriptor
                    check_role_fd(fds[role], role_kind(role), roles[role]["count"],
                                  f"{step_name}: {name}/{role}", self.n, tasks[shard][0], shard)
            except BaseException:
                for fd in fds.values():
                    os.close(fd)
                os.close(afd)
                raise
            # the owner tasks' SEGMENTS live outside the attempt directory (stable paths,
            # T2_DESIGN A2) and are bound in the projection: verify them here as well, so a
            # resume that reuses this attempt does not trust a segment nobody re-hashed
            # (T2 gate round, review MEDIUM)
            own = mf["projection"].get("owner") or {}
            segs = ([own["segment"]] if own.get("segment") else []) + list((own.get("segments") or {}).values())
            for sg in segs:
                sdir, sname = os.path.split(str(self.dir / sg["path"]))
                try:
                    sdfd = open_dir(sdir, what=f"{step_name}: segment directory")
                except ShardRefusal:
                    for fd in fds.values():
                        os.close(fd)
                    os.close(afd)
                    raise
                try:
                    sfd_ = open_verified(sdfd, sname, sg["sha"], sg["bytes"], f"{step_name}: {name} segment")
                    os.close(sfd_)
                except BaseException:
                    for fd in fds.values():
                        os.close(fd)
                    os.close(afd)
                    raise
                finally:
                    os.close(sdfd)
            acc = Accepted(shard, attempt, name, afd, fds, mf, m_sha)
            if shard in found:
                # plan section 3.2 (v4, review round 18 finding 3): several
                # VALID candidates for one shard must have equal
                # projections; ONE is selected -- the lowest published
                # attempt -- and the rest are recorded as redundant and
                # never consumed
                other = found[shard]
                if other.manifest["projection"] != mf["projection"]:
                    raise ShardRefusal(
                        f"{step_name}: attempts {other.name} and {name} "
                        f"are both valid and their projections DIFFER; "
                        f"a nondeterministic shard. Refuse.")
                if attempt < other.attempt:
                    self._redundant.append(other.name)
                    other.close()
                    found[shard] = acc
                else:
                    self._redundant.append(name)
                    acc.close()
            else:
                found[shard] = acc
        return found

    # ------------------------------------------------------ merges --
    def consume(self, accepted, role_kind_, absorb_records=None):
        """Read every accepted role of `role_kind_` through its verified
        descriptor, re-hashing as it is consumed, -> {(shard, role):
        (consumed sha, bytes, count, decoded list)}."""
        out = {}
        for i, acc in sorted(accepted.items()):
            for role, fd in acc.fds.items():
                if role_kind(role) != role_kind_:
                    continue
                mm = mmap_ro(fd)
                raw = bytes(mm) if mm else b""
                if mm:
                    mm.close()
                meta = acc.manifest["projection"]["roles"][role]
                if role_kind_ == "checked":
                    # one byte per record: decoded in C, still exact (every
                    # byte 0/1, the count the manifest's)
                    if len(raw) != meta["count"] or raw.translate(None, b"\x00\x01"):
                        raise ShardRefusal(f"{acc.name}/{role}: malformed checked "
                                           f"role ({len(raw)} bytes for {meta['count']} "
                                           f"records, or a byte not 0/1); refuse.")
                    decoded = [(b == 1,) for b in raw]
                else:
                    decoded = list(iter_run(raw, role_kind_, meta["count"],
                                            f"{acc.name}/{role}"))
                got = (sha256_bytes(raw), len(raw), len(decoded))
                # review round 20 MEDIUM: compared HERE, before anything
                # decoded can reach `absorb`, not in finish_step
                if got != (meta["sha256"], meta["bytes"], meta["count"]):
                    raise ShardRefusal(f"{acc.name}/{role}: consumed "
                                       f"{got[0][:16]}/{got[1]}/{got[2]} != "
                                       f"accepted {meta['sha256'][:16]}/"
                                       f"{meta['bytes']}/{meta['count']}; the "
                                       f"file changed after acceptance. Refuse.")
                out[(i, role)] = got + (decoded,)
        return out

    def hash_only(self, accepted, role_kind_):
        """For step A's triples, which the coordinator does not parse (the
        B shards do): the consumed record is a second hash pass through
        the verified descriptor, so merge.json still states what THIS
        process read."""
        out = {}
        for i, acc in sorted(accepted.items()):
            for role, fd in acc.fds.items():
                if role_kind(role) != role_kind_:
                    continue
                sha, nb = sha256_fd(fd)
                meta = acc.manifest["projection"]["roles"][role]
                if (sha, nb) != (meta["sha256"], meta["bytes"]):
                    raise ShardRefusal(f"{acc.name}/{role}: re-hash "
                                       f"{sha[:16]}/{nb} != accepted "
                                       f"{meta['sha256'][:16]}/{meta['bytes']}; "
                                       f"the file changed after acceptance. "
                                       f"Refuse.")
                out[(i, role)] = (sha, nb, meta["count"], None)
        return out

    def inputs_for_open(self, accepted_a, shard, step="A", suffix="triples"):
        """Step B's payload for `shard`: the accepted step-A files
        `to<shard>.triples`, each bound by (sha, bytes, count). B-9: the
        AV step's `to<shard>.vrows` for BV / B0V (step="AV", suffix="vrows")."""
        step_a_dir = self.dir / self._round["name"] / step
        inputs = []
        for j, acc in sorted(accepted_a.items()):
            role = f"to{shard}.{suffix}"
            meta = acc.manifest["projection"]["roles"][role]
            inputs.append({"dir": str(step_a_dir / acc.name), "name": role,
                           "sha": meta["sha256"], "bytes": meta["bytes"],
                           "count": meta["count"], "from_shard": j})
        return {"inputs": inputs}

    def finish_step(self, consumed, counters, walls):
        """Write the step's durable merge.json (section 3.2) and close the
        accepted descriptors."""
        st = self._step
        io0 = self.io_marks.get(st["name"], {})
        io1 = proc_io()
        tl = self.launch_log.get(st["name"], {})
        rec = {"format_version": FORMAT_VERSION, "step": st["name"],
               "round": self._round["name"], "tasks": {str(i): sha for i, (_b, sha) in st["tasks"].items()},
               # plan v3 §2.4: the coordinator's own clock per shard
               # (launch -> completion seen), and its own I/O delta over
               # the step; nothing crosses a clock
               "launch": {str(i): {"attempt": t[-1].get("attempt"),
                                   "launch_to_done_s": round(t[-1]["done_mono"] - t[-1]["launch_mono"], 3)
                                   if "done_mono" in t[-1] else None,
                                   "rc": t[-1].get("rc"), "class": t[-1].get("class")}
                          for i, t in tl.items()},
               # round 21 HIGH 2 / HIGH 3: EVERY launch of the step, with the
               # task's own started/result markers, so a killed attempt is
               # judged (host, mask, interval) and a retry does not overwrite
               "attempts": self._attempts_record(st["fd"], tl),
               # round 21 MEDIUM (G3b): the step's coordinator intervals
               "intervals": st.get("intervals"),
               "coordinator_io_delta": {k: io1.get(k, 0) - io0.get(k, 0)
                                        for k in ("rchar", "wchar", "read_bytes", "write_bytes")},
               "launcher": self.launcher,
               "accepted": {}, "orphans": st["orphans"],
               "redundant": st["redundant"],
               "launches": st["launches"], "counters": counters,
               "walls": dict(walls, wait_s=st["wait_s"]),
               "state_publish": {"s": self._round["publish_s"],
                                 "bytes": self._round["publish_bytes"],
                                 "fresh": self._round["fresh"]},
               "merge_complete": True}
        for i, acc in sorted(st["accepted"].items()):
            roles = {}
            for role, meta in acc.manifest["projection"]["roles"].items():
                c = consumed.get((i, role))
                roles[role] = {"accepted": meta,
                               "consumed": ({"sha256": c[0], "bytes": c[1],
                                             "count": c[2]} if c else None)}
                if c is not None and (c[0], c[1], c[2]) != (
                        meta["sha256"], meta["bytes"], meta["count"]):
                    raise ShardRefusal(f"{st['name']}: {acc.name}/{role} "
                                       f"consumed != accepted; refuse.")
            # the launch record of THIS attempt in THIS coordinator, if
            # any: an attempt found published on a resume (launched by the
            # crashed allocation, consumed here) has none -- the checker
            # then reports its job and host instead of judging them
            # round 24 HIGH 2: from the DURABLE issuance record (the same
            # on a resume), not from this process's memory
            _iss = acc.manifest["attempt"].get("issued_by")
            lb = ({"job_id": _iss.get("job_id"),
                   "coordinator_host": _iss.get("coordinator_host"),
                   "target_host": _iss.get("target_host"),
                   "target_node_index": _iss.get("target_node_index")}
                  if _iss else None)
            rec["accepted"][str(i)] = {
                "attempt": acc.attempt, "dir": acc.name, "roles": roles,
                "launched_by": lb,
                "counters": acc.manifest["projection"]["counters"],
                "kpath_counts": acc.manifest["projection"]["kpath_counts"],
                "meta": acc.manifest["attempt"]}
            acc.close()
        # l13_memory MG-2: the guard's per-node peaks, output only (the resume agreement
        # below compares the tasks and the roles, never this field)
        mgs = mem_guard_summary([a["meta"] for a in rec["accepted"].values()])
        if mgs:
            rec["mem_guard"] = mgs
            h, v = max(mgs.items(), key=lambda kv: kv[1]["peak_used_bytes"])
            self.log(f"  memory guard: {st['name']}: largest node peak "
                     f"{v['peak_used_bytes'] / (1 << 30):.2f} GiB on {h} (limit "
                     f"{(v['effective_bytes'] or 0) / (1 << 30):.1f} GiB), {len(mgs)} node(s)")
        # Section 3.4 (resume): a step the dead coordinator had already
        # merged carries a merge.json. It is KEPT, never replaced, iff its
        # task shas and every accepted/consumed (sha, bytes, count) equal
        # what this run has just verified and consumed itself; anything
        # else is a different computation and is refused.
        try:
            ofd = os.open("merge.json", os.O_RDONLY | os.O_NOFOLLOW,
                          dir_fd=st["fd"])
        except FileNotFoundError:
            ofd = None
        if ofd is not None:
            try:
                fstat_regular(ofd, f"{st['name']}: existing merge.json")
                old = json.loads(read_all(ofd))
            finally:
                os.close(ofd)
            same = (old.get("merge_complete") is True
                    and old.get("tasks") == rec["tasks"]
                    and {i: {r: v["accepted"] for r, v in a["roles"].items()}
                         for i, a in old.get("accepted", {}).items()}
                    == {i: {r: v["accepted"] for r, v in a["roles"].items()}
                        for i, a in rec["accepted"].items()}
                    and {i: {r: v["consumed"] for r, v in a["roles"].items()}
                         for i, a in old.get("accepted", {}).items()}
                    == {i: {r: v["consumed"] for r, v in a["roles"].items()}
                        for i, a in rec["accepted"].items()})
            if not same:
                raise ShardRefusal(f"{st['name']}: an existing merge.json "
                                   f"describes a different merge (tasks or "
                                   f"consumed roles differ); refuse.")
            self.log(f"  shards: {st['name']} merge.json exists and agrees "
                     f"with what this run consumed; kept (resume)")
            rec = old
        else:
            publish_bytes(st["fd"], "merge.json",
                          json_dumps_canonical(rec).encode())
        os.close(st["fd"])
        self.merges.append(rec)
        self._step = None
        return rec

    def _attempts_record(self, sfd, tl):
        """EVERY attempt of the step, from the DURABLE markers (issuance,
        started, result, done) plus this process's launch timing where it
        has it -- so a resume in another allocation lists the attempts the
        crashed coordinator launched (round 24 HIGH 2)."""
        out = {}
        seen = {}
        for name in os.listdir(f"/proc/self/fd/{sfd}"):
            mk = _parse_marker(name)
            if mk and mk[0] == "issued":
                seen.setdefault(mk[1], set()).add(mk[2])
        for i in sorted(seen):
            lst = []
            mine = {r.get("attempt"): r for r in tl.get(i, [])}
            for a in sorted(seen[i]):
                iss = read_marker(sfd, "issued", i, a) or {}
                st = read_marker(sfd, "started", i, a)
                res = read_marker(sfd, "result", i, a)
                r = mine.get(a, {})
                has_manifest = False
                try:
                    os.stat(f"{_attempt_dirname(i, a)}/manifest.json", dir_fd=sfd)
                    has_manifest = True
                except OSError:
                    pass
                cls = r.get("class")
                if cls is None:
                    cls = ("done" if has_manifest else "launch_failed" if st is None
                           else "refused" if res and res.get("kind") == "refusal"
                           else "crashed" if res else "killed")
                lst.append({"attempt": a, "rc": r.get("rc"), "class": cls,
                            "launch_wall": r.get("launch_wall", iss.get("t_issued")),
                            "done_wall": r.get("done_wall"),
                            "launch_to_done_s": round(r["done_mono"] - r["launch_mono"], 3)
                            if "done_mono" in r else None,
                            "job_id": iss.get("job_id"),
                            "coordinator_host": iss.get("coordinator_host"),
                            "target_host": iss.get("target_host"),
                            "started": st, "result": res})
            out[str(i)] = lst
        return out

    def ledger(self):
        """Section 4.4: the merge records THIS coordinator produced or
        reused (`finish_step`), plus -- after a resume -- the ones the
        checkpoint restored (`restore_merges`). Nothing is read back by
        pathname at finalize (review round 19, finding 2: the on-disk
        merge.json files are the durable copies, not the artifact's
        source of truth)."""
        return list(self.merges)

    def restore_merges(self, recs):
        """The pre-crash steps' merge records, from the checkpoint --
        each VALIDATED against the shard directory's own durable
        merge.json (round 21 MEDIUM: a restored record was trusted for the
        artifact without being bound to the directory it describes): the
        step directory must exist, its merge.json must be readable, and
        must equal the checkpoint's record; anything else is refused
        before the record stream is acquired."""
        recs = list(recs)
        for k, rec in enumerate(recs):
            try:
                rname, step = rec["round"], rec["step"].split(".")[1]
            except (KeyError, IndexError, AttributeError, TypeError):
                raise ShardRefusal(f"--resume: checkpoint merge record {k} "
                                   f"is malformed; refuse.")
            rfd = open_dir(rname, dir_fd=self.dfd,
                           what=f"--resume: merge record {rec['step']}: round")
            try:
                sfd = open_dir(step, dir_fd=rfd,
                               what=f"--resume: merge record {rec['step']}: step")
            finally:
                os.close(rfd)
            try:
                mfd = os.open("merge.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=sfd)
            except FileNotFoundError:
                os.close(sfd)
                raise ShardRefusal(f"--resume: the checkpoint records a merge "
                                   f"of {rec['step']} but {rname}/{step}/"
                                   f"merge.json does not exist; refuse.")
            finally:
                pass
            try:
                fstat_regular(mfd, f"{rname}/{step}/merge.json")
                old = json.loads(read_all(mfd))
            except (OSError, ValueError) as e:
                raise ShardRefusal(f"--resume: {rname}/{step}/merge.json "
                                   f"unreadable ({e}); refuse.")
            finally:
                os.close(mfd)
                os.close(sfd)
            if old != rec:
                raise ShardRefusal(f"--resume: the checkpoint's merge record "
                                   f"of {rec['step']} differs from {rname}/"
                                   f"{step}/merge.json; refuse.")
        self.merges = recs

    def close(self):
        self.end_round()
        # the lock first, while `self.dfd` is still open: the release
        # compares the name against the inode it opened THROUGH THAT
        # DESCRIPTOR, and a closed one makes it leave the lock behind
        if self._lock_entry is not None:
            self._release([self._lock_entry])
            self._lock_entry = None
        try:
            os.close(self.dfd)
        except OSError:
            pass


_KIND_OF = {"pull": "pull", "A": "survey", "B": "open",
            # B-9: the owner-resident H-0 port (--presat), B9_BUILD.md
            "AV": "vsurvey", "BV": "vopen",
            "D0": "d0pull", "R0K": "r0keys", "B0V": "r0open"}


class Accepted:
    """An accepted attempt. `manifest_sha` is the sha256 of the manifest BYTES
    this collect read through its descriptor -- the value every later binding
    of this attempt must use (review round 4, HIGH 1, the class N-1 fixed one
    level up): `manifest` itself is annotated after the read (`issued_by`,
    `completion`), and reopening the file by pathname to hash it leaves a
    window in which the directory can be replaced between acceptance and
    binding, so the record would bind a slice the collect never accepted."""

    __slots__ = ("shard", "attempt", "name", "afd", "fds", "manifest", "manifest_sha")

    def __init__(self, shard, attempt, name, afd, fds, manifest, manifest_sha=None):
        self.shard, self.attempt, self.name = shard, attempt, name
        self.afd, self.fds, self.manifest = afd, fds, manifest
        self.manifest_sha = manifest_sha

    def close(self):
        for fd in self.fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds = {}
        try:
            os.close(self.afd)
        except OSError:
            pass


def _task_identity(task_path):
    """(step directory, shard) from the task's path name -- the ONLY thing
    the started marker needs before the task file itself is verified."""
    import re
    m = re.fullmatch(r"task_shard(\d+)\.json", os.path.basename(task_path))
    return os.path.dirname(task_path) or ".", (int(m.group(1)) if m else None)


def main(argv):
    if len(argv) >= 2 and argv[0] == "run":
        attempt = 0
        for a in argv[2:]:
            if a.startswith("--attempt="):
                attempt = int(a.split("=", 1)[1])
            else:
                raise SystemExit(f"sharded.py run: unknown argument {a!r}")
        step_dir, shard = _task_identity(argv[1])
        step_fd = None
        t0 = time.time()
        if shard is not None:
            try:
                step_fd = os.open(step_dir, os.O_RDONLY | os.O_DIRECTORY)
                write_marker(step_fd, "started", shard, attempt, {
                    "t_start": round(t0, 3), "host": os.uname().nodename,
                    "pid": os.getpid(), "cpus_allowed": cpus_allowed(),
                    "slurm_job": os.environ.get("SLURM_JOB_ID"),
                    "slurm_step": os.environ.get("SLURM_STEP_ID")})
            except ShardRefusal as e:
                print(f"REFUSED: {e}", file=sys.stderr, flush=True)
                return 3
            except OSError:
                step_fd = None          # no marker: the launcher sees a launch failure

        def result(rc, kind, reason):
            if step_fd is not None:
                try:
                    write_marker(step_fd, "result", shard, attempt, {
                        "rc": rc, "kind": kind, "reason": reason[:2000],
                        "t_done": round(time.time(), 3),
                        "host": os.uname().nodename})
                except (ShardRefusal, OSError):
                    pass
            return rc
        # review D.4 round 24 HIGH 2: the attempt must have been ISSUED by
        # the coordinator -- a durable record written before the launch,
        # naming this shard, attempt and the task's sha -- or it is
        # nobody's attempt and refuses before doing any work (after its
        # started marker, so the launcher classifies it as a refusal)
        if step_fd is not None:
            try:
                issued = read_marker(step_fd, "issued", shard, attempt)
                if issued is None:
                    raise ShardRefusal(f"shard {shard} attempt {attempt}: no "
                                       f"issuance record in {step_dir}; "
                                       f"an attempt no coordinator issued. Refuse.")
                try:
                    with open(argv[1], "rb") as _tf:
                        _tsha = sha256_bytes(_tf.read())
                except OSError as e:
                    raise ShardRefusal(f"shard: cannot read task {argv[1]} ({e})")
                if issued.get("task_sha") != _tsha:
                    raise ShardRefusal(f"shard {shard} attempt {attempt}: the "
                                       f"issuance record names task "
                                       f"{str(issued.get('task_sha'))[:16]}, "
                                       f"this task hashes to {_tsha[:16]}. Refuse.")
                # l13_memory MG-3: an armed issuance starts the memory guard on this task,
                # for every task kind, before any work; not ready = a refusal
                mg = issued.get("mem_guard")
                if mg is not None:
                    if not (isinstance(mg, dict) and isinstance(mg.get("limit_bytes"), int)
                            and isinstance(mg.get("period_s"), (int, float))):
                        raise ShardRefusal(f"MEMORY GUARD: armed but malformed ({mg!r}); refuse.")
                    _MEM_GUARD[0] = MemGuard(mg["limit_bytes"], mg["period_s"], step_dir, shard,
                                             attempt, trip_after_s=mg.get("trip_after_s"))
            except ShardRefusal as e:
                print(f"REFUSED: {e}", file=sys.stderr, flush=True)
                return result(3, "refusal", str(e))
        try:
            rc = run_task(argv[1], attempt)
            if _REC_N_MAX[0]:
                print(f"  records: the largest n this task encoded = {_REC_N_MAX[0]} (l13_memory M-6a.1)",
                      file=sys.stderr, flush=True)
                print(f"  records: the largest automorphism count = {_REC_AUT_MAX[0]}, the largest rhs = "
                      f"{_REC_RHS_MAX[0]} bytes (l13_memory R2-fix F2)", file=sys.stderr, flush=True)
        except ShardRefusal as e:
            print(f"REFUSED: {e}", file=sys.stderr, flush=True)
            return result(3, "refusal", str(e))
        except SystemExit:
            raise
        except BaseException as e:            # noqa: BLE001 -- recorded, then re-raised
            result(1, "error", repr(e))
            raise
        return rc
    raise SystemExit("usage: sharded.py run <task.json> [--attempt=A]")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
