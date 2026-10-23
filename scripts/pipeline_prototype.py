"""The intertwined pipeline P(L) — prototype implementing
scientific_log/loop13_programme/PIPELINE.md (v1) verbatim.

Input: the solved loop-(L-1) dataset only. Graphs and equations are
produced by ONE primitive (OPEN a fibre: discovers members + emits the
equation); every discovered graph is classified at birth by the LOCAL
oracle (square-scan against loop-(L-1)). Phase D discovers (round-0
nonzero-image pulls + dry-round closure sweeps over nonzero-valued
graphs); Phase S determines (budget-K fibres per undetermined seed +
exact propagation). Certification against shipped loop-L data comes
last and never feeds back.

Phase D0 (rung-parent pre-generation) was REMOVED on 2026-09-02 (W-1,
sweep_closure/POST_CAMPAIGN_PLAN.md §3; design DEPLOYMENT.md §1c): D-1
proved D0 ⊂ R0 — every rung-parent of a nonzero loop-(L-1) graph is a
member of a round-0 fibre of that same graph (pinching a one-loop
square's DT IS the square move), the ORACLE assigns it the identical
INHERIT(c(j)) at discovery, and deleting the phase changes the fibre
count by exactly zero. Gate: four shas + det-entry state shas identical
at L = 8/9/10 with and without D0 (first via the old --no-d0 flag, then
with the code gone). What D0 bought — its graphs pre-seeded in `known`
so round 0 never materialized/ORACLEd them — cost 2.0 core-h against
>= 2.4 saved at L = 12 (D-1), i.e. nothing a decision turns on.

Usage: python scripts/pipeline_prototype.py <L>
           [--sweeps=D] [--budget=K] [--procs=P] [--exhaust]
"""

import gc
import hashlib
import json
import os
import sys
import itertools
import time
from contextlib import contextmanager
from fractions import Fraction
from itertools import islice
from math import gcd as _gcd
import multiprocessing as _mp
# barrier_floor F-2S (review round 7 on F2S_DESIGN.md, finding 6): the pool's
# workers receive `_G` -- the known snapshot, `idx_prev`, the packed input --
# ONLY because `fork` gives them the parent's address space. Under `spawn` or
# `forkserver` they would start with an empty module and the run would be
# wrong rather than slow. That was the resolved default on this platform and
# was nowhere stated; state it, so an interpreter that changes the DEFAULT
# (CPython 3.14 does, on Linux, to forkserver) still forks here -- and a
# platform with no fork at all fails loudly at import (review round 8,
# finding 9: the first wording said a changed default would fail, which it
# does not; it is simply overridden).
Pool = _mp.get_context("fork").Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from constructive_pipeline import pull_template  # noqa: E402
from flat_digest_set import FlatDigestSet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# review round 12 (post_s_closure step 1, finding 1): the two places a run
# WRITES outside its checkpoint are overridable, so that a test can put
# them under a namespace it exclusively owns (pytest's `tmp_path`) and
# never has to remove a name in the shared `data/` or the tracked
# artifact directory afterwards -- a cleanup that acts on a name a child
# reported is the same class one level out. Both default to where they
# have always been; the startup log prints them. Neither enters any sha.
OUT = Path(os.environ.get("BOOTSTRAP_RULES_OUT_DIR")
           or ROOT / "scientific_log" / "loop13_programme")
# `RECORDS_ROOT` is the root AS GIVEN (the environment variable, or
# `data/`). It is never used as an identity: the identity of the root is
# derived FROM THE HELD DESCRIPTOR by `_root_dfd()` -- the run opens the
# given name once, reads back the canonical pathname of the OBJECT it
# opened (`/proc/self/fd/<fd>`), and that descriptor-derived string is
# what it creates under, compares on resume, writes into every
# checkpoint and prints in its provenance.
#
# The history is three rounds of one lesson. v13 (round 13) re-resolved
# the root at every save; round 14 resolved it ONCE at import, and round
# 15 found that the descriptor was opened LATER by that name, following
# whatever the name meant by then: the string authorised A while the
# descriptor -- and every `dir_fd` operation after it -- bound B. So the
# order is now open first, name second. Within the process every
# root-level operation on a run directory goes through the descriptor.
# Across processes the identity is the canonical pathname the descriptor
# reported and nothing more: a bind mount or a remount that gives one
# object two names, or two objects one name, is outside what a pathname
# can say, and is recorded as such in PLAN.md's routed list (item 8).
RECORDS_ROOT = Path(os.environ.get("BOOTSTRAP_RULES_RECORDS_ROOT")
                    or ROOT / "data")
_ROOT_DFD = [None, None, None]    # (the given root string, fd, canonical)


def _root_dfd():
    """Open the records root ONCE per process (per given root, so a test
    that repoints `RECORDS_ROOT` gets a fresh one), hold it, and return
    `(fd, canonical)` where `canonical` is the pathname of the object the
    descriptor holds, read back through `/proc/self/fd` -- not the name
    that was resolved to reach it (review round 15, finding 1).

    READ-ONLY (review round 16, finding 1 -- the seventeenth instance):
    this used to `mkdir(exist_ok=True)` the root first, which created a
    directory at the given name from the provenance path before `main()`
    had validated anything, for `--no-record-stream` runs that never use
    one, and for a resume whose checkpoint turns out to be missing or
    foreign. Creating is an ACT, and nothing here authorises it: a fresh
    record-stream run provisions its root explicitly, a resume never
    does, and a missing root is refused legibly.

    Round 16, finding 2: the canonical name is computed BEFORE the cache
    is published, and the descriptor is closed if the read-back fails,
    so a caught exception cannot leave `(fd, None)` behind."""
    given = str(RECORDS_ROOT)
    if _ROOT_DFD[0] != given:
        if _ROOT_DFD[1] is not None:
            os.close(_ROOT_DFD[1])
            _ROOT_DFD[0] = _ROOT_DFD[1] = _ROOT_DFD[2] = None
        try:
            fd = os.open(given, os.O_RDONLY | os.O_DIRECTORY)
        except FileNotFoundError:
            raise SystemExit(
                f"record-stream root {given} does not exist. A fresh run "
                f"with a record stream creates it; a resume never does, "
                f"and nothing else needs it -- refuse rather than create "
                f"a directory nothing asked for (review round 16).")
        try:
            canonical = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            os.close(fd)
            raise
        _ROOT_DFD[0], _ROOT_DFD[1], _ROOT_DFD[2] = given, fd, canonical
    return _ROOT_DFD[1], _ROOT_DFD[2]

_G = {}

DIG = 16                      # cert_digest length (bytes)

# Checkpoint format version. ONE definition: the header check runs early in
# `main` and the writer late, and they used to carry separate literals --
# the v8 -> v9 bump desynchronised them and a checkpoint written by this
# binary was refused by it (review round 3 follow-up).
#   v8  the opened/zero key SETS rather than the raw hash tables (M-3)
#   v9  `post_s_sweep` joins the result-shaping config tuple
#   v10 Phase P gets a recovery point of its own (`post_s` phase tag,
#       `post_s_done`, `post_s_log`) and the checkpoint/record-stream
#       INTEGRITY holes review round 7 recorded are closed: the body
#       carries a blake2b trailer and the checkpoint pins a rolling
#       digest of the record-stream prefix it covers
#       (`post_s_closure/` M-P4a)
#   v11 the Phase-P FRONTIER joins the state (a graph is enqueued when it
#       first becomes nonzero after the Phase-D exit) and `post_s_global`
#       the config tuple; a v10 resume would silently start Phase P with
#       an empty frontier and skip the stage's work (M-P4b)
#   v12 the record stream lives in a per-run DIRECTORY the run creates
#       exclusively (`stream_dir` joins the header), so the name it
#       unlinks at teardown is one nothing else has a claim to -- review
#       round 5: renaming inside a SHARED namespace moved the race
#       instead of closing it
#   v13 the EFFECTIVE records root (`records_root`, absolute) joins the
#       header, and a resume under a different root is refused: with the
#       root an environment variable (round 12), `stream_dir` alone named
#       a basename that means something different under every root --
#       review round 13, the fourteenth instance
#   v14 a SECTION MANIFEST closes the body: the writer records the exact
#       sequence of body sections it emitted, the reader requires it, the
#       zero-key table's metadata is required like the opened-key table's,
#       and the structural checks are refusals rather than asserts --
#       review round 21, the twenty-second instance (a re-trailered
#       checkpoint with its zero-key sections removed restored an empty
#       table and reached the truncation)
#   v18 (2026-09-26, scientific_log/barren_fibres/ B-8a): `presat` joins
#       the result-shaping config tuple -- a pre-satisfaction run opens a
#       different fibre set, so a resume across the switch is refused at the
#       header. Nothing else is checkpointed: the accumulator and the
#       undecided set are rebuilt from the surveys a resume rebuilds anyway
#       (B8_DESIGN.md §2.2)
#   v19 (2026-09-27, scientific_log/barren_fibres/ B-8b-1): `presat_d0`
#       joins the config tuple -- Phase D0 and the round-0 pre-satisfaction
#       test open a different fibre set, so a resume across the switch is
#       refused at the header. Nothing else is checkpointed: the D0 set is
#       `disc == "d0"`, and the accumulator, the round-0 fold and the
#       pass-2 list are rebuilt from it on resume (B8b_DESIGN.md §1.5)
_CKPT_VERSION = 20                # 20: l13_memory M-5, every stored spec in the compact codec

# v10 body INTEGRITY. The trailer sits AFTER the pickle stream, so a
# reader that ignores it still parses the file; `pickle.load` stops at the
# end of each object and never sees these bytes.
#
# What this is and is not (review round 1, finding 5): the digest is
# UNKEYED and stored beside the data, so it detects corruption, truncation
# and accidental rewriting -- not an adversary, who can recompute it.
# Authentication would need a key this run does not have. The same is true
# of the record-stream digest, which additionally covers only the prefix
# `[0, stream_off)` the checkpoint points at, by design: the bytes a crash
# left after that offset are about to be truncated away.
_CKPT_MAGIC = b"CKPT-BLAKE2B-16\n"          # 16 bytes
_CKPT_TRAILER_LEN = len(_CKPT_MAGIC) + 16

# ----------------------------------------------------------------------
# The run locks (review round 5 finding 3 — PRE-EXISTING; closed by
# `post_s_closure/PLAN.md` §After the programme, step 1; corrected by
# round 7 finding 1).
#
# Two resumes of ONE checkpoint both validate, both truncate the record
# stream back to the same offset, both append to it, and both write the
# same `<ckpt>.tmp`. Nothing prevented it: there is no `flock`/`lockf`
# anywhere in this file, and DUST is a shared filesystem where advisory
# locks are not something to rely on. The primitive used instead is the
# one checkpoint v12 already uses for the stream directory — a name
# created `O_EXCL`, which is atomic on every filesystem this runs on.
#
# THERE ARE TWO LOCKS, because there are two shared objects, and round 7
# found that locking only the first is the SEVENTH instance of this
# branch's one defect class — authorisation bound to the wrong object:
#
#   * `<ckpt>.lock` guards a checkpoint PATHNAME (what `--checkpoint`
#     writes, what `--resume` reads);
#   * `<stream_dir>/records.lock` guards the record STREAM, which is
#     named INSIDE the checkpoint. A copy, a hard link or a symlink of a
#     checkpoint has a different `<ckpt>.lock` and the SAME `stream_dir`,
#     so two runs could take disjoint pathname locks and then truncate
#     and append one stream. That needs no stale lock and no filesystem
#     anomaly — just `cp ck.pkl ck2.pkl`, which is what a careful
#     operator does before a risky resume. The stream lock lives in the
#     run-private directory v12 already creates, so every alias of the
#     checkpoint reaches the same lock.
#
# They REFUSE; they never steal. A lock left behind by a killed job is
# removed by the operator, with the command printed in the refusal. That
# is deliberate, and it is round 5's lesson: an automatic
# is-it-dead-then-remove is a check-then-act race in a shared directory,
# and the cure for that is not a better sequence of syscalls (round 7
# agrees: "there is no missing pure-POSIX syscall sequence for safe stale
# lock theft"). What the code can do safely is say exactly what it found
# and let a human decide.
#
# THE COST, stated because an operator pays it: a crashed run can leave
# BOTH locks, and the refusals name them one at a time, so recovery can
# be two `rm`s rather than one. Merging them would mean choosing a lock
# name from the checkpoint body BEFORE the body has been integrity
# checked — acting on unauthenticated input, which is the class itself.
_RUN_LOCKS = []                 # [(Path, fd)] held for this process
_RUN_LOCK_PID = [None]          # the pid that took them (see below)


def _run_lock_body():
    from datetime import datetime
    return json.dumps({
        "host": os.uname().nodename,
        "pid": os.getpid(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "taken": datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": sys.argv[1:],
    }, indent=1) + "\n"


def _run_lock_refusal(lock, raw, kind):
    """The message the second run gets: who holds it, and what can — and
    cannot — be concluded from HERE about whether that run is alive.

    Everything an operator is invited to type is `shlex.quote`d (round 7,
    finding 4): a path with a space in it made the "exact `rm`" a command
    that removes two different wrong things."""
    import shlex
    try:
        h = json.loads(raw)
    except ValueError:
        h = {}
    host, pid = h.get("host", "?"), h.get("pid")
    job, taken = h.get("slurm_job_id"), h.get("taken", "?")
    me = os.uname().nodename
    out = [f"{kind}: {lock} is LOCKED by another run.",
           f"  holder: host {host}, pid {pid}"
           + (f", SLURM job {job}" if job else "")
           + f", taken {taken}",
           f"  argv:   "
           + (shlex.join(h["argv"]) if h.get("argv") else "(unrecorded)")]
    if host == me and isinstance(pid, int):
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        except PermissionError:
            alive = True                # exists; owned by someone else
        except OSError:
            alive = True                # cannot tell: assume the worst
        if alive:
            out.append(f"  pid {pid} IS ALIVE on this host ({me}) — that "
                       f"run is still going. Do NOT remove the lock.")
        else:
            out.append(f"  no process {pid} on this host ({me}), so the "
                       f"holder looks dead.")
    else:
        out.append(f"  the lock was taken on {host} and this is {me}, so "
                   f"nothing here can tell you whether it still runs.")
    # round 7, finding 4: the docs promise this whenever the lock carries
    # a job id, and the same-host branch used to swallow it.
    if job:
        out.append(f"  check the job with:  squeue -j {shlex.quote(str(job))}")
    out += ["  Nothing is stolen automatically: removing a name another "
            "process may still hold is a check-then-act race in a shared "
            "directory (review round 5).",
            f"  If you are certain the holder is gone:  "
            f"rm {shlex.quote(str(lock))}",
            "  (A crashed run can leave a checkpoint lock AND a record "
            "stream lock; each refusal names one.)"]
    return "\n".join(out)


def _take_lock(lock, kind, dir_fd=None, name=None):
    """`O_EXCL` one lock file, or refuse legibly. Returns the entry.

    Round 7 (finding 3): the entry is registered the instant `os.open`
    returns, and every later step is rolled back on failure — otherwise
    an `os.write`/`os.fsync`/`print` that raises leaves a lock the
    process does not know it holds and never releases.

    Round 8 (finding 3): when `dir_fd` is given, the lock is created and
    later removed RELATIVE TO THAT DIRECTORY OBJECT, never by resolving
    the pathname again. `lock` is then only the string the messages use.
    """
    lock = Path(lock)
    try:
        if dir_fd is None:
            fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        else:
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                         0o644, dir_fd=dir_fd)
    except FileExistsError:
        try:
            if dir_fd is None:
                raw = lock.read_text()
            else:
                _rfd = os.open(name, os.O_RDONLY, dir_fd=dir_fd)
                try:
                    raw = os.read(_rfd, 8192).decode(errors="replace")
                finally:
                    os.close(_rfd)
        except OSError:
            raw = ""
        raise SystemExit(_run_lock_refusal(lock, raw, kind))
    entry = (lock, fd, dir_fd, name)
    _RUN_LOCK_PID[0] = os.getpid()
    _RUN_LOCKS.append(entry)            # owned from here on, come what may
    try:
        os.write(fd, _run_lock_body().encode())
        os.fsync(fd)
        print(f"  {kind} lock taken: {lock} (pid {os.getpid()})",
              flush=True)
    except BaseException:
        _release_run_locks([entry])
        raise
    return entry


def _acquire_run_locks(paths):
    """Lock each distinct checkpoint PATHNAME in `paths`.

    Sorted, so two runs racing on the same pair of paths refuse each
    other in the same order rather than crossing; and everything already
    taken is released before the refusal, so a partial acquisition never
    survives the exit.
    """
    held = {str(e[0]) for e in _RUN_LOCKS}
    taken = []
    for p in sorted({str(x) for x in paths if x}):
        lock = Path(p + ".lock")
        if str(lock) in held:
            continue            # this process already holds it: not a
        try:                    # second run, so not a conflict
            taken.append(_take_lock(lock, "--checkpoint/--resume"))
        except BaseException:
            _release_run_locks(taken)   # only what THIS call acquired
            raise
    return taken


_STREAM_LOCK_NAME = "records.lock"
_STREAM_FILE_NAME = "records.bin"
# Round 11 (finding 2): a process-local sequence joins the run-directory
# name, so two `main()` calls in one process never even OFFER the same
# candidate; the exclusive `mkdir` below is what actually guarantees it.
_STREAM_DIR_SEQ = itertools.count()


def _open_stream_dir(path, dir_fd=None):
    """Open the record stream's directory ONCE, and hold it.

    Round 8, finding 3: `_acquire_stream_lock(...)` and
    `open(stream_path, "r+b")` each resolved the pathname on their own,
    so a `stream_dir` that is a retargetable SYMLINK could be locked in
    directory A and written in directory B — the same lock-one-object,
    consume-another defect rounds 2, 3 and 7 found elsewhere. Everything
    inside the directory is now done relative to this descriptor.

    `O_NOFOLLOW` refuses a symlinked final component outright: a run
    creates this directory itself with `mkdir`, so a symlink there is
    never legitimate, and refusing is cheaper than reasoning about it.
    """
    try:
        if dir_fd is None:
            return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        # round 14: relative to the HELD root, so the root cannot be
        # re-resolved between the resume's check and this open
        return os.open(Path(path).name,
                       os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                       dir_fd=dir_fd)
    except OSError as e:
        raise SystemExit(
            f"record stream: cannot hold {path} as a directory ({e}). A "
            f"run creates its own stream directory with `mkdir`, so a "
            f"symlink or a missing directory there is not something to "
            f"resolve — refuse.")


def _check_stream_names(stream_dir, stream_name, where):
    """The v12 fields name things INSIDE `data/`, so they must be plain
    basenames (round 8, finding 3). A checkpoint is a pickle and is
    already outside the security boundary, but a field that has to be a
    basename should be checked to be one before it reaches a path."""
    for label, v, want in (("stream_dir", stream_dir, None),
                           ("stream_name", stream_name,
                            _STREAM_FILE_NAME)):
        if (not isinstance(v, str) or not v or "/" in v
                or v in (".", "..")):
            raise SystemExit(
                f"{where}: `{label}` is {v!r}, which is not a plain "
                f"basename; refuse rather than build a path from it.")
        if want is not None and v != want:
            raise SystemExit(
                f"{where}: `{label}` is {v!r}, not {want!r}; this "
                f"binary writes only {want!r}. Refuse.")


def _acquire_stream_lock(dir_fd, dir_path):
    """Lock the record STREAM, in the run-private directory that names it.

    Round 7, finding 1. This is the lock that actually excludes two
    resumes, because it is reached identically from every copy, hard link
    and symlink of the checkpoint — `<ckpt>.lock` is not. Round 8
    (finding 3) binds it to the open directory rather than to the name.
    """
    return _take_lock(Path(dir_path) / _STREAM_LOCK_NAME, "record stream",
                      dir_fd=dir_fd, name=_STREAM_LOCK_NAME)


def _release_run_locks(which=None):
    """Remove the locks THIS process holds, and only where the name still
    means the inode it opened. Nothing in this file ever steals a lock, so
    the name can only have changed by hand — in which case destroy
    nothing and say so (round 4's lesson, applied where it is cheap).

    A FORKED POOL WORKER must never reach this. `multiprocessing` exits
    its children through `os._exit`, which skips `atexit`, so today they
    do not — but the failure if that ever changed is a child silently
    unlinking the parent's lock in the middle of a run, so the pid is
    checked rather than assumed."""
    if _RUN_LOCK_PID[0] is not None and os.getpid() != _RUN_LOCK_PID[0]:
        return
    todo = list(_RUN_LOCKS) if which is None else list(which)
    for entry in todo:
        try:
            _RUN_LOCKS.remove(entry)
        except ValueError:
            continue
        lock, fd, dir_fd, name = entry
        try:
            mine = os.fstat(fd)
            if dir_fd is None:
                named = os.stat(lock)
            else:
                named = os.stat(name, dir_fd=dir_fd)
            if (named.st_dev, named.st_ino) == (mine.st_dev, mine.st_ino):
                if dir_fd is None:
                    lock.unlink()
                else:
                    os.unlink(name, dir_fd=dir_fd)
            else:
                print(f"  run lock {lock} names a different inode at exit "
                      f"— left alone", flush=True)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass


@contextmanager
def durable_write(path):
    """Yield a handle whose CONTENT survives a node crash once the block
    exits: per-process temporary, `fsync`, atomic `os.replace`, `fsync`
    of the DIRECTORY (without which the rename itself can vanish).

    Round 7, finding 2: `write_text()` returning means a process death
    can no longer undo the file, which is what the `_drop_stream()` move
    was for — but it says nothing about a node or filesystem crash, and
    the recovery material is destroyed immediately afterwards. The
    checkpoint has had exactly this treatment for months (`_save_ckpt`);
    the run's own products had none of it.

    Round 8, finding 4: `--emit` is the pipeline's PRODUCT and the input
    of the required W-8 census, and it was still a plain `open(..., "w")`
    — so it takes the same route, which is why this is a streaming
    context manager rather than a write-a-string helper.
    """
    path = Path(path)
    tmp = path.with_name(
        f"{path.name}.tmp-{os.uname().nodename}-{os.getpid()}")
    try:
        with open(tmp, "w") as fh:
            yield fh
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _write_json_durably(path, text):
    with durable_write(path) as fh:
        fh.write(text)


class _HashingWriter:
    """Write-through wrapper that digests every byte on its way to disk.


    review round 7 (finding 7, pre-existing): the checkpoint body was not
    integrity-checked -- flat-table counts and capacities got structural
    checks, but a parseable mutation of `graphs`/`status`/`val`/`blocked`/
    `watch` was accepted. Hashing while writing costs one pass that was
    happening anyway; materialising the pickle as a `bytes` object to hash
    it would not survive a 28 GB L = 12 checkpoint.
    """

    __slots__ = ("_fh", "h")

    def __init__(self, fh, h):
        self._fh, self.h = fh, h

    def write(self, b):
        self.h.update(b)
        return self._fh.write(b)

    def flush(self):
        return self._fh.flush()

    def fileno(self):
        return self._fh.fileno()


def _hash_prefix(fh, nbytes, h=None, chunk=1 << 22):
    """blake2b-16 of the first `nbytes` bytes of the OPEN FILE `fh`.

    It takes a descriptor, not a pathname, and that is the whole point:
    review round 2 (finding 1) caught this code opening the checkpoint
    once to hash it and again to read it, which is the missing_four
    rounds 6-8 lesson one level further out -- an atomic replace between
    the two makes the run consume a file it never checked. Every caller
    holds ONE descriptor from verification through use; nothing here
    resolves a name.

    Leaves the file positioned at `nbytes`. Returns the hasher, so a
    resumed record-stream writer can carry the chain on from the verified
    prefix instead of starting a new one.
    """
    if not (hasattr(fh, "read") and hasattr(fh, "seek")):
        raise TypeError(
            "_hash_prefix takes an OPEN FILE, not a pathname: the digest "
            "has to be bound to the object the caller goes on to use "
            "(review round 2, finding 1)")
    h = h if h is not None else hashlib.blake2b(digest_size=16)
    fh.seek(0)
    left = nbytes
    while left > 0:
        b = fh.read(min(chunk, left))
        if not b:
            raise SystemExit(
                f"integrity: {getattr(fh, 'name', fh)} is shorter than "
                f"the {nbytes} bytes the checkpoint covers "
                f"({nbytes - left} read) -- truncated file, refuse.")
        h.update(b)
        left -= len(b)
    return h

# A/B diagnostic switch: PIPELINE_NO_K1=1 forces the class-walk kernel
# everywhere (workers inherit via fork), isolating K1-dispatch effects
_K1_OFF = os.environ.get("PIPELINE_NO_K1") == "1"
# P-4c: cross-check every incremental state sha against the reference
_VERIFY_SHA16 = os.environ.get("BOOTSTRAP_RULES_VERIFY_SHA16") == "1"
# P-6: the same role for the status scans. The four gated shas are NOT
# sufficient evidence for those changes (review, 2026-08-11): a driver
# list that gained or lost a digest whose orbits contribute no fresh
# fibre key is invisible in `system_sha` and in the printed sweep
# counts, because `open_keys` drops keys already in `fibres`. So the
# equivalences are asserted directly instead of argued: the string
# predicate against `value_of`, and each carried scan against a fresh
# one. O(one extra full scan per sweep), hence opt-in.
_VERIFY_NZ = os.environ.get("BOOTSTRAP_RULES_VERIFY_NZ") == "1"
# W-3 (walk_kernel programme): PIPELINE_NO_CHORD=1 disables the
# chord-removal embedding kernel on sideways (non-planar) member-side
# images, forcing the class-walk there too — isolates the W-3 dispatch
# effect the same way PIPELINE_NO_K1 isolates K1's.
_CHORD_OFF = os.environ.get("PIPELINE_NO_CHORD") == "1"
# M12-A (scientific_log/loop12_campaign): is `P(L)` BULK-SYNCHRONOUS?
# The 13-loop run needs ~11.7 G fibres and 10-13 TiB of parent state
# (M12-0), i.e. 15-19x one node, so it must shard across nodes -- and
# what decides whether that is "shard by key with a few barriers" or
# P-8's "distributed rewrite" is exactly this: can propagation be
# deferred to phase boundaries without changing the result?
#
# Sweeps and determination ALREADY drain once per round, at the
# boundary. The only interleaving in the pipeline is round 0's
# per-batch `solve(); spill_solved()` (12 batches), whose comment
# asserts "fixpoint is confluent, so early solve() changes nothing at
# the phase boundary" -- an argument, never a gate. This flag defers
# those drains to the end of round 0 and lets the four shas decide.
#
# Costs memory when on (round 0's records stay resident instead of
# spilling per batch), which is why it is opt-in and is a TEST mode,
# not a proposed default.
_DEFER_SOLVE = os.environ.get("BOOTSTRAP_RULES_DEFER_SOLVE") == "1"
# PROBE (2026-09-09, owner question): run the exact Gaussian solve of the
# parked residual at EVERY round boundary -- round 0 and each sweep --
# instead of only as the determination phase's last resort, and re-drain
# the watchers of whatever it values. Substitution reaches a fixpoint
# that can leave a value determinable only by combining several
# multi-unknown equations; this asks how often that happens and whether
# valuing it before the next sweep's driver list changes discovery. The
# four shas decide. Opt-in, print-only otherwise.
_ELIMINATE_EACH_ROUND = os.environ.get(
    "BOOTSTRAP_RULES_ELIMINATE_EACH_ROUND", "0") == "1"
# M12-1 (scientific_log/loop12_campaign): per-structure memory
# accounting at every phase boundary -- see `memprof` in main(). The
# distributed design needs the peak decomposed by structure AND by what
# each structure scales with, which one whole-run high-water mark
# cannot give. Additive, print-only, in no sha.
_MEMPROF = os.environ.get("BOOTSTRAP_RULES_MEMPROF") == "1"
# M12-P step 2: read the loop-(L-1) dataset from the flat mmapped file
# built by scripts/packed_input.py instead of materializing it as
# Python objects. Two things it buys, and the second is the one that
# only shows at scale:
#   * SIZE. `load_loop(keep_rotation=True)` is 10,453 B per f-graph
#     against 231 packed -- 45x, measured at loop-10.
#   * FORK. mmapped read-only pages carry no Python refcount, so they
#     stay shared across the pool's forks. The materialized form does
#     not: reading an f-graph writes to its header and un-shares its
#     page, which is what killed M12-4a's census at 391 GiB and is
#     unmeasured for `P(12)` itself.
# The packed file also carries the cert digests in graph order, so
# `idx_prev` is a lookup table rather than a computed pass -- no
# graph_key sweep at startup at all.
_PACKED_INPUT = os.environ.get("BOOTSTRAP_RULES_PACKED_INPUT") == "1"
# M12-P step 3: hold `_G["known"]` -- the digests of every graph
# discovered so far, which every worker probes once per member -- in one
# flat table instead of a `frozenset`, so the fork keeps sharing it.
#
# THE TERM THIS ADDRESSES was invisible to every earlier milestone,
# because `maxrss_gb` is RUSAGE_SELF and `memprof` samples at phase
# boundaries where the pool no longer exists. Measured from two
# instruments at L = 11: SLURM's job-level MaxRSS minus the parent, and
# the sampler's tree total minus the parent, agree on ~30-33 GiB
# resident in workers and not in the parent -- MORE than the parent.
#
# The mechanism is CPython's, not the pipeline's: `set_lookkey` increfs
# the stored key around the rich compare (the pointer-identity fast path
# is `str`-only), the refcount is in the object header, so a HIT WRITES
# to the page holding the digest and un-shares it. Misses are free.
# Measured directly in `scripts/probe_cow_setprobe.py`; the replacement
# is measured against the `frozenset` it replaces in
# `scripts/flat_digest_set.py` (2.0 MiB of Private_Dirty against 197.1
# over 3 M digests) and priced in `scripts/probe_known_repr.py`.
#
# Membership is the only operation `known` has, so this cannot move a
# coefficient -- the four shas at L = 8/9/10/11 with the flag on and off
# are the gate, and they are identical.
#
# THIS ONE DEFAULTS TO ON (owner decision, 2026-08-13), unlike every other
# flag here, because it is no longer a test mode: measured against a
# control run at L = 11 (jobs 23948939 / 23948940), worker private memory
# falls 35.92 -> 4.14 GiB and the job-level MaxRSS 54.10 -> 23.50, with
# the wall 1.2 % SHORTER and the four shas identical. Leaving it opt-in
# would mean the campaign pays 30 GiB for forgetting to set a variable.
#
# `BOOTSTRAP_RULES_FLAT_KNOWN=0` restores the `frozenset`. That path is
# what `jobs/maxwell/gate_m12_p3_control.sh` measures and what the sha gate
# compares against, so it must keep working -- but it is no longer
# exercised at scale by default, which is the cost of this decision.
_FLAT_KNOWN = os.environ.get("BOOTSTRAP_RULES_FLAT_KNOWN", "1") != "0"
# (M12-2's `BOOTSTRAP_RULES_STREAM_CERTIFY` switch and the rehydrate path
# it guarded were removed by W-2, 2026-09-02: there is no fibre store to
# rehydrate. The certify walks the record stream in sorted-key order —
# the same fused residual + content_sha pass M12-2 introduced.)
# M12 (2026-08-21): sweeps batched like round 0 — per-batch drain and
# Pool re-fork. Opt-in until the four-sha gate at 8/9/10/11 passes;
# the sample-scale legs are the evidence the single-pool sweep is
# superlinear in its own size at L = 12.
_BATCHED_SWEEP = os.environ.get(
    "BOOTSTRAP_RULES_BATCHED_SWEEP", "0") == "1"

# S-1 (scientific_log/sweep_closure): sweep s drives on the graphs that
# became nonzero during sweep s-1, not on every currently-nonzero graph.
# EXACT, not an approximation: `open_keys` dispatches every key of every
# driver it is given that is not already in `opened`, and `absorb` adds
# each key it dispatches to `opened` (W-2: the opened-key set, which is
# also where W-3 marks served keys), while a graph's DT-orbit set
# depends only on the graph. So after sweep s-1 every orbit key of every
# sweep-(s-1) driver is in `opened`, and re-offering that driver in sweep
# s yields zero fresh keys — it only pays the probe. The marker for
# "already driven" is `surveys`, which during Phase D holds exactly the
# drivers of the completed sweeps (the only other caller is Phase S,
# which runs after). `surveys` is deliberately NOT checkpointed, so a
# resume rebuilds it empty and the rule degrades to today's full driver
# list — slower, never wrong. Opt-in until the four-sha gate passes.
_DELTA_DRIVERS = os.environ.get(
    "BOOTSTRAP_RULES_DELTA_DRIVERS", "0") == "1"

# T0.2 (`loop12_campaign/COORDINATOR_PLAN.md` section 6): CHECKPOINT CADENCE.
# The 12->11 campaign wrote 42.5 h of wall, 8.0 TB and ~340 core-h -- 18 % of
# the bill -- into checkpoints, because a save is taken per batch and per
# determination round while the image stays 65 GB long after the state has
# stopped growing (~85 % of every late determination round;
# `loop13_programme/IMPROVEMENTS.md` section B). These two knobs skip a save
# when NEITHER enough wall NOR enough state has accumulated since the last
# one.
#
# BOTH DEFAULT TO 0, which is today's behaviour exactly: every call saves.
# So the checkpoint FORMAT is untouched and there is no version bump -- and
# deliberately so, because cadence changes WHEN a save happens, never what it
# contains nor what the run computes. It is therefore NOT part of the config
# identity: a checkpoint written under one cadence is a valid resume point
# under any other, because a resume from an earlier checkpoint is the same
# computation with more work redone. What a skipped save costs is recovery
# time after a crash, never correctness. (The plan's first sketch said "a v17
# header field"; that would have invalidated every existing v16 checkpoint to
# record a policy no reader needs -- and the v3/v4 L = 12 checkpoints that
# T0.1 could not resume are what that costs.)
#
# The first save of a run is never skipped, so a crash early in a long phase
# still leaves a recovery point where today there would be one.
# EACH KNOB WORKS ALONE. The first cut required BOTH tests to say "not yet"
# before skipping, which made either knob ON ITS OWN a silent no-op: with the
# delta unset, `dd < 0` is never true, so an interval-only policy -- the one
# the plan actually describes -- skipped nothing while the artifact reported
# `min_interval_s: 2700, skipped: 0`, i.e. "nothing was skippable". Zero now
# means DISABLED, and a save is due when any ENABLED test says so (audit
# 2026-09-15: all three readers, independently).
def _ckpt_knob(name):
    try:
        v = float(os.environ.get(name, "0") or 0)
    except ValueError:
        raise SystemExit(f"{name}: not a number")
    if v < 0 or v != v or v == float("inf"):
        raise SystemExit(f"{name}: must be finite and >= 0, got {v!r}")
    return v


_CKPT_MIN_S = _ckpt_knob("BOOTSTRAP_RULES_CKPT_MIN_INTERVAL_S")
_CKPT_MIN_DELTA = _ckpt_knob("BOOTSTRAP_RULES_CKPT_MIN_DELTA")

# Saves whose `phase` string differs only by the storage sub-tag are the SAME
# coarse phase: a batched sweep toggles sweep -> sweep_mid -> sweep on every
# iteration, so comparing raw strings forced ~2 saves per sweep -- at L = 12
# roughly 4 h and 0.8 TB of exactly the writes this exists to avoid.
_CKPT_COARSE_PHASE = {"sweep_mid": "sweep"}
# Phase P checkpoints at EVERY round boundary by design, and the project notes states
# the resulting property: "a crash costs one round rather than the stage".
# Cadence must not weaken a documented recovery guarantee, so post_s is never
# skipped.
_CKPT_NEVER_SKIP = ("post_s",)

# S-4 (scientific_log/sweep_closure): the sweep is SUPERLINEAR in its own
# size (loop12_campaign, 1.59 -> 4.07 core-ms/fibre from 16.5 M to 32.3 M
# fresh) and the cause is open. Sub-hypothesis (a) is CPython's cyclic GC
# tracing the growing `fibres` / `graphs` dicts: the sweep already calls
# `gc.collect(); gc.freeze()` before each Pool, but `freeze` only moves
# objects that exist AT THAT MOMENT into the permanent generation — the
# millions inserted during the sweep are still traced, and every
# allocation can trigger a collection that walks them. `gc.disable()`
# around the sweep separates (a) from (b) = memory locality on the dict
# probes. Sweep only, so `pull` stays an internal control.
_SWEEP_GC_OFF = os.environ.get(
    "BOOTSTRAP_RULES_SWEEP_GC_OFF", "0") == "1"

# W-3 (scientific_log/sweep_closure/POST_CAMPAIGN_PLAN.md §3; design
# algorithm_revision_and_ideas/DEPLOYMENT.md §1a, theorems D-17/D-18):
# Rule C. For a cusp (p; r,s) whose HOST (the image g when the wing pair
# (r,s) is not solid, g minus the (r,s) chord when it is) is planar and
# 3-connected, T1 says the fibre is the C(N,k) embedding-split candidates
# with k = |ubig| - 4, and T2 says that when one bigface of the cusp on
# the host is a 4-set {p,r,q,s} — condition C — the fibre is the SINGLETON
# {rung-parent at p-r-q-s} with coefficient 1, i.e. the equation is
# c(parent) = c(image) (or = 0 on a zero image). Under `--rulec` such a
# fibre is SERVED IN CLOSED FORM: the parent is constructed (apex over
# {p,r,q,s}, both diagonals stepped down), canonicalized once, and the
# record (key, [parent], [|f^diamond|], rhs) is absorbed exactly as an
# open would have produced it — same key, same member digest, same aut,
# same rhs — so the four shas are preserved BY CONSTRUCTION (the design
# choice DEPLOYMENT.md §1b left open: no constraint-level merge of the
# four cusp keys is performed; each key gets its own byte-identical
# record, which costs three trivial one-member equations and keeps the
# gate exact). What is saved is the open: no split enumeration, no
# per-candidate canonicalization, no class-walk. Fallbacks (host not
# 3-connected, no 4-set bigface, chord net != 1, the extra vertex not a
# common solid neighbour, non-planar parent, coefficient != 1) go
# through the normal kernels and are COUNTED per reason in `k1_paths`
# (the "fallback exercised" clause of DEPLOYMENT.md §2).
#
# BOOTSTRAP_RULES_VERIFY_RULEC=1 is the positive control (the project notes's
# rule for any image-side test): every served record is ALSO produced by
# the normal kernel and the two are asserted byte-identical. O(one open
# per served cusp), so opt-in — the L = 8/9 gate legs run it.
_VERIFY_RULEC = os.environ.get("BOOTSTRAP_RULES_VERIFY_RULEC") == "1"

# S-1's executable guard (review review, LOW): the delta rule's
# correctness was argued by code inspection and evidenced by four
# identical shas, but the gate does not exercise `_BATCHED_SWEEP`,
# `sweep_mid` resume or `--sweep-sample`, and a sha gate cannot see a
# driver that SHOULD have been re-offered. Under this flag every skipped
# driver is re-surveyed and each of its orbit keys asserted present in
# `fibres` — the exact statement the rule rests on, checked rather than
# reasoned. O(skipped orbits), so opt-in.
_VERIFY_DELTA = os.environ.get(
    "BOOTSTRAP_RULES_VERIFY_DELTA", "0") == "1"

# M-P4b, the frontier's own falsifier (`post_s_closure/DESIGN.md` §4): at
# the top of every Phase-P round, recompute the driver set the GLOBAL
# rescan would have produced and assert the (key, owner, spec) triples are
# identical. That is the global implementation, so it is only affordable
# at gate orders -- which is exactly where the forced L = 9 configuration
# makes both sets non-empty and DIFFERENT in size (10,525 nonzero graphs
# against a 191-graph frontier), so the comparison is not vacuous.
_VERIFY_FRONTIER = os.environ.get(
    "BOOTSTRAP_RULES_VERIFY_FRONTIER", "0") == "1"

# B-8b-1 (scientific_log/barren_fibres/B8b_DESIGN.md §1.3, [r8-3]): under
# --presat-d0, most D0 graphs are never delivered by a fibre (their
# round-0 fibres are deferred), so no discovery-time ORACLE checks their
# values. `BOOTSTRAP_RULES_VERIFY_D0=1` runs the ORACLE over EVERY graph
# with disc == "d0", in every invocation, whatever phase it started or
# resumed in, refuses on a disagreement and records what it checked.
# OUTPUT-ONLY: it changes no result, so it is not in the checkpoint
# identity. The production default is the owner's decision D1.
_VERIFY_D0 = os.environ.get("BOOTSTRAP_RULES_VERIFY_D0", "0") == "1"
# B-8b-1 TEST-ONLY [r9]: submit round 0's pass 1 in REVERSED image order,
# so a test can force a different pass-1 completion order and show that
# the pass-2 list, and so the resume cursor, do not depend on it.
_TEST_R0_REVERSE = os.environ.get(
    "BOOTSTRAP_RULES_TEST_R0_REVERSE", "0") == "1"


def _sha16(items):
    h = hashlib.sha256()
    for x in sorted(items):
        h.update(x)
    return h.hexdigest()[:16]


def pack_spec(n, adj_items):
    """Graph spec as compact bytes. l13_memory M-5: `spec_codec`'s compact form
    (n | k | the solid-edge bitmap | k numerator pair indices; ~24 B at L = 12
    against the triplet form's ~139), one encoding per spec. The triplet form
    -- n, then (a, b, m) signed bytes, ~10x smaller than tuple-of-tuples, which
    is what made the 96-proc fork COW explode at L = 11 -- survives as the
    codec's tagged fallback and as `spec_codec.legacy_pack`."""
    import spec_codec
    return spec_codec.pack(n, adj_items)


def unpack_spec(sp):
    """-> (n, adj in pair order); refuses (spec_codec.SpecRefused) a malformed spec."""
    import spec_codec
    return spec_codec.unpack(sp)


def iter_digs(blob):
    for off in range(0, len(blob), DIG):
        yield blob[off:off + DIG]


# l13_memory NZ (evidence/nz/PREREG_NZ.md): the lookups of a planar image's loop-(L-1)
# coefficient, counted per worker under the nonzero input and drained into the
# kpath counts of the job that ran them (`_drain_prev`); empty under the full input.
from collections import Counter as _PrevCounter  # noqa: E402
_PREV_STATS = _PrevCounter()
_FR0 = Fraction(0)


def _prev_coeff(d):
    """The loop-(L-1) coefficient of the planar image with plain digest `d`.

    Full input (the default): `idx_prev[d]`, so a miss raises -- every planar
    image must be a dataset f-graph (the fail-loud membership check).
    Nonzero input (`_G["prev_nonzero"]`, a PKLNZ001 file): a miss reads 0,
    exactly what the full file's zero-coefficient row would give. Under the
    audit (`_G["prev_audit"]` = the FULL file and its index) every lookup is
    checked against the full file: the digest must be a row there, with the
    value returned; anything else raises "NZ audit"."""
    if not _G.get("prev_nonzero"):
        return Fraction(_G["dlm1"].coeffs[_G["idx_prev"][d]])
    j = _G["idx_prev"].find(d)
    v = Fraction(_G["dlm1"].coeffs[j]) if j >= 0 else _FR0
    _PREV_STATS["nz_hit" if j >= 0 else "nz_zero"] += 1
    aud = _G.get("prev_audit")
    if aud is not None:
        full, fidx = aud
        jf = fidx.find(d)
        if jf < 0:
            raise RuntimeError(f"NZ audit: planar image {d.hex()} is not a loop-{full.loop} f-graph "
                               f"of the full input; refuse.")
        if Fraction(full.coeffs[jf]) != v:
            raise RuntimeError(f"NZ audit: planar image {d.hex()} reads {v} from the nonzero input, "
                               f"the full input has {full.coeffs[jf]}; refuse.")
        _PREV_STATS["nz_audited"] += 1
    return v


def _drain_prev(stats):
    """Move this worker's lookup counts into a job's kpath stats (nonzero input only)."""
    if _PREV_STATS:
        for k, c in _PREV_STATS.items():
            stats[k] = [stats.get(k, [0, 0.0])[0] + c, 0.0]
        _PREV_STATS.clear()
    return stats


def _oracle(fg):
    """PIPELINE.md ORACLE: local status from one square-scan."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.rules.square import apply_square, square_faces
    from bootstrap_rules.symmetry import graph_key

    known = None
    zero = False
    for z, cyc in square_faces(fg):
        mv = apply_square(fg, z, cyc)
        if mv.double_pole:
            continue
        if not mv.planar:
            zero = True
        else:
            v = _prev_coeff(cert_digest(graph_key(mv.fg_image)[0]))
            # l13_memory NZ: refusals -- the former assertions vanished under -O, and with
            # a zero-defaulting lookup these two checks are the remaining guard
            if known is not None and known != v:
                raise RuntimeError(f"ORACLE: descent conflict ({known} vs {v}); refuse.")
            known = v
    if known is not None:
        if zero and known != 0:
            raise RuntimeError(f"ORACLE: INHERIT/ZERO conflict (inherit {known}, a zero image); refuse.")
        return ("inherit", str(known))
    if zero:
        return ("zero",)
    return ("unknown",)


def _fibre_record_embed(image_fg, apex, wings, key, rhs, img_aut,
                        faces=None):
    """OPEN via the production embedding rule (K1): members arrive as
    FGraphs with plain certs and DT-highlighted auts precomputed —
    no class-walk, no split re-materialization. Domain-guarded by
    covers(); callers fall back to the class-walk path otherwise."""
    from embedding_cusp_shim import embedding_unpinch

    from bootstrap_rules.canonical import cert_digest

    known = _G.get("known", frozenset())
    digs, auts = [], []
    specs, stats = {}, {}
    for cand, dt_cert, coeff in embedding_unpinch(
            image_fg, apex, wings, faces=faces):
        d = cert_digest(dt_cert[0])
        digs.append(d)
        a = Fraction(img_aut) / coeff       # = |f^diamond| (integer)
        assert a.denominator == 1
        auts.append(int(a))
        if d not in known and d not in specs:
            specs[d] = pack_spec(cand.n, sorted(cand.adj.items()))
            stats[d] = _oracle(cand)
    return (key, b"".join(digs), tuple(auts), str(rhs), specs, stats)


def _fibre_record_chord_embed(image_fg, apex, wings, key, rhs, img_aut,
                              planar_ok=False):
    """OPEN via the W-3 chord-removal embedding kernel (walk_kernel
    programme): sideways-image (non-planar, connected, no double pole)
    members arrive as FGraphs with plain certs and DT-highlighted auts
    precomputed, exactly like ``_fibre_record_embed`` but for the
    non-planar sector via H0 = image - chord. Returns None if H0 is not
    3-connected — caller falls back to the class-walk
    (``_fibre_record``), mirroring the dataset embed/walk dispatch.
    ``planar_ok=True`` (W-4b): the same kernel at a FACE-CONTAINED cusp of
    a planar image — the (w1, w2) chord seals the wing-path triangle face
    there, which is exactly why the image-embedding split (``covers``)
    excludes the sector; removing the chord opens it. Caller must have
    established face-containment."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.sideways_embed import chord_embedding_unpinch

    triples = chord_embedding_unpinch(image_fg, apex, wings, img_aut,
                                      planar_ok=planar_ok)
    if triples is None:
        return None
    known = _G.get("known", frozenset())
    digs, auts = [], []
    specs, stats = {}, {}
    for cand, dt_cert, coeff in triples:
        d = cert_digest(dt_cert[0])
        digs.append(d)
        a = Fraction(img_aut) / coeff       # = |f^diamond| (integer)
        assert a.denominator == 1
        auts.append(int(a))
        if d not in known and d not in specs:
            specs[d] = pack_spec(cand.n, sorted(cand.adj.items()))
            stats[d] = _oracle(cand)
    return (key, b"".join(digs), tuple(auts), str(rhs), specs, stats)


def _fibre_record(fg, u, v, wings, key, rhs):
    """OPEN payload: equation + specs/statuses of NEW members only.

    The class-walk already yields every member's plain canonical cert;
    members whose digest is in the known snapshot (_G["known"],
    refreshed between worker batches) are neither materialized nor
    oracled again — the 9->8 profile showed ~94 % of per-member work
    was such re-processing."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.sideways_gen import sideways_fiber_classes
    from bootstrap_rules.symmetry import graph_key
    from dissect_pinned_graphs import split_graph
    from probe_lightport_quotient import emitted_splits

    known = _G.get("known", frozenset())
    fib = sideways_fiber_classes(fg, u, v, wings)
    digs, auts = [], []
    remaining = {}
    for cert, aut in fib.items():
        d = cert_digest(cert[0])
        digs.append(d)
        auts.append(aut)
        if d not in known:
            remaining[cert[0]] = d
    specs, stats = {}, {}
    if remaining:
        w = tuple(sorted(wings))
        others, N, splits = emitted_splits(fg, u, v, w)
        for s in splits:
            if not remaining:
                break
            pg = split_graph(fg, u, v, w, others, N, list(s))
            c, _a = graph_key(pg)
            d = remaining.pop(c, None)
            if d is not None:
                specs[d] = pack_spec(pg.n, sorted(pg.adj.items()))
                stats[d] = _oracle(pg)
        assert not remaining, "emitted member without a realizing split"
    return (key, b"".join(digs), tuple(auts), str(rhs), specs, stats)


def _rulec_host(image_fg, wings, planar_faces, is3, h0_cache, miss):
    """The host (graph, faces) condition C is tested on, or None.

    Wing pair not solid: the image itself (needs its rotation/faces and
    3-connectivity — `planar_faces` is None otherwise). Wing pair solid
    with net 1 (the pinch chord; the sideways sector and the
    face-contained planar sector): H0 = image - chord, embedded once per
    wing pair and cached. Net >= 2: no host (T1's hypothesis fails)."""
    from bootstrap_rules.embedding_cusp import (image_is_3_connected,
                                                trace_faces)
    from bootstrap_rules.sideways_embed import chord_reduced, solid_rotation

    w1, w2 = sorted(wings)
    m = image_fg.adj.get((w1, w2), 0)
    if m <= 0:
        if planar_faces is None or not is3:
            miss["rulec_miss:host_not_3conn"] += 1
            return None
        return image_fg, planar_faces
    if m >= 2:
        miss["rulec_miss:chord_net_ge2"] += 1
        return None
    ctx = h0_cache.get((w1, w2))
    if ctx is None:
        h0 = chord_reduced(image_fg, (w1, w2))
        rot = solid_rotation(h0)
        if rot is None:
            ctx = ("h0_nonplanar",)
        else:
            h0.rot = rot
            if not image_is_3_connected(h0):
                ctx = ("h0_not_3conn",)
            else:
                ctx = (h0, trace_faces(h0.n, [e for e, mm in h0.adj.items()
                                              if mm > 0], rot))
        h0_cache[(w1, w2)] = ctx
    if len(ctx) == 1:
        miss["rulec_miss:" + ctx[0]] += 1
        return None
    return ctx


def _rulec_record(image_fg, apex, wings, key, rhs, img_aut, host, faces,
                  miss):
    """Serve the cusp (apex; wings) in closed form under condition C, or
    return None (caller opens normally). See the _VERIFY_RULEC comment at
    the top of the file for what this rests on."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.embedding_cusp import _bigfaces
    from bootstrap_rules.graph import FGraph
    from bootstrap_rules.symmetry import highlighted_key_fast

    p = apex
    r, s = sorted(wings)
    try:
        ub, lb = _bigfaces(host, p, (r, s), faces=faces)
    except Exception:
        miss["rulec_miss:walk_failed"] += 1
        return None
    quad = ub if len(ub) == 4 else (lb if len(lb) == 4 else None)
    if quad is None:
        miss["rulec_miss:no_quad_bigface"] += 1
        return None
    extra = quad - {p, r, s}
    if len(extra) != 1:
        miss["rulec_miss:quad_shape"] += 1
        return None
    (q,) = extra
    adj = image_fg.adj

    def net(a, b):
        return adj.get((a, b) if a < b else (b, a), 0)

    if net(r, q) <= 0 or net(q, s) <= 0:
        miss["rulec_miss:q_not_common_solid"] += 1
        return None
    # the rung-parent at p-r-q-s: apex z over the 4-cycle, both diagonals
    # stepped down (the inverse square move — rung_parents.py's
    # construction, at ONE named 4-cycle)
    n = image_fg.n + 1
    z = n
    adj2 = dict(adj)
    for d1, d2 in ((p, q), (r, s)):
        e = (d1, d2) if d1 < d2 else (d2, d1)
        mm = adj2.get(e, 0) - 1
        if mm == 0:
            adj2.pop(e, None)
        else:
            adj2[e] = mm
    for w in (p, r, q, s):
        adj2[(w, z)] = 1
    F = FGraph(n, adj2)
    if not F.is_solid_planar():
        miss["rulec_miss:parent_nonplanar"] += 1
        return None
    # the member's DT: triangles (z,p,r), (z,p,s) sharing (p,z) — pinching
    # (p,z) is the cusp (p; r,s) again — and its |f^diamond|
    dt_edges = ([(min(a, b), max(a, b)) for a in (p, z) for b in (r, s)]
                + [(p, z)])
    dt_cert, dt_aut = highlighted_key_fast(F, dt_edges)
    if int(dt_aut) != int(img_aut):
        # T2's coefficient-1 clause would be violated: |f^diamond| must
        # equal |f^vee|. Not served; counted loudly.
        miss["rulec_miss:coeff_not_one"] += 1
        return None
    d = cert_digest(dt_cert[0])
    known = _G.get("known", frozenset())
    specs, stats = {}, {}
    if d not in known:
        specs[d] = pack_spec(F.n, sorted(F.adj.items()))
        stats[d] = _oracle(F)
    return (key, d, (int(dt_aut),), str(rhs), specs, stats)


def _rulec_verify(served, normal, where):
    """Positive control: the closed-form record must equal the opened one
    on everything that enters a sha (key, member digests, auts, rhs)."""
    assert normal is not None, f"{where}: verify could not open normally"
    a = (served[0], served[1], tuple(served[2]), served[3])
    b = (normal[0], normal[1], tuple(normal[2]), normal[3])
    assert a == b, (f"Rule C served a record that differs from the open "
                    f"at {where}: served members {served[1].hex()} auts "
                    f"{served[2]} rhs {served[3]!r}; opened members "
                    f"{normal[1].hex()} auts {normal[2]} rhs "
                    f"{normal[3]!r}")


def _r0_orbits(G):
    """Round 0's cusp orbits of the loop-(L-1) image G, in
    `highlight_orbits` order: [(key, o.sym, apex, w1, w2)], key =
    cert_digest(o.cert), w1 < w2.

    B-8b-1 (scientific_log/barren_fibres/B8b_DESIGN.md §2 item 4, [r8-4]):
    THE one enumeration of round 0's keys. `_pull_job` (its --r0-budget
    branch included) and --presat-d0's pass 1 (`_r0_keys_job`) both call
    it, so the keys pass 1 tests are by construction the keys pass 2 opens.
    """
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.highlights import highlight_orbits

    out = []
    for o in highlight_orbits(G, "cusp")[1]:
        a, ws = o.rep
        w1, w2 = sorted(ws)
        out.append((cert_digest(o.cert), o.sym, a, w1, w2))
    return out


def _r0_keys_job(gi):
    """B-8b-1 pass 1 (B8b_DESIGN.md §2 item 5): enumerate, do not open."""
    return gi, _r0_orbits(_G["dlm1"].fgraphs[gi])


def _d0_job(gi):
    """B-8b-1 Phase D0 (B8b_DESIGN.md §1.3): the rung-parents of nonzero
    loop-(L-1) graph gi, each to be registered INHERIT(c(gi)). The pre-W-1
    job (`git show 7a8be5b^:scripts/pipeline_prototype.py`) plus the ONE
    change that was measured [r8-4]: a per-source dedup, so an image emits
    each parent digest once. -> [(digest, packed spec, str(c(gi)))]; the
    value string is `_oracle`'s format, str(Fraction)."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    from rung_parents import rung_parents

    dlm1 = _G["dlm1"]
    G = dlm1.fgraphs[gi]
    v = str(Fraction(dlm1.coeffs[gi]))
    out, seen = [], set()
    for F in rung_parents(G):
        d = cert_digest(graph_key(F)[0])
        if d in seen:
            continue
        seen.add(d)
        out.append((d, pack_spec(F.n, sorted(F.adj.items())), v))
    return out


def _verify_d0_job(arg):
    """B-8b-1 `BOOTSTRAP_RULES_VERIFY_D0=1` (B8b_DESIGN.md §1.3, [r8-3]):
    the ORACLE of one D0 graph, which must be INHERIT(c(j)) exactly as D0
    registered it. -> (digest, agrees, the ORACLE's status)."""
    from bootstrap_rules.graph import FGraph

    d, sp, st = arg
    n, adj = unpack_spec(sp)
    got = _oracle(FGraph(n, adj))
    return d, got == tuple(st), got


def _pull_job_orbits(arg):
    """B-8b-1 pass 2: open exactly the listed orbits of one image."""
    gi, orbits = arg
    return _pull_job(gi, orbits=orbits)


def _pull_job(gi, orbits=None):
    """Round 0: OPEN every cusp fibre of nonzero loop-(L-1) graph gi -- or,
    under --presat-d0's pass 2, exactly `orbits`, a sublist of
    `_r0_orbits(G)` in its order (B8b_DESIGN.md §2 item 6)."""
    import time as _time

    from embedding_cusp_shim import (covers_cheap, image_faces,
                                     image_is_3_connected)

    from collections import Counter as _Counter

    dlm1 = _G["dlm1"]
    G = dlm1.fgraphs[gi]
    out = []
    stats = {"embed": [0, 0.0], "fcchord": [0, 0.0], "walk": [0, 0.0],
             "rulec": [0, 0.0]}
    miss = _Counter()
    rulec = _G.get("rulec", False)
    h0_cache = {}
    is3 = (not _K1_OFF) and image_is_3_connected(G)
    faces = image_faces(G) if is3 else None
    orbs = _r0_orbits(G) if orbits is None else orbits
    r0b = _G.get("r0_budget", 0)
    if r0b:
        if orbits is not None:
            raise SystemExit("_pull_job: an orbit list under --r0-budget "
                             "(--presat-d0 refuses --r0-budget)")
        # E1: open only the r0b canonically-smallest cusp fibres of
        # this image (same key-sorted choice rule as Phase S — the
        # rest stay discoverable through sweeps/determination). Keys
        # are distinct within an image, so the sort is by key alone.
        orbs = sorted(orbs)[:r0b]
    for key, sym, a, w1, w2 in orbs:
        rhs = Fraction(dlm1.coeffs[gi]) / sym
        t0 = _time.time()
        served = None
        if rulec:
            host = _rulec_host(G, (w1, w2), faces, is3, h0_cache, miss)
            if host is not None:
                served = _rulec_record(G, a, (w1, w2), key, rhs, sym,
                                       host[0], host[1], miss)
        if served is not None and not _VERIFY_RULEC:
            stats["rulec"][0] += 1
            stats["rulec"][1] += _time.time() - t0
            out.append(served)
            continue
        if served is not None:
            stats["rulec"][0] += 1
            stats["rulec"][1] += _time.time() - t0
            t0 = _time.time()
        if is3 and covers_cheap(G, a, (w1, w2), faces):
            rec = _fibre_record_embed(G, a, (w1, w2),
                                      key, rhs, sym, faces=faces)
            stats["embed"][0] += 1
            stats["embed"][1] += _time.time() - t0
        else:
            rec = None
            if is3 and not _CHORD_OFF:
                # W-4b: face-contained cusp of a 3-connected dataset
                # image -> chord-removal H0 split (see _open_job); the
                # image's Dial rotation is NOT reused — H0 has its own
                # (computed) embedding. None -> class-walk unchanged.
                rec = _fibre_record_chord_embed(G, a, (w1, w2), key, rhs,
                                                sym, planar_ok=True)
            if rec is not None:
                stats["fcchord"][0] += 1
                stats["fcchord"][1] += _time.time() - t0
            else:
                fg, u, v = pull_template(G, a, w1, w2)
                rec = _fibre_record(fg, u, v, (w1, w2), key, rhs)
                stats["walk"][0] += 1
                stats["walk"][1] += _time.time() - t0
        if served is not None:
            _rulec_verify(served, rec,
                          f"round 0 image {gi} cusp {a};{(w1, w2)}")
            miss["rulec_verified"] += 1
            rec = served
        out.append(rec)
    for k, c in miss.items():
        stats[k] = [c, 0.0]
    return out, _drain_prev(stats)


def _survey_job(arg):
    """DT-orbit survey of one graph: (digest, [(fibre_key, rep)])."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.graph import FGraph
    from bootstrap_rules.highlights import highlight_orbits
    from bootstrap_rules.pinch import pinch_double_triangle

    dig, sp = arg
    n, adj = unpack_spec(sp)
    fg = FGraph(n, adj)
    orbits = []
    presat = _G.get("presat")
    syms = [] if presat else None
    for o in highlight_orbits(fg, "double_triangle")[1]:
        img = pinch_double_triangle(fg, o.rep)
        shared, wings = o.rep
        u, v = sorted(shared)
        w1, w2 = sorted(wings)
        # K2(a): packed survey — 20 bytes per orbit (key + u,v,w1,w2)
        orbits.append(cert_digest(img.cert) + bytes((u, v, w1, w2)))
        if presat:
            syms.append(o.sym)
    if presat:
        # B-8a (scientific_log/barren_fibres/B8_DESIGN.md §2 item 3): the
        # per-orbit symmetry, parallel to the blob, as u16. The K2(a) blob
        # itself is unchanged, so every other reader of `surveys` is too.
        from array import array
        if not all(0 < s < 65536 for s in syms):
            raise ValueError(f"orbit sym out of u16 range: {max(syms)}")
        return dig, b"".join(orbits), array("H", syms).tobytes()
    return dig, b"".join(orbits)


def iter_orbits(blob):
    """Unpack a K2(a) survey blob: yields (fibre key, dtspec)."""
    for off in range(0, len(blob), DIG + 4):
        u, v, w1, w2 = blob[off + DIG:off + DIG + 4]
        yield blob[off:off + DIG], (u, v, (w1, w2))


_ZERO_KPATH = {"embed": [0, 0.0], "walk": [0, 0.0], "chord": [0, 0.0],
               "fcchord": [0, 0.0], "rulec": [0, 0.0]}


def _kpath(bucket, dt, extra=None):
    st = dict(_ZERO_KPATH)
    st[bucket] = [1, dt]
    if extra:
        for k, c in extra.items():
            st[k] = [c, 0.0]
    return st


def _open_job(arg):
    """OPEN one member-side fibre."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.graph import FGraph
    from bootstrap_rules.pinch import pinch_double_triangle
    from bootstrap_rules.symmetry import graph_key

    import time as _time

    from embedding_cusp_shim import covers_cheap, image_faces, \
        image_is_3_connected

    from collections import Counter as _Counter

    key, sp, (u, v, w) = arg
    n, adj = unpack_spec(sp)
    fg = FGraph(n, adj)
    img = pinch_double_triangle(fg, (frozenset({u, v}), frozenset(w)))
    t0 = _time.time()
    # W-3 follow-up (L = 10 gate, job 24383300): Rule C is VACUOUS on the
    # sweeps WHEN ROUND 0 IS UNBUDGETED (rhs 0 + nonzero driver +
    # singleton — sweep_closure/notes.md 2026-09-02; review round 1 made
    # the premise explicit: under --r0-budget a sweep may open a
    # nonzero-image key round 0 held back, and there C can fire), and
    # testing it there rebuilt H0 for 817,602 sideways fibres that the
    # chord kernel then rebuilt again: sweep wall +19 % for 0 served. The
    # member-side test now runs only where it can fire — the
    # determination phase (UNKNOWN drivers), and the sweeps of a BUDGETED
    # round 0 — via `_G["rulec_member"]`, set by the parent per Pool.
    rulec = _G.get("rulec", False) and _G.get("rulec_member", False)
    miss = _Counter()
    served = None
    if rulec and (img.double_pole or not img.connected):
        miss["rulec_sector:" + ("double_pole" if img.double_pole
                                else "disconnected")] += 1
    if rulec and not img.double_pole and img.connected:
        # W-3 Rule C on the member side: planar image -> host is the
        # image (3-connected, rotation computed) or H0 at a solid wing
        # pair; sideways image -> H0 only. Double-pole / disconnected
        # images have no planar 3-connected host (T1's hypothesis).
        miss["rulec_sector:" + ("planar" if img.planar else "sideways")] += 1
        if img.planar:
            _rhs = _prev_coeff(cert_digest(graph_key(img.fg)[0])) / img.aut
            if (not _K1_OFF) and img.fg.rot is None \
                    and image_is_3_connected(img.fg):
                from embedding_cusp_shim import computed_rotation
                img.fg.rot = computed_rotation(img.fg)
            _faces = image_faces(img.fg) if img.fg.rot is not None \
                else None
            host = _rulec_host(img.fg, img.wings, _faces,
                               img.fg.rot is not None, {}, miss)
        else:
            _rhs = Fraction(0)
            host = _rulec_host(img.fg, img.wings, None, False, {}, miss)
        if host is not None:
            miss["rulec_host_ok"] += 1
            served = _rulec_record(img.fg, img.apex, img.wings, key,
                                   _rhs, img.aut, host[0], host[1], miss)
        if served is not None and not _VERIFY_RULEC:
            return served, _drain_prev(_kpath("rulec", _time.time() - t0, miss))
        if served is not None:
            miss["rulec"] = 1
            t0 = _time.time()
    rec, kp = _open_job_normal(fg, img, key, u, v, w, t0)
    if served is not None:
        _rulec_verify(served, rec, f"member-side key {key.hex()[:12]}")
        miss["rulec_verified"] += 1
        rec = served
    for k, c in miss.items():
        kp[k] = [c, 0.0]
    return rec, _drain_prev(kp)


def _open_job_normal(fg, img, key, u, v, w, t0):
    """The kernel dispatch as it was before W-3 (unchanged)."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key

    import time as _time

    from embedding_cusp_shim import covers_cheap, image_faces, \
        image_is_3_connected

    if not img.double_pole and img.connected and img.planar:
        rhs = _prev_coeff(cert_digest(graph_key(img.fg)[0])) / img.aut
        # member-side images carry no rotation system (pinch
        # surgery) — K1 slice 2 computes one on the fly; 3-connected
        # images have a unique embedding up to reflection and
        # embedding_unpinch unions both flips, so orientation is
        # immaterial
        if (not _K1_OFF) and img.fg.rot is None \
                and image_is_3_connected(img.fg):
            from embedding_cusp_shim import computed_rotation
            img.fg.rot = computed_rotation(img.fg)
        if img.fg.rot is not None:
            faces = image_faces(img.fg)
            if covers_cheap(img.fg, img.apex, img.wings, faces):
                rec = _fibre_record_embed(img.fg, img.apex, img.wings,
                                          key, rhs, img.aut,
                                          faces=faces)
                return rec, _kpath("embed", _time.time() - t0)
            if not _CHORD_OFF:
                # W-4b: face-contained cusp (covers_cheap is exactly the
                # not-face-contained test) on a 3-connected planar image
                # -> the chord-removal H0 split serves the fibre the
                # image-embedding split cannot see (gated 0 mismatches,
                # validate_fc_embed.py). None (H0 not 3-connected) falls
                # through to the class-walk unchanged.
                rec = _fibre_record_chord_embed(img.fg, img.apex,
                                                img.wings, key, rhs,
                                                img.aut, planar_ok=True)
                if rec is not None:
                    return rec, _kpath("fcchord", _time.time() - t0)
    elif not img.double_pole and img.connected and not _CHORD_OFF:
        # sideways image (non-planar, connected, no double pole): the
        # dataset lookup never applies (a non-planar image cannot be a
        # dataset f-graph), so rhs is always 0. W-3: try the
        # chord-removal embedding kernel before falling back to the
        # class-walk (walk_kernel programme, gated 0 mismatches
        # 6->5..9->8 exhaustive, scientific_log/walk_kernel/notes.md).
        rhs = Fraction(0)
        rec = _fibre_record_chord_embed(img.fg, img.apex, img.wings,
                                        key, rhs, img.aut)
        if rec is not None:
            return rec, _kpath("chord", _time.time() - t0)
    else:
        rhs = Fraction(0)
    rec = _fibre_record(fg, u, v, w, key, rhs)
    return rec, _kpath("walk", _time.time() - t0)


def unopened_pairs(drivers, surveys, opened):
    """The (fibre key, owner, spec) triples a sweep over `drivers` would
    open: every orbit of every driver whose key is not already in `opened`.

    Extracted as a module-level function so the one piece of NEW logic in
    the after-S closure sweep (M-4H) is unit-testable --- the rest of that
    stage is `survey` / `open_keys` / `solve` / the determination rounds,
    all shared with Phase D and Phase S. The pipeline's own runs cannot
    exercise the non-empty branch: Phase D breaks only on a DRY round
    (`new_nz == 0 and new_unknown == 0`), so at the end of Phase D every
    nonzero graph has already been driven on, and at L <= 11 Phase S is
    measured to leave nothing behind either (`--diag-unswept`: 0 at 8, 9,
    10, 11). See tests/test_post_s_sweep.py.

    SORTED, and that is load-bearing: `open_keys` dedups by key, so which
    owner supplies a shared key --- and hence the stored spec's labeling ---
    would otherwise depend on pool completion order (the det-phase
    nondeterminism of 2026-08-01). Key digests are canonical.
    """
    return sorted((key, d, spec)
                  for d in drivers
                  for key, spec in iter_orbits(surveys[d])
                  if key not in opened)


class PresatState:
    """B-8a (`scientific_log/barren_fibres/B8_DESIGN.md` §2.4): the key
    state of the pre-satisfaction skip (`--presat`). Module-level so the
    arithmetic is unit-testable (review round 5 of barren_fibres).

      acc[key]  an exact INTEGER: D x sum v(d) / sym over the key's
                nonzero-valued members d seen so far (one term per orbit
                record; no aut -- it is the image's, common to a key, and
                with RHS 0 it cannot change the zero test)
      D         one global denominator, a multiple of den(v) x every sym
                of every driver added; grown to an lcm, every entry
                rescaled, when a new driver needs more
      seen      the drivers already added (first-driver tracking, by digest)
      undec     the keys of the graphs undetermined at the last rebuild

    `keep(key)` is False exactly when a candidate key is PRE-SATISFIED:
    no undetermined member and a zero sum."""

    def __init__(self):
        self.acc = {}
        self.seen = set()
        self.D = 1
        self.grows = 0
        self.undec = set()

    def add_drivers(self, drivers, value_of, surveys, survey_sym):
        """The update prepass: every driver not yet seen contributes
        vD // sym per survey record (exact: D is a multiple of den(v) x
        sym). -> (drivers added, records added). Fails closed on a driver
        without a nonzero value or without its sym array."""
        from array import array as _arr
        from math import lcm as _lcm
        acc, seen = self.acc, self.seen
        get = acc.get
        n_new = n_rec = 0
        for d in drivers:
            if d in seen:
                continue
            seen.add(d)
            v = value_of(d)
            if v is None or v == 0:
                raise SystemExit(f"--presat: driver {d.hex()} has value "
                                 f"{v!r}; a driver is nonzero-valued")
            v = Fraction(v)
            sy = _arr("H")
            sy.frombytes(survey_sym[d])      # KeyError = no sym: fail closed
            blob = surveys[d]
            if len(sy) * (DIG + 4) != len(blob):
                raise SystemExit(f"--presat: sym / survey length mismatch "
                                 f"for {d.hex()}")
            n_new += 1
            if not len(sy):
                continue
            need = v.denominator * _lcm(*set(sy))
            if self.D % need:
                D2 = _lcm(self.D, need)
                fac = D2 // self.D
                for k in acc:
                    acc[k] *= fac
                self.D = D2
                self.grows += 1
            vD = v.numerator * (self.D // v.denominator)
            for n, off in enumerate(range(0, len(blob), DIG + 4)):
                key = blob[off:off + DIG]
                acc[key] = get(key, 0) + vD // sy[n]
            n_rec += len(sy)
        return n_new, n_rec

    def set_undecided(self, digests, surveys):
        """Rebuild `undec` from the surveys of the graphs undetermined NOW."""
        undec = set()
        for d in digests:
            blob = surveys[d]
            for off in range(0, len(blob), DIG + 4):
                undec.add(blob[off:off + DIG])
        self.undec = undec

    def keep(self, key):
        return key in self.undec or self.acc.get(key, 0) != 0

    def fold_rhs(self, key, c, sym):
        """B-8b-1 (B8b_DESIGN.md §1.1): fold round-0 key `key`'s NONZERO
        right-hand side c(j) / o.sym into the accumulator,

            acc[key] -= D x c / sym,

        with D grown FIRST (as `add_drivers` grows it) to a multiple of
        den(c) x sym, every entry rescaled. Exact integers throughout.

        After the fold, B-8a's uniform predicate `keep(key)` IS the round-0
        test -- acc[key] == 0 iff the known members' D x sum v/sym equals
        D x c(j)/o.sym -- and it stays the sweep and Phase-P test for a
        deferred round-0 key, whose RHS now lives in its entry. EVERY
        round-0 key must be folded: a key with no D0 member left unfolded
        reads acc = 0, i.e. pre-satisfied, although its RHS is nonzero (the
        first L = 7 run's finding). -> True when the key had no entry before
        the fold (no D0 member contributed to it)."""
        from math import lcm as _lcm
        c = Fraction(c)
        if c == 0 or not 0 < sym < 65536:
            raise SystemExit(f"--presat-d0: fold of key {key.hex()} with "
                             f"c = {c}, sym = {sym}; a round-0 RHS is "
                             f"nonzero and its sym a u16 > 0")
        need = c.denominator * sym
        if self.D % need:
            D2 = _lcm(self.D, need)
            fac = D2 // self.D
            acc = self.acc
            for k in acc:
                acc[k] *= fac
            self.D = D2
            self.grows += 1
        fresh = key not in self.acc
        self.acc[key] = self.acc.get(key, 0) - c.numerator * (self.D // need)
        return fresh


def r0_pass2_list(results, nz_prev):
    """B-8b-1 (B8b_DESIGN.md §1.5, §2 items 5-6; review round 8 HIGH 1, round
    9): round 0's pass-2 list from pass-1 results delivered in ANY
    completion order.

    `results` yields (gi, failing orbits) once per round-0 image; the list
    is the images with at least one failing orbit, in ASCENDING position of
    gi in `nz_prev`, each with its orbits in the order given (the
    `_r0_orbits` order). The round-0 resume cursor `next_lo` indexes this
    list, so its order must be a function of the D0 state alone, never of
    the pool's completion order. Fails closed on an image that is not a
    round-0 image, one delivered twice, or one never delivered."""
    pos = {gi: i for i, gi in enumerate(nz_prev)}
    slots = [None] * len(nz_prev)
    for gi, orbs in results:
        i = pos.get(gi)
        if i is None or slots[i] is not None:
            raise SystemExit(f"--presat-d0: pass 1 delivered image {gi} "
                             f"{'twice' if i is not None else 'outside nz_prev'}")
        slots[i] = list(orbs)
    missing = sum(1 for x in slots if x is None)
    if missing:
        raise SystemExit(f"--presat-d0: pass 1 never delivered {missing} "
                         f"round-0 images; refuse")
    return [(nz_prev[i], x) for i, x in enumerate(slots) if x]


def presat_stream(drivers, surveys, opened, state, counts):
    """B-8a: a sweep's (key, owner, spec) stream with the pre-satisfied
    candidates removed. Consumed lazily by `open_keys` in the pool's
    task-handler thread while the main thread absorbs: it reads `state`,
    which is FROZEN for the sweep, and `opened`, which only grows and whose
    probe can at worst MISS a racing insertion -- so an unopened key is
    never skipped (a miss yields a redundant task `absorb` dedups). Each
    candidate key is tested once; `counts` receives `tested_keys` and
    `deferred_keys` when the stream is exhausted."""
    deferred, tested = set(), set()
    for d in drivers:
        for key, spec in iter_orbits(surveys[d]):
            if key in opened or key in deferred:
                continue
            if key not in tested:
                tested.add(key)
                if not state.keep(key):
                    deferred.add(key)
                    continue
            yield key, d, spec
    counts["tested_keys"] = len(tested)
    counts["deferred_keys"] = len(deferred)


def presat_filter_sorted(pairs, state):
    """B-8a, Phase P: the round's SORTED unopened triples less the
    pre-satisfied keys, order kept (the owner of a shared key stays the
    smallest triple). -> (kept triples, keys tested, keys deferred)."""
    keep, out = {}, []
    for t in pairs:
        k = t[0]
        if k not in keep:
            keep[k] = state.keep(k)
        if keep[k]:
            out.append(t)
    return out, len(keep), sum(1 for v in keep.values() if not v)


def budget_pairs(drivers, surveys, opened, budget):
    """The determination round's opens: up to `budget` FRESH orbits per
    driver, smallest fibre key first.

    Canonical choice, and it is load-bearing: the survey's own order
    follows the stored spec's labeling, which depends on WHICH fibre
    delivered the graph first (pool completion order) --- the det-phase
    nondeterminism found in the 2026-08-01 A/B/A runs (676/685/690 det
    opens from the same entry state). Key digests are canonical, so
    sorting by key removes it.

    M-P2: extracted so Phase S's determination loop and Phase P's inner
    determination loop run the SAME code instead of two copies of it.
    """
    pairs = []
    for d in drivers:
        fresh = sorted((key, d, spec)
                       for key, spec in iter_orbits(surveys[d])
                       if key not in opened)
        pairs.extend(fresh[:budget])
    return pairs


class PostSOps:
    """Everything Phase P --- the after-S closure sweep --- does to the
    run's state, as injected callbacks.

    M-P2 (`scientific_log/post_s_closure/`): the stage's SELECTION logic
    was already unit-testable (`unopened_pairs`), but its ORCHESTRATION
    --- the outer alternation, the nested determination rounds,
    termination after elimination, the phase tags, the save boundary ---
    was not, and could not be: the pipeline's own runs cannot reach the
    non-empty branch below L = 12 except under the forced configuration
    of M-P0. This seam lets `tests/test_post_s_orchestration.py` drive the
    real control flow over a toy state model.

    The callbacks, all required:

      drivers()          -> the round's driver digests
      survey(digests)    -> ensure each digest's orbit list is cached
      unopened(drivers)  -> the (key, owner, spec) triples to open
      det_fresh(undet)   -> the determination round's budget-limited pairs
      open_keys(pairs, bucket) -> open them (dedup by key is the callee's)
      solve()            -> propagate to fixpoint
      undetermined()     -> the undetermined unknowns
      eliminate()        -> the Gaussian fallback
      n_graphs()         -> len(graphs), for the round record
      n_nonzero()        -> the nonzero count AFTER the round, for the record
      set_phase(round)   -> set the phase tag (`p1`, `p2`, ...)
      add_wall(seconds)  -> accumulate the stage's wall bucket
      save(round)        -> the round-boundary recovery point (M-P4a)
      verify(drivers, pairs) -> optional cross-check of the driver set
                                (M-P4b: the frontier against the global
                                rescan, under _VERIFY_FRONTIER)
      log(message)       -> one line per productive round
    """

    _FIELDS = ("drivers", "survey", "unopened", "det_fresh", "open_keys",
               "solve", "undetermined", "eliminate", "n_graphs",
               "n_nonzero", "set_phase", "add_wall", "save", "verify",
               "log")
    __slots__ = _FIELDS

    def __init__(self, **kw):
        missing = [f for f in self._FIELDS if f not in kw]
        extra = sorted(k for k in kw if k not in self._FIELDS)
        if missing or extra:
            raise TypeError(f"PostSOps: missing {missing}, unexpected "
                            f"{extra}")
        for f in self._FIELDS:
            setattr(self, f, kw[f])


def run_post_s_sweep(ops, start_round=0, records=None):
    """The after-S closure sweep's control flow (M-4H), over `ops`.

    Alternates to fixpoint: (a) open EVERY unopened fibre of every driver;
    (b) determine whatever that discovered, on the same K budget --- (b)
    can make new graphs nonzero, which is why (a) repeats. Returns the
    per-round records (output-only; they enter no sha).

    `start_round` / `records` exist for a Phase-P resume (M-P4a): a run
    that crashed after round r re-enters with the rounds it already did.
    """
    recs = [] if records is None else records
    pround = start_round
    while True:
        pround += 1
        ops.set_phase(pround)
        ts = time.time()
        drv = ops.drivers()
        ops.survey(drv)
        pairs = ops.unopened(drv)
        ops.verify(drv, pairs)
        if not pairs:
            ops.add_wall(time.time() - ts)
            break
        # `nonzero_before` is the population, `drivers` is what this round
        # drove on. They coincide in global mode and do NOT under the
        # frontier (M-P4b), which is the whole point of the frontier.
        g0, nz0 = ops.n_graphs(), ops.n_nonzero()
        ops.open_keys(pairs, "post_s")
        ops.solve()
        dr = 0
        while True:
            undet = ops.undetermined()
            if not undet:
                break
            ops.survey(undet)
            dpairs = ops.det_fresh(undet)
            if not dpairs:
                ops.eliminate()
                ops.solve()          # the mandatory drain after a batch publisher
                break
            ops.open_keys(dpairs, "post_s_det")
            ops.solve()
            dr += 1
        rec = {"round": pround,
               "fibres_opened": len({k for k, _d, _s in pairs}),
               "driver_incidences": len(pairs),
               "drivers": len(drv),
               "new_graphs": ops.n_graphs() - g0,
               "nonzero_before": nz0, "nonzero_after": ops.n_nonzero(),
               "det_rounds": dr, "wall_s": round(time.time() - ts, 1)}
        ops.add_wall(time.time() - ts)
        recs.append(rec)
        ops.log(f"  post-S round {pround}: opened {rec['fibres_opened']} "
                f"fibres, +{rec['new_graphs']} graphs, nonzero "
                f"{nz0} -> {rec['nonzero_after']}, {dr} det rounds "
                f"({rec['wall_s']}s)")
        ops.save(pround)
    return recs


def inherit_nonzero(st):
    """Is a graph NONZERO AT DISCOVERY? (M-P4b, frontier event 1.)

    Module level so the predicate the two `absorb` branches use is the
    one a test can call. It rests on the same convention as
    `nonzero_driver_digests`: the ORACLE renders an INHERIT value as
    `str(Fraction)`, which is exactly `"0"` when the value is zero. An
    `unknown` graph has no value at discovery -- it becomes nonzero, if
    ever, through a `val` write, which is event 2.
    """
    return st[0] == "inherit" and st[1] != "0"


def nonzero_driver_digests(status, val):
    """The digests of every currently-NONZERO graph — the sweep driver set.

    Module-level so production and tests call the SAME function: review
    round 7 (finding 3) retired the test-side mirror + source-text pin,
    which pinned this body's text but could not see its dependencies.
    What still is not covered by calling this directly: the WRITERS of
    `status` and `val` (e.g. `_oracle` rendering an INHERIT value as
    `str(Fraction)`, which is "0" exactly when the value is zero — the
    fact the string comparison below rests on).

    `st[1]` is compared as a string to avoid re-parsing 9.8 M Fractions
    per scan at L = 11; UNKNOWN graphs are nonzero iff propagation has
    given them a nonzero value; ORACLE-zero graphs are never drivers.
    """
    outp = []
    for d, st in status.items():
        k = st[0]
        if k == "inherit":
            if st[1] != "0":
                outp.append(d)
        elif k == "unknown":
            v = val.get(d)
            if v is not None and v != 0:
                outp.append(d)
        # "zero" -> value 0, never nonzero
    return outp


def _eliminate(blocked, status, val, value_of, on_nonzero=None, publish=None):
    """PIPELINE.md Phase-S fallback: exact Gaussian elimination on the
    opened equations restricted to the undetermined unknowns.

    W-2 (I-5, D-23 finding 3): the rows are exactly the BLOCKED records —
    an equation with an undetermined member is parked under it by
    multi-watch and stays in RAM until it resolves, while every consumed
    record has all members valued (its restricted row is empty). The
    2026-08-31 rewrite's sequential warm of a 48 GB spill, and the legacy
    getf() path, are gone with the store. Rows in sorted fibre-key
    order, smallest-digest pivot (review 2026-08-01): pool completion
    order must not leak into which variables become pivots."""
    pivot_of = {}
    for fkey in sorted(blocked):
        digs, auts, rhs = blocked[fkey]
        row = {}
        acc = Fraction(rhs)
        for d, a in zip(iter_digs(digs), auts):
            v = value_of(d)
            if v is not None:
                acc -= v / a
            else:
                row[d] = row.get(d, Fraction(0)) + Fraction(1, a)
        for piv, (prow, prhs) in pivot_of.items():
            if piv in row:
                fac = row.pop(piv)
                for j, c in prow.items():
                    row[j] = row.get(j, Fraction(0)) - fac * c
                    if row[j] == 0:
                        del row[j]
                acc -= fac * prhs
        if not row:
            assert acc == 0, "inconsistent residual row"
            continue
        piv = min(row)
        fac = row.pop(piv)
        pivot_of[piv] = ({j: c / fac for j, c in row.items()},
                         acc / fac)
    changed = True
    while changed:
        changed = False
        for piv, (prow, prhs) in list(pivot_of.items()):
            if all(j in val for j in prow):
                v = prhs - sum(prow[j] * val[j] for j in prow)
                if publish is not None:
                    # M12-D.6 step 1: the ONE assignment to val (it wakes
                    # the watchers and fires the frontier event itself)
                    publish(piv, v)
                else:
                    val[piv] = v
                    if on_nonzero is not None and v != 0:
                        on_nonzero(piv)          # M-P4b: a nonzero EVENT
                del pivot_of[piv]
                changed = True


def _digest_chunk(rng):
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key

    dL = _G["dL_cert"]
    return {cert_digest(graph_key(dL.fgraphs[i])[0]): i for i in rng}


def main(L, sweeps, budget, procs, exhaust,
         dump_det=None, out_tag="", r0_budget=0,
         no_truth=False, emit=None, dump_state=None, stop_after=None,
         checkpoint=None, resume=None, sweep_sample=0,
         inject_values=None, record_stream=True, rulec=True,
         zero_registry=False, diag_unswept=False,
         post_s_sweep=False, post_s_global=False,
         shards=0, shard_dir=None, shard_procs=None, shard_kill=None,
         barrier_shas=False, shard_launcher="local", shard_nodes=1,
         shard_cpus=None, shard_threads_per_core=None, presat=False,
         presat_d0=False):
    # M12-D.2 (scientific_log/loop12_campaign/M12D2_PLAN.md): `shards`
    # > 0 runs round 0 and the sweeps in N shard processes through
    # `scripts/sharded.py` (the coordinator is this function). Sharded
    # mode is DEFER-equivalent; the residual solve of BARRIER_SOLVE_PROBE.md
    # is a separate opt-in (BOOTSTRAP_RULES_ELIMINATE_EACH_ROUND=1) in every
    # mode and is NOT sha-preserving at L = 11 (M12-D.4, 2026-09-11).
    # `barrier_shas` adds the per-barrier parity record to the artifact
    # in BOTH modes (output-only).
    # W-7 (owner, 2026-09-04): `rulec` and the dropped zero registry are
    # the DEFAULTS here too, so a programmatic caller and the CLI agree.
    # `record_stream` stays True — it is the one that certifies.
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.datasets import load_loop
    from bootstrap_rules.symmetry import graph_key

    t0 = time.time()

    # B-8a (scientific_log/barren_fibres/B8_DESIGN.md §4): `presat` skips,
    # in the sweeps, every candidate fibre that is PRE-SATISFIED at the
    # sweep's start (all known members valued, their sum the RHS = 0). It
    # is refused, before anything runs, wherever its argument fails:
    #   --shards / sharded modes     not built there
    #   --r0-budget                  round 0 must be complete, or a sweep
    #                                candidate's RHS need not be 0 (§1)
    #   DELTA_DRIVERS / BATCHED      the delta-driver invariant (a surveyed
    #                                driver's keys are all in `opened`) is
    #                                false under deferral; batched untested
    #   --budget <= 0                Phase S's rank-deficient exit argument
    #                                needs budget_pairs non-empty (§2.5)
    #   --diag-unswept               "must be 0" is false by design
    #   VERIFY_FRONTIER              compares the frontier to the global
    #                                rescan, but under --presat Phase P IS
    #                                the global rescan (below)
    # B-8b-1 (scientific_log/barren_fibres/B8b_DESIGN.md §4): `presat_d0`
    # brings Phase D0 back and tests round 0 against the D0 state. It IS
    # the pre-satisfaction skip extended to round 0, so it inherits every
    # --presat refusal above and needs --presat itself.
    if presat_d0 and not presat:
        raise SystemExit("--presat-d0 requires --presat; refuse "
                         "(B8b_DESIGN.md §4).")
    if presat_d0 and L >= 12:
        # review round 11 F7: pass 1 holds every round-0 key in a Python set
        # and D0 is ~28.7 M graphs at L = 12 (~296 M round-0 keys): not
        # feasible as built. Refused until a flat / owner-resident form or
        # a resource gate establishes it (NEXT_SESSION_B8b1.md §6: L = 12
        # is out of scope).
        raise SystemExit("--presat-d0 is not certified at L >= 12 (pass 1's "
                         "key set and D0 at that size); refuse "
                         "(B8b_DESIGN.md §6).")
    if presat:
        _why = None
        if shards:
            _why = "is not built for --shards"
        elif r0_budget:
            _why = "needs a complete round 0 (no --r0-budget)"
        elif _DELTA_DRIVERS:
            _why = "breaks the delta-driver invariant (unset " \
                   "BOOTSTRAP_RULES_DELTA_DRIVERS)"
        elif _BATCHED_SWEEP:
            _why = "is not built for BOOTSTRAP_RULES_BATCHED_SWEEP=1"
        elif budget <= 0:
            _why = "needs --budget >= 1 (Phase S's exit argument)"
        elif diag_unswept:
            _why = "makes --diag-unswept's 'must be 0' false by design"
        elif _VERIFY_FRONTIER:
            _why = "runs Phase P as the global rescan; unset " \
                   "BOOTSTRAP_RULES_VERIFY_FRONTIER"
        if _why:
            raise SystemExit(f"--presat {_why}; refuse (B8_DESIGN.md §4).")
    _G["presat"] = bool(presat)      # B-8a: workers inherit via fork

    # The run lock, before ANY state is touched — in particular before
    # the resume block, which truncates the record stream. Two resumes of
    # one checkpoint used to both validate and both truncate/append the
    # same stream (review round 5, finding 3, pre-existing). Both paths are
    # locked when they differ, because the stream a resume rewrites is
    # named by `--resume` while `--checkpoint` names what it writes.
    #
    # `<ckpt>.tmp` was a fixed name for the same reason — a second writer
    # would have interleaved into it. It is per-process now, and removed
    # at exit because a crash mid-save leaves 28 GB of it at L = 12.
    _ck_tmp = (Path(f"{checkpoint}.tmp-{os.uname().nodename}-{os.getpid()}")
               if checkpoint else None)
    # bound here, before the teardown closure can read it (round 8,
    # finding 2): a refusal during lock acquisition runs `atexit` while
    # the stream section below has not executed at all.
    stream_w = None
    import atexit

    _tear_pid = os.getpid()

    def _run_teardown():
        if os.getpid() != _tear_pid:        # never from a fork
            return
        # Round 8, finding 2, the sharper half: releasing the stream lock
        # while `stream_w` is still open lets interpreter cleanup flush
        # this run's buffer into an inode another resume has meanwhile
        # locked and opened. Close first, always.
        try:
            if stream_w is not None and not stream_w.closed:
                stream_w.close()
        except (OSError, ValueError):
            pass
        if _ck_tmp is not None:
            try:
                _ck_tmp.unlink()            # a name only this pid writes
            except OSError:
                pass
        _release_run_locks()

    # Registered BEFORE the first lock is taken (round 7, finding 3): a
    # failure between `os.open` and the registration used to leave a lock
    # nothing would ever release. Registered UNCONDITIONALLY, because the
    # record-stream lock below exists whenever there is a stream, with or
    # without a checkpoint.
    atexit.register(_run_teardown)
    if checkpoint or resume:
        _acquire_run_locks((checkpoint, resume))

    # M12-1: the loop-(L-1) dataset is parent state for the whole run
    # and it scales with the PREVIOUS loop's f-graph count, not with
    # fibres -- the term a per-fibre memory model hides. Measured by
    # RSS delta rather than by walking the objects: `sys.getsizeof` on
    # an FGraph misses everything nested inside it and undercounts this
    # block ~4x (checked at L = 9). Zero cost when MEMPROF is off.
    def _rss():
        if not _MEMPROF:
            return 0
        for ln in open("/proc/self/status"):
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) * 1024
        return 0

    _rss_pre = _rss()
    # review round 7, finding 1 (HIGH): the input fingerprint must identify
    # the object the run CONSUMES, not a pathname — round 6's fix stat()ed
    # the path long AFTER the load, leaving a window in which an atomic
    # replace makes the checkpoint record file B's identity while the run
    # holds file A (for packed input the mmap stays attached to A's inode
    # outright). Round 8 then killed the first repair attempt too: a
    # pre/post stat BRACKET around the load misses replace-and-replace-back
    # (A -> B before the open, B -> A before the post-stat: both stats see
    # A, the run read B). The only race-free identity is fstat OF THE OPEN
    # DESCRIPTOR the reader uses — so BOTH input paths now do exactly
    # that: packed from the mmapped fd, parquet by opening the descriptor
    # here and handing the file OBJECT to pyarrow (`load_loop(source=…)`).
    if _PACKED_INPUT:
        from packed_input import PACKED_DIR, PackedLoop
        _pk_path = PACKED_DIR / f"loop_{L - 1}.pkl0"
        if not _pk_path.exists():
            raise SystemExit(
                f"{_pk_path} missing — build it with\n"
                f"    python scripts/packed_input.py build {L - 1}")
        dlm1 = PackedLoop(_pk_path)
        _st_in = os.fstat(dlm1._fh.fileno())
        _in_fp = f"{_pk_path.name}:{_st_in.st_size}:{_st_in.st_mtime_ns}"
    else:
        from bootstrap_rules.datasets import DATA_DIR
        _pq_path = Path(DATA_DIR) / f"f_graph_{L - 1}.parquet"
        with open(_pq_path, "rb") as _pq_fh:
            _st_in = os.fstat(_pq_fh.fileno())
            # keep_rotation: the K1 embedding kernel reads the image's
            # plane-embedding rotation system (Dial-derived) on the pull
            # side. load_loop materializes fully before returning, so the
            # descriptor may close here.
            dlm1 = load_loop(L - 1, keep_rotation=True, source=_pq_fh)
        _in_fp = f"{_pq_path.name}:{_st_in.st_size}:{_st_in.st_mtime_ns}"
    # user-visible statement of what the fingerprint does and does not
    # cover (round 7: the limitation lived only in a source comment)
    print(f"  input identity: {_in_fp} — a CHANGE DETECTOR "
          f"(name:size:mtime_ns of the consumed file), not a content hash")
    # ---- M12-D.2: what sharded mode refuses, and the input bound by
    # CONTENT for the shards' tasks (plan section 2.4 / 2.5). Every
    # refusal names the reason; the shards then verify the same things.
    _shard_input = None
    if shards:
        import sharded as _shd
        _why = None
        if not _PACKED_INPUT:
            _why = "needs BOOTSTRAP_RULES_PACKED_INPUT=1 (every shard mmaps the whole input, F4)"
        elif not _FLAT_KNOWN:
            _why = "needs BOOTSTRAP_RULES_FLAT_KNOWN=1 (the known snapshot is the flat table)"
        elif _DELTA_DRIVERS:
            _why = "does not support BOOTSTRAP_RULES_DELTA_DRIVERS=1"
        elif _BATCHED_SWEEP:
            _why = "does not support BOOTSTRAP_RULES_BATCHED_SWEEP=1"
        elif _DEFER_SOLVE:
            _why = "makes BOOTSTRAP_RULES_DEFER_SOLVE meaningless (no per-batch drain); unset it"
        elif r0_budget:
            _why = "does not support --r0-budget"
        elif dump_state or stop_after or inject_values:
            _why = "does not support --dump-state / --stop-after / --inject-values"
        elif sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
            _why = "must not run under -O / PYTHONOPTIMIZE"
        elif shards < 1 or not shard_dir:
            _why = "needs --shards=N >= 1 and --shard-dir=PATH"
        if _why:
            raise SystemExit(f"--shards: sharded mode {_why}; refuse.")
        _sha_in, _n_in = _shd.sha256_fd(dlm1._fh.fileno())
        _shard_input = {"name": _pk_path.name, "sha256": _sha_in,
                        "bytes": _n_in,
                        # barrier_floor F-1: the digest index the shards
                        # mmap as `idx_prev`, bound by content too
                        "idx": _shd.bind_index(L - 1)}
        print(f"  SHARDED (M12-D.2): N = {shards}, shard dir {shard_dir}; "
              f"input bound by content sha256 {_sha_in[:16]} ({_n_in} B) "
              f"through the mmapped descriptor; residual solve at the "
              f"barriers {'ON' if _ELIMINATE_EACH_ROUND else 'off (DEFER-equivalent)'}; "
              f"launcher {shard_launcher}", flush=True)
    _ex = None
    _shard_kill_local = None
    _shard_kill_coord_early = None
    if shards and shard_kill:
        _ka, _kb = shard_kill.split(":", 1)
        if _ka == "coordinator":
            if not (_kb.startswith("s") and _kb.endswith(".B")):
                raise SystemExit(
                    "--shard-kill=coordinator:<step>: only a sweep's "
                    "step B (e.g. s1.B) is accepted -- there is no "
                    "checkpoint before the round-0 merge to recover "
                    "from (plan section 4.3)")
            _shard_kill_coord_early = _kb
        else:
            _shard_kill_local = (_ka, int(_kb))

    def _make_executor():
        import sharded as _shd
        return _shd.ShardExecutor(
            shard_dir, shards, shard_procs or max(1, procs // shards), L,
            os.environ.get("BOOTSTRAP_RULES_ENGINE", "pure"),
            {"rulec": bool(rulec), "rulec_member": False,
             "memprof": bool(_MEMPROF),
             # round 21 HIGH 1: the residual-solve opt-in is result-shaping
             # (checkpoint v16) and therefore part of the shard directory's
             # identity too -- a checkpoint written under one setting must
             # not resume against a directory made under the other
             "eliminate_each_round": bool(_ELIMINATE_EACH_ROUND)},
            _shard_input, _take_lock, _release_run_locks,
            resume=bool(resume), kill=_shard_kill_local,
            provenance=_G.get("provenance") or {},
            launcher=shard_launcher, srun_nodes=shard_nodes,
            srun_cpus=shard_cpus, srun_threads_per_core=shard_threads_per_core)
    # The records root is opened and HELD once for this run, by
    # `_hold_root()` below -- but only at the point where the run is
    # ENTITLED to it: a resume after its checkpoint header has passed
    # every acceptance test and declared a stream (review round 18: the
    # nineteenth instance was opening it before the checkpoint had been
    # read at all, so a missing or foreign checkpoint still opened -- and
    # a programmatic caller catching SystemExit still cached -- a root
    # the checkpoint never named), and a fresh run right before it
    # provisions its run directory. `--no-record-stream` never opens it.
    _rdfd = _rroot = None

    def _hold_root():
        nonlocal _rdfd, _rroot
        _rdfd, _rroot = _root_dfd()
        # round 17: the provenance learns the root from THIS capture --
        # the one descriptor the run holds -- and from nothing earlier
        if _G.get("provenance") is not None:
            _G["provenance"]["records_root"] = _rroot
        print(f"  record-stream root: {_rroot} (held)", flush=True)

    print(f"  artifact directory: {OUT}; record-stream root: "
          f"{'held once the checkpoint or the fresh run entitles this run to it' if record_stream else '(none: --no-record-stream)'}",
          flush=True)
    _rss_dlm1 = _rss()
    _G["dlm1"] = dlm1
    # M12-P: index by the 16-byte cert DIGEST, not by the cert tuple.
    # `datasets.cert_index` keys on the full nested tuple, which M12-1
    # measured at 4.76 KiB per entry -- 4.08 GiB for loop-10's 898,353
    # graphs, 46 % of the whole input block, and ~100 GiB at loop-11.
    # A digest-keyed dict is ~112 B/entry, so this is ~42x on that
    # structure. It is also close to time-neutral: hashing the big cert
    # tuple for the dict insert costs about what blake2b does, which is
    # why `cert_index` and `cert_digest(graph_key(fg)[0])` both measure
    # ~0.06 ms/graph.
    #
    # `datasets.cert_index` is left alone -- it is a shared cert->index
    # API with other callers (review, round 3). This is the pipeline's
    # own index.
    #
    # NB at L = 13 even 112 B/entry is 65 GiB over 620 M graphs; that
    # one wants a sorted digest array plus binary search -- which is what
    # the packed branch below uses since F-1.
    if _PACKED_INPUT:
        # the digests are already in the file, in graph order, and they
        # were written by the same cert_digest(graph_key(fg)[0]) this
        # branch would recompute -- so the whole startup sweep goes away
        # (53.5 s at L = 10, ~1,300 s projected at L = 12).
        # barrier_floor F-1 (2026-09-22): and the table itself is the
        # mmapped sorted sidecar `loop_<L-1>.idx` (built when absent,
        # bound to the packed file by its header), not a dict built here
        # -- 2.9 GiB / ~19 s at L = 12, 65 GiB at L = 13.
        from packed_input import PackedIndex, ensure_index
        _G["idx_prev"] = PackedIndex(ensure_index(L - 1), dlm1)
    else:
        _G["idx_prev"] = {cert_digest(graph_key(fg)[0]): i
                          for i, fg in enumerate(dlm1.fgraphs)}
    assert len(_G["idx_prev"]) == len(dlm1), \
        "cert digest collision across the loop-(L-1) dataset"
    _rss_idx = _rss()
    _input_bytes = {"baseline": _rss_pre,
                    "dlm1": _rss_dlm1 - _rss_pre,
                    "idx_prev": _rss_idx - _rss_dlm1,
                    "n_prev_fgraphs": len(dlm1)}
    if _MEMPROF:
        print(f"  MEMPROF input: baseline {_rss_pre/2**30:.2f} GiB, "
              f"load_loop({L-1}) +{_input_bytes['dlm1']/2**30:.2f}, "
              f"cert_index +{_input_bytes['idx_prev']/2**30:.2f} "
              f"over {len(dlm1):,} f-graphs = "
              f"{(_input_bytes['dlm1']+_input_bytes['idx_prev'])/1024/max(len(dlm1),1):.2f}"
              f" KiB/f-graph")
    # B-0 (scientific_log/pipeline_benchmark/PLAN.md): the phase timers
    # accounted for 38,266 s of the 82,486 s P(11) wall. `setup` is the
    # first of the five buckets that close that gap — timing only.
    setup_s = time.time() - t0

    graphs = {}       # digest -> packed spec bytes
    status = {}       # digest -> ("inherit", v)|("zero",)|("unknown",)
    val = {}          # digest -> solved Fraction (unknowns)
    surveys = {}      # digest -> packed orbit blob (K2(a))
    survey_sym = {}   # B-8a: digest -> u16 per-orbit sym (--presat only)

    # ---- W-2 (I-5, scientific_log/sweep_closure/POST_CAMPAIGN_PLAN.md;
    # design IDEAS.md §I-5 + notes.md D-23): THERE IS NO FIBRE STORE.
    # Until 2026-09-02 `fibres` mapped every opened key to its record
    # (or its spill offset) for the whole run — 593,651,114 entries and
    # ~63.6 GiB at L = 12 — 98.5 % of which existed only to be re-read
    # once by the certify pass. Now:
    #   opened   FlatDigestSet — every key ever dispatched (or, from W-3,
    #            served in closed form). Membership is all the sweeps and
    #            determination need; the state sha is the table's sorted
    #            keys (byte-identical to the dict's, D-23 finding 1).
    #   pending  key -> (digs, auts, rhs) absorbed, not yet solved
    #   blocked  key -> record parked under >= 2 unknowns (multi-watch)
    # A record is CONSUMED — written once to an append-only stream and
    # dropped from RAM — the moment solve() checks it (0 unknowns) or
    # solves with it (1 unknown). The stream (gate mode, default) is what
    # certify, --dump-state and content_sha walk in sorted-key order via
    # a numpy (key, offset) index built at that point; under
    # --no-record-stream (campaign mode) nothing is written, content_sha
    # and the uniform residual audit are reported as not computed, and
    # the certification statement says so.
    opened = FlatDigestSet()
    pending = {}
    blocked = {}
    rec_stats = {"consumed": 0, "parked_ever": 0, "blocked_peak": 0}
    # ---- W-4 (S-7 registry-side, scientific_log/sweep_closure): under
    # --no-zero-registry a graph the ORACLE decides ZERO at the moment of
    # discovery — `("zero",)` (pole-free non-planar square image) or
    # `("inherit", "0")` (its square image is a dataset graph with c = 0)
    # — is NOT registered: no `graphs[d]` spec, no `status[d]`, no
    # `disc[d]`, and its member slot is dropped from every equation
    # record it appears in (it contributes 0/a_i — exact). Its 16-byte
    # digest goes into `zero_known`, a flat table the workers' `known`
    # snapshot includes, so it is never re-materialized or re-ORACLEd
    # (members appear in ~5 fibres each; S-7's "not registering" would
    # otherwise cost ~5x re-canonicalization of the zero sector). Measured
    # share of the registry this removes: 60.4 / 68.2 / 73.1 / 76.21 % at
    # L = 9 / 10 / 11 / 12. What moves BY DESIGN: `content_sha` (records
    # lose slots), `status_sha` and `system_sha` (fewer registered graphs)
    # and the `graphs` state sha. What must NOT move: `values_sha` and
    # `--emit`, which are computed over registry ∪ zero_known in sorted
    # digest order with value 0 for the dropped set, the fibre keys /
    # `fibres` state sha, the discovery census (nonzero graphs only), and
    # every count of opened fibres. In truth mode every dropped graph is
    # compared against the shipped coefficient like any other.
    zero_known = FlatDigestSet()
    _zero_fresh = []          # dropped since the last publish_known()
    _zero_resume = [False]    # resume: fold the whole table in once
    drop_stats = {"dropped_graphs": 0, "dropped_slots": 0,
                  "empty_records": 0}
    import struct as _st
    # unique per run: concurrent jobs share DUST, a fixed name would
    # interleave writes (exactly what broke the first L=10 K2 pair,
    # jobs 23804695/96). PID alone is not unique across nodes (review)
    # — include job id + hostname.
    # M12-R (owner rule, 2026-08-16): checkpoint/resume. The checkpoint
    # references the stream by name and holds its offset, so a resumed
    # run must reopen THAT file — and truncate it back to the
    # checkpointed offset first, because a crash can leave bytes
    # written after the last checkpoint.
    _ck = _ck_fh = None
    # review round 19 (the twentieth instance): the inject-values
    # fingerprint and the result-shaping config tuple are built HERE, before
    # the resume header is read, because the header's loop / engine /
    # config acceptance tests need them and those tests must run before
    # the run holds its root or opens its stream.
    _inj_map, _inj_fp = None, None
    if inject_values:
        import hashlib as _hl
        _inj_map = {}
        for _ln, _l in enumerate(
                Path(inject_values).read_text().splitlines(), start=1):
            if not _l.strip():
                continue
            try:
                _hx, _vs = _l.split("\t")
                _d, _v = bytes.fromhex(_hx.strip()), Fraction(_vs.strip())
            except ValueError as _e:
                raise SystemExit(
                    f"--inject-values {inject_values}:{_ln}: malformed row "
                    f"({_l!r}) — expected '<hex digest>\\t<rational>' ({_e})")
            if _d in _inj_map and _inj_map[_d] != _v:
                raise SystemExit(
                    f"--inject-values {inject_values}:{_ln}: digest "
                    f"{_d.hex()[:12]} appears twice with different values "
                    f"({_inj_map[_d]} then {_v}) — refuse rather than pick")
            _inj_map[_d] = _v
        _inj_fp = _hl.blake2b(
            repr(sorted((_d.hex(), str(_v)) for _d, _v in _inj_map.items()))
            .encode(), digest_size=8).hexdigest()
    # M-P4b: `post_s_global` selects the driver set of a stage that is
    # RESULT-SHAPING at L = 12. The equivalence argument
    # (`post_s_closure/DESIGN.md` §2) says the two agree triple for
    # triple, and the frontier is checkpointed STATE while the global
    # rescan recomputes it -- so a resume that switched modes would take
    # its driver set from a different source. Refuse instead, as with
    # every other result-shaping switch.
    # v15 (M12-D.2, review round 19 finding 1): the four import-latched
    # kernel controls that change WHAT is computed, and the shard count,
    # join the result-shaping tuple -- a resume under a different kernel
    # selection or in the other execution mode is refused at the header.
    # M12-D.4 (review round 20 HIGH / D.4 round 1 HIGH 7): the LATCHED
    # values, not the environment re-read after import
    from bootstrap_rules import sideways_embed as _sw, embedding_cusp as _ec
    _kernel_env = (bool(_sw._ROT_NX), bool(_ec._CONN_NX),
                   bool(_K1_OFF), bool(_CHORD_OFF))
    _ck_cfg = (sweeps, budget, r0_budget, exhaust,
               no_truth, stop_after, sweep_sample, post_s_sweep, _inj_fp,
               _in_fp, post_s_global, _kernel_env, int(shards or 0),
               # v16 (M12-D.4): the residual solve at every barrier is
               # result-shaping at L = 11 (a different system, EXACT
               # values), so it is part of the identity
               bool(_ELIMINATE_EACH_ROUND),
               # v17 (2026-09-16): the M12-D.6 step-1 coordinator path. It is
               # sha-PRESERVING -- its gate proved that -- so this is not here
               # to protect the values. It is here because the two modes use
               # DIFFERENT SHARD ROLE AND STATE LAYOUTS, so a checkpoint whose
               # shard directory was written in one mode cannot be resumed in
               # the other; binding it makes that a legible refusal at the
               # header instead of a mismatched-format failure mid-merge.
               bool(_shd._STEP1) if shards else False,
               # v18 (B-8a): the pre-satisfaction skip
               bool(presat),
               # v19 (B-8b-1): Phase D0 and the round-0 test
               bool(presat_d0))

    if resume:
        import pickle
        # v10 (M-P4a): INTEGRITY-CHECK THE BODY BEFORE ACTING ON IT, and
        # -- review round 2, finding 1 -- check the OBJECT that is then
        # used, not a pathname that may be replaced between the two. One
        # descriptor is opened here and every subsequent read of the
        # checkpoint (trailer, body digest, header, body) goes through
        # it; the size comes from `fstat` on that descriptor. This is the
        # same lesson missing_four rounds 6-8 learned about the loop-(L-1)
        # input, applied to the checkpoint.
        try:
            _ck_fh = open(resume, "rb")
        except FileNotFoundError:
            raise SystemExit(f"--resume: no checkpoint at {resume}")
        _ck_size = os.fstat(_ck_fh.fileno()).st_size
        _ck_trailer = None
        if _ck_size > _CKPT_TRAILER_LEN:
            _ck_fh.seek(_ck_size - _CKPT_TRAILER_LEN)
            _t = _ck_fh.read(_CKPT_TRAILER_LEN)
            if _t[:len(_CKPT_MAGIC)] == _CKPT_MAGIC:
                _ck_trailer = _t[len(_CKPT_MAGIC):]
        if _ck_trailer is not None:
            _t0 = time.time()
            _got = _hash_prefix(_ck_fh,
                                _ck_size - _CKPT_TRAILER_LEN).digest()
            if _got != _ck_trailer:
                raise SystemExit(
                    f"--resume: {resume} fails its v{_CKPT_VERSION} "
                    f"integrity check (body digest {_got.hex()} vs "
                    f"trailer {_ck_trailer.hex()}). The file was "
                    f"modified or truncated after it was written; "
                    f"refuse rather than resume a mutated state. (The "
                    f"digest is unkeyed: it catches corruption, not an "
                    f"adversary who can recompute it.)")
            print(f"  checkpoint body integrity-checked "
                  f"({_ck_size / 1e9:.2f} "
                  f"GB, {time.time() - _t0:.0f}s, {_got.hex()[:16]})",
                  flush=True)
        _ck_fh.seek(0)
        _ck = pickle.load(_ck_fh)           # the HEADER only (round 13:
        # the body is streamed later, chunk by chunk, directly into the
        # live structures — never held twice in RAM), from the SAME
        # descriptor the digest covered
        # M-3: refuse a foreign format HERE, before anything is read from
        # the body or the record stream is truncated back. The version
        # lives in the module-level `_CKPT_VERSION` -- ONE definition,
        # because duplicating it once made this binary refuse a checkpoint
        # it had itself written. There is NO converter (owner decision,
        # 2026-09-04): a run holding an older checkpoint either finishes on
        # the binary that wrote it, or restarts.
        _ck_v = _ck.get("version")
        if _ck_v != _CKPT_VERSION:
            raise SystemExit(
                f"--resume: {resume} is a version-{_ck_v} checkpoint and "
                f"this binary writes/reads version {_CKPT_VERSION}. v8 "
                f"stores the opened/zero key SETS where v7 stored the raw "
                f"hash tables (M-3, sweep_closure/notes.md 2026-09-04), "
                f"v9 adds `post_s_sweep` to the result-shaping config "
                f"(review round 3, 2026-09-06), and v10 gives Phase P a "
                f"recovery point and integrity-checks the body and the "
                f"record-stream prefix (M-P4a, 2026-09-07); no converter "
                f"is shipped. Either resume with the commit that wrote "
                f"the checkpoint, or restart the run.")
        if _ck_trailer is None:
            raise SystemExit(
                f"--resume: {resume} declares version {_ck_v} but "
                f"carries no integrity trailer. Every v{_CKPT_VERSION} "
                f"checkpoint is written with one, so this file is "
                f"truncated, hand-edited, or was written by a binary "
                f"that claims the version without the format; refuse.")
    stream_path = stream_w = _stream_fh = None
    _stream_lock = None         # round 7: the lock on the STREAM
    _stream_dfd = None          # round 8: its directory, held open
    _stream_fh = None           # round 20: opened only once accepted
    # v10 (M-P4a): `h` is a rolling blake2b over every byte the stream has
    # ever carried. review round 7 (finding 6, pre-existing): the
    # checkpoint pinned the stream by basename, byte offset and
    # record count only, so a SAME-LENGTH mutation of a retained record
    # passed every check and silently altered `content_sha` and the
    # uniform residual audit. The digest is over the prefix the checkpoint
    # points at, and a resume re-hashes that prefix and carries the chain
    # on rather than starting a new one.
    stream_state = {"off": 0, "n": 0, "h": hashlib.blake2b(digest_size=16)}
    if _ck is not None:
        if bool(_ck.get("zero_registry", True)) != bool(zero_registry):
            raise SystemExit(
                f"--resume: checkpoint written with zero_registry="
                f"{_ck.get('zero_registry')} but this run has "
                f"{zero_registry} — a different registry; refuse.")
        if bool(_ck.get("record_stream", True)) != bool(record_stream):
            raise SystemExit(
                f"--resume: checkpoint written with record_stream="
                f"{_ck.get('record_stream')} but this run has "
                f"{record_stream} — the certification statement would "
                f"change mid-run; refuse.")
        # review round 19 (the twentieth instance): loop, engine and the
        # result-shaping config are accepted HERE, before the run is
        # entitled to hold its root or open its stream -- they used to be
        # checked after the stream had been locked and its prefix hashed.
        if _ck["L"] != L:
            raise SystemExit(
                f"--resume: {resume} is a checkpoint for loop "
                f"{_ck['L']}, not {L}; refuse.")
        _eng = os.environ.get("BOOTSTRAP_RULES_ENGINE", "pure")
        if _ck["engine"] != _eng:
            raise SystemExit(
                f"--resume: {resume} was written under engine "
                f"{_ck['engine']!r} and this run uses {_eng!r} — certs "
                f"are engine-specific (the packed-digest lesson); "
                f"refuse.")
        _cfg_ck = tuple(_ck["config"])
        if (_cfg_ck[:6] == _ck_cfg[:6] and len(_cfg_ck) == 11
                and _cfg_ck[6] == 0 and sweep_sample
                and _cfg_ck[7:] == _ck_cfg[7:]):
            # round 14: a checkpoint written WITHOUT sampling may be
            # resumed INTO a sampled rate leg (the reverse, or any other
            # mismatch, still refuses). Loud, because runs so made are
            # rate measurements, never certifications.
            print(f"  resume: sweep_sample 0 -> {sweep_sample} allowed "
                  f"(RATE MEASUREMENT leg on a full-state checkpoint)")
            _cfg_ck = _cfg_ck[:6] + (sweep_sample,) + _cfg_ck[7:]
        if _cfg_ck != _ck_cfg:
            raise SystemExit(
                f"--resume: the checkpoint was written under config "
                # the NAMES must track `_ck_cfg` field for field: the list
                # had drifted to 11 names for a 15-field tuple (missing the
                # kernel controls, the shard count, eliminate_each_round and
                # the step-1 mode), so a refusal printed two tuples a reader
                # could not line up against the labels
                f"(sweeps, budget, r0_budget, exhaust, no_truth, "
                f"stop_after, sweep_sample, post_s_sweep, "
                f"inject_values fingerprint, loop-{L-1} input "
                f"name:size:mtime, post_s_global, kernel_env, shards, "
                f"eliminate_each_round, shard_step1, presat, "
                f"presat_d0) = "
                f"{tuple(_ck['config'])} but "
                f"this command line gives {_ck_cfg}. A resume under a "
                f"different result-shaping config is a silently "
                f"different computation — refuse (round 13). `procs` "
                f"and output-only flags may differ.")
        if record_stream:
            # round 8, finding 3: these fields become a PATH, so they are
            # checked to be plain basenames before they do
            _check_stream_names(_ck.get("stream_dir"),
                                _ck.get("stream_name"), f"--resume: {resume}")
            # v13 (review round 13, finding 1): the root is an environment
            # input, so the checkpoint names the one its stream lives
            # under and a resume under any other is refused BEFORE a path
            # is built from the basename -- otherwise `stream_dir` would
            # be resolved in a namespace the checkpoint never identified,
            # and a prefix-matching file there would be truncated. The
            # field's PRESENCE needs no descriptor and is checked before
            # the hold (round 19); its VALUE is compared against the
            # name read back from the held descriptor.
            if "records_root" not in _ck:
                raise SystemExit(
                    f"--resume: {resume} declares version {_CKPT_VERSION} "
                    f"but carries no `records_root`; every "
                    f"v{_CKPT_VERSION} checkpoint records the root its "
                    f"stream lives under. Refuse.")
            # review round 3 (finding 4): reading this with a default let
            # a checkpoint that CLAIMS v11 silently disable record-stream
            # integrity. The writer always emits it, so its absence means
            # the file is not this format.
            if "stream_sha" not in _ck:
                raise SystemExit(
                    f"--resume: {resume} declares version "
                    f"{_CKPT_VERSION} and a record stream but carries no "
                    f"`stream_sha`. Every v{_CKPT_VERSION} checkpoint "
                    f"pins the digest of the stream prefix it "
                    f"authorises; refuse rather than resume unverified.")
            _s_sha = _ck["stream_sha"]
            if _s_sha is None:
                raise SystemExit(
                    f"--resume: {resume} was written with a record stream "
                    f"but its `stream_sha` is null; refuse rather than "
                    f"resume unverified.")
            # review round 20 (the twenty-first instance): everything the
            # resume ACQUIRES -- the root, the stream directory, the stream
            # lock, the stream itself -- is acquired by this function, which
            # `main()` calls only after the checkpoint has been accepted in
            # full: header, body structure, post-read digest, Phase-P fields
            # and frontier. Until round 20 it ran here, after the header
            # alone, so a correctly trailered checkpoint with a missing
            # `frontier` still held the root and `records.lock` before
            # refusing. The prefix is hashed here, under the lock,
            # immediately before the truncation that follows the call.
            def _acquire_resumed_stream():
                nonlocal _stream_dfd, _stream_lock, _stream_fh, stream_path, stream_state
                _hold_root()
                _root_now = _rroot                  # from the HELD descriptor
                if _ck["records_root"] != _root_now:
                    raise SystemExit(
                        f"--resume: checkpoint {resume} was written with its "
                        f"record stream under {_ck['records_root']}, and this "
                        f"run's record-stream root is {_root_now} "
                        f"(BOOTSTRAP_RULES_RECORDS_ROOT). A resume under a "
                        f"different root would open whatever "
                        f"{_ck['stream_dir']}/{_ck['stream_name']} means "
                        f"THERE -- a namespace the checkpoint never "
                        f"identified -- so refuse; resume with the root the "
                        f"checkpoint names.")
                stream_path = (Path(_rroot) / _ck["stream_dir"]
                               / _ck["stream_name"])
                try:                        # through the held root (round 14)
                    os.stat(f"{_ck['stream_dir']}/{_ck['stream_name']}",
                            dir_fd=_rdfd)
                    _stream_there = True
                except FileNotFoundError:
                    _stream_there = False
                if not _stream_there:
                    # round 13 (LOW): a completed run tears its stream down —
                    # a resume of a finished run must refuse legibly
                    raise SystemExit(
                        f"--resume: checkpoint {resume} references record "
                        f"stream {stream_path}, which no longer exists. A "
                        f"run that COMPLETED deletes its stream — this "
                        f"checkpoint is from a finished run and cannot be "
                        f"resumed.")
                # review round 1 (MEDIUM), and it was my own ordering bug: the
                # first version TRUNCATED here and hashed afterwards, so a
                # resume that then refused had already destroyed the bytes
                # written after the last checkpoint -- the very evidence
                # someone debugging a corrupt stream would want. Check first,
                # destroy second, which is what the comment above the
                # checkpoint trailer already claimed for the body.
                #
                # review round 2 (findings 1 and 5) pushed both halves further.
                # (1) The hash and the truncation ran through DIFFERENT opens
                # of the same name, so a replace between them truncated a file
                # nothing had checked: one `r+b` descriptor now serves the
                # digest, the truncation and every subsequent append.
                # (2) Truncation is destructive and was still happening before
                # the run had established it was ENTITLED to this checkpoint at
                # all -- wrong loop, wrong engine, wrong budget all destroyed
                # the crash suffix and only then refused. The truncation now
                # waits until after the config validation, far below; nothing
                # writes to the stream in between.
                #
                # review round 7 (finding 1) is the third turn of the same
                # screw. `<ckpt>.lock` guards the checkpoint's NAME, and this
                # line is where the run reaches the object it will actually
                # truncate — one that every copy, hard link and symlink of the
                # checkpoint reaches too, under the SAME `stream_dir`. So the
                # exclusion has to be taken here, on the stream, before it is
                # opened for writing at all.
                _stream_dfd = _open_stream_dir(stream_path.parent, dir_fd=_rdfd)
                _stream_lock = _acquire_stream_lock(_stream_dfd,
                                                    stream_path.parent)
                # round 8, finding 3: opened RELATIVE to the directory the
                # lock was taken in, so no second pathname resolution can
                # land the lock and the file in different directories.
                # round 9, finding 2: `O_NOFOLLOW` and a regular-file check,
                # because binding the DIRECTORY still let the LEAF escape —
                # a crashed run's `records.bin` replaced by a symlink out of
                # the locked directory would be locked in A and truncated in
                # B, which is round 8's finding one level down.
                _sfd = os.open(_STREAM_FILE_NAME, os.O_RDWR | os.O_NOFOLLOW,
                               dir_fd=_stream_dfd)
                import stat as _stat_mod
                _sst = os.fstat(_sfd)
                if not _stat_mod.S_ISREG(_sst.st_mode):
                    os.close(_sfd)
                    raise SystemExit(
                        f"--resume: {stream_path} is not a regular file; "
                        f"refuse rather than truncate whatever it is.")
                # Round 10 (finding 2): `O_NOFOLLOW` stops a SYMLINK and a
                # hard link walks straight past it — same inode, same mode,
                # a second name outside this run's directory that keeps the
                # bytes after we truncate and append through them. A stream
                # this run owns has exactly one name.
                if _sst.st_nlink != 1:
                    os.close(_sfd)
                    raise SystemExit(
                        f"--resume: {stream_path} has {_sst.st_nlink} links; "
                        f"a record stream this run owns has exactly one. "
                        f"Refuse rather than truncate a file that is also "
                        f"reachable under another name.")
                _stream_fh = os.fdopen(_sfd, "r+b")
                _t0 = time.time()
                _sh = _hash_prefix(_stream_fh, _ck["stream_off"])
                if _sh.hexdigest() != _s_sha:
                    raise SystemExit(
                        f"--resume: the record stream {stream_path} does not "
                        f"match the checkpoint's digest of its first "
                        f"{_ck['stream_off']} bytes ({_sh.hexdigest()} vs "
                        f"{_s_sha}). The retained records were modified after "
                        f"the checkpoint was written -- `content_sha` and the "
                        f"uniform residual audit would both be computed over "
                        f"a different stream; refuse.")
                print(f"  record-stream prefix integrity-checked "
                      f"({_ck['stream_off'] / 1e9:.2f} GB, "
                      f"{time.time() - _t0:.0f}s) — truncation deferred "
                      f"until every acceptance test has passed", flush=True)
                stream_state = {"off": _ck["stream_off"], "n": _ck["stream_n"],
                                "h": _sh}
    elif record_stream:
        # Round 10 (finding 3): successful runs now KEEP their empty
        # directory (round 9), so tag+job+host+pid is no longer unique
        # over time -- two programmatic `main()` calls in one process
        # collide deterministically, and pid reuse does it eventually
        # across processes. `mkdir` is exclusive, so the collision is a
        # hard refusal where there used to be a fresh start.
        # Round 11 (finding 2): the first repair, `monotonic_ns() % 10**9`,
        # made that PROBABILISTIC -- two calls exactly one second apart
        # produced one name. The guarantee now comes from the exclusive
        # `mkdir` itself: a collision is RETRIED with a fresh candidate
        # (untruncated monotonic ns plus a process-local sequence), and
        # nothing is removed to make room -- the one repair round 9
        # forbids. Sixty-four collisions in a row means something else
        # is wrong, and the run refuses rather than guesses.
        _base = [out_tag, os.environ.get("SLURM_JOB_ID"),
                 os.uname().nodename, str(os.getpid())]
        # a FRESH run provisions its root, explicitly, and holds it
        # (rounds 16 and 18)
        RECORDS_ROOT.mkdir(exist_ok=True)
        _hold_root()
        # review round 5 (finding 1): a run cannot safely delete a name in
        # a SHARED directory -- POSIX unlinks names, not inodes, so any
        # check-then-remove has a window, and round 4's rename-first
        # version merely moved it (and relocated a stranger's file on the
        # way). The fix is an exclusive NAMESPACE: `mkdir` fails if the
        # directory exists, so this run owns every name inside it, and the
        # file is created O_EXCL so a collision is an error rather than a
        # silent truncation. Teardown then unlinks inside its own
        # directory and LEAVES the directory (round 9).
        for _attempt in range(64):
            uniq = "-".join(filter(None, _base + [
                f"{time.monotonic_ns()}x{next(_STREAM_DIR_SEQ)}"]))
            stream_dir = Path(_rroot) / f"pipeline_records_L{L}_{uniq}"
            try:                        # exclusive by construction, and
                os.mkdir(stream_dir.name, dir_fd=_rdfd)   # under the HELD root
                break
            except FileExistsError:
                continue                # somebody's name; offer another
        else:
            raise SystemExit(
                f"record stream: 64 candidate run directories under "
                f"{_rroot} for tag {out_tag!r} already exist; "
                f"refusing to remove any of them (review round 9) -- "
                f"look at what is creating them.")
        # Round 7 (finding 1): the fresh run takes the stream lock too,
        # and not because it could lose a race to create the directory —
        # `mkdir` already settles that. It takes it so that a RESUME of
        # this run's checkpoint, from any copy of it, meets a held lock
        # while this run is still writing. `mkdir` succeeded, so this
        # cannot refuse; it establishes the token.
        _stream_dfd = _open_stream_dir(stream_dir, dir_fd=_rdfd)
        _stream_lock = _acquire_stream_lock(_stream_dfd, stream_dir)
        stream_path = stream_dir / _STREAM_FILE_NAME
        # "w+b", not "wb": every later reader of this stream reopens THIS
        # descriptor through `/proc/self/fd` rather than resolving the
        # name again (review round 3, finding 1), and a write-only fd can
        # be neither mmapped nor re-opened for reading.
        stream_w = os.fdopen(
            os.open(_STREAM_FILE_NAME, os.O_RDWR | os.O_CREAT | os.O_EXCL,
                    0o644, dir_fd=_stream_dfd),
            "w+b")

    def consume(key, rec):
        """A record leaves RAM: appended to the stream (gate mode)."""
        rec_stats["consumed"] += 1
        if stream_w is None:
            return
        digs, auts, rhs = rec
        n = len(auts)
        rb = rhs.encode()
        buf = (key + _st.pack("<I", n) + digs
               + _st.pack(f"<{n}Q", *auts)
               + _st.pack("<H", len(rb)) + rb)
        stream_w.write(buf)
        stream_state["h"].update(buf)      # v10: the prefix digest
        stream_state["off"] += len(buf)
        stream_state["n"] += 1

    def getrec(key):
        """A record still in RAM (pending or blocked), else None."""
        rec = pending.get(key)
        return rec if rec is not None else blocked.get(key)

    def _drop_stream():
        """Remove the record stream, inside the directory this run owns.

        The history is worth keeping, because it is three rounds of one
        lesson. Round 3: the teardown unlinked the PATHNAME with no check
        at all. Round 4: it compared `fstat(fd)` with `stat(name)` and
        then unlinked the name -- authorising inode A and removing
        whatever the name meant by then. Round 5: renaming to a
        "private" name first was worse, not better, because the rename
        itself relocates a stranger's file and the same race reappears at
        the new name.

        POSIX unlinks names, not inodes, so no sequence of syscalls makes
        this safe in a SHARED directory. What does make it safe is owning
        the namespace: v12 puts the stream in a directory created with
        `mkdir` (which fails if it exists) and the file is `O_EXCL`, so
        every name in there is this run's. Teardown checks the inode
        anyway -- belt and braces against a stale mount or a bug -- and
        unlinks through the held directory descriptor. It does NOT
        `rmdir`: round 9 (finding 1) showed that removing that name in
        the shared `data/` parent is the same defect one level up, and
        the empty directory is left instead.

        Round 7 (finding 1) added a `records.lock` beside the stream, in
        the same private directory. Round 8 (finding 2) then found the
        EIGHTH instance of the class in the order this function used:
        it released that lock FIRST and unlinked afterwards, so between
        the two a resume through a copied checkpoint could take the free
        lock and open a stream this run was about to delete underneath
        it. The retirement now happens entirely WHILE THE LOCK IS HELD --
        close, unlink `records.bin`, and only then release the lock --
        so "the lock is free" and "the stream exists" are
        never both true.
        """
        if stream_w is None:
            if _stream_lock is not None:
                _release_run_locks([_stream_lock])
            return
        try:
            _mine = os.fstat(stream_w.fileno())
        except OSError:
            _mine = None
        stream_w.close()
        _gone = False
        if _mine is not None:
            try:
                # bound to the directory OBJECT, not to a resolved path;
                # and not through a symlink (round 9, finding 2)
                _named = os.stat(_STREAM_FILE_NAME, dir_fd=_stream_dfd,
                                 follow_symlinks=False)
                if (_named.st_dev, _named.st_ino) == (_mine.st_dev,
                                                      _mine.st_ino):
                    os.unlink(_STREAM_FILE_NAME, dir_fd=_stream_dfd)
                    _gone = True
                else:
                    print(f"  record stream NOT deleted: {stream_path} "
                          f"names a different inode at teardown — left "
                          f"alone", flush=True)
            except FileNotFoundError:
                _gone = True            # already gone; nothing to remove
            except OSError as _e:
                print(f"  record stream not removed ({_e}); "
                      f"{stream_path.parent} left in place", flush=True)
        # only now: the stream is retired, so a lock taken after this
        # cannot find a stream to open
        if _stream_lock is not None:
            _release_run_locks([_stream_lock])
        # Round 9, finding 1 — the TENTH instance, and the one where the
        # answer is to STOP. This used to `os.rmdir(stream_path.parent)`
        # after releasing the lock: authorisation bound to the directory
        # OBJECT, destruction performed on whatever that NAME meant a
        # moment later. There is no `rmdir` of an inode in POSIX, and the
        # parent is `data/`, which this run does not own — so no ordering
        # of syscalls fixes it, exactly as rounds 4 and 5 established for
        # the file. **So the empty directory is LEFT.** Declining destroys
        # nothing; the alternative can destroy a stranger's directory to
        # save a `find` one-liner. The names are per-run and the
        # directories are empty, so they are clutter, not state.
        if _gone:
            # Round 10 (finding 1, the ELEVENTH instance) deleted the
            # `find -empty -delete` this used to recommend: `-empty`
            # authorises on one directory and `-delete` acts on whatever
            # the name means afterwards, which is the very race that
            # stopped this function calling `rmdir`. Recommending it
            # would have re-introduced the defect in the operator's
            # hands. The directories are EMPTY and cost an inode; remove
            # them by hand when no `P(L)` is running, if at all.
            print(f"  record stream removed; its now-empty directory "
                  f"{stream_path.parent} is LEFT IN PLACE — an `rmdir` "
                  f"here would resolve a name in a shared parent that "
                  f"nothing can bind to the directory this run held "
                  f"(review round 9). It is empty; leave it, or remove it "
                  f"by hand when nothing is running (NOT with an "
                  f"unsynchronised `find -empty -delete`, which is the "
                  f"same race one level out — round 10).", flush=True)
        try:
            os.close(_stream_dfd)
        except OSError:
            pass

    def _stream_reader():
        """A read-only file object on the SAME INODE as `stream_w`.

        review round 3 (finding 1): the resume binds the stream's identity
        to one descriptor for hashing, truncation and appending -- and
        then every later reader (`_stream_index`, `dump_s1_state`, the
        residual/`content_sha` pass) reopened the PATHNAME, so an atomic
        replacement between the appends and the certification would
        certify a different file than the one the run wrote.

        `/proc/self/fd/N` and NOT `os.dup(N)`: a dup shares the file
        OFFSET with the writer, so a reader would both start wherever the
        writer happens to be (measured: `dump_s1_state` read b"" because
        the writer sits at EOF) and move the writer's append position
        underneath it. The procfs magic link opens the same inode with a
        fresh file description -- verified here to keep the inode across
        an `os.replace` of the pathname, which is exactly the substitution
        this guards against. Linux-only, like the rest of this pipeline.
        """
        stream_w.flush()
        return open(f"/proc/self/fd/{stream_w.fileno()}", "rb")

    def _stream_index():
        """One sequential pass over the record stream -> (keys as one
        S16 numpy array, offsets as uint64), unsorted. The caller sorts.
        No Python object per record: 24 B per entry."""
        import numpy as np
        stream_w.flush()
        nrec = stream_state["n"]
        keys = np.empty(nrec, dtype="S16")
        offs = np.empty(nrec, dtype="<u8")
        if nrec == 0:
            return keys, offs
        import mmap as _mmap_mod
        with _stream_reader() as fh:
            mm = _mmap_mod.mmap(fh.fileno(), 0, access=_mmap_mod.ACCESS_READ)
            off = 0
            for i in range(nrec):
                keys[i] = mm[off:off + 16]
                offs[i] = off
                n, = _st.unpack_from("<I", mm, off + 16)
                pl = off + 20 + 24 * n
                ln, = _st.unpack_from("<H", mm, pl)
                off = pl + 2 + ln
            assert off == stream_state["off"], "stream index/offset drift"
            mm.close()
        return keys, offs

    def _read_stream_record(mm, off):
        n, = _st.unpack_from("<I", mm, off + 16)
        digs = mm[off + 20:off + 20 + 16 * n]
        auts = _st.unpack_from(f"<{n}Q", mm, off + 20 + 16 * n)
        pl = off + 20 + 24 * n
        ln, = _st.unpack_from("<H", mm, pl)
        return digs, auts, mm[pl + 2:pl + 2 + ln].decode()

    def flush_blocked_to_stream():
        """Before a sorted-key walk: every record not yet consumed (still
        blocked — undetermined members, i.e. --stop-after=r0 or an
        inconsistent run) is appended so the stream holds every opened
        record exactly once. `pending` must be empty (solve() drains)."""
        assert not pending, "pending records at a sorted-key walk"
        for k in sorted(blocked):
            consume(k, blocked[k])
        assert stream_state["n"] == len(opened), (
            f"record stream holds {stream_state['n']} records for "
            f"{len(opened)} opened keys")
    # B-0: the five buckets after `certify` are the previously untimed
    # serial blocks between the phases (setup, the state-sha prints, the
    # nonzero/unknown rescans, the spill drains, the final artifact).
    # Additive: nothing here changes what is computed, and `walls` enters
    # no sha.
    walls = {"pull": 0.0, "sweep": 0.0, "determine": 0.0,
             "solve": 0.0, "certify": 0.0,
             "setup": setup_s, "state_sha": 0.0, "nz_scan": 0.0,
             "finalize": 0.0, "post_s": 0.0,
             # B-0 fix (review 2026-08-10): the buckets are NOT a
             # partition. solve() runs INSIDE the pull window (the batch
             # loop drains per batch) and OUTSIDE the sweep/determine
             # ones. Attribute it by call site so `accounted` can be
             # computed exactly. (W-2: the record stream is written from
             # inside solve(), so it is inside the `solve` bucket.)
             "solve_in_phase": 0.0}
    in_phase = [False]      # True while a phase timer is open
    _diag_unswept = []      # --diag-unswept records (output-only)

    from contextlib import contextmanager, nullcontext

    @contextmanager
    def clock(bucket):
        _t = time.time()
        try:
            yield
        finally:
            walls[bucket] += time.time() - _t
    n_probes = {}        # S-4: dict-probe counts per bucket (additive)
    n_opened = {"round0": 0, "sweep": 0,
                "determine": 0, "post_s": 0, "post_s_det": 0}

    # ---- P-4c: incremental state shas. `_sha16` re-sorts every key on
    # every call, and it is called on `fibres` and `graphs` after round 0,
    # after every sweep and at det entry: 12 s at 10->9 and **324 s at
    # 11->10**, all of it one core with the rest of the node idle. The
    # key sets only ever GROW, so keep them sorted and let Timsort merge
    # the (already ascending) old run with the freshly sorted new one --
    # near-linear instead of n log n, and the digest is unchanged BY
    # CONSTRUCTION because the byte sequence fed to sha256 is identical.
    #
    # The tracked lists must contain EXACTLY the keys inserted since the
    # last call: both insertion sites are guarded against duplicates
    # (`if key in fibres: return`, `if d not in graphs`), which is what
    # makes that exact. review (2026-08-11) enumerated every store into
    # both dicts: three into `fibres` and two into `graphs`, of which the
    # true inserts were absorb's two and D0's (gone with W-1). W-2: the
    # fibre side no longer uses this path at all -- its sha is the flat
    # table's sorted export -- so only `graphs` is tracked here.
    # A future UNTRACKED insert would make the printed value silently
    # wrong while the four gated shas still pass, because they do not use
    # this path. BOOTSTRAP_RULES_VERIFY_SHA16=1 (read once at import, so
    # set it before the interpreter starts) is the cross-check.
    #
    # COST: the cache retains one pointer per key for the life of the
    # run -- 341 MB at 11->10 (0.26 % of that run's 128.8 GB peak) and
    # ~5.8 GiB projected at 12->11. That is a real regression on a
    # memory-bound path and is the price of the 1.9x; at 12 it should be
    # re-weighed against K2(d)'s planned certify restructure.
    _sorted_keys = {}
    _fresh_keys = {"graphs": []}

    def _sha16_incr(name, d):
        if name == "fibres":
            # W-2: the fibre keys live in the flat table; its sorted
            # export is the identical byte stream (no per-key Python
            # object retained — P-4c's cache was 5.8 GiB projected at 12)
            blob = d.sorted_keys_bytes()
            h = hashlib.sha256()
            for off in range(0, len(blob), 1 << 26):
                h.update(blob[off:off + (1 << 26)])
            out = h.hexdigest()[:16]
            if _VERIFY_SHA16:
                assert out == _sha16(list(d)), "flat fibres sha diverged"
            return out
        prev = _sorted_keys.get(name)
        fresh = _fresh_keys[name]
        if prev is None:
            keys = sorted(d)
        elif fresh:
            # IN PLACE. `prev + sorted(fresh)` allocated the whole merged
            # list while `prev` was still alive, doubling the transient
            # peak -- 0.6 GB at 11->10, ~11 GB projected at 12->11, on a
            # path the repo already documents as memory-bound (review,
            # 2026-08-11). extend+sort keeps one list. Timsort still sees
            # two ascending runs and gallops.
            keys = prev
            keys.extend(sorted(fresh))
            keys.sort()
        else:
            keys = prev
        _sorted_keys[name] = keys
        fresh.clear()
        h = hashlib.sha256()
        for x in keys:
            h.update(x)
        out = h.hexdigest()[:16]
        if _VERIFY_SHA16:
            # permanent cross-check against the reference, the role
            # canonical.py plays for engine_nauty. O(n log n), so it is
            # opt-in: BOOTSTRAP_RULES_VERIFY_SHA16=1
            ref = _sha16(d)
            assert out == ref and keys == sorted(d), (
                f"incremental state sha diverged on {name}: "
                f"{out} vs {ref}")
        return out

    # R1/R2 census bookkeeping: which phase first delivered each
    # graph (pure bookkeeping — outside every sha)
    disc = {}
    phase_tag = ["r0"]

    # M12-P step 3. `known` is monotone -- `graphs` only grows (W-1 removed
    # the one subtraction, D0's `d0_unverified`) -- so the flat table is
    # updated with the increment before each Pool rather than rebuilt,
    # which is what makes the INSERTS amortize to one per graph over the
    # whole run instead of one per graph per Pool (17 of them at L = 11).
    # `_flat_seen` is a cursor into `graphs`' insertion order, which CPython
    # guarantees; `islice` skips the prefix in C without materializing it --
    # but it does still CONSUME it (review, round 6), so the refresh stays
    # O(len(graphs)) in iterator steps. What the flat form removes is the
    # 17 key-set copies and hash-table rebuilds, not the 17 scans.
    _flat_known = FlatDigestSet() if _FLAT_KNOWN else None
    _flat_seen = [0]

    def _refuse_member(key, d):
        # M12-D.2 (review round 16, finding 6): completeness of a record --
        # every member registered, certified zero, or delivered by the
        # record itself -- is an ACCEPTANCE test, so it is a refusal, not
        # an `assert` that `python -O` strips. Before this it was the
        # assert "member neither known nor delivered".
        raise SystemExit(
            f"absorb: member {d.hex()[:12]} of fibre {key.hex()[:12]} is "
            f"neither registered, nor certified zero, nor delivered by the "
            f"record (registry {'on' if zero_registry else 'off'}, phase "
            f"{phase_tag[0]}); the record or its inserts are incomplete. "
            f"Refuse.")

    def register(rec):
        """M12-D.6 step 1 (plan v3 section 3.3, step 0): absorb's first
        half -- the key into `opened`, the members' registration and the
        dropped-zero normalisation -- WITHOUT the queue. -> the normalised
        (key, digs, auts, rhs), or None when the key was already opened."""
        key, digs, auts, rhs, specs, stats = rec
        if key in opened:
            return None
        opened.add(key)
        unv = False                      # any member unvalued NOW (step 1)
        if zero_registry:
            for d, sp in specs.items():
                if d not in graphs:
                    graphs[d] = sp
                    _fresh_keys["graphs"].append(d)
                    status[d] = tuple(stats[d])
                    disc[d] = phase_tag[0]
                    if _frontier_mode and inherit_nonzero(status[d]):
                        _became_nonzero(d)      # M-P4b, event 1
            for d in iter_digs(digs):
                if d not in graphs:
                    _refuse_member(key, d)
                if not unv and value_of(d) is None:
                    unv = True
        else:
            # W-4: classify the new members; register only the ones the
            # ORACLE could not decide zero; filter the record's slots
            for d, sp in specs.items():
                if d in graphs or d in zero_known:
                    continue
                st = tuple(stats[d])
                if st == ("zero",) or (st[0] == "inherit" and st[1] == "0"):
                    zero_known.add(d)
                    _zero_fresh.append(d)
                    drop_stats["dropped_graphs"] += 1
                else:
                    graphs[d] = sp
                    _fresh_keys["graphs"].append(d)
                    status[d] = st
                    disc[d] = phase_tag[0]
                    if _frontier_mode and inherit_nonzero(st):
                        _became_nonzero(d)      # M-P4b, event 1
            keep_d, keep_a = [], []
            for d, a in zip(iter_digs(digs), auts):
                if d in zero_known:
                    drop_stats["dropped_slots"] += 1
                    continue
                if d not in graphs:
                    _refuse_member(key, d)
                keep_d.append(d)
                keep_a.append(a)
                if not unv and value_of(d) is None:
                    unv = True
            if len(keep_a) != len(auts):
                digs, auts = b"".join(keep_d), tuple(keep_a)
                if not keep_a:
                    drop_stats["empty_records"] += 1
        register.unvalued = unv          # read by the barrier merge only
        return key, digs, auts, rhs

    def enqueue(key, norm):
        """absorb's second half: the normalised record into `pending` and
        the propagation queue."""
        _k, digs, auts, rhs = norm
        pending[key] = (digs, auts, rhs)      # digs = packed bytes
        solve_queue.append(key)

    def absorb(rec):
        norm = register(rec)
        if norm is not None:
            enqueue(norm[0], norm)

    def publish_known():
        """Put the current `graphs` key set in `_G` for the pool about to
        be forked. Same membership either way; the flat form just holds
        no Python object per digest for a probe to incref."""
        if _flat_known is None:
            _G["known"] = frozenset(graphs) | set(zero_known)
            return
        if len(graphs) > _flat_seen[0]:
            _flat_known.update(list(islice(iter(graphs), _flat_seen[0],
                                           None)))
            _flat_seen[0] = len(graphs)
        if _zero_resume[0]:
            _flat_known.update(zero_known)      # lazy table iteration
            _zero_resume[0] = False
        if _zero_fresh:
            _flat_known.update(_zero_fresh)     # W-4: dropped = known
            _zero_fresh.clear()
        _G["known"] = _flat_known

    # P-6: `value_of` built a NEW Fraction on every call — parsing
    # `st[1]` from scratch for every inherit graph, every time — and it
    # is called from `solve` (376 s at L = 11), the certification
    # comparison, `--emit` and the census. `Fraction` is immutable and
    # is only ever used by value here (no identity test, no mutation),
    # so one object per DISTINCT coefficient string is the same object
    # semantically. The cache is O(distinct values), not O(graphs) —
    # 9 strings at L = 9 — so it costs nothing at L = 12 either.
    _vcache = {}
    _ZERO = Fraction(0)

    def value_of(d):
        st = status[d]
        if st[0] == "inherit":
            v = _vcache.get(st[1])
            if v is None:
                v = _vcache[st[1]] = Fraction(st[1])
            return v
        if st[0] == "zero":
            return _ZERO
        return val.get(d)

    from collections import deque
    solve_queue = deque()
    watch = {}          # digest -> [fibre keys waiting on it]

    # ---- M-P4b: the Phase-P FRONTIER (`post_s_closure/DESIGN.md` §2) ----
    # Phase P's driver set is "every nonzero graph holding an unopened
    # fibre". At the exit of Phase D every nonzero graph is CLOSED (the
    # dry-round argument, measured 0 at L = 8..11 by `--diag-unswept`), so
    # from that moment the only graphs that can qualify are the ones that
    # BECOME nonzero afterwards. `frontier` collects exactly those, and
    # the stage drives on it instead of re-surveying all 35.5 M nonzero
    # graphs per round (review round 3, findings 2 and 3).
    #
    # The gate is off until the Phase-D exit, so the millions of
    # valuations Phase D itself makes are not accumulated; the
    # initialiser at that exit is `set()` -- EXCEPT under
    # `--sweep-sample`, where the dry-round test reports on a sample and
    # the base case does not hold (DESIGN.md §3 case C, measured: 10,256
    # of 10,265 unclosed at L = 9).
    #
    # The events are the two ways a graph becomes nonzero, and they are
    # the ONLY two, because `status` and `val` are write-once and are
    # assigned at five sites in this file (DESIGN.md §4):
    #   1. `absorb` registers a new graph with INHERIT != 0;
    #   2. a nonzero `val[d]` is written -- `solve`, `_eliminate`,
    #      `--inject-values`.
    frontier = set()
    _frontier_on = [False]      # armed at the Phase-D exit
    # B-8a: under --presat the frontier's base case (every Phase-D nonzero
    # graph CLOSED) is false by design -- deferred keys stay open -- so
    # Phase P drives on the GLOBAL nonzero set every round, which re-offers
    # every deferred key to the test each round (B8_DESIGN.md §2.5)
    _frontier_mode = post_s_sweep and not post_s_global and not presat

    def _became_nonzero(d):
        if _frontier_on[0]:
            frontier.add(d)

    # ---- M12-1 (scientific_log/loop12_campaign): per-structure memory
    # accounting. `maxrss` is one number for the whole run; the
    # distributed design (M12-D) needs to know, per structure, how many
    # bytes it costs, whether it scales with FIBRES or with GRAPHS or
    # with neither, and whether a shard would own it or merely
    # reference it.
    #
    # OWNED vs SHARED is the whole point and is stated per structure
    # rather than inferred. `graphs[d]`, `status[d]`, `disc[d]`,
    # `surveys[d]` and `val[d]` are five dicts over the SAME digest
    # objects: the first insert allocates the bytes object, the rest
    # store a pointer. Counting the key bytes five times would inflate
    # the total ~5x and would give M12-D exactly the wrong answer about
    # what a shard holds. Likewise `parked`, `resident`, `_sorted_keys`
    # and `watch`'s lists all reference fibre keys owned by `fibres`.
    #
    # Additive: enters no sha and nothing in the pipeline reads it. NOT
    # "print-only" -- the artifact gains `memprof` and `input_bytes`
    # fields, and `_input_bytes` is written (as zeros) even when MEMPROF
    # is off (review, round 3). The four gated shas are neutral; the
    # artifact is not. Opt-in because the sampling walks the structures.
    #
    # SAMPLING CAVEAT: `sample_bytes` takes the FIRST <=512 entries and
    # dicts iterate in insertion order, so before the certify rehydrate
    # the `fibres` mean over-weights already-spilled int offsets. review
    # bounded that at ~57 MiB worst case at L = 11. At the post-rehydrate
    # peak -- which is the row every extrapolation uses -- the rehydrate
    # has turned every value back into a tuple, so the bias cannot
    # apply there.
    _memprof_log = []

    # M12-P/M12-4 follow-up: the WORKERS' memory, which every projection in
    # this programme has ignored. At L = 11 the job-level MaxRSS is 53.6 GiB
    # against a 20.92 GiB parent, so the pool holds 32.7 GiB -- MORE than the
    # parent -- and nothing has measured it, because `maxrss_gb` is
    # RUSAGE_SELF and `memprof` samples at phase BOUNDARIES, where the pool
    # has already been torn down.
    #
    # A sampler thread is the only way to see it: it walks /proc for direct
    # children while the phases are running. Enters no sha, touches no
    # pipeline state, and only runs under MEMPROF.
    #
    # IT SUMS **PSS**, NOT RSS, AND THE FIRST VERSION SUMMED RSS -- which is
    # wrong by an order of magnitude and was measured to be: at L = 11 it
    # reported 542.12 GiB against SLURM's cgroup figure of 52.5 for the whole
    # job (job 23946705). Every worker is a fork of the parent and shares
    # almost all of its pages, so summing RSS counts each shared page once per
    # process -- 38 times here. PSS ("proportional set size") divides each
    # page by the number of processes mapping it, so PSS sums correctly across
    # a process tree and is directly comparable to the cgroup total. The
    # parent's own PSS is sampled too, so `total` should reconcile with SLURM.
    _wrss = {"peak_pss": 0, "peak_rss_sum": 0, "parent_pss": 0,
             "nproc": 0, "phase": "", "samples": 0, "unreadable": 0,
             "worker_private": 0, "worker_private_dirty": 0,
             "worker_shared": 0, "parent_private_dirty": 0,
             "private_phase": "", "private_nproc": 0,
             "at_pss_peak_private": 0}

    # M12-P step 3. PSS alone cannot answer the question this sampler was
    # built for. It divides each page by the number of processes mapping
    # it, so with 39 processes 38/39 of everything the PARENT shares is
    # attributed to the worker column -- a perfectly copy-on-write-clean
    # run still shows most of the parent's pages as "worker PSS" (a reviewer's
    # control: an idle forked child off a 525 MiB parent reports 262 MiB
    # of Pss). PSS still sums correctly across the tree, so it stays as
    # the reconciliation against the cgroup figure; but the quantity that
    # answers "how much did this worker un-share by writing" is
    # Private_Dirty, and Shared_* is what stayed shared. Both reviewers
    # asked for this split, and both rejected reporting it through the
    # result path -- that path is the bottleneck P-7 identified, so this
    # stays out-of-band in the sampler thread.
    _SMAPS = ("Pss", "Private_Clean", "Private_Dirty",
              "Shared_Clean", "Shared_Dirty")

    def _smaps_of(pid):
        """The _SMAPS fields in bytes, or None if unreadable."""
        out = dict.fromkeys(_SMAPS, 0)
        try:
            with open(f"/proc/{pid}/smaps_rollup") as fh:
                for ln in fh:
                    k, _, rest = ln.partition(":")
                    if k in out:
                        out[k] = int(rest.split()[0]) * 1024
        except (OSError, IndexError, ValueError):
            return None
        return out

    def _pss_of(pid):
        """PSS in bytes, or None when smaps_rollup is unavailable."""
        s = _smaps_of(pid)
        return None if s is None else s["Pss"]

    def _sample_workers(stop_ev):
        while not stop_ev.is_set():
            _sample_workers_once()
            stop_ev.wait(2.0)

    def _sample_workers_once():
        """One sample of every direct child (M12-D.2 gate 4: also called
        SYNCHRONOUSLY at the end of a pool phase while the workers are
        still alive, because a 2 s cadence misses a sub-second phase)."""
        me = os.getpid()
        if True:
            pss = rss = nproc = 0
            bad = 0
            parts = {}
            try:
                kids = []
                for d in os.listdir("/proc"):
                    if not d.isdigit():
                        continue
                    try:
                        with open(f"/proc/{d}/stat") as fh:
                            if int(fh.read().split()[3]) != me:
                                continue
                    except (OSError, IndexError, ValueError):
                        continue
                    kids.append(d)
                wmax = 0
                for d in kids:
                    s = _smaps_of(d)
                    if s is None:
                        bad += 1
                        continue
                    # M12-D.2 gate 4: the maximum of ONE worker's
                    # Private_Dirty, per phase -- the quantity a shard's
                    # sampler reports, so the two are comparable
                    wmax = max(wmax, s["Private_Dirty"])
                    pss += s["Pss"]
                    for f in _SMAPS[1:]:
                        parts[f] = parts.get(f, 0) + s[f]
                    try:
                        with open(f"/proc/{d}/statm") as fh:
                            rss += int(fh.read().split()[1]) * 4096
                    except (OSError, IndexError, ValueError):
                        pass
                    nproc += 1
            except OSError:
                pass
            _wrss["samples"] += 1
            if bad == 0 and nproc:
                _byph = _wrss.setdefault("worker_max_private_dirty_by_phase",
                                         {})
                if wmax > _byph.get(phase_tag[0], 0):
                    _byph[phase_tag[0]] = wmax
            priv = (parts.get("Private_Dirty", 0)
                    + parts.get("Private_Clean", 0))
            if pss > _wrss["peak_pss"]:
                pme = _smaps_of(me) or {}
                _wrss.update(peak_pss=pss, peak_rss_sum=rss, nproc=nproc,
                             phase=phase_tag[0], unreadable=bad,
                             parent_pss=pme.get("Pss", 0),
                             at_pss_peak_private=priv)
            # The private figures take their OWN maximum, not the value at
            # the PSS peak (review, round 6): PSS is dominated by the
            # parent's shared pages divided 39 ways, so its peak is not
            # where the workers' private footprint peaks, and reporting
            # one at the other's instant would be a third instrument
            # reading a fourth quantity. `at_pss_peak_private` is kept so
            # the two can be compared rather than confused.
            if priv > _wrss["worker_private"]:
                pme = _smaps_of(me) or {}
                _wrss.update(worker_private=priv,
                             worker_private_dirty=parts.get(
                                 "Private_Dirty", 0),
                             worker_shared=parts.get("Shared_Clean", 0)
                             + parts.get("Shared_Dirty", 0),
                             private_phase=phase_tag[0],
                             private_nproc=nproc,
                             parent_private_dirty=pme.get(
                                 "Private_Dirty", 0))

    _wrss_stop = None
    if _MEMPROF:
        import threading
        _wrss_stop = threading.Event()
        _wrss_thread = threading.Thread(target=_sample_workers,
                                        args=(_wrss_stop,), daemon=True)
        _wrss_thread.start()

    def memprof(tag):
        if not _MEMPROF:
            return
        import sys as _sys
        vm = {}
        for ln in open("/proc/self/status"):
            if ln.startswith(("VmRSS:", "VmHWM:")):
                vm[ln.split(":")[0]] = int(ln.split()[1]) * 1024

        def sample_bytes(it, n, per_entry):
            """Mean owned bytes/entry over <=512 entries, x n."""
            if not n:
                return 0
            k = 0
            tot = 0
            for x in it:
                tot += per_entry(x)
                k += 1
                if k >= 512:
                    break
            return int(tot / k * n)

        rows = []

        def d_row(name, d, scales, owns_key, val_bytes):
            n = len(d)
            box = _sys.getsizeof(d)
            own = sample_bytes(d.items(), n,
                               lambda kv: ((_sys.getsizeof(kv[0])
                                            if owns_key else 0)
                                           + val_bytes(kv[1])))
            rows.append((name, n, box, own, scales,
                         "own-key" if owns_key else "ref-key"))

        _sz = _sys.getsizeof
        # fibres owns the fibre-key objects; every other fibre-keyed
        # structure references them
        d_row("pending", pending, "fibres", True,
              lambda v: _sz(v) + _sz(v[0]) + _sz(v[1]) + _sz(v[2]))
        d_row("blocked", blocked, "fibres", True,
              lambda v: _sz(v) + _sz(v[0]) + _sz(v[1]) + _sz(v[2]))
        # graphs owns the digest objects; status/disc/surveys/val ref
        d_row("graphs", graphs, "graphs", True, _sz)
        d_row("status", status, "graphs", False, _sz)
        d_row("disc", disc, "graphs", False, lambda v: 0)   # interned
        d_row("surveys", surveys, "graphs", False, _sz)
        d_row("val", val, "graphs", False, _sz)
        d_row("watch", watch, "graphs", False,
              lambda v: _sz(v))                             # elems ref
        # _G["known"] is a persistent frozenset over ~every graph digest
        # by pre-certify -- box-only, since `graphs` owns the digests,
        # but ~0.25 GiB at L = 11, and the first version of this
        # instrument omitted it entirely (review, round 3), understating
        # the graph-scaled term by 6-7 %.
        for name, obj, scales in (("opened", opened, "fibres"),
                                  ("zero_known", zero_known, "graphs"),
                                  ("solve_queue", solve_queue, "fibres"),
                                  ('_G["known"]', _G.get("known") or (),
                                   "graphs"),
                                  ("_vcache", _vcache, "values")):
            # a FlatDigestSet keeps its entries in one bytearray, which
            # `getsizeof` does not see through — count the table, or the
            # flag would look like it made 512 MiB vanish rather than
            # move it out of the fork's way
            box = _sz(obj) + (obj.nbytes() if hasattr(obj, "nbytes") else 0)
            rows.append((name, len(obj), box, 0, scales, "ref"))
        for k in ("graphs",):
            lst = _sorted_keys.get(k)
            rows.append((f"_sorted_keys[{k}]", len(lst) if lst else 0,
                         _sz(lst) if lst is not None else 0, 0,
                         k, "ref"))
        # the INPUT: loop-(L-1) data, from the RSS deltas measured at
        # load time (see _input_bytes). Scales with neither fibres nor
        # discovered graphs -- it scales with the PREVIOUS loop's
        # f-graph count, which is the term a per-fibre model hides, and
        # it is the one structure a shard cannot simply split by fibre
        # key.
        for name in ("dlm1", "idx_prev"):
            rows.append((f"_G[{name}]", _input_bytes["n_prev_fgraphs"],
                         0, _input_bytes[name], "loop-(L-1)", "own"))
        rows.append(("interpreter+imports", 0, 0,
                     _input_bytes["baseline"], "constant", "own"))

        acc = sum(r[2] + r[3] for r in rows)
        print(f"  MEMPROF {tag}: VmRSS {vm.get('VmRSS', 0)/2**30:.2f} "
              f"VmHWM {vm.get('VmHWM', 0)/2**30:.2f} GiB; "
              f"accounted {acc/2**30:.2f} "
              f"({100*acc/max(vm.get('VmRSS', 1), 1):.0f} % of RSS)")
        for name, n, box, own, scales, kind in rows:
            if box + own < 2**20:
                continue
            print(f"    {name:22s} n={n:>12,} box={box/2**20:>9.1f} MiB "
                  f"own={own/2**20:>10.1f} MiB  ~{scales:11s} {kind}")
        _memprof_log.append({"tag": tag,
                             "rss": vm.get("VmRSS", 0),
                             "hwm": vm.get("VmHWM", 0),
                             "rows": [{"name": r[0], "n": r[1],
                                       "box": r[2], "own": r[3],
                                       "scales": r[4], "kind": r[5]}
                                      for r in rows]})

    def _residual_solve(where):
        """PROBE: exact elimination on the parked residual, then re-drain
        the watchers of every graph it valued so the parked records are
        consumed exactly as a substitution-found value would consume
        them (`_eliminate` itself only writes `val`)."""
        _t = time.time()
        _before = set(val)
        _eliminate(blocked, status, val, value_of, publish=publish_value)
        _new = [d for d in val if d not in _before]
        solve()                     # the mandatory drain
        _nnz = sum(1 for d in _new if val[d] != 0)
        print(f"  {where}: RESIDUAL SOLVE valued {len(_new)} graph(s) "
              f"({_nnz} nonzero) from "
              f"{len(blocked)} parked equation(s) left, "
              f"{time.time() - _t:.1f}s", flush=True)
        return len(_new), _nnz

    # M12-D.2: `iter_status_and_zero` / `values_sha` are defined HERE,
    # before round 0, because the per-barrier parity record
    # (--barrier-shas) needs `values_sha()` at the round-0 boundary.
    # Moved verbatim from the Phase-S section; nothing else changed.
    def iter_status_and_zero():
        """(digest, status | None) over registry ∪ zero_known in sorted
        digest order — None marks a W-4-dropped (certified-zero) graph.
        Sliced from the raw sorted blob, never through numpy `S16`
        elements (those strip trailing NULs)."""
        sk = sorted(status)
        if zero_registry or not len(zero_known):
            for d in sk:
                yield d, status[d]
            return
        zb = zero_known.sorted_keys_bytes()
        nz_ = len(zb)
        j = 0
        for d in sk:
            while j < nz_:
                z = zb[j:j + 16]
                if z < d:
                    yield z, None
                    j += 16
                else:
                    break
            yield d, status[d]
        while j < nz_:
            yield zb[j:j + 16], None
            j += 16

    def values_sha():
        # P-6: `str(value_of(d))` round-tripped every inherit graph
        # through a Fraction — parse then re-format — to reproduce the
        # string it started from: `st[1]` is `str(Fraction)` at both
        # writers, and `str(Fraction(s)) == s` for such an s. 9.8 M
        # parses per call at L = 11, and the call happens three times
        # (det entry, det exit, the artifact). The byte stream fed to
        # sha256 is unchanged, which the four gated shas verify.
        h = hashlib.sha256()
        for d, st in iter_status_and_zero():
            h.update(d)
            if st is None or st[0] == "zero":
                h.update(b"0")            # str(Fraction(0)); W-4 dropped
            elif st[0] == "inherit":
                h.update(st[1].encode())
            else:
                h.update(str(val.get(d)).encode())
        return h.hexdigest()[:16]

    def publish_value(d, v):
        """M12-D.6 step 1: THE assignment to `val` -- write-once with
        equality on a repeat (a disagreement is a refusal: the system is
        consistent, so two equations valuing one digest agree), the
        frontier event, and the watchers of `d` onto the queue. Every
        batch publisher (the residual solve, the determination fallback,
        Phase P's elimination, --inject-values, the barrier proposals)
        must be followed by a `solve()` drain. -> True iff newly valued."""
        old = val.get(d)
        if old is not None:
            if old != v:
                raise SystemExit(f"publish_value: {d.hex()[:12]} is valued "
                                 f"{old}, a second source says {v}; the "
                                 f"system is inconsistent or a shard "
                                 f"proposed a wrong value. Refuse.")
            return False
        val[d] = v
        if _frontier_mode and v != 0:
            _became_nonzero(d)              # M-P4b, event 2
        for k2 in watch.pop(d, []):
            solve_queue.append(k2)
        return True

    def solve():
        """Event-driven exact propagation (multi-watch): a blocked
        equation is parked under EVERY currently-unknown member and
        reprocessed when any of them resolves — fixpoint-equivalent
        to full passes (one-watch is not: a resolution of a
        non-watched unknown would be missed), near-linear in
        practice."""
        ts = time.time()
        while solve_queue:
            key = solve_queue.popleft()
            rec = pending.pop(key, None)
            if rec is None:
                rec = blocked.get(key)
                if rec is None:
                    # re-fired from a watch list after it was already
                    # consumed: the old code re-checked a fully-known
                    # fibre here (acc == 0), a no-op on the state
                    continue
            digs, auts, rhs = rec
            acc = Fraction(rhs)
            unknown, coef = None, Fraction(0)
            unknowns = []
            for d, a in zip(iter_digs(digs), auts):
                v = value_of(d)
                if v is not None:
                    acc -= v / a
                else:
                    if unknown is None or unknown == d:
                        unknown = d
                        coef += Fraction(1, a)
                    if not unknowns or unknowns[-1] != d:
                        unknowns.append(d)
            distinct = set(unknowns)
            if len(distinct) > 1:
                if key not in blocked:
                    blocked[key] = rec       # parked -> stays in RAM
                    rec_stats["parked_ever"] += 1
                    if len(blocked) > rec_stats["blocked_peak"]:
                        rec_stats["blocked_peak"] = len(blocked)
                for d in distinct:
                    watch.setdefault(d, []).append(key)
                continue
            if unknown is None:
                assert acc == 0, f"inconsistent fibre {key.hex()[:8]}"
            else:
                publish_value(unknown, acc / coef)
            blocked.pop(key, None)
            consume(key, rec)
        _el = time.time() - ts
        walls["solve"] += _el
        if in_phase[0]:
            walls["solve_in_phase"] += _el

    def survey(digest_list, pool):
        jobs = [(d, graphs[d]) for d in digest_list
                if d not in surveys]
        for res in pool.imap_unordered(_survey_job, jobs, chunksize=16):
            surveys[res[0]] = res[1]
            if presat:
                # B-8a: filled together with `surveys`, so a driver never
                # has one without the other (neither is checkpointed)
                survey_sym[res[0]] = res[2]

    def open_keys(pairs, pool, bucket):
        """Dispatch one fibre-open per fresh key, STREAMING.

        P-4b (scientific_log/python_performance): this used to build the
        whole dedup dict and then `list(seen.values())` before handing
        anything to the pool, so every worker sat idle through a
        parent-only pass over every (key, owner, dtspec) triple — 23 s
        of one-core work at 10->9 with 37 cores reserved, and it grows
        with the fibre count (32.8 M at 11->10). Feeding `imap_unordered`
        a generator instead lets the first chunk dispatch immediately and
        overlaps the rest of the dedup with the workers.

        Identical task SET, identical dispatch order, so nothing about
        what is computed changes: `opened` only ever grows with keys
        this generator already yielded, which `seen` dedups anyway, so
        the concurrent `key not in opened` test cannot exclude a key the
        list version would have included. (W-2: `opened` is a
        FlatDigestSet; a probe racing a rehash can at worst MISS, which
        yields a redundant task that `absorb` dedups — the same safety
        net the dict had.)

        TWO INVARIANTS MAKE THAT TRUE, and neither is testable — the
        generator runs in the pool's `_handle_tasks` THREAD, so it reads
        `fibres` and `graphs` while the main thread's `absorb()` writes
        them:

          1. nothing may insert a NEW key into `opened` except
             `absorb()`, and only the key of a job this generator
             dispatched (W-2 restatement; nothing else writes the
             table at all);
          2. every writer of `status` must set `graphs[d]` BEFORE
             `status[d]`, since `d` reaches this generator via
             `nonzero_digests()` / `undet`, which read `status`.

        Break either and the dispatched set changes silently. Verified
        against every writer, review 2026-08-11.
        """
        seen = set()
        n_probe = [0]        # S-4: how many `key not in opened` probes

        def _tasks():
            for key, d, spec in pairs:
                n_probe[0] += 1
                if key not in opened and key not in seen:
                    seen.add(key)
                    yield (key, graphs[d], spec)

        for rec, st in pool.imap_unordered(_open_job, _tasks(),
                                           chunksize=8):
            add_kpath(st)
            absorb(rec)
        n_opened[bucket] += len(seen)
        n_probes[bucket] = n_probes.get(bucket, 0) + n_probe[0]
        return seen

    def dump_s1_state(phase="post-s1"):
        """D1a (scientific_log/early_solve): deterministic dump of the
        full post-s1 state — every opened fibre's equation (members +
        auts + rhs), every graph's oracle status, discovery tag and
        propagation value. Canonical orders everywhere (sorted fibre
        keys / digests / member pairs, exactly content_sha's
        canonicalization): the in-RAM member order and the spill file
        order follow pool completion and MUST NOT leak into the dump —
        two internally-deterministic runs produce byte-identical
        files. Read-only on all pipeline state.

        M12-D (round 10): `phase="post-r0"` writes the same format at
        the round-0 boundary instead — the boundary whose cut the
        shard-traffic replay could not see. Only the summary label and
        the prints change; the reader is unchanged."""
        ts = time.time()
        assert stream_w is not None, "--dump-state needs the record stream"
        assert zero_registry, ("--dump-state under --no-zero-registry: the "
                               "GRAPHS section would omit the dropped set")
        # review round 1 (HIGH): the dump must NOT flush the blocked
        # records into the persistent stream — the run continues after a
        # post-s1 / post-r0 dump, those records are still live, and a
        # later consume (or the final certify's flush) would write them a
        # second time. The blocked records are merged from RAM instead:
        # stream ∩ blocked = ∅ (a record is in the stream iff consumed,
        # and consumption removes it from `blocked`), `pending` is empty.
        assert not pending, "pending records at a --dump-state boundary"
        import numpy as np
        keys, offs = _stream_index()
        order = np.argsort(keys, kind="stable")
        assert stream_state["n"] + len(blocked) == len(opened), (
            "stream + blocked != opened at the dump")
        bkeys = sorted(blocked)
        # sequential-read the stream once into RAM (the K2 lesson:
        # random-order reads on DUST are ~600 us/record); slicing the
        # in-RAM blob per sorted key is then cheap
        with _stream_reader() as _sfh:          # the held inode
            blob = _sfh.read()
        h = hashlib.sha256()

        def _merged():
            bi = 0
            for i in order:
                off = int(offs[i])
                key = blob[off:off + 16]
                while bi < len(bkeys) and bkeys[bi] < key:
                    yield bkeys[bi], blocked[bkeys[bi]]
                    bi += 1
                yield key, _read_stream_record(blob, off)
            while bi < len(bkeys):
                yield bkeys[bi], blocked[bkeys[bi]]
                bi += 1

        with open(dump_state, "wb") as fh:
            def w(b):
                h.update(b)
                fh.write(b)
            w(b"S1DUMP01")
            w(_st.pack("<Q", len(opened)))
            for key, (digs, auts, rhs_s) in _merged():
                rhs = rhs_s.encode()
                pairs = sorted(zip(iter_digs(digs), auts))
                w(_st.pack("<B", len(key)))
                w(key)
                w(_st.pack("<I", len(pairs)))
                for d, a in pairs:
                    w(d)
                    w(_st.pack("<Q", a))
                w(_st.pack("<H", len(rhs)))
                w(rhs)
            del blob
            w(b"GRAPHS--")
            w(_st.pack("<Q", len(status)))
            for d in sorted(status):
                st = repr(status[d]).encode()
                tag = disc.get(d, "?").encode()
                v = value_of(d)
                vs = ("?" if v is None else str(v)).encode()
                w(d)
                w(_st.pack("<H", len(st)))
                w(st)
                w(_st.pack("<B", len(tag)))
                w(tag)
                w(_st.pack("<H", len(vs)))
                w(vs)
        dump_sha = h.hexdigest()
        # side summary: the s1-boundary censuses the D1a gate compares
        from collections import Counter as _C
        by_tag = _C(disc.values())
        nz_known, unk_status, unk_valued, undet = _C(), _C(), _C(), _C()
        for d, st in status.items():
            tag = disc.get(d, "?")
            v = value_of(d)
            if v is not None and v != 0:
                nz_known[tag] += 1
            if st[0] == "unknown":
                unk_status[tag] += 1
                if d in val:
                    unk_valued[tag] += 1
                else:
                    undet[tag] += 1
        hv = hashlib.sha256()
        for d in sorted(status):
            hv.update(d)
            hv.update(str(value_of(d)).encode())
        summary = {
            "loop": L, "phase": phase,
            "config": {"sweeps": sweeps, "budget": budget,
                       "r0_budget": r0_budget, "exhaust": exhaust,
                       "procs": procs,
                       "engine": os.environ.get(
                           "BOOTSTRAP_RULES_ENGINE", "pure")},
            "fibres": len(opened), "graphs": len(status),
            "state_shas": {"fibres": _sha16_incr("fibres", opened),
                           "graphs": _sha16_incr("graphs", graphs),
                           "values": hv.hexdigest()[:16]},
            "discovered_by_tag": dict(by_tag),
            "nonzero_value_known_by_tag": dict(nz_known),
            "K_prop_s1": sum(nz_known.values()),
            "unknown_status_by_tag": dict(unk_status),
            "unknown_status_valued_by_tag": dict(unk_valued),
            "undetermined_by_tag": dict(undet),
            "dump_sha256": dump_sha,
            "dump_bytes": os.path.getsize(dump_state),
            "dump_wall_s": round(time.time() - ts, 1),
        }
        Path(str(dump_state) + ".json").write_text(
            json.dumps(summary, indent=1))
        print(f"  {phase} dump -> {dump_state} "
              f"({summary['dump_bytes'] / 1e9:.2f} GB, "
              f"{summary['dump_wall_s']:.0f}s) sha256 {dump_sha}")
        print(f"  {phase} summary: K_prop {summary['K_prop_s1']}, "
              f"nonzero by tag {dict(nz_known)}, undetermined "
              f"{sum(undet.values())}")

    # ---- M12-R: checkpoint/resume (owner rule 2026-08-16 — no long run
    # may be submitted without one; a crash or TIMEOUT must not lose the
    # run, which job 23982683's 12-h margin made concrete). A checkpoint
    # is written at every consistency boundary the pipeline already has:
    # after each round-0 batch drain, at each sweep top, after each
    # determination-round drain. Atomic (tmp + rename, fsync'd, spill
    # fsync'd first), latest-only. Everything NOT in the checkpoint is
    # rebuilt deterministically on resume: `_sorted_keys`/`_fresh_keys`
    # (next _sha16_incr does a full sort), `_flat_known`/`_flat_seen`
    # (publish_known re-inserts every graph on its first refresh),
    # `_vcache`, `surveys` (per-sweep recomputed), `solve_queue` (empty
    # at every boundary by construction — solve() runs to fixpoint
    # before each save). The four shas are all computed from sorted
    # state, so insertion-order differences across a resume are
    # invisible to them.
    kpath = {"embed": [0, 0.0], "walk": [0, 0.0], "chord": [0, 0.0],
             "fcchord": [0, 0.0], "rulec": [0, 0.0]}
    kpath_by_phase = {}     # W-3: the same counters per discovery phase
    # M-3 (2026-09-04): v8 writes the opened/zero key SETS instead of the
    # raw hash tables (see `_save_ckpt`). A v7 file carries
    # `opened_buf`/`zero_buf` sections this reader does not know, so a
    # cross-version resume is refused with a message rather than an
    # assertion — there is no converter, by decision.
    _ck_count = [0]
    _fresh_ref = [0]      # cumulative fresh of the in-progress sweep
    # round 13 (HIGH): the result-shaping config is serialized and
    # validated on resume — a mid-run resume with a different budget or
    # stopping rule would be a silently different computation. `procs`
    # is deliberately whitelisted (the counts are proc-independent,
    # eleven proc-sweep legs on record) and so are the output-only
    # flags (out_tag, emit, dump_det, dump_state, checkpoint path).
    # W-1: the D0 pair left the tuple (there is no D0 to configure), hence
    # the checkpoint version bump — a v4 checkpoint would carry a
    # different config shape and must refuse.
    # review round 3, finding 1 (HIGH): `post_s_sweep` is RESULT-SHAPING at
    # L = 12 (it is what discovers the four), so it belongs in the config
    # tuple. Without it an operator could resume a Phase-P checkpoint
    # without the flag and silently ship the OLD, incomplete closure with
    # only argv revealing the switch. The version bump makes a pre-Phase-P
    # checkpoint refuse rather than be reinterpreted.
    # review round 4, finding 1 (HIGH): `inject_values` mutates `val`, so it
    # is result-shaping too, and it was NOT in the identity -- a pre-
    # injection checkpoint could be resumed without its injection file, or
    # with a different one, and both passed validation. The PATH is not
    # enough (a file can change in place), so the identity carries a digest
    # of the PARSED mapping. Added to v9 now rather than needing a v10.
    #
    # review round 5 corrected the first attempt, which hashed the RAW sorted
    # LINES. That was not canonical (hex case, spacing, `1/2` vs `2/4` and
    # redundant duplicate rows all changed the fingerprint, refusing
    # legitimate resumes) and it left a TOCTOU window, because the file was
    # fingerprinted here and re-read hours later at determination entry.
    # Parse ONCE into a canonical {digest bytes: Fraction}, fingerprint THAT,
    # reject conflicting duplicates at parse time, and let determination use
    # this same immutable object rather than the file.
    # review round 6, finding 1 (HIGH): the SAME CLASS one level further out
    # -- the loop-(L-1) INPUT is mutable external content (data/f_graphs is
    # a symlink outside git) and was not in the checkpoint identity at all.
    # Replace or rebuild the parquet between checkpoint and resume and the
    # run mixes A's restored equations with B's freshly-read coefficients,
    # under an identical config tuple.
    #
    # Fingerprint = (name, size, mtime_ns) of the file actually read. That
    # is a CHANGE DETECTOR, not a content hash: it catches the realistic
    # failure (someone rebuilds the dataset) and would not catch two files
    # that collide on all three — which `cp -p`, `rsync -t`, a snapshot
    # restore or a same-sized fixed-width edit with preserved timestamps
    # can all produce without an adversary. Hashing a 215 MB parquet on
    # every start is not worth it; say what this does and does not cover
    # rather than imply more (the startup log now says it too).
    # review round 7, finding 1 (HIGH): round 6's version of this stat()ed
    # the PATHNAME here — long after the dataset was loaded — so a replace
    # during startup fingerprinted a file the run never read. `_in_fp` is
    # now captured AT THE LOAD SITE, bound to the consumed object (fstat
    # of the packed mmap's fd; a bracketed, inode-checked stat pair around
    # the parquet load). Nothing to compute here any more.
    # (the result-shaping config tuple is built ABOVE the resume header
    # now -- review round 19 -- so that a checkpoint's loop, engine and
    # config can be refused before the run holds any root or stream)
    _det_dump_ref = [None]      # set by the determination section
    _post_s_ref = [[]]          # set by the after-S sweep (v10)

    # T0.2: [last save's wall clock, last save's state size, skipped,
    #        written, last save's phase]
    _ck_cad = [None, 0, 0, 0, None]

    def _save_ckpt(phase, next_lo=0, s_done=0, det_done=0,
                   sweep_nz=None, before=(0, 0), post_s_done=0):
        if not checkpoint:
            return
        # ---- T0.2 cadence gate. `opened`/`graphs`/`blocked` are the three
        # containers the image is made of, so their total entry count is the
        # cheapest honest proxy for "has the state moved". A save is skipped
        # only when BOTH tests say no; the first save of a run always runs.
        # A PHASE TRANSITION IS NEVER SKIPPED. Without this a crash could
        # cost a whole phase: resuming is always correct, but resuming into
        # the middle of the previous phase redoes all of it. Honouring every
        # change of `phase` costs one save per transition (there are ~6 in a
        # run) and buys the invariant "a crash loses at most one phase".
        _coarse = _CKPT_COARSE_PHASE.get(phase, phase)
        if (_CKPT_MIN_S or _CKPT_MIN_DELTA) and _ck_cad[0] is not None \
                and _coarse == _ck_cad[4] and phase not in _CKPT_NEVER_SKIP:
            # The proxy must see DETERMINATION progress, which fills values in
            # for keys that already exist: without len(val) the count is flat
            # through the whole det phase and the delta test never fires
            # there -- precisely the phase the item is aimed at.
            _sz = len(opened) + len(graphs) + len(blocked) + len(val)
            _dt = time.monotonic() - _ck_cad[0]
            _dd = abs(_sz - _ck_cad[1]) / float(_ck_cad[1] or 1)
            _due = ((_CKPT_MIN_S > 0 and _dt >= _CKPT_MIN_S)
                    or (_CKPT_MIN_DELTA > 0 and _dd >= _CKPT_MIN_DELTA))
            if not _due:
                _ck_cad[2] += 1
                return
        import pickle
        _t = time.time()
        _ck_cad[0] = time.monotonic()
        _ck_cad[1] = len(opened) + len(graphs) + len(blocked) + len(val)
        _ck_cad[3] += 1
        _ck_cad[4] = _CKPT_COARSE_PHASE.get(phase, phase)
        assert not pending, "checkpoint with unsolved pending records"
        if stream_w is not None:
            stream_w.flush()
            os.fsync(stream_w.fileno())
        tmp = _ck_tmp                   # per-process; see the run lock
        with open(tmp, "wb") as _raw_fh:
            fh = _HashingWriter(_raw_fh, hashlib.blake2b(digest_size=16))
            pickle.dump({
                "version": _CKPT_VERSION, "L": L,
                "engine": os.environ.get("BOOTSTRAP_RULES_ENGINE",
                                         "pure"),
                "config": _ck_cfg,
                "phase": phase, "next_lo": next_lo, "s_done": s_done,
                "det_done": det_done, "before": before,
                "fresh_so_far": _fresh_ref[0],
                "record_stream": bool(record_stream),
                "stream_name": stream_path.name if stream_path else None,
                # v12: the run-private directory the stream lives in
                "stream_dir": (stream_path.parent.name
                               if stream_path else None),
                # v13: and the root it lives under, so a resume with a
                # different BOOTSTRAP_RULES_RECORDS_ROOT is refused rather
                # than opening whatever that basename means elsewhere
                "records_root": _rroot,     # from the held descriptor
                "stream_off": stream_state["off"],
                "stream_n": stream_state["n"],
                # v10: the digest of exactly those `stream_off` bytes
                "stream_sha": (stream_state["h"].hexdigest()
                               if stream_w is not None else None),
                # v10 (M-P4a): Phase P's recovery point. `post_s_done` is
                # the number of COMPLETED rounds; the log rides along so a
                # resumed run's artifact still carries the rounds it did
                # before the crash (the `det_dump` precedent).
                "post_s_done": post_s_done,
                "post_s_log": list(_post_s_ref[0]),
                # v11 (M-P4b): the frontier is STATE, not a cache -- a
                # resume that started Phase P with an empty one would
                # skip the stage's work in silence. Every save from the
                # Phase-D exit onward carries it, which is why v10
                # checkpoints are refused rather than read with a
                # default.
                "frontier": sorted(frontier),
                # v15 (M12-D.2): the sharded coordinator's merge records --
                # the artifact's ledger is built from THESE, never read
                # back by pathname (review round 19, finding 2); None in a
                # single-node run, whose config tuple says shards = 0
                "shard_merges": (_ex.ledger() if _ex is not None
                                 else None),
                "rec_stats": dict(rec_stats),
                # round 8 (LOW): the diagnostic records survive a resume,
                # so a det resume neither loses a taken end_of_D reading
                # nor claims one that was never taken (output-only; read
                # with .get, so older v9 checkpoints stay resumable)
                "diag_unswept": list(_diag_unswept),
                "zero_registry": bool(zero_registry),
                "drop_stats": dict(drop_stats),
                "n_opened": n_opened, "kpath": kpath,
                "walls": {k: round(v, 3) for k, v in walls.items()},
                "phase_tag": phase_tag[0],
                "det_dump": _det_dump_ref[0],
                # round 15: informational, printed on a mismatched
                # resume — batching is sha-gated equivalent, but a rate
                # measured across a silent schedule change is not
                # reproducible from checkpoint metadata alone
                "batched_sweep": _BATCHED_SWEEP,
                # W-3: informational like batched_sweep — the served
                # records are byte-identical to opened ones (gated), so
                # a resume across the flag is sha-equivalent but its
                # kernel accounting is not comparable
                "rulec": bool(rulec),
            }, fh, protocol=4)
            # round 13 (HIGH): the big structures are streamed in chunks
            # with a fresh pickle per chunk — `pickle.dump` memoizes
            # every object it sees, and one monolithic dump of ~296 M
            # fibre entries would hold tens of GiB of memo before a
            # byte reaches the disk. Per-chunk memo is bounded.
            def _chunks(it, n=500_000):
                buf = []
                for x in it:
                    buf.append(x)
                    if len(buf) >= n:
                        yield buf
                        buf = []
                if buf:
                    yield buf
            # W-2: the opened-key set goes out without a per-key Python
            # object, the blocked records as items.
            # M-3 (2026-09-04, checkpoint v8): what goes out is the
            # SORTED KEYS, not the raw hash table. Measured at the L = 12
            # round-0 boundary: the raw table was 17.18 of a 28.43 GB
            # checkpoint (60.4 %), and **43.8 % of every file was empty
            # slots** at 27.6 % load. The keys are 4.74 GB, so this is
            # 12.4 GB per save at L = 12 — the sizing of
            # `loop13_programme/IMPROVEMENTS.md` item B, which prices the
            # current policy at hundreds of TB for L = 13. The table
            # CAPACITY is carried so the resume reallocates the same
            # shape and the next `_grow` lands where it would have.
            _tbl_b = _key_b = 0
            _manifest = []          # v14: every body section, in order

            def _emit(name, buf):
                _manifest.append(name)
                pickle.dump((name, buf), fh, protocol=4)

            _nb, _nn, _chs = opened.sorted_keys_chunks()
            _tbl_b += _nb
            _key_b += 16 * _nn
            _emit("opened_keys_meta", (_nb, _nn))
            for _c in _chs:
                _emit("opened_keys", _c)
            _nb, _nn, _chs = zero_known.sorted_keys_chunks()
            _tbl_b += _nb
            _key_b += 16 * _nn
            _emit("zero_keys_meta", (_nb, _nn))
            for _c in _chs:
                _emit("zero_keys", _c)
            for name, obj in (("blocked", blocked), ("graphs", graphs),
                              ("status", status), ("val", val),
                              ("disc", disc), ("watch", watch)):
                for buf in _chunks(iter(obj.items())):
                    _emit(name, buf)
            for name, obj in (("sweep_nz#", sweep_nz or []),):
                for buf in _chunks(iter(obj)):
                    _emit(name, buf)
            # v14: the manifest is the last section before the end marker;
            # it is inside the trailer-hashed body, and a reader compares
            # the sequence it actually read against it
            pickle.dump(("__manifest__", list(_manifest)), fh, protocol=4)
            pickle.dump(("__end__", None), fh, protocol=4)
            # v10: the body's own digest, after every byte of it and
            # outside the pickle stream, so a reader that ignores the
            # trailer still parses the file
            _raw_fh.write(_CKPT_MAGIC + fh.h.digest())
            _raw_fh.flush()
            os.fsync(_raw_fh.fileno())
        os.replace(tmp, checkpoint)
        # round 13 (HIGH): fsync the DIRECTORY too — without it the
        # rename itself can vanish in a node crash, and the log would
        # still say "checkpoint #N"
        _dfd = os.open(os.path.dirname(os.path.abspath(checkpoint))
                       or ".", os.O_RDONLY)
        os.fsync(_dfd)
        os.close(_dfd)
        _ck_count[0] += 1
        # M-3: report what v8 saved over v7 at THIS save — the two flat
        # tables' raw capacity against their key sets. It is the number
        # `IMPROVEMENTS.md` item B is sized on, and quoting it per save
        # is how the L = 12/13 legs get it without a separate probe.
        _sav = (_tbl_b - _key_b) / 1e9
        print(f"  checkpoint #{_ck_count[0]} -> {checkpoint} ({phase}, "
              f"{os.path.getsize(checkpoint) / 1e9:.2f} GB, "
              f"{time.time() - _t:.0f}s; key sets {_key_b / 1e9:.3f} GB "
              f"vs raw tables {_tbl_b / 1e9:.3f} GB, v8 saves "
              f"{_sav:.3f} GB)", flush=True)
        # test hook for the kill-and-resume gate: die like SIGKILL
        # (no teardown, spill left behind) right after the Nth save
        if os.environ.get("BOOTSTRAP_RULES_CKPT_EXIT_AFTER") == \
                str(_ck_count[0]):
            print(f"  CKPT_EXIT_AFTER: simulated crash after "
                  f"checkpoint #{_ck_count[0]}", flush=True)
            os._exit(3)

    _resume_phase = None
    _resume_lo = _resume_s = _resume_det = _resume_post_s = 0
    _resume_post_s_log = []
    _resume_frontier = []
    _resume_shard_merges = []
    _resume_det_dump = None
    _resume_nz = []
    _resume_before = (0, 0)
    _ck_fresh0 = 0
    if _ck is not None:
        # review round 7 (finding 8, pre-existing): these were `assert`s,
        # so under `python -O` the loop and engine refusals VANISHED while
        # the config/registry/stream refusals beside them (SystemExit)
        # stayed -- a resume under the wrong engine would have run.
        # v10 converts them.
        # (version, loop, engine and config were accepted in the HEADER
        # region, before any root or stream was held -- review round 19; a
        # "belt and braces" re-check of the same `_ck` object here was
        # tautological and is gone -- round 20)
        # (The record stream is NOT truncated here. review round 2 moved
        # the truncation behind the config check; round 3 (finding 3)
        # pointed out that a corrupt body, a missing v11 field or an
        # invalid frontier still destroyed the crash suffix and only then
        # refused. It now happens at the END of this block, after every
        # acceptance test has passed.)
        # stream the body straight into the live structures — one chunk
        # in flight at a time, digests interned so a digest shared
        # across graphs/status/val/disc/watch is one object again
        import pickle
        _intern = {}
        _si = _intern.setdefault
        # review round 1 (HIGH): the flat tables are filled chunk by chunk
        # AS THEY ARE READ — allocated once from their meta record, never
        # accumulated in a list and copied (that was 2x 19 GB at L = 12)
        # M-3 (v8): the flat tables are REBUILT from their sorted keys —
        # allocated once at the checkpointed capacity, then filled chunk
        # by chunk as they are read. `_ob_meta` holds (capacity bytes,
        # key count) so the fill can be checked against both.
        _ob_meta = _zb_meta = None
        _ob_seen = [0]
        _zb_seen = [0]
        _read_names = []            # v14: the sequence actually read
        _manifest = None
        # the SAME descriptor the trailer digest covered (round 2,
        # finding 1) -- rewound, header re-read, body streamed
        _ck_fh.seek(0)
        with nullcontext(_ck_fh) as _fh:   # NOT reopened by name
            pickle.load(_fh)          # header, validated above
            while True:
                _name, _buf = pickle.load(_fh)
                if _name == "__end__":
                    # round 22: nothing may sit between the end marker and
                    # the trailer -- bytes there are inside the digest but
                    # outside the manifest, and "accepted as a whole" means
                    # every byte of the body was read as a section
                    _tail = _ck_size - _CKPT_TRAILER_LEN - _fh.tell()
                    if _tail != 0:
                        raise SystemExit(
                            f"--resume: {resume}: {_tail} bytes between the "
                            f"end marker and the trailer; refuse.")
                    break
                if _name == "__manifest__":
                    if _manifest is not None:
                        raise SystemExit(f"--resume: {resume} carries two "
                                         f"section manifests; refuse.")
                    _manifest = list(_buf)
                    continue
                _read_names.append(_name)
                if _name == "opened_keys_meta":
                    _ob_meta = _buf
                    try:
                        opened = FlatDigestSet.empty_table(_buf[0])
                    except (ValueError, TypeError, IndexError) as _e:
                        raise SystemExit(f"--resume: {resume}: opened-key "
                                         f"table metadata rejected ({_e}); "
                                         f"refuse.")
                elif _name == "opened_keys":
                    _ob_seen[0] += opened.insert_blob(_buf)
                elif _name == "zero_keys_meta":
                    _zb_meta = _buf
                    try:
                        zero_known = FlatDigestSet.empty_table(_buf[0])
                    except (ValueError, TypeError, IndexError) as _e:
                        raise SystemExit(f"--resume: {resume}: zero-key "
                                         f"table metadata rejected ({_e}); "
                                         f"refuse.")
                elif _name == "zero_keys":
                    _zb_seen[0] += zero_known.insert_blob(_buf)
                elif _name == "blocked":
                    blocked.update((_si(_k, _k), _v) for _k, _v in _buf)
                elif _name in ("graphs", "status", "val", "disc",
                               "watch"):
                    {"graphs": graphs, "status": status, "val": val,
                     "disc": disc, "watch": watch}[_name].update(
                        (_si(_k, _k), _v) for _k, _v in _buf)
                elif _name == "sweep_nz#":
                    _resume_nz.extend(_buf)
                else:
                    raise SystemExit(f"--resume: unknown section "
                                     f"{_name!r} in {resume}")
        # review round 2 (finding 1) asked for "revalidation against
        # in-place modification": the digest above covers the bytes as
        # they were when the header was read, and the body is read from
        # the same descriptor a few seconds later. Re-verify now, through
        # that same descriptor, so a same-length in-place edit between the
        # two reads cannot go unnoticed either. One extra streaming pass
        # (~0.6 GB/s, measured), on a resume only.
        if _ck_trailer is not None:
            _again = _hash_prefix(_ck_fh,
                                  _ck_size - _CKPT_TRAILER_LEN).digest()
            if _again != _ck_trailer:
                raise SystemExit(
                    f"--resume: {resume} changed WHILE it was being read "
                    f"(body digest {_again.hex()} now vs "
                    f"{_ck_trailer.hex()} at the header). The restored "
                    f"state is a mixture of two files; refuse.")
        _ck_fh.close()
        _ck_fh = None
        del _intern, _si
        # review round 21 (the seam it named before the content filter cut
        # it off): these are ACCEPTANCE tests of foreign input, and they
        # were `assert`s -- under `python -O` they vanished, so a
        # structurally short checkpoint would have been accepted and the
        # stream then acquired on its behalf. Round 7 converted the loop
        # and engine refusals for the same reason; these follow.
        # v14 (round 21): the body is accepted as a WHOLE only if the
        # sequence of sections read is exactly the sequence the writer
        # recorded -- a dropped, duplicated or reordered section is refused
        # here, before anything is acquired, even when the trailer was
        # recomputed to match the shortened file
        if _manifest is None:
            raise SystemExit(f"--resume: {resume} carries no section "
                             f"manifest; every v{_CKPT_VERSION} checkpoint "
                             f"records the sections it wrote. Refuse.")
        if _read_names != _manifest:
            _missing = [n for n in _manifest if n not in _read_names]
            raise SystemExit(
                f"--resume: {resume}: the body's sections do not match its "
                f"manifest -- read {len(_read_names)}, manifest "
                f"{len(_manifest)}, missing {sorted(set(_missing))[:6]}; "
                f"refuse.")
        if _ob_meta is None:
            raise SystemExit(f"--resume: {resume} lacks the opened-key "
                             f"set (no `opened_keys_meta` section); refuse.")
        if _zb_meta is None:
            raise SystemExit(f"--resume: {resume} lacks the zero-key set "
                             f"(no `zero_keys_meta` section); the writer "
                             f"always emits one. Refuse.")
        if not (_ob_seen[0] == _ob_meta[1] == len(opened)):
            raise SystemExit(
                f"--resume: {resume}: opened key set short -- the sections "
                f"delivered {_ob_seen[0]} keys, the meta declares "
                f"{_ob_meta[1]}, the table holds {len(opened)}; refuse.")
        if opened.nbytes() != _ob_meta[0]:
            raise SystemExit(
                f"--resume: {resume}: opened table capacity moved "
                f"({opened.nbytes()} vs {_ob_meta[0]} declared); refuse.")
        if True:                    # the zero-key table is required (v14)
            if not (_zb_seen[0] == _zb_meta[1] == len(zero_known)):
                raise SystemExit(
                    f"--resume: {resume}: zero key set short -- the "
                    f"sections delivered {_zb_seen[0]} keys, the meta "
                    f"declares {_zb_meta[1]}, the table holds "
                    f"{len(zero_known)}; refuse.")
            if zero_known.nbytes() != _zb_meta[0]:
                raise SystemExit(
                    f"--resume: {resume}: zero table capacity moved "
                    f"({zero_known.nbytes()} vs {_zb_meta[0]} declared); "
                    f"refuse.")
            # the flat `known` is rebuilt from scratch on resume; the
            # dropped set rides along on its first refresh — iterated
            # straight from the table, no per-digest Python object
            _zero_resume[0] = True
        drop_stats.update(_ck.get("drop_stats", {}))
        rec_stats.update(_ck.get("rec_stats", {}))
        _diag_unswept.extend(_ck.get("diag_unswept", []))
        n_opened.update(_ck["n_opened"])
        for _k, _v in _ck["kpath"].items():
            kpath[_k] = [_v[0], _v[1]]
        for _k, _v in _ck["walls"].items():
            walls[_k] = walls.get(_k, 0.0) + _v
        if _ck.get("batched_sweep") != _BATCHED_SWEEP:
            print(f"  resume NOTICE: checkpoint written with "
                  f"batched_sweep={_ck.get('batched_sweep')} but this "
                  f"process runs {_BATCHED_SWEEP} — sha-equivalent "
                  f"(gated), NOT rate-comparable (round 15)")
        if _ck.get("rulec", False) != bool(rulec):
            print(f"  resume NOTICE: checkpoint written with "
                  f"rulec={_ck.get('rulec')} but this process runs "
                  f"{bool(rulec)} — sha-equivalent (gated), kernel "
                  f"accounting NOT comparable (W-3)")
        phase_tag[0] = _ck["phase_tag"]
        _resume_phase = _ck["phase"]
        _resume_lo = _ck["next_lo"]
        _resume_s = _ck["s_done"]
        _resume_det = _ck["det_done"]
        _resume_det_dump = _ck["det_dump"]
        _resume_before = tuple(_ck.get("before", (0, 0)))
        _ck_fresh0 = _ck.get("fresh_so_far", 0)
        # review round 2 (finding 3): v11 exists BECAUSE resuming without a
        # frontier silently skips Phase P's work, so reading these with a
        # default would reintroduce exactly the failure the version bump
        # is there to prevent. A file that claims this version must carry
        # them; if it does not, it was written by something that is not
        # this format.
        for _req in ("post_s_done", "post_s_log", "frontier",
                     "shard_merges"):
            if _req not in _ck:
                raise SystemExit(
                    f"--resume: {resume} declares version "
                    f"{_CKPT_VERSION} but carries no `{_req}`. Every "
                    f"v{_CKPT_VERSION} checkpoint is written with the "
                    f"Phase-P state (post_s_closure/ M-P4a/M-P4b); "
                    f"resuming without it would start the after-S sweep "
                    f"with an empty driver set and skip its work in "
                    f"silence. Refuse.")
        _resume_post_s = _ck["post_s_done"]
        _resume_post_s_log = list(_ck["post_s_log"])
        _resume_frontier = _ck["frontier"]
        _resume_shard_merges = _ck["shard_merges"]
        if shards and not isinstance(_resume_shard_merges, list):
            raise SystemExit(
                f"--resume: {resume} was written by a single-node run "
                f"(no merge records) but this run is sharded; refuse.")
        # review round 2 (finding 3), second half, moved here by round 3
        # (finding 3): the restored frontier is STATE, so check it against
        # the state it describes -- and check it BEFORE anything
        # destructive, not at the Phase-D exit where it used to sit.
        # Nonzero-ness is monotone and write-once (DESIGN.md §2, Lemma 3),
        # so every member must be a registered, currently-nonzero graph.
        # O(|frontier|), no scan.
        if _frontier_mode and _resume_phase in ("det", "post_s"):
            _bad = [d for d in _resume_frontier
                    if d not in status
                    or not (status[d][1] != "0"
                            if status[d][0] == "inherit"
                            else status[d][0] == "unknown"
                            and val.get(d) not in (None, 0))]
            if _bad:
                raise SystemExit(
                    f"--resume: {len(_bad)} of {len(_resume_frontier)} "
                    f"restored Phase-P frontier members are not "
                    f"registered nonzero graphs in the restored state "
                    f"(first: {_bad[0].hex()[:12]}). Nonzero-ness is "
                    f"monotone, so this checkpoint is internally "
                    f"inconsistent; refuse.")
        # EVERY acceptance test has now passed -- version, trailer, loop,
        # engine, config, body structure, the post-read re-digest, the
        # required v11 fields and the frontier. Only now is the record
        # stream ACQUIRED at all (round 20) and truncated back, through
        # the descriptor whose prefix was verified a moment earlier.
        if record_stream:
            # round 20: the root and the stream are held only HERE, after
            # the body's structure, its post-read digest, the Phase-P
            # fields and the frontier have all been accepted; the prefix
            # is hashed under the lock inside the call, immediately before
            # this truncation, so there is no earlier hash for the bytes
            # to drift from (round 3's re-hash is now the only hash)
            if shards:
                # M12-D.4 (plan v3 §1.1): the shard directory is opened,
                # the coordinator lock taken and run.json compared ONLY
                # NOW -- every acceptance test of the checkpoint has
                # passed -- and BEFORE the record stream is acquired and
                # truncated, so a shard-directory mismatch touches
                # nothing of the stream, and an invalid checkpoint never
                # touched the shard directory
                _ex = _make_executor()
                _ex.restore_merges(_resume_shard_merges)
                print(f"  shards: {len(_resume_shard_merges)} merge "
                      f"record(s) restored from the checkpoint", flush=True)
            _acquire_resumed_stream()
            _stream_fh.truncate(stream_state["off"])
            _stream_fh.seek(stream_state["off"])
            stream_w = _stream_fh
        elif shards:
            # round 21 MEDIUM: a sharded resume WITHOUT a record stream
            # constructs the executor and restores the merge records at the
            # same point (after every acceptance test of the checkpoint);
            # before this it fell through to the fresh-run construction
            # below and lost the checkpoint's ledger
            _ex = _make_executor()
            _ex.restore_merges(_resume_shard_merges)
            print(f"  shards: {len(_resume_shard_merges)} merge "
                  f"record(s) restored from the checkpoint (no record "
                  f"stream)", flush=True)
        print(f"  resumed from {resume}: phase {_resume_phase}, "
              f"{len(opened):,} fibres ({len(blocked):,} blocked), "
              f"{len(graphs):,} graphs, record stream "
              f"{stream_state['off'] / 1e9:.2f} GB", flush=True)
        _ck = None          # free the loader's references

    # (Phase D0 stood here until W-1, 2026-09-02 — see the module
    # docstring. Round 0 delivers every graph it produced, at the same
    # INHERIT value, from the ORACLE. B-8b-1 brings it back under
    # --presat-d0 only, just below.)
    nz_prev = [i for i in range(len(dlm1)) if dlm1.coeffs[i] != 0]

    # B-8a's key state (`PresatState`, see the --presat block after round
    # 0). B-8b-1 fills it BEFORE round 0 under --presat-d0, so it is
    # created here; without --presat-d0 nothing touches it until sweep 1.
    _ps = PresatState()
    presat_stats = []

    # ---- B-8b-1: Phase D0 and the round-0 pre-satisfaction test --------
    # (--presat-d0; scientific_log/barren_fibres/B8b_DESIGN.md §1, §2).
    #   D0      the rung-parents of every nonzero loop-(L-1) graph,
    #           registered INHERIT(c(j)) with disc "d0" (fresh runs only;
    #           a resume restores them with `disc`), surveyed, and added to
    #           the accumulator as drivers -- the same surveys sweep 1
    #           would make; they move, none is added
    #   pass 1  enumerate every round-0 key (`_r0_orbits`), FOLD its
    #           nonzero RHS into the accumulator, and test it at the D0
    #           state; the failing orbits, slot-indexed by image, give the
    #           canonical pass-2 list (`r0_pass2_list`)
    #   pass 2  the round-0 batch loop below, opening only that list
    # The round-0 decision is a function of the D0 state alone, so a
    # resume INSIDE round 0 rebuilds the accumulator from {disc == "d0"}
    # only and re-derives the same list; a resume AFTER round 0 redoes
    # the fold over every round-0 key, and B-8a's next prepass adds every
    # driver. Everything after round 0 is B-8a unchanged.
    _d0_digests = None
    _d0_sha = None
    _verify_d0_rec = None

    def _presat_r0_pass1(test):
        """Pass 1 (B8b_DESIGN.md §2 item 5): enumerate + fold every
        round-0 key; with `test`, the O(1) test at the D0 state and the
        failing orbits. -> (pass-2 list, this invocation's r0 record)."""
        t_p = time.time()
        if test and _ps.undec:
            raise SystemExit("--presat-d0: the round-0 test found undecided "
                             "keys; the D0 state has none. Refuse.")
        # review round 11 F9: the D0 count and walls, as B8b_DESIGN §2
        # item 8 lists them (the D0 walls are this invocation's: None
        # when D0 ran in an earlier one)
        rec = {"at": "r0", "tested": bool(test),
               "d0_graphs": len(_d0_digests),
               "d0_s": (round(walls["d0"], 3) if _resume_phase is None
                        else None),
               "d0_survey_s": (round(walls["d0_survey"], 3)
                               if "d0_survey" in walls else None),
               "D_before_fold": str(_ps.D), "acc_keys_before_fold":
               len(_ps.acc)}
        g0 = _ps.grows
        seen_r0 = set()
        cnt = {"keys": 0, "deferred": 0, "no_d0": 0, "no_d0_opened": 0}
        hcomp = hashlib.sha256()
        t_fold = [0.0]
        order = nz_prev[::-1] if _TEST_R0_REVERSE else nz_prev
        if _TEST_R0_REVERSE:
            print("  TEST HOOK (BOOTSTRAP_RULES_TEST_R0_REVERSE): pass 1 "
                  "submitted in REVERSED image order", flush=True)
        coeffs = dlm1.coeffs
        _n_done = [0]

        def results(pool):
            for gi, orbs in pool.imap_unordered(_r0_keys_job, order,
                                                chunksize=16):
                t_f = time.time()
                hcomp.update(int(gi).to_bytes(8, "little"))
                _n_done[0] += 1
                c = coeffs[gi]
                fail = []
                for o in orbs:
                    k = o[0]
                    if k in seen_r0:
                        raise SystemExit(
                            f"--presat-d0: round-0 key {k.hex()} repeats "
                            f"across images (image {gi}); refuse")
                    seen_r0.add(k)
                    nod0 = _ps.fold_rhs(k, c, o[1])
                    cnt["keys"] += 1
                    cnt["no_d0"] += nod0
                    if not test:
                        continue
                    if _ps.keep(k):
                        fail.append(o)
                        cnt["no_d0_opened"] += nod0
                    else:
                        cnt["deferred"] += 1
                t_fold[0] += time.time() - t_f
                yield gi, fail

        with Pool(procs) as pool:
            items = r0_pass2_list(results(pool), nz_prev)
        seen_r0 = None
        hp = hashlib.sha256()
        for gi, orbs in items:
            hp.update(int(gi).to_bytes(8, "little"))
            for o in orbs:
                hp.update(o[0])
        rec.update({
            "images": len(nz_prev), "keys_enumerated": cnt["keys"],
            "keys_folded": cnt["keys"],
            "keys_deferred": cnt["deferred"] if test else None,
            "keys_opened": (cnt["keys"] - cnt["deferred"]) if test else None,
            "keys_opened_no_d0_member": cnt["no_d0_opened"] if test else None,
            "keys_no_d0_member": cnt["no_d0"] if test else None,
            "images_pass2": len(items),
            "D_after_fold": str(_ps.D), "D_grows_in_fold": _ps.grows - g0,
            "acc_keys_after_fold": len(_ps.acc),
            "pass1_s": round(time.time() - t_p, 3),
            "fold_s": round(t_fold[0], 3),
            # review round 11 F8: the FULL sha256 of the completion
            # sequence, and its length, not a 64-bit prefix
            "pass1_completion_sha256": hcomp.hexdigest(),
            "pass1_completed": _n_done[0],
            "pass2_list_sha16": hp.hexdigest()[:16],
            "pass2_keys_sha16": _sha16(o[0] for _gi, orbs in items
                                       for o in orbs),
            "test_hook_reversed": _TEST_R0_REVERSE})
        return items, rec

    if presat_d0:
        if _resume_phase is None:
            ts = time.time()
            _n_d0 = 0
            with Pool(procs) as pool:
                for out in pool.imap_unordered(_d0_job, nz_prev,
                                               chunksize=8):
                    for d, sp, v in out:
                        if d not in graphs:
                            # `graphs` before `status` (open_keys'
                            # invariant 2), as `register` does
                            graphs[d] = sp
                            _fresh_keys["graphs"].append(d)
                            status[d] = ("inherit", v)
                            disc[d] = "d0"
                            _n_d0 += 1
                        elif status[d] != ("inherit", v):
                            # the descent-conflict assert of pre-W-1 D0,
                            # as a refusal: two nonzero square images of
                            # one parent disagree
                            raise SystemExit(
                                f"--presat-d0: D0 descent conflict at "
                                f"{d.hex()}: {status[d]} vs inherit {v}")
            walls["d0"] = time.time() - ts
            n_opened["d0_graphs"] = _n_d0
        _d0_digests = sorted(d for d, t in disc.items() if t == "d0")
        if n_opened.get("d0_graphs") != len(_d0_digests):
            raise SystemExit(
                f"--presat-d0: {len(_d0_digests):,} graphs carry disc 'd0' "
                f"but D0 registered {n_opened.get('d0_graphs')}; the "
                f"(restored) state is inconsistent. Refuse.")
        _d0_sha = _sha16(_d0_digests)
        print(f"L={L} P(L): D0 — {len(_d0_digests):,} rung-parent graphs "
              f"{'pre-generated' if _resume_phase is None else 'restored'}"
              f", set {_d0_sha} ({time.time()-t0:.0f}s)", flush=True)
        if _VERIFY_D0:
            # [r8-3]: EVERY disc == "d0" graph, in every invocation
            ts = time.time()
            _chk, _bad = [], []
            with Pool(procs) as pool:
                for d, _agree, got in pool.imap_unordered(
                        _verify_d0_job,
                        [(d, graphs[d], status[d]) for d in _d0_digests],
                        chunksize=64):
                    _chk.append(d)
                    if not _agree:
                        _bad.append((d, got))
            walls["verify_d0"] = walls.get("verify_d0", 0.0) \
                + (time.time() - ts)
            _verify_d0_rec = {"checked": len(_chk),
                              "distinct": len(set(_chk)),
                              "disagreements": len(_bad),
                              "checked_digests_sha": _sha16(_chk),
                              "d0_graphs": len(_d0_digests)}
            print(f"  VERIFY_D0: ORACLE-checked {len(_chk):,} of "
                  f"{len(_d0_digests):,} D0 graphs, disagreements "
                  f"{len(_bad)}, checked set {_verify_d0_rec['checked_digests_sha']}"
                  f" ({time.time() - ts:.1f}s)", flush=True)
            if _bad or len(set(_chk)) != len(_d0_digests):
                raise SystemExit(
                    f"--presat-d0 VERIFY_D0: {len(_bad)} D0 graphs disagree "
                    f"with the ORACLE (first: "
                    f"{_bad[0][0].hex() if _bad else '-'} -> "
                    f"{_bad[0][1] if _bad else '-'}), or "
                    f"{len(set(_chk))} checked of {len(_d0_digests)}. "
                    f"Refuse.")
        if _resume_phase in (None, "r0"):
            # the D0 state: the D0 graphs, and ONLY them, as drivers
            ts = time.time()
            with Pool(procs) as pool:
                survey(_d0_digests, pool)
            _n_new, _n_rec = _ps.add_drivers(_d0_digests, value_of, surveys,
                                             survey_sym)
            walls["d0_survey"] = walls.get("d0_survey", 0.0) \
                + (time.time() - ts)
            print(f"  D0 state: {_n_new:,} drivers, {_n_rec:,} survey "
                  f"records, acc {len(_ps.acc):,} keys, D {_ps.D} "
                  f"({time.time() - ts:.1f}s)", flush=True)
        else:
            # resumed AFTER round 0: redo the fold over every round-0 key
            # (no test -- round 0 is done); the next prepass adds every
            # driver, D0 included (B8b_DESIGN.md §1.5)
            ts = time.time()
            _items, _rec = _presat_r0_pass1(test=False)
            if _items:
                raise SystemExit("--presat-d0: an untested fold returned "
                                 "a pass-2 list")
            presat_stats.append(_rec)
            walls["r0_fold_resume"] = walls.get("r0_fold_resume", 0.0) \
                + (time.time() - ts)
            print(f"  round-0 fold redone after the resume: "
                  f"{_rec['keys_folded']:,} keys, D {_rec['D_after_fold']}"
                  f" ({time.time() - ts:.1f}s)", flush=True)
    elif _VERIFY_D0:
        print("  VERIFY_D0 is set but this run has no Phase D0 "
              "(--presat-d0 is off): nothing to check", flush=True)

    _G["r0_budget"] = r0_budget      # E1: workers inherit via fork
    _G["rulec"] = bool(rulec)         # W-3: workers inherit via fork
    _G["rulec_member"] = bool(r0_budget)   # sweeps: only if r0 budgeted

    # ---- M12-D.2: the sharded executor and the barrier records --------
    # (plan sections 2.2, 2.3, 4.2). `_elim` is the residual Gaussian
    # solve at every r0/sweep barrier (BARRIER_SOLVE_PROBE.md). It was
    # IMPLIED by sharded mode until 2026-09-11; the two-node L = 11 gate
    # (M12-D.4, jobs 24547213/24547214) showed it is NOT sha-preserving
    # at L = 11 -- it values 9,442 graphs at the round-0 barrier that the
    # standard pipeline values later, and that moves the discovery
    # downstream (17 fewer determination fibres, 2 fewer registered
    # graphs; every value EXACT, the census complete). The distributed
    # run must produce the SAME system (M12D_DESIGN.md gate 1), so it is
    # now an explicit opt-in everywhere, recorded in the checkpoint
    # identity (v16); sharded mode is DEFER-equivalent by construction
    # (no per-batch drain, one solve() at each barrier).
    _elim = _ELIMINATE_EACH_ROUND
    _barriers = []
    _pending_barrier = [None]
    _shard_kill_coord = _shard_kill_coord_early

    def _open_barrier(tag, fsha, gsha, fresh, new_nz, new_unknown, resid):
        rec = {"tag": tag, "fibres_sha": fsha, "graphs_sha": gsha,
               "fresh": fresh, "new_nz": new_nz, "new_unknown": new_unknown,
               "n_graphs": len(graphs), "n_val": len(val),
               "n_blocked": len(blocked),
               "residual_valued": list(resid) if resid else [0, 0]}
        if barrier_shas:
            hg = hashlib.sha256()
            for d in sorted(status):
                hg.update(d)
                hg.update(repr(status[d]).encode())
            rec["status_sha"] = hg.hexdigest()[:16]
            rec["values_sha"] = values_sha()
            hb = hashlib.sha256()
            for k in sorted(blocked):
                _dg, _au, _rh = blocked[k]
                hb.update(k)
                for d, a in sorted(zip(iter_digs(_dg), _au)):
                    hb.update(d)
                    hb.update(str(a).encode())
                hb.update(_rh.encode())
            rec["blocked_sha"] = hb.hexdigest()[:16]
        _pending_barrier[0] = rec

    def _close_barrier(next_drivers):
        """The record is complete once the NEXT consumer's driver list is
        known: the post-policy list (after --sweep-sample), or the
        determination entry's `undet` (plan section 4.2)."""
        rec = _pending_barrier[0]
        if rec is None:
            return
        rec["n_next_drivers"] = len(next_drivers)
        if barrier_shas:
            rec["next_drivers_sha"] = _sha16(next_drivers)
        _barriers.append(rec)
        _pending_barrier[0] = None

    if shards and _ex is None:
        # a FRESH sharded run: the executor is constructed here, where
        # D.2 constructed it. A RESUMED one was constructed inside the
        # resume block, after the whole checkpoint was accepted and
        # immediately before the record stream was acquired (plan
        # M12D4 v3 §1.1; review D.4 round 1 HIGH 4 / round 2 confirmed).
        _ex = _make_executor()

    def _shard_blobs():
        """The barrier state the shards consume (plan section 2.2, v4):
        the SORTED UNION graphs | zero_known as keys -- the flat known
        table's own sorted export, so its sha is the semantic `known_sha`
        and the shards rebuild their table from these verified keys --
        and the opened keys' sorted export (= what `fibres_sha` hashes)."""
        publish_known()
        _kt = _G["known"]
        _ksb = _kt.sorted_keys_bytes()
        _ob = opened.sorted_keys_bytes()
        # M12-D.6 step 1 (plan v3 section 3.1): the value table of the
        # REGISTRY (status's keys, sorted -- the incremental cache when it
        # is current, else a sort): code + value string per digest
        # review, T1 review (2026-09-16), HIGH 3b: with step 1 OFF the value
        # table was still BUILT and hashed here (a sort of every status key
        # plus one string per value) and then discarded by begin_round, so
        # "gated off" was incomplete -- the construction cost remained.
        if not _shd._STEP1:
            return (_ksb, len(_kt), _shd.known_sha_of_sorted(_ksb),
                    _ob, len(opened), _shd.known_sha_of_sorted(_ob),
                    b"", 0, None)
        if _fresh_keys["graphs"] or _sorted_keys.get("graphs") is None \
                or len(_sorted_keys["graphs"]) != len(status):
            _skeys = sorted(status)
        else:
            _skeys = _sorted_keys["graphs"]

        def _code(d):
            st = status[d]
            if st[0] == "inherit":
                return _shd.VT_INHERIT
            if st[0] == "zero":
                return _shd.VT_ZERO
            return _shd.VT_VALUED if d in val else _shd.VT_OPEN

        def _vstr(d):
            st = status[d]
            return st[1] if st[0] == "inherit" else str(val[d])
        _vb = _shd.encode_value_table(_skeys, _code, _vstr)
        return (_ksb, len(_kt), _shd.known_sha_of_sorted(_ksb),
                _ob, len(opened), _shd.known_sha_of_sorted(_ob),
                _vb, len(_skeys), _shd.sha256_bytes(_vb))

    # ---- M12-D.6 step 1 is an OPT-IN since 2026-09-16 -------------------
    # Two coordinator barrier paths now coexist and `_shard_absorb`
    # dispatches on `BOOTSTRAP_RULES_SHARD_STEP1` (default OFF):
    #   _shard_absorb_step0 -- the pre-step-1 merge+absorb, restored
    #       verbatim from 43f0577. This is the DEFAULT, because step 1's
    #       gate measured its coordinator path at -13.0 % against a -30 %
    #       target at L = 10 and +12.7 % at L = 11, N = 16, and the recorded
    #       disposition is "the coordinator path as built is not worth
    #       keeping". It had nonetheless been left as the unconditional
    #       default, with no flag, until the 2026-09-16 review found it.
    #   _shard_absorb_step1 -- registers every merged record, verifies the
    #       shards' proposals by recomputation and consumes attested C
    #       records without arithmetic. Kept because step 2 inherits the
    #       shard-side mechanisms and because it is exact and gated; it is
    #       simply not what a run should pay for by default.
    # The two are NOT interchangeable within one shard directory: step 1
    # adds the checked/proposals roles and a values.tab state slice, so
    # sharded.py carries a different FORMAT_VERSION per mode and a
    # mismatched --shard-dir is refused rather than silently mixed.
    class _GcTimer:
        """Time spent inside the cyclic collector across a barrier, from
        `gc.callbacks` -- (third reader, T1 review 2026-09-16), HIGH 1:
        the replay harness cannot be transferred to the coordinator, so the
        coordinator measures its own collector time and writes it to the
        ledger's `walls_`. Output-only: the four shas cannot see it."""
        def __init__(self):
            self.n = 0
            self.s = 0.0
            self.by_gen = [0, 0, 0]
            self._t = None
            gc.callbacks.append(self._cb)

        def _cb(self, phase, info):
            if phase == "start":
                self._t = time.perf_counter()
            elif self._t is not None:
                self.s += time.perf_counter() - self._t
                self.n += 1
                self.by_gen[info.get("generation", 0)] += 1
                self._t = None

        def walls(self):
            gc.callbacks.remove(self._cb)
            return {"gc_s": round(self.s, 3), "gc_collections": self.n,
                    "gc_collections_by_gen": list(self.by_gen)}

    def _shard_absorb_step0(acc, kind, step_name):
        """The barrier merge (plan section 2.3): inserts per owner under
        the 2.3.1 rule, then records per owner in key order through the
        existing `absorb`, with specs/statuses looked up from this round's
        accepted inserts. -> (records absorbed, merge record)."""
        _t0 = time.time()
        _gct = _GcTimer()
        cons_ins = _ex.consume(acc, "inserts")
        ins = {}
        n_recv = n_acc = 0
        for o in range(shards):
            runs = [cons_ins[(j, f"to{o}.inserts")][3] for j in sorted(acc)]
            for d, sp, st in _shd.merge_inserts(
                    runs, what=f"{step_name}: inserts owner {o}"):
                ins[d] = (sp, st)
            n_recv += _shd.merge_inserts.last_stats["received"]
            n_acc += _shd.merge_inserts.last_stats["accepted"]
        cons_rec = _ex.consume(acc, "records")
        if kind == "pull":
            runs_by_owner = [[cons_rec[(j, f"to{o}.records")][3]
                              for j in sorted(acc)] for o in range(shards)]
        else:
            runs_by_owner = [[cons_rec[(o, "records.bin")][3]]
                             for o in range(shards)]
        _t_merge = time.time() - _t0
        n_rec = n_rec_recv = 0
        for o in range(shards):
            for key, digs, auts, rhs in _shd.merge_records(
                    runs_by_owner[o], what=f"{step_name}: records owner {o}"):
                specs, stats = {}, {}
                for d in iter_digs(digs):
                    if d in graphs or d in zero_known or d in specs:
                        continue
                    e = ins.get(d)
                    if e is None:
                        _refuse_member(key, d)
                    specs[d] = e[0]
                    stats[d] = e[1]
                absorb((key, digs, auts, rhs, specs, stats))
                n_rec += 1
                if n_rec == 1 and _shard_kill_coord == step_name:
                    # plan section 4.3: die like SIGKILL after the first
                    # absorbed record of this merge -- the checkpoint of
                    # the previous barrier is what a resume recovers from
                    print(f"  KILL HOOK: coordinator exits (os._exit) "
                          f"after the first absorbed record of "
                          f"{step_name}", flush=True)
                    sys.stdout.flush()
                    os._exit(75)
            n_rec_recv += _shd.merge_records.last_stats["received"]
        for _i, _a in sorted(acc.items()):
            _kc = _a.manifest["projection"]["kpath_counts"]
            _ks = _a.manifest["attempt"]["kpath_secs"]
            add_kpath({k: [c, _ks.get(k, 0.0)] for k, c in _kc.items()})
        counters = {"inserts_received": n_recv, "inserts_accepted": n_acc,
                    "records_received": n_rec_recv, "records_absorbed": n_rec,
                    "duplicate_insert_ratio":
                        (str(Fraction(n_recv, n_acc)) if n_acc else None)}
        walls_ = {"merge_s": round(_t_merge, 3),
                  "merge_absorb_s": round(time.time() - _t0, 3),
                  **_gct.walls()}
        rec = _ex.finish_step({**cons_ins, **cons_rec}, counters, walls_)
        return n_rec, rec


    def _shard_absorb_step1(acc, kind, step_name):
        """The barrier merge, M12-D.6 step 1 (plan v3 section 3.3): inserts
        per owner under the 2.3.1 rule; then EVERY merged record is
        registered and normalised (absorb's first half, today's order);
        then the shards' proposals are verified -- recomputed from the
        merged record against coordinator-visible values -- and published
        through publish_value, iterated until nothing new; then every
        record is classified by MEMBERSHIP: all members valued -> consumed
        now (an attested C record with no arithmetic; an unattested one
        after its residual is recomputed), else enqueued for the tail;
        the tail is today's solve(). -> (records absorbed, merge record)."""
        _t0 = time.time()
        _gct = _GcTimer()
        cons_ins = _ex.consume(acc, "inserts")
        ins = {}
        n_recv = n_acc = 0
        for o in range(shards):
            runs = [cons_ins[(j, f"to{o}.inserts")][3] for j in sorted(acc)]
            for d, sp, st in _shd.merge_inserts(
                    runs, what=f"{step_name}: inserts owner {o}"):
                ins[d] = (sp, st)
            n_recv += _shd.merge_inserts.last_stats["received"]
            n_acc += _shd.merge_inserts.last_stats["accepted"]
        cons_rec = _ex.consume(acc, "records")
        cons_chk = _ex.consume(acc, "checked")
        cons_prp = _ex.consume(acc, "proposals")
        if kind == "pull":
            runs_by_owner = [[cons_rec[(j, f"to{o}.records")][3]
                              for j in sorted(acc)] for o in range(shards)]
            chk_by_owner = [[cons_chk[(j, f"to{o}.checked")][3]
                            for j in sorted(acc)] for o in range(shards)]
            prp_by_owner = [[cons_prp[(j, f"to{o}.proposals")][3]
                            for j in sorted(acc)] for o in range(shards)]
        else:
            runs_by_owner = [[cons_rec[(o, "records.bin")][3]]
                             for o in range(shards)]
            chk_by_owner = [[cons_chk[(o, "checked.bin")][3]]
                            for o in range(shards)]
            prp_by_owner = [[cons_prp[(o, "proposals.bin")][3]]
                            for o in range(shards)]
        _t_merge = time.time() - _t0
        # the keys that carry a proposal: only THEIR records need a
        # canonical identity (a sha256 per merged record was 8 s of the
        # L = 10 barrier cost -- prediction 2c's first run)
        prop_keys = set()
        for o in range(shards):
            for run in prp_by_owner[o]:
                for key, _c, _d, _v in run:
                    prop_keys.add(key)
        # ---- step 0: register and normalise every merged record, in
        # today's absorb order; the attestation bit travels with its
        # record (the bit of a deduplicated copy is the AND of the copies);
        # whether every member is already valued is noted HERE (the
        # previous barrier's values cannot change), so only the records
        # with an unvalued member are re-examined after the proposals
        n_rec = n_rec_recv = 0
        merged = []               # (key, norm, attested, had_unvalued)
        rec_canon = {}
        for o in range(shards):
            for run, chk in zip(runs_by_owner[o], chk_by_owner[o]):
                if len(chk) != len(run):
                    raise SystemExit(f"{step_name}: owner {o}: {len(chk)} "
                                     f"checked bits for {len(run)} records; refuse.")
            att = {}
            for run, chk in zip(runs_by_owner[o], chk_by_owner[o]):
                for (key, _d, _a, _r), (bit,) in zip(run, chk):
                    att[key] = att.get(key, True) and bool(bit)
            for key, digs, auts, rhs in _shd.merge_records(
                    runs_by_owner[o], what=f"{step_name}: records owner {o}"):
                # the proposal's canonical identity is the record AS THE
                # SHARD WROTE IT (before the dropped-zero normalisation)
                if key in prop_keys:
                    rec_canon[key] = _shd.canon_sha(digs, auts, rhs)
                specs, stats = {}, {}
                for d in iter_digs(digs):
                    if d in graphs or d in zero_known or d in specs:
                        continue
                    e = ins.get(d)
                    if e is None:
                        _refuse_member(key, d)
                    specs[d] = e[0]
                    stats[d] = e[1]
                norm = register((key, digs, auts, rhs, specs, stats))
                if norm is None:
                    continue
                merged.append((key, norm, att.get(key, False), register.unvalued))
                n_rec += 1
                if n_rec == 1 and _shard_kill_coord == step_name:
                    # plan section 4.3: die like SIGKILL after the first
                    # absorbed record of this merge -- the checkpoint of
                    # the previous barrier is what a resume recovers from
                    print(f"  KILL HOOK: coordinator exits (os._exit) "
                          f"after the first absorbed record of "
                          f"{step_name}", flush=True)
                    sys.stdout.flush()
                    os._exit(75)
            n_rec_recv += _shd.merge_records.last_stats["received"]
        rec_by_key = {key: norm for key, norm, _b, _u in merged}
        verified_keys = set()     # a verified V record's residual IS its verification
        _t_reg = time.time() - _t0 - _t_merge

        # ---- helpers on coordinator-visible values (exact)
        def _unvalued(norm):
            out = []
            for d in iter_digs(norm[1]):
                if value_of(d) is None and d not in out:
                    out.append(d)
            return out

        def _v_of(norm):
            """-> ('C', residual) | ('V', (d, value)) | ('O', None)."""
            _k, digs, auts, rhs = norm
            acc_ = Fraction(rhs)
            unknown, coef, distinct = None, Fraction(0), 0
            for d, a in zip(iter_digs(digs), auts):
                v = value_of(d)
                if v is not None:
                    acc_ -= v / a
                elif unknown is None or unknown == d:
                    if unknown is None:
                        distinct = 1
                    unknown = d
                    coef += Fraction(1, a)
                else:
                    distinct = 2
            if distinct > 1:
                return "O", None
            if unknown is None:
                return "C", acc_
            return "V", (unknown, acc_ / coef)

        # ---- step 1: verify and publish the proposals, iterated
        todo = {}
        n_prop = dup_conflict = 0
        for o in range(shards):
            for run in prp_by_owner[o]:
                for key, canon, d, vs in run:
                    n_prop += 1
                    prev = todo.get(key)
                    if prev is not None and prev[1:] != (canon, d, vs):
                        raise SystemExit(f"{step_name}: two proposals for "
                                         f"fibre {key.hex()[:12]} disagree; "
                                         f"a shard computed a wrong value. Refuse.")
                    todo[key] = (key, canon, d, vs)
        verified = dup_equal = 0
        _vcache = {}
        while True:
            newly = 0
            for key in sorted(todo):
                _k, canon, d, vs = todo[key]
                norm = rec_by_key.get(key)
                if norm is None:
                    del todo[key]              # its key was already opened: nothing to do
                    continue
                if rec_canon.get(key) != canon:
                    raise SystemExit(f"{step_name}: proposal for fibre "
                                     f"{key.hex()[:12]} names a record that is "
                                     f"not the merged one; refuse.")
                cls, payload = _v_of(norm)
                if cls == "V" and payload[0] == d:
                    v = _vcache.get(vs)
                    if v is None:
                        v = _vcache[vs] = Fraction(vs)
                    if payload[1] != v:
                        raise SystemExit(f"{step_name}: shard proposed {vs} for "
                                         f"{d.hex()[:12]}, the record gives "
                                         f"{payload[1]}; refuse.")
                    if publish_value(d, v):
                        newly += 1
                    else:
                        dup_equal += 1
                    verified += 1
                    verified_keys.add(key)
                    del todo[key]
                elif cls == "C":
                    # the digest was valued by another verified proposal:
                    # the proposal must agree with that value
                    v = _vcache.get(vs)
                    if v is None:
                        v = _vcache[vs] = Fraction(vs)
                    if value_of(d) != v:
                        raise SystemExit(f"{step_name}: proposal {vs} for "
                                         f"{d.hex()[:12]} disagrees with its "
                                         f"value {value_of(d)}; refuse.")
                    dup_equal += 1
                    del todo[key]
            if newly == 0:
                break
        rejected = len(todo)              # prerequisites from another shard: the tail
        _t_ver = time.time() - _t0 - _t_merge - _t_reg

        # ---- step 2: classify by membership; C consumed now, O enqueued
        n_c_att = n_c_re = n_o = 0
        for key, norm, attested, had_unv in merged:
            if had_unv and _unvalued(norm):
                enqueue(key, norm)
                n_o += 1
                continue
            if key in verified_keys:
                attested = True           # its residual was recomputed in step 1
            if not attested:
                cls, resid = _v_of(norm)
                if cls != "C" or resid != 0:
                    raise SystemExit(f"{step_name}: fibre {key.hex()[:12]} is "
                                     f"inconsistent (residual {resid}); refuse.")
                n_c_re += 1
            else:
                n_c_att += 1
            consume(key, (norm[1], norm[2], norm[3]))
        _t_cls = time.time() - _t0 - _t_merge - _t_reg - _t_ver
        # ---- step 3: the tail
        _n_val0 = len(val)
        solve()
        _t_tail = time.time() - _t0 - _t_merge - _t_reg - _t_ver - _t_cls
        for _i, _a in sorted(acc.items()):
            _kc = _a.manifest["projection"]["kpath_counts"]
            _ks = _a.manifest["attempt"]["kpath_secs"]
            add_kpath({k: [c, _ks.get(k, 0.0)] for k, c in _kc.items()})
        counters = {"inserts_received": n_recv, "inserts_accepted": n_acc,
                    "records_received": n_rec_recv, "records_absorbed": n_rec,
                    "duplicate_insert_ratio":
                        (str(Fraction(n_recv, n_acc)) if n_acc else None),
                    # step 1
                    "proposals_received": n_prop, "proposals_verified": verified,
                    "proposals_duplicate_equal": dup_equal,
                    "proposals_to_tail": rejected,
                    "records_c_attested": n_c_att, "records_c_recomputed": n_c_re,
                    "records_to_tail": n_o, "tail_values": len(val) - _n_val0}
        walls_ = {"merge_s": round(_t_merge, 3),
                  "register_s": round(_t_reg, 3), "verify_s": round(_t_ver, 3),
                  "classify_s": round(_t_cls, 3), "tail_s": round(_t_tail, 3),
                  "merge_absorb_s": round(time.time() - _t0, 3),
                  **_gct.walls()}
        rec = _ex.finish_step({**cons_ins, **cons_rec, **cons_chk, **cons_prp},
                              counters, walls_)
        return n_rec, rec

    def _shard_absorb(acc, kind, step_name):
        """Dispatch to the mode the run declared (see the note above)."""
        if _shd._STEP1:
            return _shard_absorb_step1(acc, kind, step_name)
        return _shard_absorb_step0(acc, kind, step_name)

    def _shard_pull():
        _ex.begin_round(0, "r0", *_shard_blobs())
        _n, _N = len(nz_prev), shards
        payloads = [{"nz_prev_slice": [i * _n // _N, (i + 1) * _n // _N],
                     "n_nz_prev": _n} for i in range(_N)]
        acc = _ex.run_step("pull", payloads)
        n_rec, _ = _shard_absorb(acc, "pull", "r0.pull")
        _ex.end_round()
        print(f"  shards: round 0 merged {n_rec} records from {_N} shards",
              flush=True)

    def _shard_sweep(s, nz):
        _ex.begin_round(s, f"s{s}", *_shard_blobs())
        _N = shards
        per = {i: [] for i in range(_N)}
        for d in nz:
            per[_shd.owner(d, _N)].append(d)
        drivers, payloads = {}, []
        for i in range(_N):
            ds = sorted(per[i])
            drivers[i] = b"".join(_shd.encode_driver(d, graphs[d]) for d in ds)
            payloads.append({"drivers": {"name": f"drivers_shard{i}.bin",
                                         "count": len(ds)}})
        accA = _ex.run_step("A", payloads, drivers=drivers)
        consA = _ex.hash_only(accA, "triples")
        n_tr = sum(v[2] for v in consA.values())
        payB = [_ex.inputs_for_open(accA, i) for i in range(_N)]
        _ex.finish_step(consA, {"triples_routed": n_tr}, {})
        accB = _ex.run_step("B", payB)
        fresh, _ = _shard_absorb(accB, "open", f"s{s}.B")
        _ex.end_round()
        n_opened["sweep"] += fresh
        return fresh
    phase_tag[0] = "r0"
    ts = time.time()
    in_phase[0] = True     # the batch loop calls solve()
    # B-8b-1: under --presat-d0 the batch loop opens the pass-2 list
    # (`next_lo` indexes IT, [r8-1]); otherwise every image, as always
    if presat_d0 and _resume_phase in (None, "r0"):
        r0_items, _r0_rec = _presat_r0_pass1(test=True)
        presat_stats.append(_r0_rec)
        print(f"  round 0 (presat-d0): {_r0_rec['keys_enumerated']:,} keys "
              f"enumerated and folded; deferred "
              f"{_r0_rec['keys_deferred']:,}, open "
              f"{_r0_rec['keys_opened']:,} in "
              f"{_r0_rec['images_pass2']:,} of {len(nz_prev):,} images "
              f"({_r0_rec['keys_opened_no_d0_member']:,} with no D0 "
              f"member); D {_r0_rec['D_before_fold']} -> "
              f"{_r0_rec['D_after_fold']}; pass 1 {_r0_rec['pass1_s']}s "
              f"(fold {_r0_rec['fold_s']}s)", flush=True)
    elif presat_d0:
        r0_items = []      # resumed past round 0 (the fold is redone above)
    else:
        r0_items = nz_prev
    r0_job = _pull_job_orbits if presat_d0 else _pull_job
    step = max(64, len(r0_items) // 12)
    import gc
    # kpath is initialized in the M12-R block above (it must survive a
    # resume, so it can no longer be re-created here)

    def add_kpath(st):
        ph = kpath_by_phase.setdefault(phase_tag[0], {})
        for k, (c, s) in st.items():
            kk = kpath.setdefault(k, [0, 0.0])
            kk[0] += c
            kk[1] += s
            pk = ph.setdefault(k, [0, 0.0])
            pk[0] += c
            pk[1] += s

    # M12-R: a resume inside round 0 continues at the recorded batch; a
    # resume from a later phase skips the loop entirely (start index
    # past the end) and must not overwrite the restored round-0 count
    _lo0 = 0
    if _resume_phase == "r0":
        _lo0 = _resume_lo
    elif _resume_phase is not None:
        _lo0 = len(r0_items)
    if shards and _resume_phase is None:
        _shard_pull()          # M12-D.2: the whole of round 0, sharded
    for lo in (range(_lo0, len(r0_items), step) if not shards else ()):
        publish_known()
        gc.collect()
        gc.freeze()          # shield the parent heap from COW churn
        with Pool(procs) as pool:
            for out, st in pool.imap_unordered(
                    r0_job, r0_items[lo:lo + step], chunksize=4):
                add_kpath(st)
                for rec in out:
                    absorb(rec)
            if _MEMPROF:
                _sample_workers_once()      # pool still alive
        # K2(b)/W-2: drain per batch — peak RAM tracks the batch
        # increment, not the phase total (fixpoint is confluent, so
        # early solve() changes nothing at the phase boundary); a
        # consumed record leaves RAM for the stream inside solve()
        if not _DEFER_SOLVE:      # M12-A tests exactly that assertion
            solve()
            _save_ckpt("r0", next_lo=lo + step)
    if _resume_phase in (None, "r0"):
        n_opened["round0"] = len(opened)
    walls["pull"] = time.time() - ts
    in_phase[0] = False    # every later solve() is outside
    print(f"L={L} P(L): round 0 — {len(opened)} fibres, "
          f"{len(graphs)} graphs ({time.time()-t0:.0f}s)")
    memprof("round0")
    with clock("state_sha"):
        _st_f, _st_g = (_sha16_incr("fibres", opened),
                        _sha16_incr("graphs", graphs))
    print(f"  state: fibres {_st_f} graphs {_st_g}")
    solve()
    _resid = _residual_solve("round 0") if _elim else (0, 0)
    if _resume_phase is None:
        _open_barrier("r0", _st_f, _st_g, len(opened), None, None, _resid)
    if dump_state and stop_after == "r0":
        # M12-D: the round-0 boundary state, after the boundary drain —
        # the cut the shard-traffic replay (round 10) could not see.
        # Same format, same reader as the post-s1 dump; only fires on a
        # run that stops here, so the s == 1 dump below is unreachable
        # in the same run and the path collision is impossible.
        dump_s1_state(phase="post-r0")
    if _resume_phase in (None, "r0"):
        # M12-R: the round-0 boundary checkpoint. Saved with the sweep
        # phase label and s_done = 0 so the resume logic is uniform:
        # "k sweeps are complete, continue with sweep k + 1".
        _save_ckpt("sweep", s_done=0)

    # ---- Phase D: closure sweeps (dry-round rule / exhaust) ----
    # P-6: `nonzero_digests` is the sweep DRIVER (its list, in this
    # order, is what the sweep surveys), so the list it returns must not
    # change -- but it called `value_of`, which re-parses
    # `Fraction(st[1])` for every INHERIT graph on every scan, and the
    # test only needs to know whether the value is zero. `st[1]` is
    # `str(Fraction)` at its writer (`_oracle`; D0 was the other), and
    # `str` of a Fraction is "0" exactly when it is zero, so comparing
    # the string is the same predicate without the parse. At L = 11 that
    # is 9.8 M parses removed per scan. The selection body itself lives
    # at module level (`nonzero_driver_digests`) so the tests call the
    # real thing (review round 7, finding 3); this wrapper only adds the
    # opt-in _VERIFY_NZ cross-check against `value_of`.
    def nonzero_digests():
        outp = nonzero_driver_digests(status, val)
        if _VERIFY_NZ:
            ref = []
            for d in status:
                v = value_of(d)
                if v is not None and v != 0:
                    ref.append(d)
            assert outp == ref, "nonzero driver list diverged"
        return outp

    def n_unknown_status():
        return sum(1 for st in status.values() if st[0] == "unknown")

    def unswept_nonzero(pool, tag):
        """M-4G surrogate (`scientific_log/missing_four/`): how many
        NONZERO-valued graphs still have an unopened fibre?

        The four unreachable loop-12 graphs sit in fibres whose only
        nonzero co-member is a seed, so nothing ever drove a sweep on
        their behalf. Whether that is a POLICY gap or a DEFECT is
        decided by WHEN this count is taken:

          end of Phase D  -- must be 0. A sweep drives on every
            currently-nonzero-valued graph and runs to a dry round, so a
            nonzero graph with an unopened fibre at that point is a
            sweep BUG, not a scheduling artefact.
          end of Phase S  -- the policy-gap population. These are the
            graphs Phase S valued (or discovered) after the sweeps
            stopped; nothing re-drove on them, and the four's partners
            are the L = 12 instance. This is exactly the set an
            after-S sweep would fire on.

        Output-only and opt-in (`--diag-unswept`): it touches no sha, no
        value and no status. It does populate `surveys` for every nonzero
        graph, which is memory the run would not otherwise hold -- fine at
        L <= 11, deliberately not for a 12-loop campaign.
        """
        ts = time.time()
        nz = nonzero_digests()
        survey(nz, pool)
        pairs = unopened_pairs(nz, surveys, opened)
        # review round 3, finding 6: `unopened_pairs` returns one triple per
        # (driver, orbit), so several drivers sharing a fibre yield several
        # triples for ONE key. Report distinct keys, not incidences.
        n_k = len({key for key, _d, _spec in pairs})
        n_g = len({d for _key, d, _spec in pairs})
        rec = {"at": tag, "nonzero_graphs": len(nz),
               "with_unopened_fibre": n_g, "unopened_fibres": n_k,
               "driver_incidences": len(pairs),
               "wall_s": round(time.time() - ts, 1)}
        _diag_unswept.append(rec)
        print(f"  diag-unswept @{tag}: {n_g} of {len(nz)} nonzero graphs "
              f"have an unopened fibre ({n_k} fibres, {rec['wall_s']}s)"
              + ("   <-- MUST BE 0; a sweep bug if not" if tag == "end_of_D"
                 else "   <-- the after-S sweep would fire on these"),
              flush=True)
        return rec

    # P-6: `status` was scanned FIVE times per sweep -- before_nz,
    # before_unknown, the driver list itself, then new_nz and
    # new_unknown -- where two suffice. Nothing mutates `status` or
    # `val` between the top-of-sweep scan and the driver's (only
    # `_G["known"]`, gc and the Pool spin-up sit between them), nor
    # between the bottom-of-sweep scan and the next sweep's top one
    # (state shas, the optional dump and the break tests). So the
    # driver list IS the "before" list, and each sweep's "after" scan IS
    # the next sweep's "before". The bucket was 6 s at L = 10 and 145 s
    # at L = 11, plus one more full scan hidden inside the `sweep`
    # timer. `new_nz` / `new_unknown` are load-bearing -- the dry-round
    # rule breaks on them -- and are computed from the same scans.
    s = (_resume_s if _resume_phase == "sweep"
         else _resume_s - 1 if _resume_phase == "sweep_mid" else 0)
    _nz_carry = _unk_carry = None
    # M12-4: `--stop-after=r0` ends the run at the round-0 boundary, with
    # the accounting, the artifact and the certification pass intact --
    # unlike `--stop-after=s1`, which returns early and skips them.
    #
    # WHY THE OPTION HAS TO EXIST for the L = 12 rehearsal: `--r0-budget`
    # bounds how many cusp fibres each image opens, but the closure sweeps
    # then drive on the DISCOVERED nonzero loop-L graphs and re-open
    # everything the budget held back, so a budgeted round 0 followed by a
    # sweep is not a bounded run at all. At L = 12 that is the difference
    # between ~33 M fibres and 296 M.
    # ---- B-8a: the pre-satisfaction skip (--presat) -------------------
    # scientific_log/barren_fibres/B8_DESIGN.md §2.4. A sweep candidate k
    # (a driver's surveyed key not in `opened`) has RHS 0, because round 0
    # opened every key with a nonzero image (refusals above). It is
    # PRE-SATISFIED when no known member is undetermined and the known
    # members' sum is already 0 -- then opening it can discover only
    # members whose own sum is 0. The key state is an exact INTEGER
    # accumulator, acc[k] = D x sum v(d)/sym over k's nonzero-valued
    # members d (no aut: it is the image's, common to a key); `aut`-free
    # and RHS 0 make the zero test scale-free. D is one global denominator,
    # grown (and every entry rescaled) when a driver needs more. A driver's
    # records are added ONCE, in a prepass before any test; the undecided
    # set is rebuilt at every sweep start from the undetermined graphs'
    # surveys. Both are frozen for the sweep, so the test is a function of
    # the sweep-start state (the replay's batch H-0), however the lazy
    # triple stream interleaves with `absorb`. Not checkpointed: a resume
    # rebuilds them from the surveys it rebuilds anyway (§2.2).
    # (`_ps` and `presat_stats` are created before round 0 since B-8b-1)

    def _presat_prepass(acc_drivers, pool, tag, n_candidate_drivers=None):
        """The update prepass over `acc_drivers` -- EVERY known nonzero
        driver, even when the sweep's candidates come from a sample (review
        round 5, finding 1: under --sweep-sample the accumulator must still
        hold every known nonzero member) -- then the undecided set from the
        graphs undetermined now. Returns this sweep's stats record."""
        t_a = time.time()
        n_new, n_rec = _ps.add_drivers(acc_drivers, value_of, surveys,
                                       survey_sym)
        t_u = time.time()
        und = [d for d, st in status.items()
               if st[0] == "unknown" and d not in val]
        survey(und, pool)
        _ps.set_undecided(und, surveys)
        return {"at": tag, "acc_drivers": len(acc_drivers),
                "candidate_drivers": (len(acc_drivers)
                                      if n_candidate_drivers is None
                                      else n_candidate_drivers),
                "new_drivers": n_new, "update_records": n_rec,
                "D": str(_ps.D), "D_grows": _ps.grows,
                "acc_keys": len(_ps.acc), "undetermined": len(und),
                "undec_keys": len(_ps.undec),
                "update_s": round(t_u - t_a, 3),
                "undec_s": round(time.time() - t_u, 3),
                "tested_keys": 0, "deferred_keys": 0}

    _r0_only = stop_after == "r0"
    # M12-R: a determination-phase resume must not re-enter the sweep
    # loop — the restored state is post-all-sweeps, and one more sweep
    # over it would be a different computation, not a continuation
    _skip_sweeps = _resume_phase in ("det", "post_s")
    _delta_log = []       # S-1 accounting: (sweep, full drivers, delta)
    _mid = _resume_phase == "sweep_mid"   # M12-R v4: resuming INSIDE a
    # sweep — the saved driver list and top-of-sweep counters replace
    # the recomputed ones (the state is already partially drained, so a
    # fresh scan would give a DIFFERENT list than the sweep started with)
    while not _r0_only and not _skip_sweeps:
        if s and s != _resume_s and not _mid:
            # top-of-iteration checkpoint: s sweeps complete, the
            # dry-rule/exhaust decision to continue already taken (the
            # s == _resume_s case is the state just restored — nothing
            # new to save)
            _save_ckpt("sweep", s_done=s)
        s += 1
        phase_tag[0] = f"s{s}"
        with clock("nz_scan"):
            if _mid:
                pass          # counters restored below; no fresh scan
            elif _nz_carry is None:
                _nz_carry = nonzero_digests()
                _unk_carry = n_unknown_status()
            elif _VERIFY_NZ:
                # what the deleted top-of-sweep scan would have seen
                assert (_nz_carry == nonzero_digests()
                        and _unk_carry == n_unknown_status()), \
                    "carried sweep scan diverged from a fresh one"
            if _mid:
                before_nz, before_unknown = _resume_before
            else:
                before_nz, before_unknown = len(_nz_carry), _unk_carry
        ts = time.time()
        import gc
        nz = _resume_nz if _mid else _nz_carry
        if _DELTA_DRIVERS and not _mid:
            # S-1: drop the drivers whose orbits a previous sweep already
            # dispatched. `before_nz` above stays the FULL count — it is
            # the dry-round rule's baseline, not the driver list.
            _n_full = len(nz)
            _skipped = [d for d in nz if d in surveys]
            nz = [d for d in nz if d not in surveys]
            if _VERIFY_DELTA and _skipped:
                # the rule's whole claim, asserted: a skipped driver's
                # orbit keys are ALL already in `opened`, so it could not
                # have contributed a fresh key (W-2: the invariant is now
                # stated over the opened-key set, the structure Rule C
                # will also mark served keys in)
                _n_chk = 0
                for _d in _skipped:
                    for _k, _sp in iter_orbits(surveys[_d]):
                        assert _k in opened, (
                            "delta-driver rule unsound: skipped driver "
                            f"{_d.hex()} owns unopened fibre {_k.hex()}")
                        _n_chk += 1
                print(f"  sweep {s}: VERIFY_DELTA ok — {_n_chk:,} orbit "
                      f"keys of {len(_skipped):,} skipped drivers all "
                      f"present in opened")
            _delta_log.append((s, _n_full, len(nz)))
            print(f"  sweep {s}: delta drivers {len(nz):,} of "
                  f"{_n_full:,}")
        if sweep_sample and s == 1 and not _mid:
            # M12 sweep RATE leg: survey a deterministic 1-in-N
            # sample of the drivers. Result-shaping (in the ckpt
            # config tuple, v3); runs so tagged are RATE
            # MEASUREMENTS, never certifications.
            # review round 2 (finding 6): `nz` is `status` insertion
            # order, i.e. DISCOVERY order, i.e. pool completion order --
            # so the same command line sampled different drivers on every
            # run (measured: 7 / 16 / 2 fresh fibres in sweep 1 at L = 9).
            # A rate measurement that cannot be repeated is a poor rate
            # measurement, and `post_s_closure/`'s forced configurations
            # depend on WHICH driver is picked. Sort first: digests are
            # canonical, so the sample is now a function of the state.
            nz = sorted(nz)[::sweep_sample]
            print(f"  sweep 1: SAMPLED drivers 1/{sweep_sample} "
                  f"({len(nz):,} of {len(_nz_carry):,}) — "
                  f"RATE MEASUREMENT, not a certification")
        # M12-D.2: the previous barrier's record closes with the list this
        # sweep actually drives on (post-policy: after the sample)
        _close_barrier(nz)
        if shards:
            # M12-D.2: the sweep in N shard processes (plan section 2.3):
            # step A surveys by owner(d) and routes triples by owner(key),
            # step B opens by owner(key); the merge absorbs in key order.
            fresh = _shard_sweep(s, nz)
            walls["sweep"] += time.time() - ts
            solve()
        elif _BATCHED_SWEEP:
            # M12 (2026-08-21): the sweep, batched like round 0. The
            # sample-scale legs measured the single-pool sweep as
            # SUPERLINEAR in its own size at L = 12 (avg rate 1.59 ->
            # 4.07 core-ms/fibre from 16.5 M to 32.3 M fresh, marginal
            # >= 6 by the timed-out 1/9 leg) while round 0 — the same
            # absorb/solve machinery, batched with per-batch drains and
            # Pool re-forks — opened 296 M fibres at 5.94. Same safety
            # argument as M12-A: opening never reads `val` and the
            # driver list is fixed at sweep top, so mid-sweep drains are
            # a propagation-schedule change the fixpoint cannot see —
            # and the four-sha gate, not the argument, decides.
            fresh = _ck_fresh0 if _mid else 0
            _fresh_ref[0] = fresh
            _sstep = max(64, len(nz) // 12)
            _slo0 = _resume_lo if _mid else 0
            for _slo in range(_slo0, len(nz), _sstep):
                _sbatch = nz[_slo:_slo + _sstep]
                publish_known()
                gc.collect()
                gc.freeze()
                if _SWEEP_GC_OFF:
                    gc.disable()          # S-4
                with Pool(procs) as pool:
                    survey(_sbatch, pool)
                    pairs = ((key, d, spec) for d in _sbatch
                             for key, spec in iter_orbits(surveys[d]))
                    fresh += len(open_keys(pairs, pool, "sweep"))
                    if _MEMPROF:
                        _sample_workers_once()
                if _SWEEP_GC_OFF:
                    gc.enable()           # S-4
                _fresh_ref[0] = fresh
                solve()
                # M12-R v4: the mid-sweep save — an ~85 h campaign
                # sweep must not be a single point of loss. `fresh` so
                # far is recomputable (len growth), the driver list and
                # the top counters ride in the checkpoint.
                _save_ckpt("sweep_mid", next_lo=_slo + _sstep,
                           s_done=s, sweep_nz=nz,
                           before=(before_nz, before_unknown))
            walls["sweep"] += time.time() - ts
            _mid = False      # only the first resumed sweep is special
        else:
            publish_known()
            gc.collect()
            gc.freeze()
            if _SWEEP_GC_OFF:
                gc.disable()              # S-4
            with Pool(procs) as pool:
                survey(nz, pool)
                if presat:
                    # B-8a: the full update prepass BEFORE any test, then
                    # the filtered stream (B8_DESIGN.md §2.4). Under
                    # --sweep-sample the candidates come from the sample
                    # but the accumulator takes EVERY nonzero driver
                    _acc_drv = (_nz_carry if len(nz) != len(_nz_carry)
                                else nz)
                    if _acc_drv is not nz:
                        survey(_acc_drv, pool)
                    _pst = _presat_prepass(_acc_drv, pool, f"s{s}",
                                           n_candidate_drivers=len(nz))
                    pairs = presat_stream(nz, surveys, opened, _ps, _pst)
                else:
                    # generator, not a list: the sweep's triple stream is
                    # the largest object the parent used to materialize
                    # (P-4b)
                    pairs = ((key, d, spec) for d in nz
                             for key, spec in iter_orbits(surveys[d]))
                fresh = len(open_keys(pairs, pool, "sweep"))
                if presat:
                    _pst["opened"] = fresh
                    presat_stats.append(_pst)
                    print(f"  sweep {s}: presat tested {_pst['tested_keys']:,} "
                          f"candidate keys, deferred "
                          f"{_pst['deferred_keys']:,}, opened {fresh:,}; "
                          f"undetermined {_pst['undetermined']:,} "
                          f"(undecided keys {_pst['undec_keys']:,}); "
                          f"acc {_pst['acc_keys']:,} keys, D {_pst['D']} "
                          f"(+{_pst['new_drivers']:,} drivers, "
                          f"{_pst['update_s']}s + {_pst['undec_s']}s)",
                          flush=True)
                if _MEMPROF:
                    _sample_workers_once()  # pool still alive
            if _SWEEP_GC_OFF:
                gc.enable()               # S-4
            walls["sweep"] += time.time() - ts
            solve()
        _resid = _residual_solve(f"sweep {s}") if _elim else (0, 0)
        with clock("nz_scan"):
            _nz_carry = nonzero_digests()
            _unk_carry = n_unknown_status()
            new_nz = len(_nz_carry) - before_nz
            new_unknown = _unk_carry - before_unknown
        print(f"  sweep {s}: fibres {len(opened)} (+{fresh}), graphs "
              f"{len(graphs)}, new nonzero {new_nz}, new unknown "
              f"{new_unknown} ({time.time()-t0:.0f}s)")
        with clock("state_sha"):
            _st_f, _st_g = (_sha16_incr("fibres", opened),
                        _sha16_incr("graphs", graphs))
        print(f"  state: fibres {_st_f} graphs {_st_g}")
        _open_barrier(f"s{s}", _st_f, _st_g, fresh, new_nz, new_unknown,
                      _resid)
        memprof(f"sweep{s}")
        if dump_state and s == 1:
            dump_s1_state()
        if stop_after == "s1" and s == 1:
            # D1a dedicated stop-after-s1 run: halt before sweep 2 —
            # no determination / certification.
            # (Was nested under `if dump_state` — a --sweep-sample rate
            # leg without a dump would have sailed into sweep 2, which
            # at L = 12 opens the FULL remainder. Caught before the
            # node job that would have paid for it.)
            # Round 14: (a) an s1-stopped CHECKPOINTED run must NOT
            # unlink the record stream — the checkpoint references it, and
            # deleting it silently killed multi-leg reuse; (b) a
            # minimal rate artifact is written so the leg can be
            # audited from its own JSON instead of from the log.
            import resource as _res
            _write_json_durably(OUT.joinpath(
                f"prototype_L{L}{('_' + out_tag) if out_tag else ''}"
                f"_s1rate.json"), json.dumps({
                    "loop": L, "stopped_after": "s1",
                    "sweep_sample": sweep_sample,
                    "resumed_from": resume,
                    "fibres": len(opened), "graphs": len(graphs),
                    # B-8b-1, review round 11 F5: `opened_sha` in EVERY
                    # artifact -- here the s1 barrier's fibres_sha, which
                    # IS the opened set's `_sha16` at this stop
                    "opened_sha": _st_f,
                    "s1_fresh": fresh, "s1_new_nz": new_nz,
                    "s1_new_unknown": new_unknown,
                    "presat": bool(presat),
                    "presat_stats": presat_stats if presat else None,
                    "presat_stats_scope": ("this invocation only"
                                           if presat else None),
                    # B-8b-1: Phase D0 and the round-0 test
                    "presat_d0": bool(presat_d0),
                    "d0": ({"graphs": len(_d0_digests), "sha": _d0_sha}
                           if presat_d0 else None),
                    "verify_d0": _verify_d0_rec,
                    "walls_s": {k: round(v, 1)
                                for k, v in walls.items()},
                    "k1_paths": {k: [v[0], round(v[1], 1)]
                                 for k, v in kpath.items()},
                    "maxrss_gb": round(
                        _res.getrusage(_res.RUSAGE_SELF).ru_maxrss
                        / 1024 / 1024, 2),
                    "procs": procs,
                    "wall_s": round(time.time() - t0, 1)}, indent=1))
            if stream_w is not None:
                if checkpoint:
                    stream_w.close()    # the checkpoint references it
                else:
                    _drop_stream()      # round 4, finding 2 (pre-existing)
            print(f"L={L} P(L): stopped after s1 by request "
                  f"({time.time()-t0:.0f}s)")
            return True
        if exhaust:
            if fresh == 0:
                break       # fibre fixpoint of the nonzero closure
        elif s >= sweeps and new_nz == 0 and new_unknown == 0:
            break

    # ---- M-P4b: arm the Phase-P frontier at the Phase-D exit ----------
    # Everything nonzero HERE is closed, so the frontier starts empty and
    # collects what becomes nonzero from now on (DESIGN.md §2-3). The two
    # exceptions are stated once, here, rather than discovered later.
    if _frontier_mode:
        if _resume_phase in ("det", "post_s"):
            # validated at restore time, before the truncation (round 3)
            frontier.update(_resume_frontier)
            print(f"  frontier: {len(frontier):,} graph(s) restored from "
                  f"the checkpoint (phase {_resume_phase}), all "
                  f"registered and nonzero", flush=True)
        elif sweep_sample:
            # DESIGN.md §3 case C: sweep 1 drove on a 1-in-N SAMPLE, so
            # the dry-round test reported on the sample and the base case
            # -- every nonzero graph closed at the exit -- does not hold.
            # Fall back to the full nonzero set for the first round; this
            # costs a `status` scan, NOT a survey, so defect A is still
            # avoided. Rate-measurement legs only.
            frontier.update(nonzero_digests())
            print(f"  frontier: --sweep-sample invalidates the Phase-D "
                  f"closure argument, so the frontier starts as the FULL "
                  f"nonzero set ({len(frontier):,})", flush=True)
        _frontier_on[0] = True

    # ---- Phase S: determination ----
    # round 13 (MEDIUM): a det-phase resume restores the det_dump built
    # so far, so --dump-det survives a crash instead of relabelling the
    # post-resume state as "entry" and dropping the completed rounds
    # M12-6 (2026-08-31): --inject-values — the triangle-closure values
    # for the cusp system's rank-free unknowns, applied at determination
    # entry with watcher wakeup so parked equations propagate through
    # them. Digests not in `status` (the never-discovered DT-less pair)
    # are skipped with a note: they live in the closure artifact and the
    # final diff, not in the pipeline state. The streamed certify
    # re-checks every equation with the injected values — the arbiter.
    # review round 5, finding 1: a det-phase resume must NOT re-apply the
    # injection. Injection happens once, at determination ENTRY; the values
    # are in `val` and therefore in the restored state. Re-applying is not a
    # no-op — a digest that was undiscovered (and so skipped) at the original
    # entry may have been discovered and checkpointed since, so the resumed
    # run would either inject a value the uninterrupted run never injected,
    # or abort on the `unknown` assert. That is a resume divergence under an
    # IDENTICAL config tuple, which no fingerprint can catch.
    if inject_values and not _r0_only and _resume_phase in ("det",
                                                            "post_s"):
        print(f"  --inject-values: NOT re-applied ({_resume_phase}-phase "
              f"resume; the {len(_inj_map)} values are already in the "
              f"restored state)")
    elif inject_values and not _r0_only:
        _n_inj = _n_skip_inj = 0
        for _d, _v in sorted(_inj_map.items()):
            if _d not in status:
                _n_skip_inj += 1
                continue
            assert status[_d][0] == "unknown", "inject on non-unknown"
            if _d in val:
                assert val[_d] == _v, \
                    "inject conflicts with a propagated value"
                continue
            publish_value(_d, _v)
            _n_inj += 1
        solve()                     # the mandatory drain
        print(f"  injected {_n_inj} closure values "
              f"({_n_skip_inj} undiscovered digests skipped — the "
              f"DT-less pair lives outside the pipeline state)")

    if _resume_phase in ("det", "post_s") and _resume_det_dump is not None:
        det_dump = _resume_det_dump
    else:
        det_dump = {"entry": None, "rounds": []}
    _det_dump_ref[0] = det_dump
    phase_tag[0] = "det"
    r = _resume_det if _resume_phase == "det" else 0
    _round_t = None
    # E3: one persistent pool for the whole determination phase — the
    # per-round spin-ups cost ~1.3 ks at 11 over 23 shrinking rounds.
    # The known snapshot is taken once at det entry; workers may
    # redundantly re-materialize graphs discovered during det (absorb
    # dedups; record equation content is unaffected — specs are
    # outside every sha).
    publish_known()
    _G["rulec_member"] = True         # W-3: det drivers are UNKNOWN graphs
    det_pool = Pool(procs) if not _r0_only else None
    # The `end_of_D` reading is only meaningful when the state really IS
    # the Phase-D boundary: nothing may have mutated status/val since the
    # last sweep's dry-round decision. review round 4 (finding 4) named ONE
    # way that fails -- a mid-determination resume restores Phase-S
    # valuations -- and I guarded exactly that. Found while preparing
    # round 6: there is a SECOND way, on a straight run. `--inject-values`
    # is applied ABOVE this point, and it makes seeds nonzero that nothing
    # swept on behalf of, so their unopened fibres would be reported as
    # "MUST BE 0; a sweep bug if not" -- a false alarm with no resume
    # involved. Same class, third instance of it in this branch.
    #
    # So state the CONDITION once instead of enumerating the ways it
    # breaks: the reading is valid iff the state has not been mutated
    # since the sweeps stopped.
    #
    # review round 7 (finding 4): a det_done = 0 resume used to RE-RUN the
    # diagnostic, because the det-entry checkpoint was written BEFORE it.
    # The save now happens AFTER the diagnostic (below), and — round 8
    # (finding 2) — the records themselves are CHECKPOINTED, so the
    # decision is by the restored LOG, not by phase inference: a restored
    # end_of_D record is reported once and never repeated; a det_done = 0
    # resume whose original run did not carry the flag takes the reading
    # NOW (its state is still the boundary); a mid-determination resume
    # without a record says honestly that none was taken.
    _diag_d_prior = any(r.get("at") == "end_of_D" for r in _diag_unswept)
    _at_phase_d_boundary = not (
        (_resume_phase == "det" and _resume_det > 0)   # restored past it
        or _resume_phase == "post_s"                  # the whole of S is past
        or (inject_values and not _r0_only))          # values injected above
    _diag_d_new = False
    if diag_unswept and det_pool is not None:
        if _diag_d_prior:
            print("  diag-unswept @end_of_D: already recorded — restored "
                  "from the checkpoint, not repeated")
        elif _at_phase_d_boundary:
            unswept_nonzero(det_pool, "end_of_D")
            _diag_d_new = True
        elif (_resume_phase == "post_s"
              or (_resume_phase == "det" and _resume_det > 0)):
            # review round 9 (LOW, case a): the absence of a record here
            # does NOT prove none was taken — a checkpoint written before
            # the records were checkpointed (a820d21) cannot restore one,
            # and its counts are unreconstructable. Say so IN THE
            # ARTIFACT, not just the log, instead of silently omitting
            # the reading. v10 (M-P4a) adds the Phase-P resume, which is
            # past the boundary by even more.
            _where = ("Phase-P" if _resume_phase == "post_s"
                      else "mid-determination")
            _diag_unswept.append({
                "at": "end_of_D", "unavailable":
                    f"{_where} resume with no checkpointed record "
                    "— either none was taken, or the checkpoint predates "
                    "record checkpointing; the boundary is past and the "
                    "reading cannot be retaken"})
            print(f"  diag-unswept @end_of_D: UNAVAILABLE ({_where} "
                  f"resume, no checkpointed record) — recorded as such "
                  f"in the artifact")
        else:
            print("  diag-unswept @end_of_D: SKIPPED (--inject-values "
                  "mutated `val` above this point) — the reading would "
                  "not be the Phase-D boundary")
    if not _r0_only and _resume_phase != "post_s" and (
            _resume_phase != "det"
            or (_diag_d_new and _resume_det == 0)):
        # M12-R: determination-entry checkpoint — the sweeps are done
        # and the dry-rule decision is in the state, so a crash in round
        # 1 resumes here instead of re-running the last sweep. Written
        # AFTER the end_of_D diagnostic (round 7, finding 4) so that a
        # det_done = 0 resume never repeats it and never loses it. The
        # diagnostic is output-only, so the saved STATE is unchanged.
        # review round 9 (LOW, case b): a det_done = 0 resume that just
        # TOOK the reading re-saves the same checkpoint WITH the record,
        # so a second crash cannot re-take it (exactly-once).
        _save_ckpt("det", det_done=0)
    while not _r0_only and _resume_phase != "post_s":
        undet = sorted(d for d, st in status.items()
                       if st[0] == "unknown" and d not in val)
        # P-6: the `nz_scan` bucket -- 6 s at L = 10 and 145 s at
        # L = 11 -- was a SECOND full scan of `status` at the bottom of
        # this loop, computing a number this scan recomputes one
        # statement later under the identical predicate. Nothing
        # mutates `status` or `val` between the two (the loop back-edge
        # is the only path), so `len(undet)` here IS the value that
        # scan produced. The round line is therefore printed at the top
        # of the NEXT iteration, and once more before the break, which
        # keeps the log's line-per-round shape. Verified at L = 10: the
        # three `det round … undetermined` lines are identical to the
        # pre-change run (52 / 8 / 0), elapsed stamps aside.
        if r and _round_t is not None:
            if _VERIFY_NZ:
                assert len(undet) == _n_undet_ref, \
                    "det-round undetermined count diverged"
            print(f"  det round {r}: fibres {len(opened)}, undetermined "
                  f"{len(undet)} ({_round_t - t0:.0f}s)")
        if det_dump["entry"] is None:
            _close_barrier(undet)      # M12-D.2: the last sweep's record
            with clock("state_sha"):
                det_dump["entry"] = {
                    "fibres_sha": _sha16_incr("fibres", opened),
                    "graphs_sha": _sha16_incr("graphs", graphs),
                    "values_sha": values_sha(),
                    "n_undet": len(undet),
                    "undet": sorted(d.hex() for d in undet)}
            print(f"  det entry: fibres {det_dump['entry']['fibres_sha']} "
                  f"graphs {det_dump['entry']['graphs_sha']} "
                  f"values {det_dump['entry']['values_sha']} "
                  f"undet {len(undet)}")
        if not undet:
            break
        ts = time.time()
        survey(undet, det_pool)
        pairs = budget_pairs(undet, surveys, opened, budget)
        if not pairs:
            _eliminate(blocked, status, val, value_of, publish=publish_value)
            solve()                 # the mandatory drain after a batch publisher
            break
        seen = open_keys(pairs, det_pool, "determine")
        # the round's own opens are still `pending` here (solve() runs
        # after the dump), so the records are read from RAM (D-23 §4)
        det_dump["rounds"].append({
            "round": r + 1, "n_undet": len(undet),
            "opened": sorted(
                ({"key": k.hex(), "rhs": getrec(k)[2],
                  "members": sorted(
                      [d.hex(), a] for d, a in
                      zip(iter_digs(getrec(k)[0]), getrec(k)[1]))}
                 for k in seen), key=lambda o: o["key"])})
        walls["determine"] += time.time() - ts
        solve()
        r += 1
        _save_ckpt("det", det_done=r)
        if _VERIFY_NZ:
            # the deleted scan itself, kept only under the flag, so the
            # next iteration can assert it against `len(undet)`
            _n_undet_ref = sum(1 for d, st in status.items()
                               if st[0] == "unknown" and d not in val)
        # the instant the round's work ended, so the printed elapsed is
        # still stamped here rather than at the next iteration's top.
        # It is not identical to the old stamp: that one was taken
        # AFTER the scan this change deletes, so it ran ~12 s later per
        # round at L = 11. The stamp is a log field, in no sha.
        _round_t = time.time()
    if diag_unswept and det_pool is not None:
        # v10 (M-P4a): after a Phase-P resume this reading would not be
        # the end-of-S boundary any more -- the stage has already opened
        # fibres. Decide by the RESTORED LOG, not by phase inference:
        # round 9's `end_of_D` lesson, applied to the other boundary.
        if any(r.get("at") == "end_of_S" for r in _diag_unswept):
            print("  diag-unswept @end_of_S: already recorded — restored "
                  "from the checkpoint, not repeated")
        else:
            unswept_nonzero(det_pool, "end_of_S")

    # ---- Phase P: the after-S closure sweep (opt-in, --post-s-sweep) ----
    # M-4H (`scientific_log/missing_four/`). Phase D's sweeps drive on
    # graphs that are ALREADY nonzero-VALUED, and a seed has no value
    # until propagation gives it one. A seed first valued in Phase S is
    # therefore never driven on, and any nonzero graph reachable only
    # through that seed's fibres is never discovered at all -- an
    # equation that is never GENERATED, which no self-consistency check
    # can see. That is the measured shape of the four unreachable
    # loop-12 graphs: all 38 of their cusp fibres carry exactly one
    # nonzero co-member, and every one of those 31 partners is a seed.
    #
    # The stage alternates to fixpoint:
    #   (a) open EVERY unopened fibre of every currently-nonzero graph;
    #   (b) determine whatever that discovered, on the same K budget.
    # (b) can make new graphs nonzero, which is why (a) repeats.
    #
    # IDEMPOTENT: it only ever opens keys not already in `opened`, so a
    # crash re-runs whatever it lost without double-opening anything.
    # That is the CORRECTNESS argument, and it used to be the whole story:
    # until 2026-09-07 the stage took no checkpoint of its own, so a crash
    # anywhere in it resumed from the last det checkpoint and redid the
    # entire stage (measured, `post_s_closure/` M-P0.5). Since v10 it
    # saves at every round boundary under the `post_s` phase tag, so a
    # crash costs one round; the documented trap that a det-phase resume
    # must not re-enter the Phase D sweep loop is untouched, and a
    # `post_s` resume skips the determination loop as well.
    #
    # DRIVERS: the FRONTIER (v11, M-P4b) -- the graphs that became nonzero
    # since the last round -- not a rescan of every nonzero graph.
    # `--post-s-global` restores the rescan; the two offer the same
    # triples by `post_s_closure/DESIGN.md` §2, checked at every round
    # under BOOTSTRAP_RULES_VERIFY_FRONTIER=1.
    #
    # MEASURED no-op at L = 8, 9, 10 and 11 under the gated standard
    # configurations (`--diag-unswept`: 0 nonzero graphs hold an unopened
    # fibre at the end of Phase S), so it does not perturb any certified
    # result there. That is a MEASUREMENT, not a construction guarantee --
    # there is no `L >= 12` guard, and forcing a late nonzero seed (e.g.
    # via `--inject-values`) could make it productive at a lower order
    # (review round 4, finding 5). At L = 12 the population is provably
    # >= 31 without a run: the four's partners are nonzero and the fibre
    # holding each target was never opened.
    _post_s_log = []
    if post_s_sweep and not _r0_only and det_pool is not None:
        in_phase[0] = True   # review round 4, finding 6: this stage calls
        # solve(), and `_acct` adds the out-of-phase solve time on top of
        # the phase buckets -- without this the first productive Phase P
        # would count its solve twice and could exceed the total wall.
        #
        # M-P2: the control flow itself is `run_post_s_sweep`, module
        # level, so the orchestration can be driven by a toy state model
        # in tests instead of only by a 12-loop campaign. Everything the
        # stage touches arrives through these callbacks, and each one is
        # the SAME object production uses elsewhere in this function.
        def _post_s_undet():
            return sorted(d for d, st in status.items()
                          if st[0] == "unknown" and d not in val)

        def _frontier_drivers():
            """Snapshot-and-clear (DESIGN.md §2): the round drives on what
            became nonzero since the last one, and everything that becomes
            nonzero DURING the round lands in the emptied set for the
            next. Sorted for a deterministic log; `unopened_pairs` sorts
            the triples anyway."""
            drv = sorted(frontier)
            frontier.clear()
            return drv

        def _post_s_verify(drv, pairs):
            """The frontier's falsifier: what would the GLOBAL rescan have
            offered? Triple-set equality, not key-set equality -- the
            owner decides the stored spec's labeling and hence the record
            bytes (DESIGN.md §2)."""
            if not _VERIFY_FRONTIER:
                return
            nz = nonzero_digests()
            survey(nz, det_pool)
            ref = unopened_pairs(nz, surveys, opened)
            assert ref == pairs, (
                f"frontier/global driver sets diverge: {len(pairs)} "
                f"triples from {len(drv)} frontier graphs vs {len(ref)} "
                f"from {len(nz)} nonzero graphs")
            print(f"  post-S VERIFY_FRONTIER ok: {len(drv):,} drivers "
                  f"reproduce the {len(nz):,}-graph rescan exactly "
                  f"({len(pairs):,} triples)", flush=True)

        def _post_s_unopened(ds):
            """B-8a: under --presat, the round's unopened triples less
            the pre-satisfied keys -- after the prepass, same test as the
            sweeps, SAME sorted order (the owner of a shared key is still
            the smallest triple). Determination (`det_fresh`) is never
            filtered: §2.5's Phase-S exit argument needs every fresh fibre
            of an undetermined graph eligible."""
            pairs = unopened_pairs(ds, surveys, opened)
            if not presat:
                return pairs
            st = _presat_prepass(ds, det_pool, phase_tag[0])
            out, n_t, n_d = presat_filter_sorted(pairs, _ps)
            st["tested_keys"] = n_t
            st["deferred_keys"] = n_d
            # what the round OFFERS to open_keys; the opened count is the
            # round's own record in `post_s_sweep`
            st["offered_keys"] = n_t - n_d
            presat_stats.append(st)
            print(f"  post-S presat: tested {n_t:,} keys, deferred "
                  f"{n_d:,}", flush=True)
            return out

        _post_s_ops = PostSOps(
            drivers=(nonzero_digests if (post_s_global or presat)
                     else _frontier_drivers),
            verify=_post_s_verify,
            survey=lambda ds: survey(ds, det_pool),
            unopened=_post_s_unopened,
            det_fresh=lambda ds: budget_pairs(ds, surveys, opened, budget),
            open_keys=lambda pairs, bucket: open_keys(pairs, det_pool,
                                                      bucket),
            solve=solve,
            undetermined=_post_s_undet,
            eliminate=lambda: _eliminate(
                blocked, status, val, value_of, publish=publish_value),
            n_graphs=lambda: len(graphs),
            n_nonzero=lambda: len(nonzero_digests()),
            set_phase=lambda pr: phase_tag.__setitem__(0, f"p{pr}"),
            add_wall=lambda el: walls.__setitem__("post_s",
                                                  walls["post_s"] + el),
            # M-P4a: the recovery point. The round is over, `pending` is
            # empty, the stream is flushed -- a crash in round pr+1 now
            # costs one round instead of the stage.
            save=lambda pr: _save_ckpt("post_s", post_s_done=pr),
            log=lambda m: print(m, flush=True))
        memprof("post_s_entry")      # M-P3: the stage's own footprint,
        _post_s_log = _resume_post_s_log      # cold vs warm `surveys`
        _post_s_ref[0] = _post_s_log
        if _resume_phase == "post_s":
            print(f"  post-S sweep: resuming after round "
                  f"{_resume_post_s} ({len(_post_s_log)} record(s) "
                  f"restored)", flush=True)
        run_post_s_sweep(_post_s_ops, start_round=_resume_post_s,
                         records=_post_s_log)
        memprof("post_s_exit")       # (output-only)
        in_phase[0] = False
        print(f"  post-S sweep: {len(_post_s_log)} productive round(s), "
              f"{n_opened['post_s']} + {n_opened['post_s_det']} fibres, "
              f"{walls['post_s']:.0f}s")
        if diag_unswept:
            unswept_nonzero(det_pool, "after_post_s")

    if det_pool is not None:
        det_pool.terminate()
        det_pool.join()
    with clock("state_sha"):
        det_dump["final_values_sha"] = values_sha()
    if dump_det:
        Path(dump_det).write_text(json.dumps(det_dump, indent=1))
        print(f"  det dump -> {dump_det}")

    memprof("pre-certify")

    # ---- certification ----
    ts = time.time()
    # P-6: `certify` is 1,332 s at L=11 -- 27 % of the run -- and the
    # mixed 12->11 cost model scales it as part of the serial term. Its
    # blocks have very different fates in a `--no-truth` campaign
    # (load_loop, the digest map and both truth comparisons do not run
    # at all), so time them separately instead of scaling the sum.
    # Purely additive: `cert_parts` enters no sha, and nothing reads it.
    cert_parts = {"load_truth": 0.0, "digest_map": 0.0,
                  "truth_cmp": 0.0, "truth_missing": 0.0,
                  "residual": 0.0}

    @contextmanager
    def cpart(name):
        _t = time.time()
        try:
            yield
        finally:
            cert_parts[name] += time.time() - _t

    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.highlights import highlight_orbits
    from bootstrap_rules.symmetry import graph_key as gk

    # K3: no-ground-truth mode (the 13-loop situation) — skip every
    # comparison against shipped loop-L data. What remains certifiable
    # without truth: (a) zero residuals across ALL opened equations
    # (nontrivial for inherited values — equations overlap), (b) no
    # undetermined unknown, (c) the discovery-time oracle asserts
    # (descent conflict, INHERIT/ZERO conflict) never fired. The
    # complement-zero claim rests on Law R + the dry rule; DT-less
    # exemptions need an independent census at a new loop order.
    if no_truth:
        dL = None
        wrong = unmapped = wrong_dropped = 0
        missing_bad = []
        dig_of = {}
    else:
        with cpart("load_truth"):
            dL = load_loop(L)
    # K2(d): the loop-L canonical digests are a pure function of the
    # shipped dataset (given the engine + cert version), so cache
    # them once in row order — certification re-runs then skip the
    # full canonicalization pass (at 12 this pass is the ~730 core-h
    # item; the cache turns every rerun warm). Invalidate by deleting
    # data/digest_cache/ if the engine or canonical labeler changes.
    # NB at L=12 replace the Python dict with a sorted-array join —
    # a 620M-entry dict would not fit.
    # cache name carries provenance (review): the engine and a hash of
    # the labeler sources — an engine/labeler change makes the old
    # cache unreachable instead of silently misleading certification
    lab_src = b"".join(
        (ROOT / "src" / "bootstrap_rules" / f).read_bytes()
        for f in ("canonical.py", "engine_nauty.py"))
    prov = (os.environ.get("BOOTSTRAP_RULES_ENGINE", "pure") + "-"
            + hashlib.sha256(lab_src).hexdigest()[:8])
    dcache = ROOT / "data" / "digest_cache" / f"loop_{L}.{prov}.bin"
    if no_truth:
        pass
    elif dcache.exists():
        with cpart("digest_map"):
            blob = dcache.read_bytes()
            assert len(blob) == DIG * len(dL), "stale digest cache"
            dig_of = {blob[i * DIG:(i + 1) * DIG]: i
                      for i in range(len(dL))}
        print(f"  certify: digest cache hit ({dcache.name})")
    else:
        with cpart("digest_map"):
            _G["dL_cert"] = dL
            with Pool(procs) as pool:
                chunks = [range(s, min(s + 500, len(dL)))
                          for s in range(0, len(dL), 500)]
                dig_of = {}
                for part in pool.imap_unordered(_digest_chunk, chunks):
                    dig_of.update(part)
            row_digs = [b""] * len(dL)
            for d, i in dig_of.items():
                row_digs[i] = d
            assert all(row_digs), "digest collision across dataset rows"
            dcache.parent.mkdir(exist_ok=True)
            dcache.write_bytes(b"".join(row_digs))
    if not no_truth:
        with cpart("truth_cmp"):
            wrong = unmapped = 0
            for d in graphs:
                i = dig_of.get(d)
                if i is None:
                    unmapped += 1
                    continue
                v = value_of(d)
                if v is None or v != Fraction(dL.coeffs[i]):
                    wrong += 1
            # W-4: the dropped complement is checked graph by graph too
            wrong_dropped = 0
            for d in zero_known:
                i = dig_of.get(d)
                if i is None:
                    unmapped += 1
                    continue
                if dL.coeffs[i] != 0:
                    wrong += 1
                    wrong_dropped += 1
        with cpart("truth_missing"):
            missing_nz = [i for d, i in dig_of.items()
                          if d not in graphs and d not in zero_known
                          and dL.coeffs[i] != 0]
            missing_bad = [i for i in missing_nz
                           if highlight_orbits(dL.fgraphs[i],
                                               "double_triangle")[1]]
    # P-6: the residual pass recomputes every opened equation from the
    # final values and counts the failures. It is PURE VERIFICATION and
    # it is what certify still costs in `--no-truth`, the mode a 12- or
    # 13-loop campaign runs in: 18.9 s of certify's 52.4 at L = 10 and
    # 83 % of the 22.7 s that survives `--no-truth` there. (Not the
    # ~5 s P-4a reported — that figure came from attributing parent
    # py-spy samples by source line, and the timers say 3.8x more.)
    #
    # Three exact rewrites, ranked by what the L = 9 probe measured
    # (all variants returned the same n_resid):
    #   * THE ARITHMETIC, which is the win. Accumulate one reduced
    #     (num, den) integer pair and finish with a cross-multiplication
    #     instead of building a Fraction per member and per fibre:
    #     1.56 -> 0.38 s with everything else held fixed (4.1x).
    #   * `Fraction(st[1])` re-parsed the same few strings once per
    #     member OCCURRENCE — 253,233 parses of 9 distinct strings at
    #     L = 9. Cache keyed by the STRING, not by the digest: the cache
    #     is O(distinct coefficient values) (9 at L = 9), where a
    #     digest -> value map would be O(graphs) and would not fit at 12.
    #   * the same for the rhs string, once per fibre.
    # 3.18 -> 0.38 s at L = 9 (8.4x). The per-step gcd is deliberate:
    # leaving the accumulator unreduced is marginally faster (0.35 s)
    # but its denominator grows as the product of the member
    # denominators, and fibres are already 25 members wide at L = 9.
    #
    # SHA-NEUTRAL BY CONSTRUCTION, and more strongly than that: nothing
    # in this block writes to any state that any sha reads. It computes
    # one counter. The arithmetic is exact on both sides — a/b == c/d
    # over the rationals is a*d == c*b over the integers, which is what
    # `Fraction.__eq__` does after normalization.
    # M12-2 / W-2: the streaming certify — ONE pass in sorted-key order
    # fusing the residual count and content_sha. Two invariants make it
    # byte-identical to the original pair of loops over the dict:
    # content_sha's update sequence is exactly the original one (key,
    # then sorted (member, aut) pairs, then rhs, over sorted keys), and
    # the residual count is order-independent (each equation checks
    # independently; the exact rational accumulation reduces at every
    # step, and a/b == c/d is decided by cross-multiplication whatever
    # order the members came). W-2: the sorted order comes from a numpy
    # index over the record stream (every consumed record, plus the
    # blocked ones flushed now), not from `sorted(fibres)`; the records
    # are read back through an mmap in that order — the file fits the
    # page cache at every gate order, and the L = 12 campaign runs
    # --no-record-stream, where this pass does not exist.
    _stream_content_sha = None
    n_resid = None
    n_skipped = 0      # only ever nonzero under --stop-after=r0
    if stream_w is not None:
        with cpart("residual"):
            import numpy as np
            flush_blocked_to_stream()
            _keys, _offs = _stream_index()
            _order = np.argsort(_keys, kind="stable")
            del _keys
            _mm_obj = _mm_fh = None
            if stream_state["off"]:
                import mmap as _mmap_mod
                _mm_fh = _stream_reader()      # the held inode
                _mm_obj = _mmap_mod.mmap(_mm_fh.fileno(), 0,
                                         access=_mmap_mod.ACCESS_READ)
            hc = hashlib.sha256()
            n_resid = 0
            _sc, _rc = {}, {}
            for _i in _order:
                rec_off = int(_offs[_i])
                key = _mm_obj[rec_off:rec_off + 16]
                digs, auts, rhs = _read_stream_record(_mm_obj, rec_off)
                pairs = list(zip(iter_digs(digs), auts))
                hc.update(key)
                for d, a in sorted(pairs):
                    hc.update(d)
                    hc.update(str(a).encode())
                hc.update(rhs.encode())
                num, den = 0, 1
                checkable = True
                for d, a in pairs:
                    st = status[d]
                    if st[0] == "inherit":
                        pq = _sc.get(st[1])
                        if pq is None:
                            _f = Fraction(st[1])
                            pq = _sc[st[1]] = (_f.numerator,
                                               _f.denominator)
                        p, q = pq
                    elif st[0] == "zero":
                        p, q = 0, 1
                    else:
                        v = val.get(d)
                        if v is None:
                            assert _r0_only, \
                                "undetermined member at certification"
                            n_skipped += 1
                            checkable = False
                            break
                        p, q = v.numerator, v.denominator
                    q *= a
                    num = num * q + p * den
                    den *= q
                    g = _gcd(num, den)
                    if g > 1:
                        num //= g
                        den //= g
                if not checkable:
                    continue
                r = _rc.get(rhs)
                if r is None:
                    _f = Fraction(rhs)
                    r = _rc[rhs] = (_f.numerator, _f.denominator)
                if num * r[1] != r[0] * den:
                    n_resid += 1
            del _order, _offs
            if _mm_obj is not None:
                _mm_obj.close()
                _mm_fh.close()
            _stream_content_sha = hc.hexdigest()[:16]
        print(f"  certify: streamed {stream_state['n']} records in "
              f"sorted-key order ({stream_state['off'] / 1e9:.2f} GB "
              f"record stream)")
        memprof("post-stream-certify")
    else:
        print("  certify: --no-record-stream — no uniform residual audit "
              "and no content_sha (inline solve() checks only)")
    walls["certify"] = time.time() - ts
    print("  certify parts (s): "
          + ", ".join(f"{k} {v:.1f}" for k, v in cert_parts.items())
          + f"; survives --no-truth: "
            f"{cert_parts['residual']:.1f}"
            f"/{walls['certify']:.1f}")
    _fin_t = time.time()

    n_unknown = sum(1 for st in status.values() if st[0] == "unknown")
    # no-truth mode: the truth-only metrics were NOT checked — report
    # them as n/a everywhere (print + JSON), never as passing zeros
    # (review 2026-08-02)
    na = "n/a(no-truth)"
    _nres = "n/a(no-record-stream)" if n_resid is None else n_resid
    print(f"\nP(L={L}) RESULT: {len(opened)} fibres "
          f"(round0 {n_opened['round0']}, sweeps "
          f"{n_opened['sweep']}, determination "
          f"{n_opened['determine']}, post-S {n_opened['post_s']}+"
          f"{n_opened['post_s_det']}), {len(graphs)} graphs "
          f"({na if no_truth else unmapped} unmapped), "
          f"unknowns {n_unknown}, values wrong "
          f"{na if no_truth else wrong}"
          + (f" (of which dropped-zero graphs wrong "
             f"{na if no_truth else wrong_dropped})"
             if not zero_registry else "")
          + f"; missing nonzero non-DT-less: "
          f"{na if no_truth else len(missing_bad)}; "
          f"opened-equation residual failures {_nres}/{len(opened)}"
          + (f" ({n_skipped} unchecked — undetermined members, expected "
             f"under --stop-after=r0)" if n_skipped else ""))
    print(f"K1 PATHS: embed {kpath['embed'][0]} fibres / "
          f"{kpath['embed'][1]:.0f} core-s "
          f"({kpath['embed'][1] * 1000 / max(kpath['embed'][0], 1):.1f} "
          f"core-ms/fibre), chord-embed {kpath['chord'][0]} / "
          f"{kpath['chord'][1]:.0f} core-s "
          f"({kpath['chord'][1] * 1000 / max(kpath['chord'][0], 1):.1f}), "
          f"fc-chord {kpath['fcchord'][0]} / "
          f"{kpath['fcchord'][1]:.0f} core-s "
          f"({kpath['fcchord'][1] * 1000 / max(kpath['fcchord'][0], 1):.1f}), "
          f"class-walk {kpath['walk'][0]} / "
          f"{kpath['walk'][1]:.0f} core-s "
          f"({kpath['walk'][1] * 1000 / max(kpath['walk'][0], 1):.1f}), "
          f"rule-C served {kpath['rulec'][0]} / "
          f"{kpath['rulec'][1]:.0f} core-s "
          f"({kpath['rulec'][1] * 1000 / max(kpath['rulec'][0], 1):.2f})")
    if rulec:
        _rm = {k: v[0] for k, v in sorted(kpath.items())
               if k.startswith("rulec_")}
        print(f"RULE C: {'ON' if rulec else 'off'}; served "
              f"{kpath['rulec'][0]}; misses/verifies {_rm}; per phase "
              + "; ".join(f"{ph}: served {d.get('rulec', [0])[0]} of "
                          f"{sum(v[0] for k, v in d.items() if k in ('embed', 'walk', 'chord', 'fcchord', 'rulec'))}"
                          for ph, d in kpath_by_phase.items()))
    # (the WALLS line moved to just before the artifact write, so it can
    # report the `finalize` bucket and the accounted fraction — B-0)
    n_undet_final = sum(1 for d, st in status.items()
                        if st[0] == "unknown" and d not in val)
    if no_truth and _r0_only:
        # M12-4: determination never ran, so `n_undet_final` is large BY
        # CONSTRUCTION and the no-truth criterion below would report
        # FAILED for a run that did exactly what was asked (review, round
        # 7 -- caught before the node was spent). What IS still a real
        # check here: every equation whose members are all determined
        # must hold.
        # W-5 (2026-09-03): `--no-record-stream` sets `n_resid` to None BY
        # DECLARATION -- there is no stream to walk, so no uniform
        # residual audit -- and `n_resid == 0` made that a FAILED verdict
        # for a run that did exactly what was asked. The full-run branch
        # below already reads None as "inline only"; this one did not, and
        # `--stop-after=r0 --no-record-stream` is precisely the L = 12
        # campaign-mode pricing leg. Same shape as the branch below: None
        # is a declaration, not a passing zero, and the verdict says so.
        ok = n_resid == 0 or n_resid is None
        if not ok:
            _verdict = (f"FAILED (round-0 rehearsal): {n_resid} residual "
                        f"failures")
        elif n_resid is None:
            _verdict = (f"ROUND-0 REHEARSAL OK (INLINE ONLY, --no-record-"
                        f"stream) — NO uniform residual audit and no "
                        f"content_sha; solve()'s inline checks only. "
                        f"{n_undet_final} graphs undetermined and all "
                        f"{len(opened)} equations unchecked, both EXPECTED "
                        f"(no determination phase). This is a RATE "
                        f"MEASUREMENT, not a certification.")
        else:
            _verdict = (f"ROUND-0 REHEARSAL OK — {n_resid} residual "
                        f"failures over the {len(opened) - n_skipped} "
                        f"checkable equations; {n_undet_final} graphs "
                        f"undetermined and {n_skipped} equations "
                        f"unchecked, both EXPECTED (no determination "
                        f"phase). This is a RATE MEASUREMENT, not a "
                        f"certification.")
        print("P(L) " + _verdict)
    elif no_truth:
        ok = (n_resid == 0 or n_resid is None) and n_undet_final == 0
        # B-8b-1 [r8-3]: under --presat-d0 most D0 values were never
        # delivered by a fibre, so "oracle asserts" alone would hide that
        # they rest on the rung rule; the line says how many were checked
        _d0_clause = ""
        if presat_d0:
            _n_chk = _verify_d0_rec["checked"] if _verify_d0_rec else 0
            _d0_clause = (f"; D0 values ORACLE-checked in this invocation: "
                          f"{_n_chk:,} of {len(_d0_digests):,} (unchecked "
                          f"ones rest on the rung rule; those emitted by "
                          f"several nonzero sources also on D0's "
                          f"agreement check)")
        print("P(L) " + (("SELF-CONSISTENT — no-truth certification "
                          "(residuals+determination+oracle asserts); "
                          "complement rests on Law R + dry rule"
                          if n_resid is not None else
                          "SELF-CONSISTENT (INLINE ONLY, --no-record-"
                          "stream) — determination + oracle asserts + "
                          "solve()'s inline checks; NO uniform residual "
                          "audit and no content_sha; complement rests on "
                          "Law R + dry rule") + _d0_clause
                         if ok else "FAILED (no-truth)"))
    else:
        ok = (wrong == 0 and unmapped == 0 and not missing_bad
              and (n_resid == 0 or n_resid is None))
        print("P(L) " + (("EXACT — spec certification passed"
                          if n_resid is not None else
                          "EXACT (values vs shipped; INLINE residuals "
                          "only, --no-record-stream)")
                         if ok else "FAILED"))
    if emit:
        # the pipeline's PRODUCT: the solved coefficient vector
        # (digest -> status/value), independent of any shipped data
        _n_emit = 0
        # round 8, finding 4: durable, because `_drop_stream()` destroys
        # the recovery material below and this file is what the REQUIRED
        # W-8 census consumes
        with durable_write(emit) as fh:
            for d, st in iter_status_and_zero():
                if st is None:            # W-4 dropped: certified zero
                    fh.write(f"{d.hex()}\tzero\t0\n")
                else:
                    v = value_of(d)
                    fh.write(f"{d.hex()}\t{st[0]}\t"
                             f"{'?' if v is None else v}\n")
                _n_emit += 1
        print(f"  emitted {_n_emit} (digest, status, value) "
              f"rows -> {emit}")
        # W-8: coverage is a REQUIRED post-run stage. This certification —
        # truth or no-truth — cannot see a nonzero graph the run never
        # generated (P(12) missed 6 of 35,503,735 while SELF-CONSISTENT).
        print(f"  COVERAGE (W-8, required): python scripts/"
              f"nonzero_digest_census.py --loop={L} --emit={emit} "
              f"--positive-control [--artifact=<this run's json>]  "
              f"(jobs/maxwell/coverage_census.sh for L >= 11)")
    h = hashlib.sha256()
    for d in sorted(graphs):
        h.update(d)
    _kb = opened.sorted_keys_bytes()
    # B-8b-1 [r9]: `opened_sha` -- `_sha16` over the FINAL opened-key set,
    # the same bytes `fibres_sha` hashes at every barrier. `system_sha`
    # mixes graph digests and fibre keys, so no final sha held the opened
    # set alone. Written for every run; output-only, enters no sha.
    _ho = hashlib.sha256()
    for off in range(0, len(_kb), 1 << 26):
        h.update(_kb[off:off + (1 << 26)])
        _ho.update(_kb[off:off + (1 << 26)])
    del _kb
    system_sha = h.hexdigest()[:16]
    opened_sha = _ho.hexdigest()[:16]
    # content-level identities (review 2026-08-01): system_sha covers
    # the key/digest SETS only. content_sha hashes every equation's
    # full record — (member, aut) multiset order-canonicalized (the
    # raw digs order follows the opener's labeling) + rhs;
    # status_sha hashes every graph's oracle status. Stored specs are
    # deliberately excluded: their labeling is owner-dependent by
    # design and nothing downstream may depend on it (that was the
    # det-phase lottery).
    # computed in the fused certify pass, over identical bytes in
    # identical order; None under --no-record-stream (declared, not
    # a passing zero)
    content_sha = _stream_content_sha
    hg = hashlib.sha256()
    for d in sorted(status):
        hg.update(d)
        hg.update(repr(status[d]).encode())
    status_sha = hg.hexdigest()[:16]
    print(f"SHAS: system {system_sha} content {content_sha} "
          f"status {status_sha} values {values_sha()}")
    print(f"  opened_sha {opened_sha} ({len(opened):,} fibres)")
    # R1/R2 discovery census: when was each NONZERO graph (and each
    # nonzero SEED — oracle-unknown, the straggler theorem's open
    # residue) first delivered. Late-sweep nonzero seeds are the
    # object of the R1 sweep-depth question; their digests are kept
    # for R2 dissection.
    disc_census = {}
    seed_census = {}
    late_seeds = []
    for d, st in status.items():
        v = value_of(d)
        if v is None or v == 0:
            continue
        tag = disc.get(d, "?")
        disc_census[tag] = disc_census.get(tag, 0) + 1
        if st[0] == "unknown":
            seed_census[tag] = seed_census.get(tag, 0) + 1
            # B-8b-1: "d0" is an early tag, as before W-1 (a D0 graph is
            # INHERIT, never a seed, so this is for the record)
            if tag not in ("d0", "r0", "s1"):
                late_seeds.append([d.hex(), tag])
    print(f"R1 census: nonzero by discovery {disc_census}; "
          f"nonzero seeds {seed_census}; late seeds "
          f"{len(late_seeds)}")

    # W-2 bookkeeping + teardown: record-stream stats into the JSON, then
    # drop the stream (regenerable; data/ is git-ignored and quota'd)
    import resource
    if _wrss_stop is not None:
        _wrss_stop.set()
        print(f"  MEMPROF workers: peak PSS {_wrss['peak_pss'] / 2**30:.2f} "
              f"GiB over {_wrss['nproc']} procs during '{_wrss['phase']}' "
              f"(naive RSS sum would say "
              f"{_wrss['peak_rss_sum'] / 2**30:.1f}); parent PSS at that "
              f"moment {_wrss['parent_pss'] / 2**30:.2f}; total "
              f"{(_wrss['peak_pss'] + _wrss['parent_pss']) / 2**30:.2f} GiB "
              f"({_wrss['samples']} samples, {_wrss['unreadable']} "
              f"unreadable)")
        # THE LINE THAT ANSWERS THE COPY-ON-WRITE QUESTION. `Private_*`
        # is memory a worker holds alone -- pages it wrote and thereby
        # un-shared, plus its own allocations. `Shared_*` is what the
        # fork is still sharing. PSS cannot separate them, which is what
        # made "the workers hold 40.94 GiB" the wrong reading.
        print(f"  MEMPROF workers: PEAK private "
              f"{_wrss['worker_private'] / 2**30:.2f} GiB "
              f"(dirty {_wrss['worker_private_dirty'] / 2**30:.2f}) over "
              f"{_wrss['private_nproc']} procs during "
              f"'{_wrss['private_phase']}'; shared at that moment "
              f"{_wrss['worker_shared'] / 2**30:.2f}, parent private-dirty "
              f"{_wrss['parent_private_dirty'] / 2**30:.2f}; "
              f"private at the PSS peak instead was "
              f"{_wrss['at_pss_peak_private'] / 2**30:.2f} GiB")
    maxrss_gb = resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    if not zero_registry:
        print(f"ZERO REGISTRY OFF (W-4): dropped {drop_stats['dropped_graphs']} "
              f"certified-zero graphs (registered {len(graphs)}), "
              f"{drop_stats['dropped_slots']} member slots, "
              f"{drop_stats['empty_records']} records left empty; "
              f"zero_known table {zero_known.nbytes() / 2**20:.1f} MiB")
    print(f"RECORDS: consumed {rec_stats['consumed']}/{len(opened)} "
          f"(stream {stream_state['n']} records, "
          f"{stream_state['off'] / 1e9:.2f} GB), parked ever "
          f"{rec_stats['parked_ever']}, blocked peak "
          f"{rec_stats['blocked_peak']}, blocked at end {len(blocked)}; "
          f"parent maxrss {maxrss_gb:.1f} GB")
    # The teardown of the record stream USED TO BE HERE, before the final
    # artifact write (review round 5, finding 3, pre-existing): a crash in
    # that window left no artifact AND an unresumable checkpoint, because
    # the stream its `stream_off` points at was already gone. Nothing
    # between here and the artifact reads the stream — the last reader is
    # the residual/`content_sha` pass, far above — so the drop simply
    # moves to after the artifact exists. Order now: certify, write the
    # artifact, then destroy the recovery material.
    walls["finalize"] = time.time() - _fin_t
    # B-0 accounting (corrected, review 2026-08-10). The buckets overlap:
    # solve() runs inside the `pull` window (per-batch drain) and
    # outside the `sweep`/`determine` ones. So the exact accounted total
    # adds back only the solve time spent OUTSIDE a phase. The artifact
    # write below (incl. the values_sha it computes) is after the last
    # timer and is reported separately.
    _acct = (sum(v for k, v in walls.items()
                 if k not in ("solve", "solve_in_phase"))
             + walls["solve"] - walls["solve_in_phase"])
    _tot = time.time() - t0
    print(f"WALLS (s, {procs} procs): "
          f"pull {walls['pull']:.0f}, sweeps {walls['sweep']:.0f}, "
          f"determination {walls['determine']:.0f}, "
          f"certify {walls['certify']:.0f}, setup {walls['setup']:.0f}, "
          f"state-sha {walls['state_sha']:.0f}, "
          f"nz-scan {walls['nz_scan']:.0f}, "
          f"post-S {walls['post_s']:.0f}, "
          f"finalize {walls['finalize']:.0f} "
          f"[solve {walls['solve']:.0f}, of which "
          f"{walls['solve_in_phase']:.0f} inside pull/post-S]; "
          f"accounted {_acct:.0f}/{_tot:.0f} "
          f"({100 * _acct / max(_tot, 1e-9):.1f} %); total {_tot:.0f}")
    # S-4 (sweep_closure) sub-hypothesis (b): the parent's task-generator
    # thread does one `key not in opened` probe per (driver, DT-orbit)
    # pair — 32.8 M entries at L = 11, ~600 M projected at L = 12 — and a
    # dict that far past cache is a random-access memory cost that grows
    # with the run. This measures it directly at the final registry size:
    # microseconds per HIT and per MISS on both big dicts. Additive: no
    # sha, nothing reads it back, ~0.2 s.
    def _probe_cost(d, n=200_000):
        import random as _rnd
        _r = _rnd.Random(0)
        ks = list(islice(iter(d), min(len(d), 1_000_000)))
        if not ks:
            return None
        hits = [ks[_r.randrange(len(ks))] for _ in range(n)]
        miss = [bytes(_r.randrange(256) for _ in range(len(ks[0])))
                for _ in range(n)]
        _t = time.perf_counter()
        for k in hits:
            k in d
        t_hit = (time.perf_counter() - _t) / n * 1e6
        _t = time.perf_counter()
        for k in miss:
            k in d
        t_miss = (time.perf_counter() - _t) / n * 1e6
        return {"entries": len(d), "us_per_hit": round(t_hit, 4),
                "us_per_miss": round(t_miss, 4)}

    _probe_costs = {"fibres": _probe_cost(opened),
                    "graphs": _probe_cost(graphs)}
    print(f"  S-4 probe cost: fibres {_probe_costs['fibres']}, "
          f"graphs {_probe_costs['graphs']}")

    _w_t = time.time()
    suffix = f"_{out_tag}" if out_tag else ""
    # M12-D.2: the task ledger is the coordinator's own merge records --
    # the ones this run produced or reused plus, after a resume, the ones
    # the v15 checkpoint restored (plan section 3.2 v5). Nothing is read
    # back by pathname here (review round 19, finding 2).
    _ledger = _ex.ledger() if _ex is not None else None
    # Round 7 (finding 2): fsync + atomic replace + directory fsync, the
    # same crash model `_save_ckpt` already uses, because `_drop_stream()`
    # destroys the recovery material immediately after this returns.
    # B-8b-1 WP3 (found building the gate): "engine" was the LITERAL
    # "nauty", whatever engine ran -- a field a judge could not fail on.
    # It is now the engine the canonicalization module latched (nauty runs
    # write what they always wrote). Output-only; enters no sha.
    from bootstrap_rules import symmetry as _symmetry
    _write_json_durably(OUT.joinpath(f"prototype_L{L}{suffix}.json"),
                        json.dumps({
        "loop": L, "engine": _symmetry.ENGINE, "sweeps": s,
        "budget": budget,
        "r0_budget": r0_budget, "no_truth": no_truth,
        # S-1 (sweep_closure): additive accounting only — enters no sha,
        # nothing in the pipeline reads it back
        "delta_drivers": _DELTA_DRIVERS,
        "delta_driver_log": _delta_log,
        "sweep_gc_off": _SWEEP_GC_OFF,
        "probe_costs": _probe_costs,
        "probe_counts": n_probes,
        "record_stream": bool(record_stream),
        "checkpoint": bool(checkpoint), "resumed_from": resume,
        "sweep_sample": sweep_sample, "inject_values": inject_values,
        "system_sha": system_sha, "content_sha": content_sha,
        "status_sha": status_sha, "final_values_sha": values_sha(),
        "exhaust": exhaust, "fibres": len(opened),
        "opened": n_opened, "graphs": len(graphs),
        "unknown_graphs": n_unknown,
        # S-7 (sweep_closure): how much of the registry is a graph the
        # ORACLE decided ZERO at the moment it was discovered, plus the
        # member slots the fibre records spend on them.  Additive: enters
        # no sha, nothing in the pipeline reads it back.
        "status_census": {
            "graphs": len(graphs),
            "oracle_zero": sum(1 for st in status.values()
                               if st[0] == "zero"),
            "inherit_zero": sum(1 for st in status.values()
                                if st[0] == "inherit" and st[1] == "0"),
            "inherit_nonzero": sum(1 for st in status.values()
                                   if st[0] == "inherit" and st[1] != "0"),
            "unknown": sum(1 for st in status.values()
                           if st[0] == "unknown"),
            "zero_valued_total": sum(1 for d in status
                                     if (value_of(d) or 0) == 0)
            + len(zero_known),
            # W-4: certified-zero graphs kept as digests only
            "dropped_zero": len(zero_known)},
        "zero_registry": bool(zero_registry),
        # B-8a: the pre-satisfaction skip and what it did, per sweep and
        # per Phase-P round (output-only; enters no sha)
        "presat": bool(presat),
        "presat_stats": presat_stats if presat else None,
        # review round 5 (finding 5): output-only and NOT checkpointed, like
        # `ckpt_cadence` -- a resumed run reports its own sweeps / rounds,
        # and its first prepass re-adds every driver (as `new_drivers`)
        "presat_stats_scope": ("this invocation only" if presat else None),
        # B-8b-1 (B8b_DESIGN.md §2 item 8, §1.3): Phase D0 and the round-0
        # test. `d0.sha` is `_sha16` over the sorted D0 digests (the gate
        # binds it to the replay's prediction); `verify_d0` is None unless
        # BOOTSTRAP_RULES_VERIFY_D0=1 ran under --presat-d0, and then
        # counts THIS invocation's ORACLE checks of every D0 graph.
        "presat_d0": bool(presat_d0),
        "d0": ({"graphs": len(_d0_digests), "sha": _d0_sha}
               if presat_d0 else None),
        "verify_d0": _verify_d0_rec,
        # [r9] the final opened-key set's `_sha16` (every run; output-only)
        "opened_sha": opened_sha,
        "drop_stats": dict(drop_stats),
        "wrong_dropped": None if no_truth else wrong_dropped,
        "wrong": None if no_truth else wrong,
        "unmapped": None if no_truth else unmapped,
        "missing_nonzero_nondtless":
            None if no_truth else len(missing_bad),
        "opened_residual_failures": n_resid,
        "opened_residual_unchecked": n_skipped,
        "walls_s": {k: round(v, 1) for k, v in walls.items()},
        # T0.2: what the cadence policy actually did
        # THIS INVOCATION ONLY: `_ck_cad` is not checkpointed, so a resumed
        # run reports its own writes, not the original process's as well.
        "ckpt_cadence": {"written_this_invocation": _ck_cad[3],
                         "skipped_this_invocation": _ck_cad[2],
                         "min_interval_s": _CKPT_MIN_S,
                         "min_delta": _CKPT_MIN_DELTA},
        "certify_parts_s": {k: round(v, 1)
                            for k, v in cert_parts.items()},
        "k1_paths": {k: [v[0], round(v[1], 1)]
                     for k, v in kpath.items()},
        # W-3: Rule C — flag, and the kernel/serve/miss counters per
        # discovery phase (round 0 / each sweep / det). `rulec_miss:*`
        # are the fallback reasons; `rulec_verified` only under
        # BOOTSTRAP_RULES_VERIFY_RULEC=1
        "rulec": bool(rulec),
        "k1_paths_by_phase": {ph: {k: [v[0], round(v[1], 1)]
                                   for k, v in d.items()}
                              for ph, d in kpath_by_phase.items()},
        # W-2: what remains of the fibre store. `parked_ever` is what
        # I-5's falsifier reads (k2_spill.parked before W-2);
        # `blocked_peak` is the resident-record high-water mark.
        "records": {"stream": bool(record_stream),
                    "consumed": rec_stats["consumed"],
                    "stream_records": stream_state["n"],
                    "bytes": stream_state["off"],
                    "parked_ever": rec_stats["parked_ever"],
                    "blocked_peak": rec_stats["blocked_peak"],
                    "blocked_final": len(blocked),
                    "opened_table_bytes": opened.nbytes()},
        "discovery_census": {"nonzero": disc_census,
                             "nonzero_seeds": seed_census,
                             "late_seeds": sorted(late_seeds),
                             # sorted (round 13): raw status insertion
                             # order is schedule-dependent and differed
                             # between a straight and a resumed run;
                             # sorted, the field is resume-stable.
                             # `records` stays UNSORTED bookkeeping:
                             # consumed/bytes/parked are schedule-
                             # dependent by nature and are operational
                             # numbers, not gateable ones.
                             "disc_nonzero": {
                                 d.hex(): disc.get(d, "?")
                                 for d, st in sorted(status.items())
                                 if (value_of(d) or 0) != 0}},
        "diag_unswept": _diag_unswept,
        "post_s_sweep": {"enabled": post_s_sweep, "rounds": _post_s_log},
        "maxrss_gb": round(maxrss_gb, 2),
        "memprof": _memprof_log,
        # M12-1 follow-up / M12-D.2 gate 4: the worker sampler's figures,
        # including the per-worker Private_Dirty maximum per phase
        "memprof_workers": dict(_wrss) if _MEMPROF else None,
        # M12-D.2 (plan sections 4.2, 4.4): the per-barrier parity record
        # (both modes; the shas only under --barrier-shas) and, sharded,
        # the task ledger rebuilt from every merge.json on disk
        "barrier_shas": bool(barrier_shas),
        "barriers": _barriers,
        "sharded": ({"N": shards, "shard_procs": _ex.procs,
                     # the SHARD-DIRECTORY layout version (sharded.py's
                     # FORMAT_VERSION: 2 = M12-D.6 step-1 roles, 3 = step-0).
                     # Distinct from each ledger entry's own "format_version",
                     # which versions the merge record. Recorded so the parity
                     # checker can expect the right role list WITHOUT reading
                     # the flag from its own environment, where a mis-set
                     # shell would pass a run that wrote the other layout.
                     "shard_format_version": _shd.FORMAT_VERSION,
                     "step1": bool(_shd._STEP1),
                     "launcher": _ex.launcher,
                     "allocation": getattr(_ex, "alloc", None),
                     "coordinator_io": _shd.proc_io(),
                     "dir": str(shard_dir), "ledger": _ledger,
                     "max_worker_private_dirty_by_step": {
                         m["step"]: max(
                             (a["meta"].get("memprof", {})
                              .get("max_private_dirty", 0)
                              for a in m["accepted"].values()), default=0)
                         for m in _ledger}}
                    if _ex is not None else None),
        "input_bytes": _input_bytes,
        "worker_rss": dict(_wrss),
        "procs": procs,
        # W-1b: which binary produced this artifact (commit, dirty code
        # paths, argv). Additive; enters no sha.
        "provenance": _G.get("provenance"),
        "wall_s": round(time.time() - t0, 1)}, indent=1))
    print(f"  artifact write (incl. final values_sha): "
          f"{time.time() - _w_t:.0f} s")
    _drop_stream()      # only now: the artifact exists (round 5, f.3)
    if _ex is not None:
        _ex.close()     # the coordinator lock goes with the run locks
    return ok


# W-1b (scientific_log/sweep_closure/POST_CAMPAIGN_PLAN.md §3;
# loop13_programme/IMPROVEMENTS.md D): the CLI REJECTS anything it does not
# know. The previous parser was a chain of `next(... if a.startswith(...))`
# scans, so a misspelt or unsupported flag was silently ignored — which is
# how the final L = 12 campaign leg was launched without the flag it was
# meant to carry (the flag was simply not there). Every accepted flag is
# listed once, here, and an unknown one is a hard exit BEFORE any state is
# built.
_VALUE_FLAGS = {
    "--sweeps": int, "--budget": int, "--procs": int, "--r0-budget": int,
    "--sweep-sample": int, "--dump-det": str, "--emit": str,
    "--out-tag": str, "--dump-state": str, "--stop-after": str,
    "--checkpoint": str, "--resume": str, "--inject-values": str,
    # M12-D.2 (scientific_log/loop12_campaign/M12D2_PLAN.md)
    "--shards": int, "--shard-dir": str, "--shard-procs": int,
    "--shard-kill": str,
    # M12-D.4: the launcher (local | srun), the shard-node count of the
    # allocation, the CPUs each srun step requests (R) and its
    # --threads-per-core
    "--shard-launcher": str, "--shard-nodes": int, "--shard-cpus": int,
    "--shard-threads-per-core": int,
}
# W-7 (owner decision, 2026-09-04): `--rulec` and `--no-zero-registry`
# are the DEFAULT. Both are kept as accepted no-ops so every gate script
# and runbook line written before the flip still means what it said; the
# opt-outs are `--no-rulec` and `--zero-registry`. `--no-record-stream`
# is NOT flipped — it is the only one of the three that gives up a
# certification step (`content_sha` and the uniform residual audit), so
# it stays something an operator has to type (M-4, notes.md 2026-09-03).
_BOOL_FLAGS = ("--exhaust", "--no-truth", "--no-record-stream", "--rulec",
               "--no-rulec", "--no-zero-registry", "--zero-registry",
               "--diag-unswept", "--post-s-sweep", "--post-s-global",
               "--barrier-shas", "--presat", "--presat-d0")
_USAGE = ("usage: pipeline_prototype.py <L> [--sweeps=D] [--budget=K] "
          "[--procs=P] [--exhaust] [--no-truth] [--no-record-stream] "
          "[--no-rulec] [--zero-registry] "
          "[--r0-budget=N] [--sweep-sample=N] [--dump-det=PATH] "
          "[--emit=PATH] [--out-tag=TAG] [--dump-state=PATH] "
          "[--stop-after=r0|s1] [--checkpoint=PATH] [--resume=PATH] "
          "[--inject-values=PATH] [--diag-unswept] [--post-s-sweep] "
          "[--post-s-global] [--shards=N --shard-dir=PATH "
          "[--shard-procs=P] [--shard-kill=<step>:<shard>|coordinator:<step>]] "
          "[--barrier-shas] [--presat [--presat-d0]]\n"
          "  B-8a (scientific_log/barren_fibres/B8_DESIGN.md): --presat "
          "skips, in the sweeps, every candidate fibre pre-satisfied at the "
          "sweep's start (opt-in, default OFF; refused with --shards, "
          "--r0-budget, --budget<=0, --diag-unswept and the delta / "
          "batched sweep modes).\n"
          "  B-8b-1 (scientific_log/barren_fibres/B8b_DESIGN.md): "
          "--presat-d0 (requires --presat) brings Phase D0 back and opens, "
          "in round 0, only the cusp fibres NOT pre-satisfied at the D0 "
          "state (opt-in, default OFF; BOOTSTRAP_RULES_VERIFY_D0=1 "
          "ORACLE-checks every D0 graph).\n"
          "  M12-D.2: --shards runs round 0 and the sweeps in N shard "
          "processes (scripts/sharded.py), DEFER-equivalent by construction; "
          "--barrier-shas adds the per-barrier parity record (both "
          "modes, output-only).\n"
          "  W-7 defaults: Rule C ON (--no-rulec to disable), the "
          "certified-zero registry OFF (--zero-registry to restore it, "
          "which --dump-state requires), record stream ON "
          "(--no-record-stream declines content_sha and the uniform "
          "residual audit).\n"
          "  --diag-unswept: output-only count of nonzero graphs with an "
          "unopened fibre at the end of Phase D (must be 0) and of Phase S "
          "(the after-S sweep population). Touches no sha; holds surveys "
          "for every nonzero graph, so not for an L = 12 campaign.\n"
          "  --post-s-global: drive the after-S sweep from a full rescan "
          "of every nonzero graph instead of the frontier (M-P4b). Same "
          "driver set by the equivalence argument, and the fallback if "
          "that argument is ever doubted -- slow and right.")


def parse_cli(argv):
    """Strict parser: exactly one positional (L), known flags only.
    Returns (L, values, bools); raises SystemExit(2) on anything else."""
    if any(a in ("-h", "--help") for a in argv):
        raise SystemExit(_USAGE)
    positional = []
    values = {}
    bools = set()
    for a in argv:
        if a in _BOOL_FLAGS:
            if a in bools:
                raise SystemExit(f"duplicate flag {a}\n{_USAGE}")
            bools.add(a)
        elif a.startswith("--"):
            name, eq, raw = a.partition("=")
            if name not in _VALUE_FLAGS or not eq:
                raise SystemExit(f"unknown or malformed argument {a!r} "
                                 f"(W-1b: unknown CLI arguments are "
                                 f"REJECTED, not ignored)\n{_USAGE}")
            if name in values:
                raise SystemExit(f"duplicate flag {name}\n{_USAGE}")
            try:
                values[name] = _VALUE_FLAGS[name](raw)
            except ValueError:
                raise SystemExit(f"bad value for {name}: {raw!r}\n{_USAGE}")
        elif a.startswith("-"):
            raise SystemExit(f"unknown argument {a!r}\n{_USAGE}")
        else:
            positional.append(a)
    if len(positional) != 1:
        raise SystemExit(f"expected exactly one positional argument <L>, "
                         f"got {positional}\n{_USAGE}")
    try:
        L = int(positional[0])
    except ValueError:
        raise SystemExit(f"<L> must be an integer, got {positional[0]!r}")
    return L, values, bools


def cli_provenance(argv):
    """What binary ran, for the artifact (W-1b): the HEAD commit of the
    tree this script lives in, whether `scripts/` or `src/` differ from
    it, and the exact argv. A frozen worktree that was advanced under a
    running campaign is invisible to the artifact without this
    (loop12_campaign/notes.md, 2026-09-02 provenance addendum)."""
    import subprocess
    prov = {"argv": list(argv), "cwd": os.getcwd(),
            "script": str(Path(__file__).resolve()),
            # review round 13: the two write roots are environment inputs,
            # so the artifact says which ones this run actually used.
            # The records root is recorded here only AS GIVEN: its
            # canonical name is filled in by `main()` from the descriptor
            # it holds, after it has decided whether this run has a
            # record stream at all and provisioned the root if it is a
            # fresh one -- review round 17 (the eighteenth instance):
            # opening the root HERE, before that decision, cached a
            # descriptor to whatever the name meant at provenance time
            # (or recorded None for a root `main()` then created, which
            # the committed L = 8 gate artifact showed), and opened a
            # root a `--no-record-stream` run never uses.
            "records_root_given": str(RECORDS_ROOT),
            "records_root": None,       # filled in by main(), see above
            "out_dir": str(OUT.resolve()),
            "commit": None, "dirty_paths": None}
    try:
        prov["commit"] = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=60).stdout.strip() \
            or None
        diff = subprocess.run(
            ["git", "-C", str(ROOT), "diff", "--name-only", "HEAD", "--",
             "scripts", "src"],
            capture_output=True, text=True, timeout=60)
        if diff.returncode == 0:
            prov["dirty_paths"] = diff.stdout.split()
    except (OSError, subprocess.SubprocessError):
        pass
    return prov


if __name__ == "__main__":
    L, _v, _b = parse_cli(sys.argv[1:])
    sweeps = _v.get("--sweeps", 1)
    budget = _v.get("--budget", 1)
    procs = _v.get("--procs", 8)
    dump_det = _v.get("--dump-det")
    r0_budget = _v.get("--r0-budget", 0)
    emit = _v.get("--emit")
    out_tag = _v.get("--out-tag", "")
    dump_state = _v.get("--dump-state")
    stop_after = _v.get("--stop-after")
    if stop_after not in (None, "s1", "r0"):
        raise SystemExit(f"--stop-after must be r0 or s1, got {stop_after!r}")
    sweep_sample = _v.get("--sweep-sample", 0)
    if stop_after == "s1" and not (dump_state or sweep_sample):
        raise SystemExit("--stop-after=s1 requires --dump-state "
                         "(unless --sweep-sample)")
    checkpoint = _v.get("--checkpoint")
    resume = _v.get("--resume")
    inject_values = _v.get("--inject-values")
    if resume and not checkpoint:
        raise SystemExit("--resume requires --checkpoint (a resumed run "
                         "must keep checkpointing — round 13)")
    # W-7: resolve the two flipped flags here, once, and refuse a line
    # that asks for both directions rather than silently picking one.
    if "--rulec" in _b and "--no-rulec" in _b:
        raise SystemExit("--rulec and --no-rulec are contradictory")
    if "--zero-registry" in _b and "--no-zero-registry" in _b:
        raise SystemExit("--zero-registry and --no-zero-registry are "
                         "contradictory")
    _diag_unswept_cli = "--diag-unswept" in _b
    _post_s_cli = "--post-s-sweep" in _b
    _post_s_global_cli = "--post-s-global" in _b
    if _post_s_global_cli and not _post_s_cli:
        raise SystemExit("--post-s-global selects HOW the after-S sweep "
                         "picks its drivers; it needs --post-s-sweep")
    if "--presat-d0" in _b and "--presat" not in _b:
        raise SystemExit("--presat-d0 requires --presat (B-8b-1 extends "
                         "the pre-satisfaction skip to round 0)")
    _rulec = "--no-rulec" not in _b
    _zero_registry = "--zero-registry" in _b
    if "--no-record-stream" in _b and dump_state:
        raise SystemExit("--dump-state needs the record stream; drop "
                         "--no-record-stream")
    if dump_state and not _zero_registry:
        raise SystemExit("--dump-state needs the full registry, which is "
                         "no longer the default (W-7, 2026-09-04): add "
                         "--zero-registry")
    _shards = _v.get("--shards", 0)
    _shard_dir = _v.get("--shard-dir")
    _shard_procs = _v.get("--shard-procs")
    _shard_kill = _v.get("--shard-kill")
    _shard_launcher = _v.get("--shard-launcher", "local")
    _shard_nodes = _v.get("--shard-nodes", 1)
    _shard_cpus = _v.get("--shard-cpus")
    _shard_tpc = _v.get("--shard-threads-per-core")
    if _shard_launcher not in ("local", "srun"):
        raise SystemExit("--shard-launcher must be local or srun")
    if (_shard_dir or _shard_procs or _shard_kill or _shard_cpus
            or _shard_tpc) and not _shards:
        raise SystemExit("--shard-dir / --shard-procs / --shard-kill need "
                         "--shards=N")
    if _shards and not _shard_dir:
        raise SystemExit("--shards needs --shard-dir=PATH (a directory "
                         "that does not exist yet, or the one a --resume "
                         "reopens)")
    if L >= 11 and not checkpoint:
        print("WARNING: L >= 11 without --checkpoint — the owner rule "
              "(2026-08-16) requires checkpoints on every long run; "
              "proceeding, but a crash loses everything", flush=True)
    _G["provenance"] = cli_provenance(sys.argv[1:])
    print(f"provenance: commit {_G['provenance']['commit']} dirty "
          f"{_G['provenance']['dirty_paths']} argv "
          f"{_G['provenance']['argv']} records_root_given "
          f"{_G['provenance']['records_root_given']} out_dir "
          f"{_G['provenance']['out_dir']} (the canonical records root is "
          f"printed by main() once it holds it)", flush=True)
    sys.exit(0 if main(L, sweeps, budget, procs,
                       "--exhaust" in _b,
                       dump_det=dump_det, out_tag=out_tag,
                       r0_budget=r0_budget,
                       no_truth="--no-truth" in _b,
                       emit=emit, dump_state=dump_state,
                       diag_unswept=_diag_unswept_cli,
                       post_s_sweep=_post_s_cli,
                       post_s_global=_post_s_global_cli,
                       stop_after=stop_after,
                       checkpoint=checkpoint, resume=resume,
                       sweep_sample=sweep_sample,
                       inject_values=inject_values,
                       record_stream="--no-record-stream" not in _b,
                       rulec=_rulec,
                       zero_registry=_zero_registry,
                       shards=_shards, shard_dir=_shard_dir,
                       shard_procs=_shard_procs, shard_kill=_shard_kill,
                       barrier_shas="--barrier-shas" in _b,
                       shard_launcher=_shard_launcher,
                       shard_nodes=_shard_nodes, shard_cpus=_shard_cpus,
                       shard_threads_per_core=_shard_tpc,
                       presat="--presat" in _b,
                       presat_d0="--presat-d0" in _b)
             else 1)
