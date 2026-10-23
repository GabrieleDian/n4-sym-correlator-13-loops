#!/usr/bin/env python
"""owner_pipeline.py -- the OWNER-RESIDENT coordinator of the intertwined
pipeline P(L) (T2 point 3, 2026-09-18; `scientific_log/loop12_campaign/
T2_DESIGN.md` v4 and COORDINATOR_PLAN.md "Point 3 build spec").

No process holds the state. The coordinator drives BARRIERS over today's
`ShardExecutor` (task identity, issuance, attempts, markers, the
verifying collect, merge.json, the local / srun launcher) and uses it for
both kinds of task:

  the PRODUCER steps -- `pull` (round 0), `A` (survey) and `B` (open) --
  are today's `sharded.run_task`, given a state directory that holds ONE
  manifest of BINDINGS to the owners' K slices (barrier_floor F-4,
  2026-09-23): each owner publishes `known.keys` (= its registered ∪
  dropped) and `opened.keys`, the coordinator binds the N of each by their
  manifest shas, and the producers read them -- the per-owner parts in
  owner order ARE the sorted whole, so the coordinator materialises
  nothing (it used to write and hash 12 GB per barrier at L = 12);

  the OWNER steps -- `R`, `C1 … CG` under the switch rule, tail, `K`, and
  at the end `X` -- are `owner_resident`'s task functions run by
  `sharded.owner_task` on the shard nodes (owner o where shard o runs),
  over input directories the task payload binds by manifest sha.

Barriers: round 0; sweeps to the dry round (the rule from the K counters:
`new_nz` = nonzero inherit registrations + unknowns valued nonzero,
`new_unknown` = U registrations; `--exhaust`: until no fresh record);
determination -- drivers = the merged `unknown.run`, the survey step keeps
the `--budget` smallest fresh keys per driver (`det_fresh`), a zero-triple
survey is the zero-work close, then the elimination task and a drain
barrier if undetermined digests remain; certify -- `X` tasks, the hashing
pass over the final slices and the ledger-bound segments, the four shas
(`SHAS:` line as today), the emit table from the owners' rows,
`CERTIFIED.json`. Every barrier ends in `<round>/CLOSED.json` (the
attempts by manifest sha, the segments, the next drivers, the counters).

`--resume` re-drives the run with the executor's resume: every step is
reused by task identity (an accepted attempt is collected, not
relaunched), the coordinator's own files are write-or-compare, so a
killed run continues from its last complete step; no pickle checkpoint
(`--checkpoint` is accepted and writes a v18 stub naming the shard
directory). Phase P (`--post-s-sweep`) runs since pipeline_completion C-2
(`scientific_log/pipeline_completion/C2_DESIGN.md`): a `p<r>` sweep over the
frontier `nz.run \\ dispatched` then the determination block, to a zero-work
close; `--sweep-sample=K` forces the fixtures (sweep 1 on a 1-in-K sample) and
`--diag-unswept` counts the nonzero graphs holding an unopened orbit at the
end of D, of S and after P. Step-1 mode (`BOOTSTRAP_RULES_SHARD_STEP1`) is refused.

  python scripts/owner_pipeline.py 8 --shards=4 --shard-dir=/path/new
      [--shard-launcher=local|srun --shard-nodes=K --shard-cpus=R]
      [--procs=P] [--sweeps=1] [--exhaust] [--budget=1] [--no-truth]
      [--emit=PATH --emit-expected=REF] [--no-census] [--expect-shas=a,b,c,d] [--resume]
      [--post-s-sweep] [--sweep-sample=K] [--diag-unswept]
      [--shard-kill=r0.C1,2] [--reclaim] [--reclaim-kill=round001_s1.mid-delete] [--step-kill=r0.AV]
      [--presat --presat-audit] [--stop-after=<point>] [--stop-file=PATH]
      [--inject-values=PATH | --resume --late-inject=PATH] [--input=full|nonzero [--input-audit]] [--no-census --accept-uncensused]
`--inject-values` (pipeline_completion C-1, 2026-09-22): a file of `<hex digest>\t<rational>`
rows, consumed at DETERMINATION ENTRY as the prototype does (`pipeline_prototype` ~4979) --
one `inject` owner task on shard 0 publishes the pairs as a generation-0 value layer
(`values.tab`, the elimination's role) with the prototype's semantics (an undiscovered
digest skipped and counted, an undetermined one published, an equal repeat a no-op, a
conflict a refusal), then the elimination's drain barrier (`round<i>_inj`) consumes it.
The file is bound by content (sha256 through a descriptor) into the task and its parsed
FINGERPRINT (blake2b-8 of the sorted pairs, the prototype's) into the run identity
(run.json `flags.inject_values`), so a resume under another injection is refused.
`--reclaim` (default OFF; reclaim_transaction RC-2/RC-3, 2026-09-20): after every
CLOSED.json the coordinator deletes the closed barrier's attempt role files, its
state snapshot and the K slice two closes back through a committed tombstone
(`<b>/RECLAIMED.json`, bound by the next CLOSED.json / the certificate) --
`scripts/owner_reclaim.py` has the rules, the allowlist and the refusals. Output-only:
the four shas, the emit and the census do not depend on it. On `--resume` every closed
barrier is ADOPTED from its CLOSED.json (chain-verified; attempts re-verified through
descriptors, absent role files accepted iff a validated tombstone names them) instead of
re-driven, whatever the flag; an unbound tombstone is completed and bound at the next close.
`--stop-after=<point>` / `--stop-file=PATH` (l13_memory ST, evidence/st/PREREG_ST.md): the run never
BEGINS a barrier past <point> -- d0, r0, s<k>, D (the end of Phase D), S (of Phase S), p<k>, P (of
Phase P), audit, or round<n> (the barrier of index n) -- nor any barrier once PATH exists (absolute,
outside the run directory, absent at the start). It stops where it would begin one, before anything
of it is computed or written: no terminal record, the locks released, exit 0, the artifact
owner_L<L>_<tag>_stopped[.n].json; --resume continues. Neither is in the run identity.
`--late-inject=PATH` (l13_memory LI, evidence/li/PREREG_LI.md): on a `--resume`, the same injection barrier
at Phase P's entry (after Phase S's determination and elimination, before p1), so a run that stopped at
S with free unknowns gets their values (scripts/triangle_closure.py --run=<run> --free-from=<run>
--inject-out) and Phase P sweeps the graphs they make nonzero. Not in the run identity: the barrier binds
the file, a later resume adopts it with or without the flag (with it, the same file), and a run that
has begun Phase P refuses it. One injection per run: refused with --inject-values.
The certificate: CERTIFIED.json binds the four shas, the truth, the residual, the emit table
(and its expected identity when given) AND the W-8 census verdict + artifact; with
--no-census (or no --emit) the artifact is CORE_CERTIFIED.json -- not a gate certificate.
"""
import hashlib
import heapq
import json
import os
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import sharded as sh                                                      # noqa: E402
import owner_resident as OR                                               # noqa: E402
import pipeline_prototype as pp                                           # noqa: E402
import owner_reclaim as RC                                                # noqa: E402
from packed_input import NZ_DIR, PACKED_DIR, PackedLoop                   # noqa: E402

OUT = Path(os.environ.get("BOOTSTRAP_RULES_OUT_DIR", str(SCRIPTS.parent / "scientific_log" / "loop13_programme")))

# The CLOSED.json record's own version -- ONE definition, in the module that VALIDATES
# the record (`owner_reclaim`, where the history of the versions is), used here to write
# it. The two used to be written apart, and F-4's bump to 3 was caught by a kill/resume
# leg rather than by a test. A resume compares CLOSED.json byte for byte, so a directory
# of another version is refused, legibly, rather than adopted.
CLOSED_VERSION = RC.CLOSED_VERSION


def log(msg):
    print(msg, flush=True)


class _Lazy:
    """l13_memory M-2: `run_step`'s drivers= / values= mapping, built one owner at a
    time as `run_step` writes them (it only iterates `.items()`)."""

    def __init__(self, n, fn):
        self.n, self.fn = n, fn

    def items(self):
        for i in range(self.n):
            yield i, self.fn(i)


class DriverSet:
    """l13_memory M-2 (evidence/m2/PREREG_M2.md (a)): one step's drivers, owner by
    owner, WITHOUT holding their bytes. A first pass over each owner's VERIFIED run
    (`OR.verified`: hashed, then mapped -- file pages) keeps the entry offsets and
    lengths of the drivers it selects and their digests; `bytes_of(o)` / `values_of(o)`
    build owner o's drivers / values run on demand, byte-identical to the
    `drivers_from` / `values_for` they replace (an entry's bytes ARE
    `encode_driver(digest, spec)`), and `digs` feeds `OR.merge_sorted_unique`. Digests
    are read as raw 16-byte slices, never through numpy S16 scalars (which strip
    trailing NULs)."""

    def __init__(self, run, name, exclude=None):
        self.run, self.name, self.N = run, name, run.N
        self.raw, self.st, self.ln, self.digs, self.full = [], [], [], [], []
        ex = exclude if exclude is not None and len(exclude) else None
        for o in range(self.N):
            d, m = run._slice(o)
            self._ingest(o, OR.verified(d, name, m), OR.files_of(m)[name]["count"], ex)

    @classmethod
    def _from_runs(cls, runs, exclude=None, name="nz.run"):
        """TEST-ONLY: a DriverSet over in-memory owner runs [(raw, count)] (no slice,
        no registry: `values_of` is unavailable)."""
        self = cls.__new__(cls)
        self.run, self.name, self.N = None, name, len(runs)
        self.raw, self.st, self.ln, self.digs, self.full = [], [], [], [], []
        ex = exclude if exclude is not None and len(exclude) else None
        for o, (raw, cnt) in enumerate(runs):
            self._ingest(o, raw, cnt, ex)
        return self

    def _ingest(self, o, raw, cnt, ex):
        name = self.name
        st = sh.driver_entry_starts(raw, cnt, f"--presat: owner {o} {name}") if cnt else np.zeros(0, np.int64)
        st = np.asarray(st, dtype=np.int64)
        en = np.append(st[1:], len(raw)) if len(st) else st
        ln = (en - st).astype(np.uint32)
        u8 = np.frombuffer(raw, dtype=np.uint8) if len(raw) else np.zeros(0, np.uint8)
        dg = (np.ascontiguousarray(u8[st[:, None] + np.arange(16)]).view("S16").ravel()
              if len(st) else np.frombuffer(b"", dtype="S16"))
        full = True
        if ex is not None and len(dg):
            pos = np.searchsorted(ex, dg)
            hit = pos < len(ex)
            hit[hit] = ex[pos[hit]] == dg[hit]
            if hit.any():
                keep = ~hit
                st, ln, dg = st[keep], ln[keep], dg[keep]
                full = False
        self.raw.append(raw)
        self.st.append(st)
        self.ln.append(ln)
        self.digs.append(dg)
        self.full.append(full)

    @property
    def counts(self):
        return [len(x) for x in self.st]

    @property
    def total(self):
        return sum(self.counts)

    def _select(self, o, mask):
        self.st[o], self.ln[o], self.digs[o] = self.st[o][mask], self.ln[o][mask], self.digs[o][mask]
        self.full[o] = False

    def sample(self, k):
        """--sweep-sample=k on the GLOBAL sorted driver list (`_sample`'s rule): the
        owners are a range partition in digest order, so the global index of owner o's
        j-th driver is the drivers before it plus j; keep index = 0 mod k."""
        off = 0
        for o in range(self.N):
            n = len(self.st[o])
            self._select(o, (off + np.arange(n)) % k == 0)
            off += n
        return self

    def drop_first(self):
        """The audit's negative-control test hook: every owner's first driver left out."""
        for o in range(self.N):
            if len(self.st[o]):
                m = np.ones(len(self.st[o]), bool)
                m[0] = False
                self._select(o, m)

    def bytes_of(self, o):
        raw = self.raw[o]
        if self.full[o]:
            return bytes(raw)
        return b"".join(raw[s:s + n] for s, n in zip(self.st[o].tolist(), self.ln[o].tolist()))

    def values_of(self, o):
        """`values_for`'s run for owner o: the value string of every selected driver,
        from owner o's registry in the current K slice; every failure is a refusal."""
        raw = self.raw[o]
        d_, m = self.run._slice(o)
        reg = OR.Registry(OR.verified(d_, "registry.tab", m), OR.verified(d_, "registry.heap", m))
        buf = bytearray()
        q = self.digs[o]
        if len(q):
            idx = np.searchsorted(reg.digs, q) if reg.n else np.zeros(len(q), np.int64)
            for s, i in zip(self.st[o].tolist(), idx.tolist()):
                dg = bytes(raw[s:s + 16])
                if i >= reg.n or reg.digest(i) != dg:
                    raise sh.ShardRefusal(f"--presat: driver {dg.hex()[:12]} is not in owner {o}'s registry; refuse.")
                code, s_ = reg.entry(i)
                try:
                    ok = code in (OR.I, OR.V) and s_ is not None and Fraction(s_) != 0
                except (ValueError, ZeroDivisionError):
                    ok = False
                if not ok:
                    raise sh.ShardRefusal(f"--presat: driver {dg.hex()[:12]} has status {code} value {s_!r}; a "
                                          f"driver is nonzero-valued. Refuse.")
                buf += sh.encode_driver(dg, s_.encode())
        return bytes(buf)

    def lazy_drivers(self):
        return _Lazy(self.N, self.bytes_of)

    def lazy_values(self):
        return _Lazy(self.N, self.values_of)


def _sha_file(path):
    return sh.sha256_bytes(OR.read_bytes(path))


def bind_acc(d, acc):
    """The binding of an ACCEPTED attempt: the sha of the manifest bytes the
    collect read through its descriptor, not a second read of the pathname
    (review round 4, HIGH 1). Between acceptance and binding the directory can
    be replaced, and `bind()` would then record a slice whose counters the
    coordinator never saw -- the collect-to-bind half of the window N-1 closed
    on the other side. `Accepted.manifest_sha` is that value."""
    if not isinstance(getattr(acc, "manifest_sha", None), str):
        raise sh.ShardRefusal(f"{d}: the accepted attempt carries no manifest sha from its collect; refuse.")
    return {"dir": str(d), "manifest_sha": acc.manifest_sha}


def _prev_entry(e, what):
    """A `prev` entry -- {dir, manifest_sha} -- taken from a record (CLOSED.json,
    the K step this run just closed, the genesis construction), shape-checked."""
    if not isinstance(e, dict) or not isinstance(e.get("dir"), str) or not isinstance(e.get("manifest_sha"), str):
        raise sh.ShardRefusal(f"{what}: a K slice binding must be {{dir, manifest_sha}}, got {e!r}; refuse.")
    return {"dir": e["dir"], "manifest_sha": e["manifest_sha"]}


def _uncensused_refusal(presat, census, presat_audit):
    """l13_memory NC: why `--accept-uncensused` is refused for this line, or None."""
    if not presat:
        return "--accept-uncensused accepts a --presat run without the census and needs --presat; refuse."
    if census:
        return ("--accept-uncensused accepts the census's ABSENCE and needs --no-census (with the census on "
                "there is nothing to accept); refuse.")
    if not presat_audit:
        return ("--accept-uncensused needs --presat-audit: the in-run audit of I0 is the coverage evidence "
                "left without the census; refuse.")
    return None


def _bind_values_file(path, what):
    """C-1 (moved here by l13_memory LI): an injection file bound by content through a
    descriptor, parsed for its fingerprint -> {file: {name, path, sha256, bytes}, fingerprint, n}."""
    ipath = os.path.realpath(path)
    try:
        ifd = os.open(ipath, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise SystemExit(f"{what} {ipath}: cannot open ({e}); refuse.")
    try:
        sh.fstat_regular(ifd, what)
        isha, inb = sh.sha256_fd(ifd)
        os.lseek(ifd, 0, os.SEEK_SET)
        iraw = sh.read_all(ifd)
    finally:
        os.close(ifd)
    try:
        itext = iraw.decode()
    except UnicodeDecodeError as e:      # review round 1 (LOW 5)
        raise SystemExit(f"{what} {ipath}: not UTF-8 text ({e}); refuse.")
    imap, ifp = OR.parse_inject_values(itext, where=what)
    log(f"  {what}: {len(imap)} pairs from {ipath} (sha256 {isha[:16]}, fingerprint {ifp})")
    return {"file": {"name": os.path.basename(ipath), "path": ipath, "sha256": isha, "bytes": inb},
            "fingerprint": ifp, "n": len(imap), "map": imap}


# l13_memory ST (evidence/st/PREREG_ST.md): the stop points. A run never BEGINS a barrier
# past its point: it stops cleanly where it would begin one -- nothing of that barrier
# computed or written, the locks released, no terminal record -- exits 0, and resumes with
# --resume. The barriers are ordered by POSITION: d0 < r0 < s<k> < Phase S (det, elim,
# inj) < p<r> < Phase P round r's determination < audit < X; D, S and P are the ends of
# Phases D, S and P. round<n> is the barrier of index n, whatever it is.
_INF = float("inf")
_STOP_POINTS = "d0, r0, s<k>, D, S, p<k>, P, audit, round<n>"


def parse_stop_point(v):
    """--stop-after's value -> ("pos", position, v) or ("index", n, v); None -> None."""
    if v is None:
        return None
    fixed = {"d0": (0,), "r0": (1,), "D": (2, _INF), "S": (3, _INF), "P": (4, _INF), "audit": (5,)}
    if v in fixed:
        return ("pos", fixed[v], v)
    m = re.fullmatch(r"([sp])([1-9]\d*)", v)
    if m:
        k = int(m.group(2))
        return ("pos", (2, k) if m.group(1) == "s" else (4, k, 0), v)
    m = re.fullmatch(r"round(\d+)", v)
    if m:
        return ("index", int(m.group(1)), v)
    raise SystemExit(f"--stop-after={v!r} is not a stop point ({_STOP_POINTS}); refuse.")


class _Stopped(Exception):
    """l13_memory ST: raised where the run would begin a barrier past its stop point, or
    with the stop file present; run() writes the stopped artifact and returns."""

    def __init__(self, why, nxt):
        super().__init__(why)
        self.why, self.next = why, nxt
        self.n_unknown = None                # l13_memory LI: the undetermined digests at the stop


class OwnerRun:
    def __init__(self, L, N, shard_dir, launcher="local", nodes=1, cpus=None, shard_procs=None,
                 procs=8, sweeps=1, exhaust=False, budget=1, truth=True, emit=None, resume=False,
                 expect=None, out_tag="", kill=None, memprof=False, argv=None, tpc=None,
                 emit_expected=None, census=True, reclaim=False, reclaim_kill=None,
                 inject_values=None, post_s_sweep=False, sweep_sample=0, diag_unswept=False,
                 presat=False, step_kill=None, stop_after=None, presat_audit=False, r0_stripes=1,
                 input_kind="full", input_audit=False, accept_uncensused=False,
                 mem_guard=False, mem_guard_trip=None, stop_file=None, late_inject=None):
        # l13_memory ST: the stop point and the stop file, refused here before anything starts.
        # A point the run cannot reach would never stop it, so it is refused rather than
        # silently run past; the stop file must be absent at the start (present, the run
        # would stop before its first barrier) and outside the run directory (a name there
        # is not one the run binds)
        self.stop_point = parse_stop_point(stop_after)
        if self.stop_point and self.stop_point[0] == "pos":
            _need = {"d0": (presat, "--presat"), "audit": (presat_audit, "--presat-audit")}.get(stop_after)
            if stop_after == "P" or stop_after.startswith("p"):
                _need = (post_s_sweep, "--post-s-sweep")
            if _need and not _need[0]:
                raise SystemExit(f"--stop-after={stop_after}: this run has no such barrier without {_need[1]}; refuse.")
        if stop_file is not None:
            if not isinstance(stop_file, str) or not os.path.isabs(stop_file):
                raise SystemExit(f"--stop-file=PATH needs an absolute path, not {stop_file!r}; refuse.")
            _sd = os.path.realpath(shard_dir)
            _sf = os.path.realpath(stop_file)
            if _sf == _sd or _sf.startswith(_sd + os.sep):
                raise SystemExit(f"--stop-file={stop_file} lies inside the run directory {_sd}; refuse.")
            try:
                os.lstat(stop_file)
            except FileNotFoundError:
                pass
            except OSError as e:
                # l13_memory LI (ST review): fail-closed -- a path that cannot be checked is refused
                raise SystemExit(f"--stop-file={stop_file} cannot be checked ({e}); refuse.")
            else:
                raise SystemExit(f"--stop-file={stop_file} exists already: the run would stop before its first "
                                 f"barrier. Remove it first; refuse.")
        self.stop_file = stop_file
        # l13_memory LI (evidence/li/PREREG_LI.md): the late injection closes a STOPPED run's free
        # unknowns at Phase P's entry, so it needs a resume and Phase P, and is the only injection
        if late_inject is not None:
            if not resume:
                raise SystemExit("--late-inject values a stopped run's free unknowns and needs --resume; refuse.")
            if not post_s_sweep:
                raise SystemExit("--late-inject happens at Phase P's entry and needs --post-s-sweep; refuse.")
            if inject_values:
                raise SystemExit("--late-inject with --inject-values: a run takes one injection; refuse.")
        self._phase_p = None                 # ST: None in Phase S, r in Phase P round r
        # l13_memory M-2.0 / M-2.0b (PREREG_M20B.md), OUTPUT-ONLY: the coordinator's OWN
        # memory -- GNU time's MaxRSS includes the census child (M-1d) -- read from OUTSIDE by
        # a sidecar process. Marked after every barrier this process closes, around the census
        # and at the end; recorded in the artifact (`coordinator_memory`) and the log, never in
        # CLOSED.json / CERTIFIED.json / run.json.
        self.mw = sh.MemSidecar(period_s=1.0, rusage=True)
        if presat_audit and not presat:
            raise SystemExit("--presat-audit audits the --presat invariant and needs --presat; refuse.")
        # l13_memory M-7 (evidence/m7/PREREG_M7.md): the round-0 barrier and the audit as
        # m key-striped passes. Measurement-grade: a striped run is not resumable (M-7b).
        if not isinstance(r0_stripes, int) or not 1 <= r0_stripes <= 64:
            raise SystemExit(f"--r0-stripes=m needs an integer m in 1..64, not {r0_stripes!r}; refuse.")
        if r0_stripes > 1 and not presat:
            raise SystemExit("--r0-stripes stripes the --presat round 0 and needs --presat; refuse.")
        if r0_stripes > 1 and (stop_after is not None or stop_file is not None):
            raise SystemExit("--stop-after or --stop-file with --r0-stripes > 1: a striped run cannot --resume, "
                             "so the stop point is a dead end (l13_memory R2-fix F7); refuse.")
        if r0_stripes > 1 and resume:
            raise SystemExit("--r0-stripes > 1 cannot --resume: a striped round 0 pins its drivers in "
                             "the d0 slices, which --reclaim deletes (measurement-grade, l13_memory M-7; "
                             "M-7b would make it resumable); refuse.")
        self.r0_stripes = r0_stripes
        # the closure audit's negative-control hook (test-only), read ONCE here and recorded in the
        # run identity when set (round 14, finding 4): every judge refuses an unknown flag, and a
        # resume under another setting is refused like any identity change
        test_audit_drop = os.environ.get("BOOTSTRAP_RULES_TEST_AUDIT_DROP") or None
        if test_audit_drop not in (None, "first"):
            raise SystemExit(f"BOOTSTRAP_RULES_TEST_AUDIT_DROP must be 'first' or unset, not {test_audit_drop!r}; refuse.")
        if sh._STEP1:
            raise SystemExit("owner_pipeline: BOOTSTRAP_RULES_SHARD_STEP1 is on; the owner-resident mode replaces the step-1 path. Refuse.")
        if sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
            raise SystemExit("owner_pipeline: must not run under -O / PYTHONOPTIMIZE")
        # an ABSOLUTE run directory: CLOSED.json binds attempt directories by path and the
        # transaction requires them under the run directory it holds (review round 1, finding 5)
        self.L, self.N, self.dir = L, N, Path(os.path.realpath(shard_dir))
        # B-9 plan WP-1 (evidence/b9_plan, 2026-09-30): validated HERE as well as at the CLI --
        # a negative budget slices fresh orbits away (round-12 S2) and a sweep count below 1 is
        # not a Phase D -- so no caller can construct a run the CLI would refuse
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise SystemExit(f"owner_pipeline: budget must be an integer >= 0 (0 = every fresh key), not {budget!r}; refuse.")
        if isinstance(sweeps, bool) or not isinstance(sweeps, int) or sweeps < 1:
            raise SystemExit(f"owner_pipeline: sweeps must be an integer >= 1, not {sweeps!r}; refuse.")
        self.sweeps, self.exhaust, self.budget = sweeps, bool(exhaust), budget
        # pipeline_completion C-2 (C2_DESIGN.md): Phase P, the forced fixtures' sampler, and
        # the unswept-graph diagnostic -- the first two RESULT-SHAPING, so in the identity
        self.post_s_sweep, self.sweep_sample, self.diag_on = bool(post_s_sweep), int(sweep_sample), bool(diag_unswept)
        # barren_fibres B-9 (B9_DESIGN.md, B9_BUILD.md): H-0 in the owner-resident mode, in its
        # delta, no-undec form -- a Phase-D sweep or Phase-P round opens exactly the keys whose
        # summed NEW-driver contributions are nonzero (invariant I0). RESULT-SHAPING, so it joins
        # the run identity, but only when on: a standard run's run.json is byte-unchanged.
        self.presat = bool(presat)
        # l13_memory NC (evidence/nc/PREREG_NC.md): the explicit opt-in that lets --presat run
        # without the census -- at L = 13 there is no loop-L dataset to census against. It
        # accepts the census's ABSENCE, so it needs --no-census, and it keeps the in-run audit
        # of I0 as the coverage evidence left: the certificate is CORE_CERTIFIED, "uncensused"
        _acc_why = _uncensused_refusal(presat, census, presat_audit) if accept_uncensused else None
        if _acc_why:
            raise SystemExit(_acc_why)
        self.accept_uncensused = bool(accept_uncensused)
        if self.presat:
            _why = None
            # round-12 S1: the closure lemma's C3 holds only after Phase P, and a quoted
            # result needs the coverage census (hence the emit). --sweep-sample is ALLOWED
            # (round-12 S9's forced fixture): the owner mode's frontier is exactly the valued
            # graphs never surveyed, so an unsampled driver is surveyed in Phase P.
            if not self.post_s_sweep:
                _why = "no --post-s-sweep (Phase P establishes the closure the theorem needs, C3)"
            elif not emit or (not census and not self.accept_uncensused):
                _why = ("no --emit or --no-census (the coverage census is required under --presat; "
                        "--accept-uncensused --presat-audit accepts a run without it, ending CORE_CERTIFIED)")
            elif self.diag_on:
                _why = "--diag-unswept (its 'must be 0' is false by design under deferral)"
            elif L <= 6:
                _why = f"L = {L} (the K5 exception at L - 1 = 1 is outside the tested range)"
            if _why:
                raise SystemExit(f"owner_pipeline: --presat with {_why}; refuse (B9_DESIGN.md).")
        self.procs = procs
        self.diag = []                       # --diag-unswept readings (output-only)
        self.post_s_log = []                 # one record per Phase-P round (output-only)
        self._inject_done = False            # C-2: the injection runs ONCE, at Phase-S entry
        self.truth, self.emit, self.expect, self.out_tag = truth, emit, expect, out_tag
        self.emit_expected, self.census = emit_expected, census
        self.memory = {}                     # step name -> {kind: peak pss_anon / pss_file / private_dirty}
        self.t0 = time.time()
        self.engine = os.environ.get("BOOTSTRAP_RULES_ENGINE", "pure")
        # the loop-(L-1) input, bound by content through the mmapped descriptor. l13_memory NZ
        # (evidence/nz/PREREG_NZ.md): its KIND -- full (PKLOOP02 in PACKED_DIR) or nonzero
        # (PKLNZ001 in NZ_DIR, the nonzero rows only; a lookup miss reads 0) -- picks the
        # directory, and the file's magic must be the kind's
        if input_kind not in ("full", "nonzero"):
            raise SystemExit(f"--input={input_kind!r}: full or nonzero (l13_memory NZ); refuse.")
        if input_audit and input_kind != "nonzero":
            raise SystemExit("--input-audit checks the nonzero input against the full one and needs "
                             "--input=nonzero; refuse.")
        in_dir = NZ_DIR if input_kind == "nonzero" else PACKED_DIR
        self.pk_path = in_dir / f"loop_{L - 1}.pkl0"
        if not self.pk_path.is_file():
            raise SystemExit(f"owner_pipeline: the {input_kind} loop-{L - 1} input {self.pk_path} does not exist"
                             + (" (scripts/packed_input.py filter-nonzero or build-nonzero)"
                                if input_kind == "nonzero" else "") + "; refuse.")
        try:
            self.dlm1 = PackedLoop(str(self.pk_path))
        except ValueError as e:
            raise SystemExit(f"owner_pipeline: {e}")
        if self.dlm1.nonzero_only != (input_kind == "nonzero"):
            raise SystemExit(f"owner_pipeline: {self.pk_path} is "
                             f"{'a PKLNZ001 (nonzero-only) file' if self.dlm1.nonzero_only else 'a full file, not PKLNZ001'}"
                             f"; --input={input_kind} needs the other kind; refuse.")
        sha_in, n_in = sh.sha256_fd(self.dlm1._fh.fileno())
        self.input = {"name": self.pk_path.name, "sha256": sha_in, "bytes": n_in,
                      # barrier_floor F-1: the digest index the producers mmap as `idx_prev`,
                      # built when absent and bound by content like the packed file
                      "idx": sh.bind_index(L - 1, directory=in_dir)}
        if input_kind == "nonzero":
            # in the run identity only when on: a full-input run's `input` record is unchanged
            self.input["kind"] = "nonzero"
            if input_audit:
                full_path = PACKED_DIR / f"loop_{L - 1}.pkl0"
                try:
                    full = PackedLoop(str(full_path))
                except (OSError, ValueError) as e:
                    raise SystemExit(f"owner_pipeline: --input-audit needs the full input {full_path} ({e}); refuse.")
                if full.nonzero_only:
                    raise SystemExit(f"owner_pipeline: --input-audit: {full_path} is not a full file; refuse.")
                fsha, fn = sh.sha256_fd(full._fh.fileno())
                self.input["audit"] = {"name": full_path.name, "sha256": fsha, "bytes": fn,
                                       "idx": sh.bind_index(L - 1)}
                full = None
        self.n_nz_prev = sum(1 for i in range(len(self.dlm1)) if self.dlm1.coeffs[i] != 0)
        self.provenance = pp.cli_provenance(argv or [])
        # C-1: the injection file, bound by content through a descriptor, parsed
        # here for its fingerprint (the prototype's), which joins the run identity
        self.inject = _bind_values_file(inject_values, "--inject-values") if inject_values else None
        # l13_memory LI: the late injection's file, bound the same way; NOT in the run identity -- the
        # barrier that consumes it binds it in its CLOSED.json, which every later resume compares
        self.late = _bind_values_file(late_inject, "--late-inject") if late_inject is not None else None
        self.late_stats = None
        self.late_consumed = None
        self.inject_stats = None
        self.inject_consumed = None          # the file binding the inject task (run or adopted) consumed
        self.ex = sh.ShardExecutor(
            str(self.dir), N, shard_procs or max(1, procs // N), L, self.engine,
            {"rulec": True, "rulec_member": False, "memprof": bool(memprof),
             "eliminate_each_round": False, "owner_resident": True,
             # C-1: result-shaping, hence part of the identity (None = no injection)
             "inject_values": self.inject["fingerprint"] if self.inject else None,
             # C-2: both result-shaping (single-node v9's lesson: post_s_sweep in the
             # config tuple), so a resume under another setting is refused
             "post_s_sweep": self.post_s_sweep, "sweep_sample": self.sweep_sample,
             **({"presat": True} if self.presat else {}),
             # B-9 plan WP-1 (both planners, 2026-09-29; COMPARISON.md): the determination
             # budget and the Phase-D sweep controls are RESULT-SHAPING -- which fresh keys a
             # determination round opens, when Phase D stops -- but were absent from the
             # identity, so a resume under another --budget was accepted and the run mixed
             # policies (only a live round's task payload carried `det_budget`). Each joins
             # it when it differs from its default (budget 1, sweeps 1, no --exhaust), so a
             # default run's run.json is byte-unchanged and any change on resume is refused.
             **({"budget": self.budget} if self.budget != 1 else {}),
             **({"sweeps": self.sweeps} if self.sweeps != 1 else {}),
             **({"exhaust": True} if self.exhaust else {}),
             # B-9 WP-3: the closure audit is a refusal point, so a run that began with it
             # must end with it -- in the identity when on (default runs byte-unchanged)
             **({"presat_audit": True} if presat_audit else {}),
             **({"test_audit_drop": test_audit_drop} if test_audit_drop else {}),
             # l13_memory M-7: result-shaping per barrier (absent at the default 1)
             **({"r0_stripes": r0_stripes} if r0_stripes != 1 else {})},
            self.input, pp._take_lock, pp._release_run_locks, resume=bool(resume), kill=kill,
            provenance=self.provenance, launcher=launcher, srun_nodes=nodes, srun_cpus=cpus,
            srun_threads_per_core=tpc,
            # l13_memory MG: the memory guard, not in the identity (it shapes no result)
            mem_guard=mem_guard, mem_guard_trip=mem_guard_trip)
        self.resume = bool(resume)
        self.index = 0                       # the next round index
        self.closed = []                     # the CLOSED records so far
        self.segments = []                   # every segment so far (the ledger)
        self.dispatched = np.frombuffer(b"", dtype="S16")    # sweep drivers dispatched so far (S-1)
        self.walls = {}
        self.reclaim, self.reclaim_kill = bool(reclaim), reclaim_kill
        # round 13, finding 4 (test-only): SIGKILL the coordinator right after every attempt
        # of step `<tag>.<STEP>` is accepted, before the next step's tasks exist
        self.ex.step_kill = step_kill
        # B-9 WP-3: the stop point (not in the identity, like the kill hooks; any barrier since
        # l13_memory ST) and the closure audit (in it)
        self.stop_after, self.presat_audit, self.audit = stop_after, bool(presat_audit), None
        self.test_audit_drop = test_audit_drop
        self.adopted = []                    # the barriers a resume adopted from CLOSED.json (RC-3)
        self._pre = {}                       # the preflight's per-barrier results (RC-3 round 1)
        self._owed = []                      # the mutations adoption owes, executed at the next commit point (round 2)
        # everything after the executor holds the coordinator lock releases it on a refusal
        # (review round 1, finding 7: a scan refusal used to leave coordinator.lock behind)
        try:
            self.prev = self._genesis(create=not self.resume)
            # the CLOSED chain and its tombstones (RC-2/RC-3): read and validated under the
            # coordinator lock on a resume, empty on a fresh run; the run registers every
            # barrier it closes into it
            self.chain = RC.Chain(self.ex.dfd, N)
            if self.reclaim:
                log("  reclaim: ON -- after each CLOSED.json the barrier's attempt role files and the K slice two "
                    "closes back are deleted through <b>/RECLAIMED.json, bound by the next close (the state "
                    "snapshot is one manifest of bindings since F-4 and is never reclaimed)"
                    + (f"; KILL POINT {self.reclaim_kill}" if self.reclaim_kill else ""))
            if self.resume:
                self.chain.scan()
                log(f"  chain: {len(self.chain.closed)} closed barrier(s), {len(self.chain.tombstones)} tombstone(s) "
                    f"({len(self.chain.pending)} unbound), certificate {self.chain.certificate_name or 'absent'}")
                self._preflight()
        except BaseException:
            self.ex.close()
            raise
        log(f"  OWNER-RESIDENT (T2): L = {L}, N = {N} owners = shards, shard dir {self.dir}, launcher {launcher}; "
            f"input {self.input['name']} sha256 {sha_in[:16]} ({n_in} B), {self.n_nz_prev} nonzero loop-{L - 1} images"
            + (f"; NONZERO-ONLY input ({NZ_DIR}){', audited against the full file' if 'audit' in self.input else ''}"
               if self.input.get("kind") == "nonzero" else ""))

    # ------------------------------------------------------------ state
    def _genesis(self, create=True):
        """The empty slices every owner starts from. A fresh run writes them; a
        resume REQUIRES them (review round 2, finding 6: a resume used to regenerate
        a missing genesis before the chain had been verified -- a mutation before
        a possible refusal, and a run's durable state is never recreated).

        N-1: genesis is BOUND, not trusted because it exists -- the manifest of an
        empty slice is computable (`OR.genesis_manifest`), so the coordinator holds
        the same kind of (dir, manifest_sha) binding here as CLOSED.json gives it
        for every later slice, and the verification below is against a value that
        never came from the directory."""
        g = self.dir / "genesis" / "K"
        if (g / "owner0" / "manifest.json").exists():
            for o in range(self.N):
                if not (g / f"owner{o}" / "manifest.json").exists():
                    raise sh.ShardRefusal(f"genesis: owner {o}'s slice is missing; refuse.")
            log("  genesis: reused")
        elif create:
            OR.genesis(str(self.dir), self.N)
        else:
            raise sh.ShardRefusal(f"--resume: {g} has no genesis slices; a resume never recreates a run's durable state. Refuse.")
        prev = [_prev_entry({"dir": str(g / f"owner{o}"), "manifest_sha": OR.genesis_manifest_sha(o, self.N)},
                            "genesis") for o in range(self.N)]
        for o in range(self.N):
            OR.bound_manifest(prev[o]["dir"], prev[o]["manifest_sha"], what=f"genesis: owner {o}'s slice")
        return prev

    def _slice(self, o):
        """Owner o's current K slice, its manifest verified through a descriptor
        against the sha the record that accepted it bound (N-1)."""
        e = self.prev[o]
        return e["dir"], OR.bound_manifest(e["dir"], e["manifest_sha"], what=f"the K slice of owner {o}")

    def prev_binds(self):
        """`prev` for a task payload: the bindings themselves, copied -- not a
        fresh read of whatever manifest is on disk (N-1)."""
        return [dict(e) for e in self.prev]

    def state_bindings(self):
        """The round's state as the N BINDINGS the owners already published
        (barrier_floor F-4, 2026-09-23): each K slice's `registered.keys`,
        `dropped.keys` (together, the known set) and `opened.keys`, with the
        manifest sha this run bound them by. The coordinator materialises
        NOTHING -- no read of the keys, no union, no write, no hash. And the
        owners publish nothing new either: the union is never a file, because
        the verifying collect hashes every role a step declares, so a
        published union would hand the coordinator back exactly the work F-4
        removes (measured at L = 11; `StateBindings`).

        What it replaced: F-3 already streamed the parts, but `begin_round`
        still wrote a 3.3 GB `known.keys` and a 9.5 GB `opened.keys` per
        barrier at L = 12 and hashed both, twice per barrier boundary
        (R12-4: 337 + 188 s of coordinator segment). The producers now read the
        owners' files, bound through the state manifest."""
        owners = []
        for o in range(self.N):
            d, m = self._slice(o)
            f = OR.files_of(m)
            e = {"dir": d, "manifest_sha": self.prev[o]["manifest_sha"]}
            for role in sh.StateBindings.ROLES:
                v = f.get(role)
                if not isinstance(v, dict) or not isinstance(v.get("count"), int):
                    raise sh.ShardRefusal(f"the K slice of owner {o} publishes no {role} with a count; refuse.")
                e[role] = {"sha256": v["sha"], "bytes": v["bytes"], "count": v["count"]}
            owners.append(e)
        return sh.StateBindings(owners, self.N)

    def k_counter(self, key):
        return sum(OR.counters_of(self._slice(o)[1])[key] for o in range(self.N))

    def drivers_from(self, name, exclude=None):
        """The merged run of every owner's `name` (nz.run / unknown.run) as
        {owner: bytes} and the total, minus the `exclude` sorted digests."""
        out, total = {}, 0
        for o in range(self.N):
            d, m = self._slice(o)
            raw = OR.verified(d, name, m)
            if exclude is not None and len(exclude):
                keep = bytearray()
                n = 0
                ex_raw = exclude.tobytes()
                for dg, spec in sh.iter_run(raw, "drivers", what=name):
                    if not OR.contains_sorted(exclude, ex_raw, dg):
                        keep += sh.encode_driver(dg, spec)
                        n += 1
                out[o] = (bytes(keep), n)
            else:
                out[o] = (bytes(raw), OR.files_of(m)[name]["count"])
            total += out[o][1]
        return out, total

    # ------------------------------------------------------------ helpers over the executor
    def _attempt_dir(self, step, acc):
        return str(self.dir / self.ex._round["name"] / step / acc.name)

    def _finish(self, acc, kinds, counters):
        cons = {}
        for k in kinds:
            cons.update(self.ex.hash_only(acc, k))
        self._memory_peaks(acc)             # M-2.0: the producer steps' own memory (output-only)
        return self.ex.finish_step(cons, counters, {})

    def _memory_peaks(self, acc):
        step = f"{self.ex._round['name']}.{self.ex._step['name'].split('.', 1)[1]}"
        peaks = {}
        for i, a in acc.items():
            m = a.manifest["attempt"].get("memory") or {}
            for k, v in m.items():
                if (k.endswith("_peak") or k == "vm_hwm") and isinstance(v, int):
                    peaks[k] = max(peaks.get(k, 0), v)
        self.memory[step] = peaks

    def _owner_finish(self, acc, counters):
        self._memory_peaks(acc)
        return self.ex.finish_step({}, counters, {})

    @staticmethod
    def _roles_bytes(acc):
        """The declared role bytes of the accepted attempts of one step (their
        manifests' `projection.roles`), the coordinator's own figure for the
        `bytes` block of CLOSED.json (reclaim_transaction RC-1)."""
        return sum(int(v["bytes"]) for a in acc.values() for v in a.manifest["projection"]["roles"].values())

    def _state_bind(self):
        """The round's state snapshot, bound by its manifest sha, with the bytes
        IT allocated (RC-1; the reclaim's (E) target in RC-2).

        Under F-4 that is ZERO: `bytes` counts the files the state manifest
        DECLARES (the byte ledger compares it against exactly that), and an
        F-4 manifest declares bindings to the K slices, whose bytes the `K`
        group of the barrier that published them already counts. The manifest
        itself is a few kB of coordinator file, counted with the others."""
        d = str(self.dir / self.ex._round["name"] / "state")
        want = self.ex._round.get("state_manifest_sha")
        if want is None:
            # the one-file state, which this mode no longer writes. Not a fallback: the
            # only honest binding of a directory nobody accepted would be a fresh pathname
            # read, which is the window N-1 and round 4's HIGH 1 closed.
            raise sh.ShardRefusal(f"{d}: `begin_round` recorded no state manifest sha; this coordinator "
                                  f"writes the F-4 state only. Refuse.")
        return {"dir": d, "manifest_sha": want, "bytes": 0}

    def _drivers_av(self, drv_files):
        """B-9 plan WP-2: where a test step (BV / B0V) fetches the spec of a driver
        it opens -- the CURRENT round's AV step directory and its drivers files, each
        bound by (name, sha, bytes, count) as `run_step` wrote them. Part of the
        task payload, hence of its sha."""
        for f in drv_files:
            if not all(k in f for k in ("name", "sha", "bytes", "count")):
                raise sh.ShardRefusal(f"--presat: drivers binding {f!r} is incomplete; refuse.")
        return {"dir": str(self.ex.dir / self.ex._round["name"] / "AV"), "files": [dict(f) for f in drv_files]}

    @staticmethod
    def _values_bytes(extra_close):
        """The bytes of a --presat survey's values files (bound as `values_files`), which
        are retained with its drivers files and counted WITH them: `drivers` in the bytes
        block is drivers + values, the ledger's model (`owner_bytes_ledger._DRIVERS_RE`).
        Before the B-9 plan's WP-1 (2026-09-30) the block left them out, so the ledger's
        `closed_bytes_agree` was false on every presat barrier with a survey."""
        return sum(int(v_["bytes"]) for v_ in ((extra_close or {}).get("values_files") or []))

    def _bytes_block(self, attempts_bytes, drivers_bytes, state_bytes, segments):
        """CLOSED.json's `bytes` block: what this barrier allocated, by step, from
        the manifests the coordinator holds -- output-only, sha-neutral, and
        what `scripts/owner_bytes_ledger.py` cross-checks. `drivers_bytes` includes
        a --presat survey's values files (`_values_bytes`)."""
        seg = sum(int(s_["bytes"]) for s_ in segments)
        return {"attempts": dict(attempts_bytes), "drivers": drivers_bytes, "state": state_bytes, "segments": seg,
                "total": sum(attempts_bytes.values()) + drivers_bytes + state_bytes + seg}

    def _commit_owed(self, where):
        """The mutations a resume's adoption owes -- the completion of every
        existing tombstone and the retroactive transactions the preflight planned
        -- executed HERE, at a commit point, in chain order (review round 2, the
        ordering class): immediately before the first CLOSED.json this run writes,
        or after the certificate's write-or-compare has passed. At that moment
        every verification a resume performs on persisted state (the chain, the
        preflight, begin_round, run_step's tasks / drivers / attempts / merges, the
        certificate) has passed, so no refusal can follow a deletion."""
        if not self._owed:
            return
        log(f"  reclaim: executing {len(self._owed)} owed mutation(s) at {where}")
        owed, self._owed = self._owed, []
        for kind, name, targets in owed:
            if kind == "complete":
                RC.complete_tombstone(self.chain, name, log=log)
            else:
                RC.reclaim_after_close(self.chain, name, kill=self.reclaim_kill, log=log, targets=targets)

    def _closed_write(self, rec):
        self._commit_owed(f"the close of {rec['barrier']}")
        # RC-2 (A): this close BINDS every tombstone written since the previous one
        rec["reclaimed"] = list(self.chain.pending)
        rfd = self.ex._round["fd"]
        data = sh.json_dumps_canonical(rec).encode()
        self.ex._write_or_compare(rfd, "CLOSED.json", data, f"{rec['barrier']}: CLOSED.json")
        os.fsync(rfd)
        for e in rec["reclaimed"]:
            self.chain.tombstones[e["barrier"]]["bound_by"] = rec["barrier"]
        self.chain.pending = []

    def _after_close(self, rec):
        """Register the barrier this run has just closed into the chain, then --
        with --reclaim -- run the transaction for it (RC-2)."""
        rec["sha"] = sh.sha256_bytes(sh.json_dumps_canonical({k: v for k, v in rec.items() if k != "sha"}).encode())
        self.closed.append(rec)
        crec = dict(rec, name=rec["barrier"])
        self.chain.closed.append(crec)
        self.chain.by_name[rec["barrier"]] = crec
        if self.reclaim:
            RC.reclaim_after_close(self.chain, rec["barrier"], kill=self.reclaim_kill, log=log)
        self._mem_mark(rec["barrier"])

    def _mem_mark(self, label):
        """M-2.0b: end the coordinator's current memory interval (output-only). The
        sidecar's per-interval peaks reach the artifact at the end; the log carries
        what this process reads itself (getrusage, VmHWM)."""
        ex = self.mw.mark(label)
        g = 1 << 30
        log(f"  coordinator memory: {label}: ru_maxrss self {ex['ru_maxrss_self'] / g:.3f} / children "
            f"{ex['ru_maxrss_children'] / g:.3f} GiB, VmHWM {ex['vm_hwm_target'] / g:.3f} GiB")

    # ------------------------------------------------------------ the owner barrier
    def owner_barrier(self, tag, rnd, producers, prod_kind, extra_close=None, extra_attempts=None,
                      extra_bytes=None, drivers_files=None):
        """R -> C1..CG (switch rule) -> tail -> K -> CLOSED.json over the
        accepted producer attempts (None: a barrier with no producers, the
        elimination's drain). `extra_attempts` / `extra_bytes` / `drivers_files`:
        the survey step's bindings and bytes, which the sweep ran before the
        open step (recorded in CLOSED.json since RC-1)."""
        N = self.N
        rname = self.ex._round["name"]
        segdir = str(self.dir / "segments" / rname)
        prev_b = self.prev_binds()
        unjustified = False
        state_b = self._state_bind()
        attempts_b = dict(extra_attempts or {})
        bytes_b = dict(extra_bytes or {})
        if producers is not None:
            attempts_b[prod_kind] = [bind_acc(self._attempt_dir(prod_kind, acc), acc) for _j, acc in sorted(producers.items())]
            bytes_b[prod_kind] = self._roles_bytes(producers)
        # R
        pay = []
        for o in range(N):
            ins = []
            if producers is not None:
                for j, acc in sorted(producers.items()):
                    d = self._attempt_dir(prod_kind, acc)
                    if prod_kind in ("pull", "D0"):     # D0: B-9 stage 2, routed like a pull
                        ins.append({**bind_acc(d, acc), "records": f"to{o}.records", "inserts": f"to{o}.inserts"})
                    else:
                        ins.append({**bind_acc(d, acc), "records": "records.bin" if j == o else None, "inserts": f"to{o}.inserts"})
            pay.append({"tag": tag, "round": rnd, "prev": prev_b, "in": ins, "allow_unjustified": unjustified})
        accR = self.ex.run_step("R", pay)
        n_merged = sum(acc.manifest["projection"]["counters"]["records"] for acc in accR.values())
        r_dirs = [bind_acc(self._attempt_dir("R", accR[o]), accR[o]) for o in range(N)]
        bytes_b["R"] = self._roles_bytes(accR)
        self._owner_finish(accR, {"records": n_merged})
        # generations
        c_dirs = {}
        gens = []
        g = 0
        switched = False
        while True:
            g += 1
            payC = [{"generation": g, "prev": prev_b, "R": r_dirs, "C": {str(h): c_dirs[h] for h in range(1, g)},
                     "elim": None, "segments_dir": segdir, "run_dir": str(self.dir)} for _ in range(N)]
            accC = self.ex.run_step(f"C{g}", payC)
            acc_ = props = nb = 0
            for o in range(N):
                c = accC[o].manifest["projection"]["counters"]
                acc_ += c["n_accepted"]
                props += c["n_proposals_out"]
                nb += c["n_next_blocked"]
            c_dirs[g] = [bind_acc(self._attempt_dir(f"C{g}", accC[o]), accC[o]) for o in range(N)]
            bytes_b[f"C{g}"] = self._roles_bytes(accC)
            for o in range(N):
                sg = accC[o].manifest["projection"]["owner"]["segment"]
                self.segments.append({"barrier": rname, "step": f"C{g}", "owner": o, **sg})
            self._owner_finish(accC, {"accepted": acc_, "proposals": props, "next_blocked": nb})
            gens.append({"g": g, "accepted": acc_, "proposals": props})
            if acc_ == 0 and props == 0:
                break
            if g >= OR.GMAX or acc_ < max(OR.T_ABS, n_merged // OR.T_DIV):
                switched = True
                break
        G = g
        empty = not (switched and (nb > 0 or props > 0))
        payT = [{"generation": G, "empty": empty, "prev": prev_b, "R": r_dirs, "C": {str(h): c_dirs[h] for h in range(1, G + 1)},
                 "elim": None, "segments_dir": segdir, "run_dir": str(self.dir)}]
        accT = self.ex.run_step("tail", payT, shards=[0])
        tm = accT[0].manifest["projection"]["counters"]
        t_dir = bind_acc(self._attempt_dir("tail", accT[0]), accT[0])
        bytes_b["tail"] = self._roles_bytes(accT)
        for o in range(N):
            sg = accT[0].manifest["projection"]["owner"]["segments"][str(o)]
            self.segments.append({"barrier": rname, "step": "tail", "owner": o, **sg})
        self._owner_finish(accT, dict(tm))
        # K
        payK = [{"generation": G, "tag": tag, "prev": prev_b, "R": r_dirs, "C": {str(h): c_dirs[h] for h in range(1, G + 1)},
                 "tail": t_dir, "elim": None} for _ in range(N)]
        accK = self.ex.run_step("K", payK)
        # the K slices bound ONCE here: the same value goes into `self.prev` and into
        # CLOSED.json, so what this run reads next is what its record says it read (N-1)
        k_binds = [_prev_entry(bind_acc(self._attempt_dir("K", accK[o]), accK[o]), "K") for o in range(N)]
        bytes_b["K"] = self._roles_bytes(accK)
        kc = {}
        for o in range(N):
            for k_, v in accK[o].manifest["projection"]["counters"].items():
                if isinstance(v, int):
                    kc[k_] = kc.get(k_, 0) + v
        self._owner_finish(accK, kc)
        self.prev = k_binds
        segs = [s_ for s_ in self.segments if s_["barrier"] == rname]
        rec = {"kind": "CLOSED", "closed_version": CLOSED_VERSION, "barrier": rname, "tag": tag, "round": rnd,
               "index": self.ex._round["index"],
               "prev_closed_sha": self.closed[-1]["sha"] if self.closed else None,
               "attempts": {**attempts_b, "R": r_dirs, "C": {str(h): c_dirs[h] for h in range(1, G + 1)}, "tail": t_dir,
                            "K": k_binds},
               "state": state_b, "drivers_files": list(drivers_files or []),
               "generations": gens, "G": G, "switched": switched, "tail": tm,
               "segments": segs,
               "counters": {"records": n_merged, **kc},
               "bytes": self._bytes_block(bytes_b, sum(int(d_["bytes"]) for d_ in (drivers_files or []))
                                          + self._values_bytes(extra_close), state_b["bytes"], segs),
               **(extra_close or {})}
        self._closed_write(rec)
        self._after_close(rec)
        log(f"  {rname}: {n_merged} records, G = {G}{' + tail' if not empty else ''} (tail {tm['records_in']} in, "
            f"{tm['values']} values, {tm['parked']} parked); registered {kc.get('n_registered', 0)}, opened {kc.get('n_opened', 0)}, "
            f"blocked {kc.get('n_blocked', 0)}, new nz {kc.get('new_nz', 0)}, new unknown {kc.get('new_unknown', 0)}, "
            f"unknown {kc.get('n_unknown', 0)} ({time.time() - self.t0:.0f}s)")
        return rec

    # ------------------------------------------------------------ the phases
    def _begin(self, tag):
        """begin_round for the next index, then the `after-state` kill point of the
        RC-4 legs (a coordinator crash inside a barrier, right after its state)."""
        r = self.ex.begin_round(self.index, tag, bindings=self.state_bindings())
        self.index += 1
        RC.kill_point(f"{r['name']}.after-state", self.reclaim_kill)
        return r

    def round0(self):
        if self.presat:
            return self._round0_presat()
        rec = self._adopt("r0")
        if rec is not None:
            return rec
        self._begin("r0")
        n, N = self.n_nz_prev, self.N
        payloads = [{"nz_prev_slice": [i * n // N, (i + 1) * n // N], "n_nz_prev": n} for i in range(N)]
        acc = self.ex.run_step("pull", payloads)
        self._finish(acc, ("records", "inserts"), {"images": n})
        rec = self.owner_barrier("r0", 0, acc, "pull")
        self.ex.end_round()
        return rec

    def _round0_presat(self):
        """B-9 stage 2 (B9_DESIGN.md section 3.2, B9_BUILD.md): round 0 under
        --presat, as two barriers.
          d0  the D0 graphs registered through real one-member rung records
              (step D0, routed like a pull);
          r0  the D0 graphs are the drivers (AV, contributions), the round-0
              keys are ENUMERATED (R0K), and the test at owner(key) (B0V) opens
              exactly the keys of the union whose sum of contributions minus
              c(j)/sym is nonzero.
        After r0 the D0 graphs are dispatched: invariant I0 holds for every
        key, and the sweeps continue as in stage 1."""
        n, N = self.n_nz_prev, self.N
        slices = [[i * n // N, (i + 1) * n // N] for i in range(N)]
        if self._adopt("d0") is None:
            self._begin("d0")
            acc = self.ex.run_step("D0", [{"nz_prev_slice": sl, "n_nz_prev": n} for sl in slices])
            c = {k: sum(int(acc[i].manifest["projection"]["counters"].get(k, 0)) for i in range(N))
                 for k in ("d0_parents", "d0_unregistered", "d0_pulled")}
            self._finish(acc, ("records", "inserts"), {"images": n, **c})
            log(f"  d0 (presat): {c['d0_parents']:,} (image, parent) pairs, {c['d0_pulled']:,} pulled, "
                f"{c['d0_unregistered']:,} without a one-member rung fibre")
            if c["d0_unregistered"]:
                # round-12 S3: the relative theorem needs every INHERIT-nonzero graph in D
                raise sh.ShardRefusal(f"--presat: {c['d0_unregistered']} (image, rung-parent) pairs have no one-member "
                                      f"rung fibre, so their D0 graphs cannot be registered through a record; refuse.")
            rec_d0 = self.owner_barrier("d0", 0, acc, "D0", c)
            self.ex.end_round()
            self._d0_registered = int(rec_d0["counters"].get("new_nz", -1))
        rec = self._adopt("r0")
        if rec is not None:
            return rec
        ds = DriverSet(self, "nz.run", exclude=self.dispatched)       # l13_memory M-2 (a)
        n_drv = ds.total
        log(f"  r0 (presat): {n_drv:,} D0 drivers")
        # round-12 S3: the r0 drivers must be exactly the graphs d0 registered nonzero (every
        # registered graph of d0 is a D0 graph with value c(j) != 0; a lost registration or an
        # extra driver is a refusal). On a resume that adopted d0, compare with its record.
        reg_d0 = getattr(self, "_d0_registered", None)
        if reg_d0 is None:
            rd = next((c for c in self.closed if c.get("tag") == "d0"), None)
            reg_d0 = int(rd["counters"].get("new_nz", -1)) if rd else -1
        if n_drv != reg_d0:
            raise sh.ShardRefusal(f"--presat: r0 has {n_drv} D0 drivers but d0 registered {reg_d0} nonzero graphs; refuse.")
        if self.r0_stripes > 1:
            return self._round0_presat_striped(ds, n_drv, slices)
        self._begin("r0")
        payA = [{"drivers": {"name": f"drivers_shard{i}.bin", "count": ds.counts[i]},
                 "values": {"name": f"values_shard{i}.bin", "count": ds.counts[i]}} for i in range(N)]
        accA = self.ex.run_step("AV", payA, drivers=ds.lazy_drivers(), values=ds.lazy_values())
        consA = self.ex.hash_only(accA, "vrows")
        n_tr = sum(v[2] for v in consA.values())
        a_binds = [bind_acc(self._attempt_dir("AV", accA[i]), accA[i]) for i in range(N)]
        a_bytes = self._roles_bytes(accA)
        drv_files = [dict(payA[i]["drivers"]) for i in range(N)]
        val_files = [dict(payA[i]["values"]) for i in range(N)]          # round-12 S11
        self._memory_peaks(accA)
        self.ex.finish_step(consA, {"triples_routed": n_tr}, {})
        accK = self.ex.run_step("R0K", [{"nz_prev_slice": sl, "n_nz_prev": n} for sl in slices])
        consK = self.ex.hash_only(accK, "r0items")
        n_it = sum(v[2] for v in consK.values())
        k_binds = [bind_acc(self._attempt_dir("R0K", accK[i]), accK[i]) for i in range(N)]
        k_bytes = self._roles_bytes(accK)
        self._memory_peaks(accK)
        self.ex.finish_step(consK, {"r0items_routed": n_it}, {})
        payB = [{"inputs": self.ex.inputs_for_open(accA, i, step="AV", suffix="vrows")["inputs"],
                 "r0inputs": self.ex.inputs_for_open(accK, i, step="R0K", suffix="r0items")["inputs"],
                 "drivers_av": self._drivers_av(drv_files)}
                for i in range(N)]
        accB = self.ex.run_step("B0V", payB)
        c = {k: sum(int(accB[i].manifest["projection"]["counters"][k]) for i in range(N))
             for k in ("keys_failed", "keys_balanced", "r0_pulled", "opened_via_triple")}
        self._finish(accB, ("records", "inserts"), {"triples": n_tr, "r0items": n_it, **c})
        log(f"  r0 (presat): {n_tr:,} contributions, {n_it:,} round-0 keys to test; {c['keys_failed']:,} fail "
            f"({c['r0_pulled']:,} pulled, {c['opened_via_triple']:,} via a D0 triple), {c['keys_balanced']:,} balanced")
        rec = self.owner_barrier("r0", 0, accB, "B0V", {"drivers": n_drv, "triples": n_tr, "r0items": n_it, **c,
                                                         "values_files": val_files},
                                 extra_attempts={"AV": a_binds, "R0K": k_binds},
                                 extra_bytes={"AV": a_bytes, "R0K": k_bytes}, drivers_files=drv_files)
        self.ex.end_round()
        self.dispatched = OR.merge_sorted_unique(self.dispatched, ds.digs)
        return rec

    def _round0_presat_striped(self, ds, n_drv, slices):
        """l13_memory M-7: round 0 as m key-striped passes, each its own `r0` barrier
        (CLOSED.json `stripe` [s, m]): AV surveys EVERY pinned driver and R0K every
        image, both emitting only stripe s's keys; B0V, R, C, the tail and K run for
        them. The drivers are the ones the unstriped round would use, pinned once,
        and dispatched once after the last pass."""
        n, N, m = self.n_nz_prev, self.N, self.r0_stripes
        rec = None
        for s in range(m):
            self._begin("r0")
            payA = [{"drivers": {"name": f"drivers_shard{i}.bin", "count": ds.counts[i]},
                     "values": {"name": f"values_shard{i}.bin", "count": ds.counts[i]},
                     "stripe": [s, m]} for i in range(N)]
            accA = self.ex.run_step("AV", payA, drivers=ds.lazy_drivers(), values=ds.lazy_values())
            consA = self.ex.hash_only(accA, "vrows")
            n_tr = sum(v[2] for v in consA.values())
            a_binds = [bind_acc(self._attempt_dir("AV", accA[i]), accA[i]) for i in range(N)]
            a_bytes = self._roles_bytes(accA)
            drv_files = [dict(payA[i]["drivers"]) for i in range(N)]
            val_files = [dict(payA[i]["values"]) for i in range(N)]
            self._memory_peaks(accA)
            self.ex.finish_step(consA, {"triples_routed": n_tr}, {})
            accK = self.ex.run_step("R0K", [{"nz_prev_slice": sl, "n_nz_prev": n, "stripe": [s, m]} for sl in slices])
            consK = self.ex.hash_only(accK, "r0items")
            n_it = sum(v[2] for v in consK.values())
            k_binds = [bind_acc(self._attempt_dir("R0K", accK[i]), accK[i]) for i in range(N)]
            k_bytes = self._roles_bytes(accK)
            self._memory_peaks(accK)
            self.ex.finish_step(consK, {"r0items_routed": n_it}, {})
            payB = [{"inputs": self.ex.inputs_for_open(accA, i, step="AV", suffix="vrows")["inputs"],
                     "r0inputs": self.ex.inputs_for_open(accK, i, step="R0K", suffix="r0items")["inputs"],
                     "drivers_av": self._drivers_av(drv_files)}
                    for i in range(N)]
            accB = self.ex.run_step("B0V", payB)
            c = {k: sum(int(accB[i].manifest["projection"]["counters"][k]) for i in range(N))
                 for k in ("keys_failed", "keys_balanced", "r0_pulled", "opened_via_triple")}
            self._finish(accB, ("records", "inserts"), {"triples": n_tr, "r0items": n_it, **c})
            log(f"  r0 (presat) stripe {s}/{m}: {n_tr:,} contributions, {n_it:,} round-0 keys to test; "
                f"{c['keys_failed']:,} fail ({c['r0_pulled']:,} pulled, {c['opened_via_triple']:,} via a D0 triple), "
                f"{c['keys_balanced']:,} balanced")
            rec = self.owner_barrier("r0", 0, accB, "B0V", {"drivers": n_drv, "triples": n_tr, "r0items": n_it, **c,
                                                             "values_files": val_files, "stripe": [s, m]},
                                     extra_attempts={"AV": a_binds, "R0K": k_binds},
                                     extra_bytes={"AV": a_bytes, "R0K": k_bytes}, drivers_files=drv_files)
            self.ex.end_round()
        self.dispatched = OR.merge_sorted_unique(self.dispatched, ds.digs)
        return rec

    def sweep(self, s):
        """A Phase-D sweep `s<s>`. Under --sweep-sample, sweep 1 drives on a 1-in-K
        sample of its drivers (C-2: the forced fixtures)."""
        return self._sweep(f"s{s}", sample=self.sweep_sample if s == 1 else 0)

    def post_s_round(self, r):
        """C-2 (C2_DESIGN.md section 4): Phase-P round `r` as a sweep `p<r>` over the
        FRONTIER `nz.run \\ dispatched` -- every nonzero graph never yet driven on.
        Every dispatched graph drove a CLOSED sweep and is closed (the frontier
        theorem of post_s_closure/DESIGN.md, in barrier form), so the unopened
        triples it offers are the global rescan's. -> the CLOSED record; a
        ZERO-WORK close when the survey routes no triple (the stage's fixpoint);
        None when there is no driver at all (nothing to survey, no record)."""
        return self._sweep(f"p{r}", terminal=True)

    def _sample(self, drivers, k):
        """--sweep-sample=k on the GLOBAL sorted driver list, as the prototype's
        `sorted(nz)[::k]`: the owners' `nz.run` parts are a range partition in
        digest order, so the global index of owner o's j-th driver is the drivers
        before it plus j, and the sample keeps every index = 0 mod k."""
        out, total, off = {}, 0, 0
        for o in range(self.N):
            raw, n = drivers[o]
            keep, m = bytearray(), 0
            for j, (dg, spec) in enumerate(sh.iter_run(raw, "drivers", what="nz.run")):
                if (off + j) % k == 0:
                    keep += sh.encode_driver(dg, spec)
                    m += 1
            off += n
            out[o] = (bytes(keep), m)
            total += m
        return out, total

    def _sweep(self, tag, sample=0, terminal=False):
        rec = self._adopt(tag)
        if rec is not None:
            return rec
        ds = DriverSet(self, "nz.run", exclude=self.dispatched)       # l13_memory M-2 (a)
        n_drv = ds.total
        n_full = self.k_counter("n_nonzero")
        name = f"sweep {tag[1:]}" if tag.startswith("s") else f"post-S round {tag[1:]}"
        if sample:
            n_pre = n_drv
            n_drv = ds.sample(sample).total
            log(f"  {name}: SAMPLED drivers 1/{sample} ({n_drv:,} of {n_pre:,}) -- --sweep-sample: a RATE "
                f"MEASUREMENT / forced fixture, not a campaign run")
        else:
            log(f"  {name}: {'frontier' if terminal else 'delta'} drivers {n_drv:,} of {n_full:,}")
        if terminal and n_drv == 0:
            return None
        if self.presat:
            return self._sweep_presat(tag, name, ds, n_drv, terminal)
        self._begin(tag)
        payA = [{"drivers": {"name": f"drivers_shard{i}.bin", "count": ds.counts[i]}} for i in range(self.N)]
        accA = self.ex.run_step("A", payA, drivers=ds.lazy_drivers())
        consA = self.ex.hash_only(accA, "triples")
        n_tr = sum(v[2] for v in consA.values())
        a_binds = [bind_acc(self._attempt_dir("A", accA[i]), accA[i]) for i in range(self.N)]
        a_bytes = self._roles_bytes(accA)
        drv_files = [dict(payA[i]["drivers"]) for i in range(self.N)]
        self._memory_peaks(accA)
        self.ex.finish_step(consA, {"triples_routed": n_tr}, {})
        if terminal and n_tr == 0:
            # the stage's fixpoint: no unopened orbit on the frontier. A terminal record
            # like the determination round's zero-work close (T2_DESIGN section 4.1 /
            # RC-3): the CLOSED chain stays a prefix and a resume adopts the round
            log(f"  {name}: {n_drv} drivers, no unopened orbit -- the zero-work close (Phase P done)")
            rname = self.ex._round["name"]
            state_b = self._state_bind()
            rec = {"kind": "CLOSED", "closed_version": CLOSED_VERSION, "barrier": rname, "tag": tag, "round": 0,
                   "index": self.ex._round["index"], "zero_work": True,
                   "prev_closed_sha": self.closed[-1]["sha"] if self.closed else None,
                   "attempts": {"A": a_binds}, "state": state_b, "drivers_files": drv_files,
                   "segments": [], "counters": {"records": 0}, "drivers": n_drv, "triples": 0,
                   "bytes": self._bytes_block({"A": a_bytes}, sum(int(d_["bytes"]) for d_ in drv_files),
                                              state_b["bytes"], [])}
            self._closed_write(rec)
            self._after_close(rec)
        else:
            payB = [self.ex.inputs_for_open(accA, i) for i in range(self.N)]
            accB = self.ex.run_step("B", payB)
            self._finish(accB, ("records", "inserts"), {"triples": n_tr})
            rec = self.owner_barrier(tag, 0, accB, "B", {"drivers": n_drv, "triples": n_tr},
                                     extra_attempts={"A": a_binds}, extra_bytes={"A": a_bytes},
                                     drivers_files=drv_files)
        self.ex.end_round()
        # the dispatched set (S-1, the delta-driver rule; C-2's frontier complement): what
        # this sweep surveyed -- every one of its drivers is now closed
        self.dispatched = OR.merge_sorted_unique(self.dispatched, ds.digs)
        return rec

    def _sweep_presat(self, tag, name, ds, n_drv, terminal):
        """B-9 (B9_DESIGN.md sections 1 and 3.3-3.5): the sweep / Phase-P round under
        --presat. AV surveys the NEW drivers and routes every unopened orbit with the
        driver's contribution v/sym; BV sums the contributions per key and opens
        exactly the keys whose sum is nonzero. By invariant I0 every unopened key's
        dispatched-driver sum minus its RHS is zero at every barrier boundary, so
        nothing about a balanced key is kept. A Phase-P round in which no key
        fails the test (or no orbit is unopened) is the zero-work close."""
        self._begin(tag)
        payA = [{"drivers": {"name": f"drivers_shard{i}.bin", "count": ds.counts[i]},
                 "values": {"name": f"values_shard{i}.bin", "count": ds.counts[i]}} for i in range(self.N)]
        accA = self.ex.run_step("AV", payA, drivers=ds.lazy_drivers(), values=ds.lazy_values())
        consA = self.ex.hash_only(accA, "vrows")
        n_tr = sum(v[2] for v in consA.values())
        a_binds = [bind_acc(self._attempt_dir("AV", accA[i]), accA[i]) for i in range(self.N)]
        a_bytes = self._roles_bytes(accA)
        drv_files = [dict(payA[i]["drivers"]) for i in range(self.N)]
        val_files = [dict(payA[i]["values"]) for i in range(self.N)]     # round-12 S11: bound in CLOSED
        self._memory_peaks(accA)
        self.ex.finish_step(consA, {"triples_routed": n_tr}, {})
        n_fail = n_bal = 0
        accB = None
        if n_tr:
            payB = [dict(self.ex.inputs_for_open(accA, i, step="AV", suffix="vrows"),
                         drivers_av=self._drivers_av(drv_files)) for i in range(self.N)]
            accB = self.ex.run_step("BV", payB)
            for i in range(self.N):
                c = accB[i].manifest["projection"]["counters"]
                n_fail += int(c["keys_failed"])
                n_bal += int(c["keys_balanced"])
            self._finish(accB, ("records", "inserts"), {"triples": n_tr, "keys_failed": n_fail,
                                                         "keys_balanced": n_bal})
        log(f"  {name} (presat): {n_drv:,} drivers, {n_tr:,} contributions, {n_fail:,} keys fail the test, "
            f"{n_bal:,} balanced")
        if terminal and n_fail == 0:
            # the stage's fixpoint under the test: every orbit the frontier offers is on a
            # balanced key (or there is none) -- the zero-work close, AV (and BV) bound
            rname = self.ex._round["name"]
            state_b = self._state_bind()
            atts = {"AV": a_binds}
            byts = {"AV": a_bytes}
            if accB is not None:
                atts["BV"] = [bind_acc(self._attempt_dir("BV", accB[i]), accB[i]) for i in range(self.N)]
                byts["BV"] = self._roles_bytes(accB)
            rec = {"kind": "CLOSED", "closed_version": CLOSED_VERSION, "barrier": rname, "tag": tag, "round": 0,
                   "index": self.ex._round["index"], "zero_work": True,
                   "prev_closed_sha": self.closed[-1]["sha"] if self.closed else None,
                   "attempts": atts, "state": state_b, "drivers_files": drv_files,
                   "segments": [], "counters": {"records": 0}, "drivers": n_drv, "triples": n_tr,
                   "keys_failed": 0, "keys_balanced": n_bal, "values_files": val_files,
                   "bytes": self._bytes_block(byts, sum(int(d_["bytes"]) for d_ in drv_files)
                                              + sum(int(v_["bytes"]) for v_ in val_files), state_b["bytes"], [])}
            self._closed_write(rec)
            self._after_close(rec)
        elif accB is None:
            # a Phase-D sweep with no unopened orbit at all: a barrier with no producer
            # records, as the standard mode's dry sweep would run with empty B outputs
            payB = [dict(self.ex.inputs_for_open(accA, i, step="AV", suffix="vrows"),
                         drivers_av=self._drivers_av(drv_files)) for i in range(self.N)]
            accB = self.ex.run_step("BV", payB)
            self._finish(accB, ("records", "inserts"), {"triples": 0, "keys_failed": 0, "keys_balanced": 0})
            rec = self.owner_barrier(tag, 0, accB, "BV", {"drivers": n_drv, "triples": 0, "keys_failed": 0,
                                                          "keys_balanced": 0, "values_files": val_files},
                                     extra_attempts={"AV": a_binds}, extra_bytes={"AV": a_bytes},
                                     drivers_files=drv_files)
        else:
            rec = self.owner_barrier(tag, 0, accB, "BV", {"drivers": n_drv, "triples": n_tr, "keys_failed": n_fail,
                                                          "keys_balanced": n_bal, "values_files": val_files},
                                     extra_attempts={"AV": a_binds}, extra_bytes={"AV": a_bytes},
                                     drivers_files=drv_files)
        self.ex.end_round()
        self.dispatched = OR.merge_sorted_unique(self.dispatched, ds.digs)
        return rec

    def presat_audit_round(self):
        """B-9 WP-3 (the closure audit): the round-0 test on the FINAL state, opening
        nothing. AV surveys ALL of nz.run with the final values (every unopened orbit with
        its contribution v/sym), R0K enumerates the round-0 keys, and B0V in audit mode sums
        per key minus the round-0 RHS c(gi)/sym. The producers skip opened keys and B0V
        still refuses a stale one, so every offered key is unopened; invariant I0 says every
        sum is zero. A failing key is a REFUSAL before certify (no certificate); otherwise
        the barrier closes zero-work, its attempts bound. -> the audit summary."""
        rec = self._adopt("audit")
        if rec is not None:
            return rec.get("audit")
        if self.r0_stripes > 1:
            return self._presat_audit_striped()
        t0 = time.time()
        n, N = self.n_nz_prev, self.N
        slices = [[i * n // N, (i + 1) * n // N] for i in range(N)]
        self._begin("audit")
        ds = DriverSet(self, "nz.run")                                 # l13_memory M-2 (a)
        if self.test_audit_drop == "first":
            # the audit's negative control (test-only): the first driver of every owner is left
            # out of the survey, so the keys it contributes to no longer balance
            ds.drop_first()
            log("  audit: TEST HOOK BOOTSTRAP_RULES_TEST_AUDIT_DROP=first -- the first driver of every owner dropped")
        n_drv = ds.total
        payA = [{"drivers": {"name": f"drivers_shard{i}.bin", "count": ds.counts[i]},
                 "values": {"name": f"values_shard{i}.bin", "count": ds.counts[i]}} for i in range(N)]
        accA = self.ex.run_step("AV", payA, drivers=ds.lazy_drivers(), values=ds.lazy_values())
        consA = self.ex.hash_only(accA, "vrows")
        n_tr = sum(v[2] for v in consA.values())
        a_binds = [bind_acc(self._attempt_dir("AV", accA[i]), accA[i]) for i in range(N)]
        a_bytes = self._roles_bytes(accA)
        drv_files = [dict(payA[i]["drivers"]) for i in range(N)]
        val_files = [dict(payA[i]["values"]) for i in range(N)]
        self._memory_peaks(accA)
        self.ex.finish_step(consA, {"triples_routed": n_tr}, {})
        accK = self.ex.run_step("R0K", [{"nz_prev_slice": sl, "n_nz_prev": n} for sl in slices])
        consK = self.ex.hash_only(accK, "r0items")
        n_it = sum(v[2] for v in consK.values())
        k_binds = [bind_acc(self._attempt_dir("R0K", accK[i]), accK[i]) for i in range(N)]
        k_bytes = self._roles_bytes(accK)
        self._memory_peaks(accK)
        self.ex.finish_step(consK, {"r0items_routed": n_it}, {})
        payB = [{"inputs": self.ex.inputs_for_open(accA, i, step="AV", suffix="vrows")["inputs"],
                 "r0inputs": self.ex.inputs_for_open(accK, i, step="R0K", suffix="r0items")["inputs"],
                 "drivers_av": self._drivers_av(drv_files), "audit": True}
                for i in range(N)]
        accB = self.ex.run_step("B0V", payB)
        c = {k: sum(int(accB[i].manifest["projection"]["counters"][k]) for i in range(N))
             for k in ("keys_offered", "keys_failed", "keys_balanced")}
        self._finish(accB, ("records", "inserts"), {"triples": n_tr, "r0items": n_it, **c})
        audit = {"drivers": n_drv, "vrows": n_tr, "r0items": n_it, **c, "wall_s": round(time.time() - t0, 1)}
        log(f"  audit (presat): {n_drv:,} nonzero drivers, {n_tr:,} contributions, {n_it:,} round-0 keys; "
            f"{c['keys_offered']:,} unopened keys offered, {c['keys_failed']:,} FAIL, {c['keys_balanced']:,} balanced")
        if c["keys_failed"]:
            raise SystemExit(f"--presat-audit: {c['keys_failed']} unopened keys fail the final test (their sum of "
                             f"contributions minus the round-0 RHS is not zero): invariant I0 does not hold. No "
                             f"certificate; refuse.")
        rname = self.ex._round["name"]
        state_b = self._state_bind()
        byts = {"AV": a_bytes, "R0K": k_bytes, "B0V": self._roles_bytes(accB)}
        rec = {"kind": "CLOSED", "closed_version": CLOSED_VERSION, "barrier": rname, "tag": "audit", "round": 0,
               "index": self.ex._round["index"], "zero_work": True,
               "prev_closed_sha": self.closed[-1]["sha"] if self.closed else None,
               "attempts": {"AV": a_binds, "R0K": k_binds,
                            "B0V": [bind_acc(self._attempt_dir("B0V", accB[i]), accB[i]) for i in range(N)]},
               "state": state_b, "drivers_files": drv_files, "segments": [], "counters": {"records": 0},
               "drivers": n_drv, "triples": n_tr, "r0items": n_it, "keys_failed": 0,
               "keys_balanced": c["keys_balanced"], "values_files": val_files, "audit": audit,
               "bytes": self._bytes_block(byts, sum(int(d_["bytes"]) for d_ in drv_files)
                                          + sum(int(v_["bytes"]) for v_ in val_files), state_b["bytes"], [])}
        self._closed_write(rec)
        self._after_close(rec)
        self.ex.end_round()
        return audit

    def _presat_audit_striped(self):
        """l13_memory M-7: the closure audit as m key-striped passes, each its own
        zero-work `audit` barrier (CLOSED.json `stripe` [s, m]) over the same drivers
        (the final nz.run, computed once); any failing key is the same refusal.
        -> the summary summed over the passes."""
        t0 = time.time()
        n, N, m = self.n_nz_prev, self.N, self.r0_stripes
        slices = [[i * n // N, (i + 1) * n // N] for i in range(N)]
        ds = DriverSet(self, "nz.run")
        if self.test_audit_drop == "first":
            ds.drop_first()
            log("  audit: TEST HOOK BOOTSTRAP_RULES_TEST_AUDIT_DROP=first -- the first driver of every owner dropped")
        n_drv = ds.total
        tot = {"drivers": n_drv, "vrows": 0, "r0items": 0, "keys_offered": 0, "keys_failed": 0, "keys_balanced": 0}
        for s in range(m):
            self._begin("audit")
            payA = [{"drivers": {"name": f"drivers_shard{i}.bin", "count": ds.counts[i]},
                     "values": {"name": f"values_shard{i}.bin", "count": ds.counts[i]},
                     "stripe": [s, m]} for i in range(N)]
            accA = self.ex.run_step("AV", payA, drivers=ds.lazy_drivers(), values=ds.lazy_values())
            consA = self.ex.hash_only(accA, "vrows")
            n_tr = sum(v[2] for v in consA.values())
            a_binds = [bind_acc(self._attempt_dir("AV", accA[i]), accA[i]) for i in range(N)]
            a_bytes = self._roles_bytes(accA)
            drv_files = [dict(payA[i]["drivers"]) for i in range(N)]
            val_files = [dict(payA[i]["values"]) for i in range(N)]
            self._memory_peaks(accA)
            self.ex.finish_step(consA, {"triples_routed": n_tr}, {})
            accK = self.ex.run_step("R0K", [{"nz_prev_slice": sl, "n_nz_prev": n, "stripe": [s, m]} for sl in slices])
            consK = self.ex.hash_only(accK, "r0items")
            n_it = sum(v[2] for v in consK.values())
            k_binds = [bind_acc(self._attempt_dir("R0K", accK[i]), accK[i]) for i in range(N)]
            k_bytes = self._roles_bytes(accK)
            self._memory_peaks(accK)
            self.ex.finish_step(consK, {"r0items_routed": n_it}, {})
            payB = [{"inputs": self.ex.inputs_for_open(accA, i, step="AV", suffix="vrows")["inputs"],
                     "r0inputs": self.ex.inputs_for_open(accK, i, step="R0K", suffix="r0items")["inputs"],
                     "drivers_av": self._drivers_av(drv_files), "audit": True}
                    for i in range(N)]
            accB = self.ex.run_step("B0V", payB)
            c = {k: sum(int(accB[i].manifest["projection"]["counters"][k]) for i in range(N))
                 for k in ("keys_offered", "keys_failed", "keys_balanced")}
            self._finish(accB, ("records", "inserts"), {"triples": n_tr, "r0items": n_it, **c})
            log(f"  audit (presat) stripe {s}/{m}: {n_drv:,} nonzero drivers, {n_tr:,} contributions, {n_it:,} "
                f"round-0 keys; {c['keys_offered']:,} unopened keys offered, {c['keys_failed']:,} FAIL, "
                f"{c['keys_balanced']:,} balanced")
            if c["keys_failed"]:
                raise SystemExit(f"--presat-audit: {c['keys_failed']} unopened keys fail the final test (their sum of "
                                 f"contributions minus the round-0 RHS is not zero): invariant I0 does not hold. No "
                                 f"certificate; refuse.")
            for k_, v_ in (("vrows", n_tr), ("r0items", n_it), ("keys_offered", c["keys_offered"]),
                           ("keys_balanced", c["keys_balanced"])):
                tot[k_] += v_
            pass_audit = {"drivers": n_drv, "vrows": n_tr, "r0items": n_it, **c, "stripe": [s, m]}
            rname = self.ex._round["name"]
            state_b = self._state_bind()
            byts = {"AV": a_bytes, "R0K": k_bytes, "B0V": self._roles_bytes(accB)}
            rec = {"kind": "CLOSED", "closed_version": CLOSED_VERSION, "barrier": rname, "tag": "audit", "round": 0,
                   "index": self.ex._round["index"], "zero_work": True, "stripe": [s, m],
                   "prev_closed_sha": self.closed[-1]["sha"] if self.closed else None,
                   "attempts": {"AV": a_binds, "R0K": k_binds,
                                "B0V": [bind_acc(self._attempt_dir("B0V", accB[i]), accB[i]) for i in range(N)]},
                   "state": state_b, "drivers_files": drv_files, "segments": [], "counters": {"records": 0},
                   "drivers": n_drv, "triples": n_tr, "r0items": n_it, "keys_failed": 0,
                   "keys_balanced": c["keys_balanced"], "values_files": val_files, "audit": pass_audit,
                   "bytes": self._bytes_block(byts, sum(int(d_["bytes"]) for d_ in drv_files)
                                              + sum(int(v_["bytes"]) for v_ in val_files), state_b["bytes"], [])}
            self._closed_write(rec)
            self._after_close(rec)
            self.ex.end_round()
        return {**tot, "stripes": m, "wall_s": round(time.time() - t0, 1)}

    def _barrier_pos(self, tag):
        """l13_memory ST: the position of barrier `tag` in the run's order (module comment
        above parse_stop_point); det / elim / inj take Phase S's or Phase-P round r's."""
        fixed = {"d0": (0,), "r0": (1,), "audit": (5,), "X": (6,)}
        if tag in fixed:
            return fixed[tag]
        m = re.fullmatch(r"([sp])(\d+)", tag)
        if m:
            return (2, int(m.group(2))) if m.group(1) == "s" else (4, int(m.group(2)), 0)
        if tag in ("det", "elim", "inj"):
            return (3, 0) if self._phase_p is None else (4, self._phase_p, 1)
        raise sh.ShardRefusal(f"the stop check met a barrier tag it cannot place, {tag!r}; refuse.")

    def _stop_check(self, tag):
        """l13_memory ST: called where the run is about to begin barrier `tag` at index
        self.index -- in _adopt when that round is not closed, and before the certify --
        before anything of the barrier is computed or written. Raises _Stopped when the
        stop file exists or the barrier lies past the stop point."""
        why = None
        if self.stop_file is not None:
            # l13_memory LI (ST review): fail-closed -- an error other than "absent" stops the run
            try:
                os.lstat(self.stop_file)
                why = f"at the stop file {self.stop_file}"
            except FileNotFoundError:
                pass
            except OSError as e:
                why = f"at the stop file {self.stop_file}, which cannot be checked ({e.strerror or e})"
        if why is None and self.stop_point is not None:
            kind, at, label = self.stop_point
            if (self.index > at) if kind == "index" else (self._barrier_pos(tag) > at):
                why = f"after {label}"
        if why:
            raise _Stopped(why, f"round{self.index:03d}_{tag}")

    def _write_stopped(self, st):
        """B-9 WP-3, l13_memory ST: the partial artifact of a run stopped before the
        barrier `st.next` -- the closed chain, walls, memory. No terminal record; the
        directory is resumable with --resume. The artifact never overwrites an earlier
        stop's: owner_L<L>_<tag>_stopped.json, then .1, .2, ..."""
        self._mem_mark("end")
        last = self.closed[-1]["barrier"] if self.closed else None
        mine = [c["barrier"] for c in self.closed if c["barrier"] not in self.adopted]
        # l13_memory LI: the undetermined digests at the stop (informational, best effort: what decides
        # whether the next stage needs --late-inject); never a reason for a stop to fail
        if st.n_unknown is None and callable(getattr(self, "k_counter", None)):
            try:
                st.n_unknown = self.k_counter("n_unknown")
            except (sh.ShardRefusal, KeyError, OSError, ValueError):
                st.n_unknown = None
        art = {"loop": self.L, "mode": "owner_resident", "N": self.N,
               "stopped_after": self.stop_point[2] if self.stop_point else None,
               "n_unknown": st.n_unknown,                          # l13_memory LI
               "stop": {"why": st.why, "next": st.next, "last_closed": last, "closed_by_this_run": mine,
                        "stop_file": self.stop_file},
               "presat": self.presat, "presat_audit": self.presat_audit, "reclaim": self.reclaim,
               "adopted": self.adopted, "memory": self.memory, "walls": self.walls,
               "closed": [{k: v for k, v in c.items() if k not in ("attempts", "segments")} for c in self.closed],
               "wall_s": round(time.time() - self.t0, 1), "provenance": self.provenance,
               "coordinator_memory": self.mw.close()}
        base = f"owner_L{self.L}{('_' + self.out_tag) if self.out_tag else ''}_stopped"
        path, n = OUT / f"{base}.json", 0
        while os.path.lexists(path):
            n += 1
            path = OUT / f"{base}.{n}.json"
        pp._write_json_durably(path, json.dumps(art, indent=1, default=str))
        n_unk = st.n_unknown
        log(f"L={self.L} P(L) owner-resident: STOPPED {st.why} before {st.next} -- {len(mine)} barrier(s) closed "
            f"by this run, the last closed {last or 'none'}"
            + (f", {n_unk} undetermined digest(s)" if n_unk is not None else "")
            + f" ({time.time() - self.t0:.0f}s); "
            + (f"remove {self.stop_file} and " if self.stop_file and st.why.startswith("at the stop file") else "")
            + f"resume with --resume and the same identity (artifact {path.name})")

    def diag_unswept(self, at):
        """--diag-unswept (post_s_closure's falsifier, C2_DESIGN.md section 4.7): how
        many nonzero graphs hold an orbit whose key is NOT opened, surveyed over the
        FULL `nz.run` of the current state -- independent of the frontier, which is
        what it exists to falsify. Computed here in the coordinator over the owners'
        verified K slices (a pool of `procs`), output-only: it moves no value, status
        or record and enters no barrier. Gate orders only -- it surveys every nonzero
        graph."""
        t0 = time.time()
        drivers, n = self.drivers_from("nz.run")
        parts = []
        for o in range(self.N):
            d, m = self._slice(o)
            parts.append((OR.verified(d, "opened.keys", m), OR.files_of(m)["opened.keys"]["count"]))
        opened = sh.SortedKeyParts(parts, sum(c for _r, c in parts), self.N)
        items = [(dg, spec) for o in range(self.N) for dg, spec in sh.iter_run(drivers[o][0], "drivers", what="nz.run")]
        unswept = orbits = 0
        with sh.fork_context().Pool(max(1, self.procs)) as pool:
            for _dg, blob in pool.imap_unordered(pp._survey_job, items, chunksize=64):
                keys = [k for k, _dt in pp.iter_orbits(blob)]
                orbits += len(keys)
                if keys and not all(opened.contains_many(keys)):
                    unswept += 1
        rec = {"at": at, "nonzero": n, "orbits": orbits, "unswept": unswept, "wall_s": round(time.time() - t0, 1)}
        self.diag.append(rec)
        log(f"  diag-unswept @{at}: {unswept} of {n:,} nonzero graphs hold an unopened orbit ({orbits:,} orbits, "
            f"{rec['wall_s']} s)")
        return rec

    def determination(self):
        r = 0
        rounds = []
        if self.inject and not self._inject_done:
            # C-2: at Phase-S ENTRY only -- Phase P calls this once per round, and the
            # prototype applies the injection once, at determination entry
            self.injection()
            self._inject_done = True
        while True:
            rec = self._adopt("det")
            if rec is not None:
                r += 1
                if rec.get("zero_work"):
                    rounds.append({"round": r, "n_undet": rec.get("n_undet_before"), "triples": 0, "close": True, "adopted": True})
                    if rec.get("n_undet_before"):
                        self.elimination(r)
                    break
                rounds.append({"round": r, "n_undet": rec.get("n_undet_before"), "triples": rec.get("triples"),
                               "opened": rec["counters"]["records"], "adopted": True})
                continue
            n_undet = self.k_counter("n_unknown")
            ds = DriverSet(self, "unknown.run")                        # l13_memory M-2 (a)
            n_drv = ds.total
            if n_undet == 0 or n_drv == 0:
                if n_undet:
                    raise SystemExit(f"determination: {n_undet} undetermined digests but no driver carries a spec; refuse.")
                break
            r += 1
            self._begin("det")
            payA = [{"drivers": {"name": f"drivers_shard{i}.bin", "count": ds.counts[i]}, "det_budget": self.budget}
                    for i in range(self.N)]
            accA = self.ex.run_step("A", payA, drivers=ds.lazy_drivers())
            consA = self.ex.hash_only(accA, "triples")
            n_tr = sum(v[2] for v in consA.values())
            a_binds = [bind_acc(self._attempt_dir("A", accA[i]), accA[i]) for i in range(self.N)]
            a_bytes = self._roles_bytes(accA)
            drv_files = [dict(payA[i]["drivers"]) for i in range(self.N)]
            self._memory_peaks(accA)
            self.ex.finish_step(consA, {"triples_routed": n_tr, "det_round": r}, {})
            if n_tr == 0:
                # the zero-work close (T2_DESIGN section 4.1): no barrier, but -- since RC-3
                # (review round 1, finding 4) -- a TERMINAL RECORD of the round all the same,
                # so the CLOSED chain stays a prefix and a resume adopts the round; it leaves
                # `prev` as it was (no K) and binds like any close
                log(f"  det round {r}: {n_drv} drivers, no fresh orbit -- the zero-work close ({n_undet} undetermined)")
                rname = self.ex._round["name"]
                state_b = self._state_bind()
                rec = {"kind": "CLOSED", "closed_version": CLOSED_VERSION, "barrier": rname, "tag": "det", "round": r,
                       "index": self.ex._round["index"], "zero_work": True,
                       "prev_closed_sha": self.closed[-1]["sha"] if self.closed else None,
                       "attempts": {"A": a_binds}, "state": state_b, "drivers_files": drv_files,
                       "segments": [], "counters": {"records": 0}, "drivers": n_drv, "triples": 0, "det_round": r,
                       "n_undet_before": n_undet,
                       "bytes": self._bytes_block({"A": a_bytes}, sum(int(d_["bytes"]) for d_ in drv_files), state_b["bytes"], [])}
                self._closed_write(rec)
                self._after_close(rec)
                self.ex.end_round()
                rounds.append({"round": r, "n_undet": n_undet, "triples": 0, "close": True})
                if n_undet:
                    self.elimination(r)
                break
            payB = [{**self.ex.inputs_for_open(accA, i), "rulec_member": True} for i in range(self.N)]
            accB = self.ex.run_step("B", payB)
            self._finish(accB, ("records", "inserts"), {"triples": n_tr})
            rec = self.owner_barrier("det", r, accB, "B", {"drivers": n_drv, "triples": n_tr, "det_round": r,
                                                            "n_undet_before": n_undet},
                                     extra_attempts={"A": a_binds}, extra_bytes={"A": a_bytes}, drivers_files=drv_files)
            self.ex.end_round()
            rounds.append({"round": r, "n_undet": n_undet, "triples": n_tr, "opened": rec["counters"]["records"]})
            log(f"  det round {r}: {n_drv} drivers, {n_tr} triples, {rec['counters']['records']} opened, "
                f"undetermined {n_undet} -> {self.k_counter('n_unknown')}")
        return rounds

    def injection(self, late=False):
        """C-1: at determination entry, the `inject` task (shard 0) publishes the
        bound file's pairs as a generation-0 value layer, then the elimination's
        drain barrier consumes it (`round<i>_inj`). A resume adopts the closed
        barrier like any other; the task's counters are recorded in CLOSED.json
        (`inject`) and in the run artifact. l13_memory LI: `late=True` is the same
        barrier at Phase P's entry (late_injection), its file `self.late`, its
        CLOSED `inject` record marked `late: true`."""
        spec = self.late if late else self.inject
        rec = self._adopt("inj")
        if rec is not None:
            # review round 1 (LOW 4): the file the ADOPTED task consumed is the one
            # its CLOSED record binds, not the one this resume was given (same
            # fingerprint, possibly other bytes) -- the artifact reports both
            ij = dict(rec.get("inject") or {})
            consumed = ij.pop("file", None)
            # review round 2 (LOW 4): the same stats schema as a fresh run
            stats = dict(ij, n_undet_before=rec.get("n_undet_before"),
                         n_undet_after=(rec.get("counters") or {}).get("n_unknown"))
            if late:
                self.late_consumed, self.late_stats = consumed, stats
            else:
                self.inject_consumed, self.inject_stats = consumed, stats
            return rec
        n_undet = self.k_counter("n_unknown")
        if late:
            # l13_memory LI: the dry run BEFORE the barrier issues a task -- a task binds the round to its
            # file, so a refusal after issuance would leave a run no corrected file can resume
            dry = OR.check_injection([self._slice(o) for o in range(self.N)], self.N, spec["map"])
            log(f"  late inject: dry run: {dry['rows']} pairs, {dry['to_publish']} to publish, {dry['equal_repeats']} "
                f"equal repeats, {dry['skipped_undiscovered']} undiscovered; {dry['parked_closed']} of "
                f"{dry['parked_records']} parked record(s) closed by it, every residual 0")
        self._begin("inj")
        prev_b = self.prev_binds()
        pay = [{"prev": prev_b, "file": dict(spec["file"]), "fingerprint": spec["fingerprint"]}]
        accI = self.ex.run_step("inject", pay, shards=[0])
        st = {k: v for k, v in accI[0].manifest["projection"]["counters"].items()}
        i_dir = bind_acc(self._attempt_dir("inject", accI[0]), accI[0])
        self._owner_finish(accI, dict(st))
        what = "late inject" if late else "inject"
        log(f"  {what}: {st['rows']} pairs, {st['published']} published, {st['equal_repeats']} equal repeats, "
            f"{st['skipped_undiscovered']} undiscovered skipped; undetermined {n_undet} before")
        rec = self.owner_barrier_with_elim("inj", 0, i_dir, self._roles_bytes(accI), layer="inject",
                                           extra_close={"inject": dict(st, file=dict(spec["file"]),
                                                                       **({"late": True} if late else {})),
                                                        "n_undet_before": n_undet})
        self.ex.end_round()
        stats = dict(st, n_undet_before=n_undet, n_undet_after=self.k_counter("n_unknown"))
        if late:
            self.late_consumed, self.late_stats = dict(spec["file"]), stats
        else:
            self.inject_consumed, self.inject_stats = dict(spec["file"]), stats
        log(f"  {what}: undetermined {n_undet} -> {stats['n_undet_after']}")
        return rec

    def late_injection(self):
        """l13_memory LI (evidence/li/PREREG_LI.md): at Phase P's entry, after Phase S's
        determination and its elimination, the free unknowns a stopped run left are
        valued from `--late-inject` (scripts/triangle_closure.py's --inject-out on the
        stopped run) through the injection barrier, position (4, 0, 1): `--stop-after=S`
        stops before it, `p1` comes after it, so Phase P sweeps the graphs it values.
        - a late injection already CLOSED at this index is adopted, with or without the
          flag; with it, the file must be the one the barrier bound;
        - with the flag and none closed, every closed barrier must lie before this
          index (a run that has begun Phase P is too late), and the barrier runs;
        - without the flag and none closed, nothing happens (Phase P as before).
        -> the CLOSED record, or None."""
        self._phase_p = 0
        here = self.chain.by_name.get(f"round{self.index:03d}_inj")
        if here is None and self.late is None:
            return None
        if here is not None:
            if not (here.get("inject") or {}).get("late"):
                raise sh.ShardRefusal(f"--resume: {here['barrier']} at Phase P's entry is not a late injection; refuse.")
            bound = (here.get("inject") or {}).get("file") or {}
            if self.late is not None and bound.get("sha256") != self.late["file"]["sha256"]:
                raise sh.ShardRefusal(
                    f"--late-inject: {here['barrier']} already consumed {bound.get('name')!r} (sha256 "
                    f"{str(bound.get('sha256'))[:16]}), not {self.late['file']['name']!r} (sha256 "
                    f"{self.late['file']['sha256'][:16]}); resume without --late-inject or with that file. Refuse.")
            return self.injection(late=True)
        later = [c["name"] for c in self.chain.closed if int(RC._ROUND_RE.match(c["name"]).group(1)) >= self.index]
        if later:
            raise sh.ShardRefusal(f"--late-inject: the run has already closed {later[0]} at or after Phase P's "
                                  f"entry (index {self.index}); a late injection comes before Phase P. Refuse.")
        return self.injection(late=True)

    def elimination(self, r):
        """The gathered elimination over every owner's blocked rows, then a
        drain barrier (no producers) that consumes what its values close."""
        rec = self._adopt("elim")
        if rec is not None:
            n_left = self.k_counter("n_unknown")
            if n_left and not self.post_s_sweep:
                raise SystemExit(f"{n_left} undetermined digests remain after the adopted elimination; the certify would refuse")
            return rec
        self._begin("elim")
        prev_b = self.prev_binds()
        accE = self.ex.run_step("elim", [{"prev": prev_b}], shards=[0])
        st = accE[0].manifest["projection"]["counters"]
        e_dir = bind_acc(self._attempt_dir("elim", accE[0]), accE[0])
        self._owner_finish(accE, dict(st))
        log(f"  elimination: {st['rows']} rows, {st['unknowns']} unknowns, {st['published']} published, {st['pivots_left']} pivots left")
        # the drain: R over no producers (the elim layer is generation 0), C1.., tail, K
        rec = self.owner_barrier_with_elim("det", r + 1, e_dir, self._roles_bytes(accE))
        self.ex.end_round()
        n_left = self.k_counter("n_unknown")
        if n_left:
            if not self.post_s_sweep:
                raise SystemExit(f"{n_left} undetermined digests remain after the elimination; the certify would refuse")
            # C-2 (C2_DESIGN.md section 4.5): the prototype's `_eliminate` does not refuse
            # a leftover -- it is carried into the next Phase-P round and, finally, to
            # the check after the stage (run())
            log(f"  elimination: {n_left} undetermined left -- carried into Phase P (--post-s-sweep)")
        return rec

    def owner_barrier_with_elim(self, tag, rnd, e_dir, elim_bytes, layer="elim", extra_close=None):
        """The elimination's drain barrier: the same as owner_barrier with
        no producers and the elim layer bound into every C / K payload.
        `layer` names the attempt in CLOSED.json (`elim`, or C-1's `inject`);
        the owner tasks read it from the payload's `elim` slot either way --
        it is a generation-0 value layer to them."""
        N = self.N
        rname = self.ex._round["name"]
        segdir = str(self.dir / "segments" / rname)
        prev_b = self.prev_binds()
        pay = [{"tag": tag, "round": rnd, "prev": prev_b, "in": [], "allow_unjustified": False} for _ in range(N)]
        state_b = self._state_bind()
        bytes_b = {layer: elim_bytes}
        accR = self.ex.run_step("R", pay)
        r_dirs = [bind_acc(self._attempt_dir("R", accR[o]), accR[o]) for o in range(N)]
        bytes_b["R"] = self._roles_bytes(accR)
        self._owner_finish(accR, {"records": 0})
        c_dirs, gens, g = {}, [], 0
        while True:
            g += 1
            payC = [{"generation": g, "prev": prev_b, "R": r_dirs, "C": {str(h): c_dirs[h] for h in range(1, g)},
                     "elim": e_dir, "segments_dir": segdir, "run_dir": str(self.dir)} for _ in range(N)]
            accC = self.ex.run_step(f"C{g}", payC)
            acc_ = props = nb = 0
            for o in range(N):
                c = accC[o].manifest["projection"]["counters"]
                acc_ += c["n_accepted"]
                props += c["n_proposals_out"]
                nb += c["n_next_blocked"]
            c_dirs[g] = [bind_acc(self._attempt_dir(f"C{g}", accC[o]), accC[o]) for o in range(N)]
            bytes_b[f"C{g}"] = self._roles_bytes(accC)
            for o in range(N):
                sg = accC[o].manifest["projection"]["owner"]["segment"]
                self.segments.append({"barrier": rname, "step": f"C{g}", "owner": o, **sg})
            self._owner_finish(accC, {"accepted": acc_, "proposals": props, "next_blocked": nb})
            gens.append({"g": g, "accepted": acc_, "proposals": props})
            if (acc_ == 0 and props == 0) or g >= OR.GMAX:
                break
        G = g
        empty = not (nb > 0 or props > 0)
        payT = [{"generation": G, "empty": empty, "prev": prev_b, "R": r_dirs, "C": {str(h): c_dirs[h] for h in range(1, G + 1)},
                 "elim": e_dir, "segments_dir": segdir, "run_dir": str(self.dir)}]
        accT = self.ex.run_step("tail", payT, shards=[0])
        tm = accT[0].manifest["projection"]["counters"]
        t_dir = bind_acc(self._attempt_dir("tail", accT[0]), accT[0])
        bytes_b["tail"] = self._roles_bytes(accT)
        for o in range(N):
            sg = accT[0].manifest["projection"]["owner"]["segments"][str(o)]
            self.segments.append({"barrier": rname, "step": "tail", "owner": o, **sg})
        self._owner_finish(accT, dict(tm))
        payK = [{"generation": G, "tag": tag, "prev": prev_b, "R": r_dirs, "C": {str(h): c_dirs[h] for h in range(1, G + 1)},
                 "tail": t_dir, "elim": e_dir} for _ in range(N)]
        accK = self.ex.run_step("K", payK)
        # the K slices bound ONCE here: the same value goes into `self.prev` and into
        # CLOSED.json, so what this run reads next is what its record says it read (N-1)
        k_binds = [_prev_entry(bind_acc(self._attempt_dir("K", accK[o]), accK[o]), "K") for o in range(N)]
        bytes_b["K"] = self._roles_bytes(accK)
        kc = {}
        for o in range(N):
            for k_, v in accK[o].manifest["projection"]["counters"].items():
                if isinstance(v, int):
                    kc[k_] = kc.get(k_, 0) + v
        self._owner_finish(accK, kc)
        self.prev = k_binds
        segs = [s_ for s_ in self.segments if s_["barrier"] == rname]
        # l13_memory LI (ST review F1): the record carries the ROUND's tag -- `elim` for the elimination's
        # drain, whose owner tasks keep `tag: det` in their payloads -- so a resume's _adopt("elim") finds
        # its own tag; it used to read `det` here and refuse every resume past an elimination
        rec = {"kind": "CLOSED", "closed_version": CLOSED_VERSION, "barrier": rname, "tag": self.ex._round["tag"], "round": rnd,
               "index": self.ex._round["index"],
               "prev_closed_sha": self.closed[-1]["sha"] if self.closed else None,
               "attempts": {layer: e_dir, "R": r_dirs, "C": {str(h): c_dirs[h] for h in range(1, G + 1)}, "tail": t_dir,
                            "K": k_binds},
               "state": state_b, "drivers_files": [],
               "generations": gens, "G": G, "tail": tm,
               "segments": segs,
               "counters": {"records": 0, **kc},
               "bytes": self._bytes_block(bytes_b, 0, state_b["bytes"], segs)}
        if extra_close:
            rec.update(extra_close)
        self._closed_write(rec)
        self._after_close(rec)
        return rec

    # ------------------------------------------------------------ the preflight (RC-3, review round 1)
    @staticmethod
    def _attempt_items(rec):
        """[(step, bind)] over every attempt a CLOSED record binds."""
        att = rec.get("attempts") or {}
        out = []
        for step in sorted(att):
            if step == "C":
                out += [(f"C{g}", e) for g in sorted(att["C"], key=int) for e in att["C"][g]]
            else:
                out += [(step, e) for e in (att[step] if isinstance(att[step], list) else [att[step]])]
        return out

    def _k_binds_of(self, rec):
        """The K slices a CLOSED record leaves as `prev`, WITH the manifest shas it
        accepted (a zero-work close leaves none) -- the binding a resume carries
        forward instead of re-deriving it from the directories (N-1)."""
        att = rec.get("attempts") or {}
        if not att.get("K"):
            return None
        return [_prev_entry(e, f"{rec.get('barrier')}/CLOSED.json: attempts.K[{i}]")
                for i, e in enumerate(att["K"])]

    def _preflight(self):
        """RC-3 (review round 1, findings 1, 2, 5): verify the WHOLE closed prefix,
        the certificate and the next round's state BEFORE any mutation -- every
        bound attempt (manifest, role files present and hashed or absent under a
        validated tombstone), every state snapshot, every segment, every drivers
        file (decoded here once for `dispatched`), every binding under THIS run
        directory; with --reclaim, the plan of every retroactive reclaim (all
        targets present) and the rule that a certified run cannot start
        reclaiming (its certificate is the last binder and is immutable). Nothing
        here writes or unlinks; a refusal leaves the directory as it was found."""
        t0 = time.time()
        n_present = n_tomb = 0
        self._pre_dispatched = np.frombuffer(b"", dtype="S16")
        for c in self.chain.closed:
            name = c["name"]
            what = f"--resume preflight {name}"
            # R13 (round 1 finding 5, round 2 finding 3): every path a CLOSED record binds is
            # exactly the one under THIS run directory -- attempts, the state snapshot (the
            # segments and drivers names are structural, checked by the scan)
            for step, e in self._attempt_items(c):
                want = str(self.dir / name / step)
                if os.path.dirname(str(e.get("dir", "")).rstrip("/")) != want:
                    raise sh.ShardRefusal(f"{what}: CLOSED.json binds {e.get('dir')!r}, not an attempt under {want}: the run "
                                          f"directory was moved or copied (its bindings name another path); refuse.")
                p_, t_ = RC.check_attempt(self.chain, name, step, e, what)
                n_present += p_
                n_tomb += t_
            st = c.get("state")
            if not st or str(st.get("dir", "")).rstrip("/") != str(self.dir / name / "state"):
                raise sh.ShardRefusal(f"{what}: CLOSED.json binds the state snapshot as {st and st.get('dir')!r}, not "
                                      f"{self.dir / name / 'state'}: the run directory was moved or copied; refuse.")
            p_, t_ = RC.check_state(self.chain, name, st, what)
            n_present += p_
            n_tomb += t_
            for sg in c.get("segments") or []:
                sdir, sname = os.path.split(str(self.dir / sg["path"]))
                sdfd = sh.open_dir(sdir, what=f"{what}: segment directory")
                try:
                    fd = sh.open_verified(sdfd, sname, sg["sha"], sg["bytes"], f"{what}: segment {sg['path']}")
                    os.close(fd)
                finally:
                    os.close(sdfd)
            if c.get("drivers_files"):
                # (the record's shape -- plain drivers_shard<i>.bin names -- was checked by the scan)
                rfd = sh.open_dir(name, dir_fd=self.ex.dfd, what=f"{what}: round")
                # B-9: a --presat sweep surveys in step AV, whose directory holds its drivers
                a_step = "AV" if "AV" in (c.get("attempts") or {}) else "A"
                try:
                    afd = sh.open_dir(a_step, dir_fd=rfd, what=f"{what}: {a_step}")
                finally:
                    os.close(rfd)
                try:
                    for d_ in c["drivers_files"]:
                        fd = sh.open_verified(afd, d_["name"], d_["sha"], d_["bytes"], f"{what}: drivers")
                        try:
                            raw = sh.read_all(fd)
                        finally:
                            os.close(fd)
                        if _is_sweep_tag(c.get("tag", "")) or a_step == "AV":
                            # folded into the cumulative dispatched set as the live sweep does; nothing
                            # else is retained (round 2, finding 7)
                            arr = np.frombuffer(b"".join(dg for dg, _sp in sh.iter_run(raw, "drivers", d_["count"], d_["name"])), dtype="S16")
                            self._pre_dispatched = OR.merge_sorted_unique(self._pre_dispatched, [arr])
                        else:
                            for _ in sh.iter_run(raw, "drivers", d_["count"], d_["name"]):
                                pass
                    # round-12 S11: a --presat survey's values files, bound in CLOSED, verified here
                    for v_ in c.get("values_files") or []:
                        if not re.fullmatch(r"values_shard\d+\.bin", str(v_.get("name", ""))):
                            raise sh.ShardRefusal(f"{what}: values_files entry {v_!r} is malformed; refuse.")
                        fd = sh.open_verified(afd, v_["name"], v_["sha"], v_["bytes"], f"{what}: driver values")
                        try:
                            for _ in sh.iter_run(sh.read_all(fd), "drivers", v_["count"], v_["name"]):
                                pass
                        finally:
                            os.close(fd)
                finally:
                    os.close(afd)
            self._pre[name] = {"targets": None}
        # R12 (round 1 finding 1, round 2 finding 1): a TERMINAL record (CERTIFIED / CORE_CERTIFIED /
        # FAILED) is the run's last binder and is write-or-compare -- a tombstone it did not bind
        # can never be bound, and the retroactive deletions would precede its refusal; so with a
        # terminal record present, an unbound tombstone is a refusal, and --reclaim with a barrier
        # that has no tombstone is a refusal, both before anything is written or unlinked
        if self.chain.certified is not None:
            if self.chain.pending:
                raise sh.ShardRefusal(f"{self.chain.certificate_name} exists and does not bind the tombstone(s) of "
                                      f"{[e['barrier'] for e in self.chain.pending]}: a terminal record is the last binder; refuse.")
            if self.reclaim:
                missing = [c["name"] for c in self.chain.closed if c["name"] not in self.chain.tombstones]
                if missing:
                    raise sh.ShardRefusal(f"--reclaim on a run that {self.chain.certificate_name} already closes: the terminal record is "
                                          f"the last binder and is immutable, so the {len(missing)} barrier(s) without a tombstone "
                                          f"({missing[0]} ...) can never be bound; start a new run with --reclaim, or resume this one "
                                          f"without it. Refuse.")
        # the retroactive plans (every target present), before anything is written
        if self.reclaim:
            for c in self.chain.closed:
                if c["name"] not in self.chain.tombstones:
                    self._pre[c["name"]]["targets"] = RC.plan_close(self.chain, c["name"])
        # the next round's state, if the crashed run had begun publishing it: what this run
        # would publish must agree with what is there (begin_round verifies the same, but
        # only after the adoptions above have run their tombstones). Under F-4 the state is
        # ONE manifest of bindings, so this is a byte comparison of a few kB -- it used to
        # be a hashing pass over the two key files (12 GB at L = 12).
        nxt = [n for n in os.listdir(f"/proc/self/fd/{self.ex.dfd}")
               if RC._ROUND_RE.match(n) and int(RC._ROUND_RE.match(n).group(1)) == len(self.chain.closed)]
        if nxt and (self.dir / nxt[0] / "state").is_dir():
            prev = None
            for c in reversed(self.chain.closed):
                prev = self._k_binds_of(c)
                if prev:
                    break
            saved = self.prev
            self.prev = prev or saved
            try:
                want = sh.json_dumps_canonical(self.state_bindings().manifest()).encode()
            finally:
                self.prev = saved
            rfd = sh.open_dir(nxt[0], dir_fd=self.ex.dfd, what="--resume preflight: next round")
            try:
                sfd = sh.open_dir("state", dir_fd=rfd, what="--resume preflight: next round's state")
            finally:
                os.close(rfd)
            try:
                sh.ShardExecutor._refuse_state_format(sfd, nxt[0], want=sh.STATE_FORMAT)
                try:
                    fd = os.open("manifest.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=sfd)
                except FileNotFoundError:
                    fd = None
                if fd is not None:
                    try:
                        sh.fstat_regular(fd, f"--resume preflight: {nxt[0]}/state/manifest.json")
                        got = sh.read_all(fd)
                    finally:
                        os.close(fd)
                    if got != want:
                        raise sh.ShardRefusal(
                            f"--resume preflight: {nxt[0]}/state/manifest.json binds a state this run would not "
                            f"publish (the K slices it names, their manifest shas or their key files differ); refuse.")
            finally:
                os.close(sfd)
        log(f"  preflight: {len(self.chain.closed)} closed barrier(s) verified ({n_present} role/state files hashed, "
            f"{n_tomb} tombstoned), {sum(1 for v in self._pre.values() if v['targets'] is not None)} retroactive reclaim(s) planned "
            f"({time.time() - t0:.1f} s)")

    # ------------------------------------------------------------ adoption (RC-3)
    def _adopt(self, tag):
        """If the round this run would begin next is already CLOSED on disk (a
        resume), verify it against its CLOSED.json and take it over -- nothing
        is launched, the state is not rebuilt: every bound attempt's manifest
        must hash to its binding and each role file is present and verified
        through its descriptor or absent and named by a validated tombstone;
        the state snapshot and the segments likewise; the survey's drivers files
        (bound by sha) rebuild `dispatched`. Then the barrier's own tombstone is
        completed (idempotent) or, with --reclaim and none yet, written now.
        -> the CLOSED record, or None when the round is not closed."""
        name = f"round{self.index:03d}_{tag}"
        rec = self.chain.by_name.get(name)
        if rec is None:
            # not closed: the run is about to begin this barrier (or, in determination(),
            # to find it has nothing to do -- every later barrier lies further on, so a stop
            # here is the stop it would meet there) -- l13_memory ST
            self._stop_check(tag)
            return None
        if rec.get("tag") != tag:
            raise sh.ShardRefusal(f"--resume: {name}/CLOSED.json carries tag {rec.get('tag')!r}, this run expects {tag!r}; refuse.")
        pre = self._pre.get(name)
        if pre is None:
            raise sh.ShardRefusal(f"--resume: {name} was not preflighted; refuse.")
        # take it over (everything below was verified by the preflight, before any mutation)
        if _is_sweep_tag(tag) or "AV" in (rec.get("attempts") or {}):
            # (B-9: the --presat round-0 barrier r0 surveys the D0 drivers with AV)
            # every closed sweep is adopted before any live one, so the cumulative set the
            # preflight folded (one array, not one per sweep -- round 3, finding 3) is the
            # dispatched set of every adopted sweep prefix
            self.dispatched = self._pre_dispatched
        self.segments += list(rec.get("segments") or [])
        k = self._k_binds_of(rec)
        if k:
            self.prev = k
        self.closed.append(rec)
        self.ex.rounds.append((self.index, tag, name))
        self.adopted.append(name)
        self.index += 1
        log(f"  {name}: ADOPTED from CLOSED.json (resume){' -- a zero-work close' if rec.get('zero_work') else ''}")
        # the mutations are OWED, not performed: the barrier's own tombstone completed, or
        # -- with --reclaim and none yet -- the retroactive transaction the preflight
        # planned, both at the next commit point (_commit_owed)
        if name in self.chain.tombstones:
            self._owed.append(("complete", name, None))
        elif self.reclaim:
            self._owed.append(("reclaim", name, pre["targets"]))
        return rec

    # ------------------------------------------------------------ certify
    def certify(self):
        N = self.N
        self._stop_check("X")                # l13_memory ST: the last barrier is a stop point too
        self.ex.begin_round(self.index, "X", bindings=self.state_bindings())
        self.index += 1
        prev_b = self.prev_binds()
        seg_id = sh.sha256_bytes(sh.json_dumps_canonical(self.segments).encode())
        payX = [{"prev": prev_b, "segments": self.segments, "segments_identity": seg_id, "run_dir": str(self.dir),
                 "truth": self.L if self.truth else None} for _ in range(N)]
        accX = self.ex.run_step("X", payX)
        xm = [accX[o].manifest for o in range(N)]
        xc = {k: sum(m["projection"]["counters"][k] for m in xm) for k in ("records", "residual_nonzero", "emit_rows")}
        self._owner_finish(accX, xc)
        x_dirs = [self._attempt_dir("X", accX[o]) for o in range(N)]
        # the hashing pass (D4): three ordered walks over the final slices and the segments
        t0 = time.time()
        hs, hc, hg, hv = (hashlib.sha256() for _ in range(4))
        n_none = n_rec = 0
        regs, dropped, opened = [], [], []
        for o in range(N):
            d, km = self._slice(o)
            regs.append(OR.Registry(OR.verified(d, "registry.tab", km), OR.verified(d, "registry.heap", km)))
            dropped.append(OR.verified(d, "dropped.keys", km))
            opened.append(OR.verified(d, "opened.keys", km))
        for o in range(N):
            reg, dr = regs[o], dropped[o]
            j, nd = 0, len(dr) // 16
            for i in range(reg.n):
                dg = reg.digest(i)
                code, s = reg.entry(i)
                hs.update(dg)
                hg.update(dg)
                hg.update(_status_repr(code, s))
                while j < nd and dr[16 * j:16 * j + 16] < dg:
                    hv.update(dr[16 * j:16 * j + 16])
                    hv.update(b"0")
                    j += 1
                hv.update(dg)
                if code == OR.Z:
                    hv.update(b"0")
                elif code in (OR.I, OR.V):
                    hv.update(s.encode())
                else:
                    hv.update(b"None")
                    n_none += 1
            while j < nd:
                hv.update(dr[16 * j:16 * j + 16])
                hv.update(b"0")
                j += 1
        for o in range(N):
            hs.update(opened[o])
        for o in range(N):
            entries = [e for e in self.segments if e["owner"] == o]
            runs = []
            for e in entries:
                d_, name = os.path.split(os.path.join(str(self.dir), e["path"]))
                runs.append(OR.iter_records(OR.open_mapped(d_, name, e["sha"], e["bytes"], f"segment {e['path']}")))
            op = opened[o]
            n_o = 0
            last = None
            for key, pairs, rhs in heapq.merge(*runs, key=lambda r_: r_[0]):
                if key == last:
                    raise SystemExit(f"certify owner {o}: duplicate key across segments")
                last = key
                if op[16 * n_o:16 * n_o + 16] != key:
                    raise SystemExit(f"certify owner {o}: the segments' keys != opened.keys at record {n_o}")
                hc.update(key)
                for dg, a in sorted(pairs):
                    hc.update(dg)
                    hc.update(str(a).encode())
                hc.update(rhs.encode())
                n_o += 1
            if n_o != len(op) // 16:
                raise SystemExit(f"certify owner {o}: {n_o} records, {len(op) // 16} opened keys")
            n_rec += n_o
        shas = {"system": hs.hexdigest()[:16], "content": hc.hexdigest()[:16],
                "status": hg.hexdigest()[:16], "values": hv.hexdigest()[:16]}
        self.walls["certify_pass"] = round(time.time() - t0, 1)
        # the emit table (today's format), the owners' rows in owner order
        emit_sha = None
        reasons = []
        census = None
        # review round 4, finding 1: the emit table and the census artifact are STAGED under
        # temporary names and published only after the terminal record's comparison below --
        # a refused resume (another kind, or a same-kind mismatch) leaves the existing record's
        # bound artifact untouched, and an agreeing one keeps it
        stage_tag = f".stage-{os.uname().nodename}-{os.getpid()}"
        emit_stage = (self.emit + stage_tag) if self.emit else None
        out_final = str(self.dir / "census.json")
        out_json = out_final + stage_tag
        if self.emit:
            # review round 5, finding 1: the emit table is an OUTPUT; a path inside the run
            # directory could alias a record the run binds (CERTIFIED.json, census.json, a
            # CLOSED.json ...) and be replaced by TSV at publication -- refused before staging
            ep = os.path.realpath(self.emit)
            if ep == str(self.dir) or ep.startswith(str(self.dir) + os.sep):
                raise sh.ShardRefusal(f"certify: --emit={self.emit} lies inside the run directory {self.dir}; the emit "
                                      f"table is an output and could alias a bound record. Refuse.")
            # abandoned stage files of a KILLED certify (another pid) are named, never removed
            # (the project notes: nothing deletes outside a committed record; a human runs the rm)
            for d_, base in ((os.path.dirname(ep) or ".", os.path.basename(ep)), (str(self.dir), "census.json")):
                try:
                    stray = sorted(n for n in os.listdir(d_) if n.startswith(base + ".stage-") and not n.endswith(stage_tag)
                                   and stage_tag not in n)
                except OSError:
                    stray = []
                if stray:
                    log(f"  certify: abandoned stage file(s) of a killed certify in {d_}: {stray} -- not removed by the code; "
                        f"rm them by hand once no run holds this directory")
        if self.emit:
            h = hashlib.sha256()
            with pp.durable_write(emit_stage) as fh:
                for o in range(N):
                    raw = OR.verified(x_dirs[o], "emit.tsv", xm[o])
                    fh.write(bytes(raw).decode())
                    h.update(raw)
            emit_sha = h.hexdigest()[:16]
            log(f"  emitted {xc['emit_rows']} (digest, status, value) rows -> {self.emit} (staged until the terminal record)")
            if self.emit_expected:
                exp_sha = hashlib.sha256(OR.read_bytes(self.emit_expected)).hexdigest()[:16]
                if exp_sha != emit_sha:
                    reasons.append(f"the emit table ({emit_sha}) differs from the expected one ({exp_sha})")
            if self.census:
                # W-8: the REQUIRED coverage census, bound into the certificate (T2 gate round, review HIGH 3)
                import subprocess
                t_c = time.time()
                cmd = [sys.executable, str(SCRIPTS / "nonzero_digest_census.py"), f"--loop={self.L}", f"--emit={emit_stage}",
                       "--positive-control", f"--out={out_json}"]
                self._mem_mark("pre_census")
                r = subprocess.run(cmd, cwd=str(SCRIPTS.parent), capture_output=True, text=True)
                self._mem_mark("census")
                verdict = [l for l in r.stdout.splitlines() if l.startswith("COVERAGE")]
                if os.path.exists(out_json):
                    # the artifact records the emit path it read -- the STAGED name; rewritten to the
                    # final one before the artifact is hashed and bound (review round 5, finding 3)
                    try:
                        art = json.loads(OR.read_bytes(out_json))
                    except ValueError:
                        art = None
                    if isinstance(art, dict) and art.get("emit") == emit_stage:
                        art["emit"] = self.emit
                        pp._write_json_durably(Path(out_json), json.dumps(art, indent=1))
                ok_c = r.returncode == 0 and bool(verdict) and verdict[-1].startswith("COVERAGE OK")
                # the verdict line ends with "-> <out path>": recorded with the FINAL name the
                # artifact is published under, so a run and its resume describe the same census
                census = {"ok": ok_c, "rc": r.returncode,
                          "verdict": verdict[-1].replace(out_json, out_final)[:300] if verdict else None,
                          "out": out_final, "out_sha": _sha_file(out_json) if os.path.exists(out_json) else None,
                          "wall_s": round(time.time() - t_c, 1)}
                log(f"  census: {census['verdict'] or r.stderr[-300:]} ({census['wall_s']} s)")
                if not ok_c:
                    reasons.append("the W-8 census did not pass")
                elif census["out_sha"] is None:
                    reasons.append("the W-8 census wrote no artifact to bind")
            elif self.accept_uncensused:
                log("  COVERAGE: not measured -- --accept-uncensused (no loop-L dataset is read; the run is "
                    "CORE_CERTIFIED and its completeness rests on Phase P, the in-run audit and the triangle-closure stage)")
            else:
                log(f"  COVERAGE (W-8, required, NOT run here: --no-census): python scripts/nonzero_digest_census.py "
                    f"--loop={self.L} --emit={self.emit} --positive-control")
        elif self.census:
            reasons.append("no emit table (--emit) so no census; the certificate needs both")
        staged = [p_ for p_ in (emit_stage, out_json) if p_ and os.path.exists(p_)]

        def _discard_staged():
            for p_ in staged:
                try:
                    os.unlink(p_)
                except OSError:
                    pass

        def _publish_staged(keep_census):
            """After the terminal comparison: the emit to the caller's path (rename over an
            older table, as before); the census artifact into the run directory unless an
            existing record already binds its own (then the staged one is discarded)."""
            if emit_stage and os.path.exists(emit_stage):
                os.replace(emit_stage, self.emit)
                dfd_ = os.open(os.path.dirname(os.path.abspath(self.emit)) or ".", os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(dfd_)
                finally:
                    os.close(dfd_)
            if os.path.exists(out_json):
                if keep_census:
                    os.unlink(out_json)
                else:
                    os.replace(out_json, out_final)
                    os.fsync(self.ex.dfd)
        truth = None
        if self.truth:
            t = [m["projection"]["owner"]["truth"] for m in xm]
            ids = {sh.json_dumps_canonical(x["identity"]) for x in t}
            if len(ids) != 1:
                reasons.append(f"the X tasks used {len(ids)} truth identities")
            truth = {k: sum(x[k] for x in t) for k in ("wrong", "wrong_dropped", "unmapped", "missing_nz", "missing_bad")}
            truth["identity"] = t[0]["identity"]
            for k in ("wrong", "wrong_dropped", "unmapped", "missing_bad"):
                if truth[k]:
                    reasons.append(f"truth: {k} = {truth[k]}")
        if xc["residual_nonzero"]:
            reasons.append(f"X: {xc['residual_nonzero']} records with a nonzero residual")
        if xc["records"] != n_rec:
            reasons.append(f"X counted {xc['records']} records, the pass {n_rec}")
        if n_none:
            reasons.append(f"{n_none} unvalued unknowns at certification")
        if self.expect:
            bad = [k for k in shas if shas[k] != self.expect[k]]
            if bad:
                reasons.append(f"shas differ from the expected ones on {bad}")
        self.ex.end_round()
        print(f"SHAS: system {shas['system']} content {shas['content']} status {shas['status']} values {shas['values']}", flush=True)
        ok = not reasons
        if self.truth:
            print("P(L) " + ("EXACT — owner-resident certification passed" if ok else "FAILED: " + "; ".join(reasons)), flush=True)
        else:
            print("P(L) " + ("SELF-CONSISTENT — owner-resident no-truth certification" if ok else "FAILED (no-truth): " + "; ".join(reasons)), flush=True)
        core_only = not (self.emit and self.census)
        kind = ("CORE_CERTIFIED" if core_only else "CERTIFIED") if ok else "FAILED"
        # RC-2 (A): the certificate is the LAST binder -- the unbound tombstones, plus the
        # ones a previous certificate of this directory bound (a resume re-certifies the
        # same directory and must describe the same bindings)
        cert_reclaimed = [RC.binding_entry(c["name"], self.chain.tombstones[c["name"]]["sha"], self.chain.tombstones[c["name"]]["rec"])
                          for c in self.chain.closed if c["name"] in self.chain.tombstones
                          and self.chain.tombstones[c["name"]]["bound_by"] in (None,) + RC.TERMINAL_RECORDS]
        bound = {"kind": kind, "loop": self.L, "N": N, "engine": self.engine,
                 "reclaimed": cert_reclaimed, "adopted": list(self.adopted),
                 "emit": self.emit, "emit_expected": self.emit_expected, "census": census,
                 "input": self.input, "final_slices": self.prev_binds(),
                 "closed_chain": [{"barrier": c["barrier"], "sha": c["sha"]} for c in self.closed],
                 "segments_identity": seg_id, "X": [bind_acc(d, accX[o]) for o, d in enumerate(x_dirs)],
                 "shas": shas, "expected_shas": self.expect, "truth": truth, "emit_sha": emit_sha,
                 "counters": {"records": n_rec, **xc}, "reasons": reasons, "walls": self.walls,
                 "wall_s": round(time.time() - self.t0, 1),
                 # l13_memory NC: said only when the opt-in was given (a default record is unchanged)
                 **({"uncensused": True} if self.accept_uncensused else {})}
        # write-or-compare: a resumed run that reaches the same certificate keeps it (the
        # wall fields are outside the compared record)
        name = kind + ".json"
        # the FULL record is the durable certificate (gate round 2, review HIGH: the census
        # artifact's sha must stay bound); on a resume an existing certificate is compared on a
        # NORMALIZED representation that drops what legitimately differs between a run and its
        # resume -- walls, the emit / expected paths (their shas stay), the census artifact's path,
        # sha and wall (a resume re-runs the census and rewrites its artifact)
        bound["emit_expected_sha"] = (hashlib.sha256(OR.read_bytes(self.emit_expected)).hexdigest()[:16]
                                      if self.emit_expected else None)
        cert_bytes = sh.json_dumps_canonical(bound).encode()

        def _norm(rec):
            if not isinstance(rec, dict) or (rec.get("census") is not None and not isinstance(rec.get("census"), dict)):
                raise sh.ShardRefusal(f"certify: {name} is malformed (not a record, or its census is not a record); refuse.")
            r_ = {k: v for k, v in rec.items() if k not in ("walls", "wall_s", "emit", "emit_expected", "adopted")}
            if r_.get("census"):
                r_["census"] = {k: v for k, v in r_["census"].items() if k in ("ok", "rc", "verdict")}
            return sh.json_dumps_canonical(r_)
        # review round 3, finding 1: the terminal record a resume finds is compared WHATEVER
        # kind this run computed -- a FAILED.json met by a run that now certifies (or a
        # CORE certificate by a full one) is a different certification, refused before the
        # owed mutations and before a second terminal record could exist
        try:
            existing = self.chain.certificate_name
            if existing is not None and existing != name:
                raise sh.ShardRefusal(f"certify: {existing} exists and this run computed {name}: a different certification "
                                      f"(the terminal record is write-or-compare and there is one per run); refuse.")
            try:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=self.ex.dfd)
            except FileNotFoundError:
                fd = None
            self._terminal_commit(fd, name, bound, cert_bytes, _norm, cert_reclaimed, _publish_staged)
        except BaseException:
            _discard_staged()
            raise
        return ok, bound

    def _terminal_commit(self, fd, name, bound, cert_bytes, _norm, cert_reclaimed, _publish_staged):
        """The terminal commit point: a fresh record (owed mutations, staged artifacts,
        the record), or an existing record that must agree (then its artifact is kept,
        the emit published, the owed completions run)."""
        if fd is None:
            # a fresh terminal record: every check above has passed, so the owed mutations
            # run now, and the record written next binds what they wrote
            self._commit_owed("the terminal record")
            cert_reclaimed = [RC.binding_entry(c["name"], self.chain.tombstones[c["name"]]["sha"], self.chain.tombstones[c["name"]]["rec"])
                              for c in self.chain.closed if c["name"] in self.chain.tombstones
                              and self.chain.tombstones[c["name"]]["bound_by"] is None]
            bound["reclaimed"] = cert_reclaimed
            cert_bytes = sh.json_dumps_canonical(bound).encode()
            _publish_staged(keep_census=False)
            sh.publish_bytes(self.ex.dfd, name, cert_bytes)
            for e in cert_reclaimed:
                self.chain.tombstones[e["barrier"]]["bound_by"] = name
            self.chain.pending = []
        else:
            try:
                sh.fstat_regular(fd, f"certify: {name}")
                old = json.loads(sh.read_all(fd))
            finally:
                os.close(fd)
            if _norm(old) != _norm(bound):
                raise sh.ShardRefusal(f"certify: {name} exists and describes a different certification; refuse.")
            log(f"  certify: {name} exists and agrees (resume); kept, with its own census artifact")
            # the record agrees: its artifact stays bound, the emit goes where the caller asked,
            # and the owed completions of the tombstones it bound run now
            _publish_staged(keep_census=True)
            self._commit_owed(f"the existing {name}")
        os.fsync(self.ex.dfd)

    # ------------------------------------------------------------ the run
    def run(self):
        try:
            rec0 = self.round0()
            s = 0
            while True:
                s += 1
                rec = self.sweep(s)
                fresh = rec["counters"]["records"]
                new_nz, new_unknown = rec["counters"].get("new_nz", 0), rec["counters"].get("new_unknown", 0)
                if self.exhaust:
                    if fresh == 0:
                        break
                elif s >= self.sweeps and new_nz == 0 and new_unknown == 0:
                    break
            log(f"  Phase D: {s} sweeps; undetermined {self.k_counter('n_unknown')}, nonzero {self.k_counter('n_nonzero')}, "
                f"registered {self.k_counter('n_registered')}, dropped {self.k_counter('n_dropped')}, opened {self.k_counter('n_opened')}")
            if self.diag_on:
                self.diag_unswept("end_of_D")
            det = self.determination()
            if self.diag_on:
                self.diag_unswept("end_of_S")
            if self.post_s_sweep:
                # l13_memory LI: Phase P's entry -- a late injection closes the free unknowns
                # Phase S left, so that Phase P sweeps the graphs it values
                self.late_injection()
                # C-2 (C2_DESIGN.md section 4.2): Phase P = a `p<r>` sweep over the frontier,
                # then the determination block, to fixpoint; it ends on a zero-work close
                # (or on no driver at all)
                r = 0
                while True:
                    r += 1
                    self._phase_p = r            # ST: the position of this round's barriers
                    n_before = self.k_counter("n_nonzero")
                    rec = self.post_s_round(r)
                    if rec is None:
                        log(f"  post-S round {r}: no frontier driver -- Phase P done")
                        break
                    if rec.get("zero_work"):
                        break
                    det_p = self.determination()
                    self.post_s_log.append({"round": r, "barrier": rec["barrier"], "drivers": rec.get("drivers"),
                                            "triples": rec.get("triples"), "fibres_opened": rec["counters"]["records"],
                                            "nonzero_before": n_before, "nonzero_after": self.k_counter("n_nonzero"),
                                            "det_rounds": len(det_p)})
                    log(f"  post-S round {r}: {rec.get('triples')} triples, {rec['counters']['records']} fibres opened, "
                        f"nonzero {n_before} -> {self.k_counter('n_nonzero')}, {len(det_p)} det round(s)")
                log(f"  Phase P: {len(self.post_s_log)} productive round(s)")
                if self.diag_on:
                    self.diag_unswept("after_post_s")
                n_left = self.k_counter("n_unknown")
                if n_left:
                    raise SystemExit(f"{n_left} undetermined digests remain after Phase P; the certify would refuse "
                                     f"(l13_memory LI: stop at S, value them with scripts/triangle_closure.py "
                                     f"--run=<run> --free-from=<run>, resume with --late-inject)")
                if self.presat_audit:
                    self.audit = self.presat_audit_round()
            ok, bound = self.certify()
            self._mem_mark("end")
            art = {"loop": self.L, "mode": "owner_resident", "N": self.N, "sweeps": s, "det_rounds": det,
                   "inject": ({**{k: v for k, v in self.inject.items() if k not in ("file", "map")},
                               "requested_file": self.inject["file"],      # what this invocation was given
                               "consumed_file": self.inject_consumed,       # what the (run or adopted) task bound
                               "stats": self.inject_stats} if self.inject else None),
                   **({"late_inject": {"consumed_file": self.late_consumed, "stats": self.late_stats}}
                      if self.late_stats is not None else {}),             # l13_memory LI, when one happened
                   "memory": self.memory, "reclaim": self.reclaim, "adopted": self.adopted,
                   "post_s_sweep": self.post_s_sweep, "sweep_sample": self.sweep_sample,
                   **({"presat": True} if self.presat else {}),     # round-12 S8: absent when off
                   **({"presat_audit": self.audit} if self.presat_audit else {}),   # B-9 WP-3
                   "post_s": self.post_s_log, "diag_unswept": self.diag,
                   "tombstones": {b: {"sha": t["sha"], "bound_by": t["bound_by"], "n_targets": t["rec"]["n_targets"],
                                      "bytes": t["rec"]["bytes"]} for b, t in self.chain.tombstones.items()},
                   "closed": [{k: v for k, v in c.items() if k not in ("attempts", "segments")} for c in self.closed],
                   "certified": bound, "wall_s": round(time.time() - self.t0, 1), "provenance": self.provenance,
                   "coordinator_memory": self.mw.close()}
            pp._write_json_durably(OUT / f"owner_L{self.L}{('_' + self.out_tag) if self.out_tag else ''}.json",
                                   json.dumps(art, indent=1, default=str))
            log(f"L={self.L} P(L) owner-resident: {'EXACT' if ok else 'FAILED'} ({time.time() - self.t0:.0f}s)")
            return ok
        except _Stopped as st:
            self._write_stopped(st)
            return "stopped"
        finally:
            self.ex.close()


def _is_sweep_tag(tag):
    """A barrier whose drivers join `dispatched`: a Phase-D sweep `s<i>` or, since
    C-2, a Phase-P sweep `p<r>` (the determination rounds' drivers never do)."""
    return bool(re.fullmatch(r"[sp]\d+", tag or ""))


def _status_repr(code, s):
    if code == OR.I:
        return repr(("inherit", s)).encode()
    if code == OR.Z:
        return repr(("zero",)).encode()
    return repr(("unknown",)).encode()


_KNOWN_OPTS = frozenset((
    "shards", "shard-dir", "shard-launcher", "shard-nodes", "shard-cpus",
    "shard-threads-per-core", "shard-procs", "shard-kill", "procs", "sweeps",
    "exhaust", "budget", "no-truth", "emit", "emit-expected", "no-census",
    "expect-shas", "resume", "out-tag", "checkpoint", "reclaim", "reclaim-kill",
    "post-s-sweep",            # C-2: Phase P (pipeline_completion/C2_DESIGN.md)
    "sweep-sample",            # C-2: the forced fixtures' 1-in-K sweep-1 sample
    "diag-unswept",            # C-2: the unswept-graph falsifier (output-only)
    "inject-values",           # C-1
    "presat",                  # barren_fibres B-9: H-0, the delta no-undec form (B9_DESIGN.md)
    "step-kill",               # B-9 round 13 (test-only): the coordinator killed after a step's acceptance
    "stop-after",              # B-9 WP-3, l13_memory ST: stop before the first barrier past <point>
    "stop-file",               # l13_memory ST: stop before the next barrier once PATH exists
    "late-inject",             # l13_memory LI: a resume's injection at Phase P's entry (the free unknowns)
    "presat-audit",            # B-9 WP-3: the closure audit (in the run identity)
    "r0-stripes",              # l13_memory M-7: round 0 and the audit as m key-striped passes
    "input",                   # l13_memory NZ: full | nonzero, the loop-(L-1) input's kind
    "input-audit",             # l13_memory NZ: every lookup checked against the full file
    "accept-uncensused",       # l13_memory NC: --presat without the census (CORE_CERTIFIED, "uncensused")
    "mem-guard",               # l13_memory MG: every task watched by the memory guard (not in the identity)
    "mem-guard-trip",          # l13_memory MG (test-only): <tag>.<STEP>:<shard>[@<seconds>], a forced trip
))


def main(argv):
    if not argv or not argv[0].isdigit():
        raise SystemExit(__doc__)
    L = int(argv[0])
    opt = {}
    for a in argv[1:]:
        if not a.startswith("--"):
            raise SystemExit(f"unknown argument {a!r}")
        k, _, v = a[2:].partition("=")
        # W-1b's lesson, applied here (review round 1 on `l12_rehearsal`, finding 9):
        # an unrecognised --key used to be accepted into `opt` and SILENTLY IGNORED, so
        # `--no-rulec --zero-registry` -- the flags that would reproduce the pre-W-7
        # campaign configuration -- ran today's defaults without saying so, and a
        # runbook line could mean something it did not do. `P(L)` rejects unknown
        # arguments for exactly this reason; so does this.
        if k not in _KNOWN_OPTS:
            raise SystemExit(f"unknown argument {a!r}; owner_pipeline accepts: "
                             + ", ".join("--" + o for o in sorted(_KNOWN_OPTS)))
        opt[k] = v if _ else "1"
    N = int(opt.get("shards", 0))
    if N < 1 or not opt.get("shard-dir"):
        raise SystemExit("owner_pipeline needs --shards=N >= 1 and --shard-dir=PATH")
    sweep_sample = 0
    if "sweep-sample" in opt:
        try:
            sweep_sample = int(opt["sweep-sample"])
        except ValueError:
            sweep_sample = -1
        if sweep_sample < 1:
            raise SystemExit(f"--sweep-sample=K needs an integer K >= 1, not {opt['sweep-sample']!r}; refuse.")
    if "budget" in opt:
        # round-12 S2: a negative budget would slice fresh orbits away (`fresh[:-1]`) and break
        # the determination's exhaustion (the closure lemma's C2); 0 = every fresh key
        try:
            _b = int(opt["budget"])
        except ValueError:
            _b = -1
        if _b < 0:
            raise SystemExit(f"--budget=B needs an integer B >= 0 (0 = every fresh key), not {opt['budget']!r}; refuse.")
    for flag in ("post-s-sweep", "diag-unswept", "presat"):
        if flag in opt and opt[flag] != "1":
            raise SystemExit(f"--{flag} takes no value, not {opt[flag]!r}; refuse.")
    if "inject-values" in opt and (opt["inject-values"] == "1" or not os.path.isfile(opt["inject-values"])):
        raise SystemExit(f"--inject-values=PATH needs an existing file, not {opt['inject-values']!r}; refuse.")
    if "late-inject" in opt and (opt["late-inject"] == "1" or not os.path.isfile(opt["late-inject"])):
        raise SystemExit(f"--late-inject=PATH needs an existing file, not {opt['late-inject']!r}; refuse.")
    r0_stripes = 1
    if "r0-stripes" in opt:
        try:
            r0_stripes = int(opt["r0-stripes"])
        except ValueError:
            raise SystemExit(f"--r0-stripes=m needs an integer m in 1..64, not {opt['r0-stripes']!r}; refuse.")
        if r0_stripes > 1 and "presat" not in opt:
            raise SystemExit("--r0-stripes stripes the --presat round 0 and needs --presat; refuse.")
        if r0_stripes > 1 and "resume" in opt:
            raise SystemExit("--r0-stripes > 1 cannot --resume (measurement-grade, l13_memory M-7); refuse.")
        if r0_stripes > 1 and ("stop-after" in opt or "stop-file" in opt):
            raise SystemExit("--stop-after or --stop-file with --r0-stripes > 1: a striped run cannot --resume, "
                             "so the stop point is a dead end (l13_memory R2-fix F7); refuse.")
    # l13_memory NC: the uncensused opt-in, refused here before anything starts
    if "accept-uncensused" in opt:
        _w = _uncensused_refusal("presat" in opt, "no-census" not in opt, "presat-audit" in opt)
        if _w:
            raise SystemExit(_w)
    # l13_memory MG: the memory guard and its test hook, refused here before anything starts
    if "mem-guard" in opt and opt["mem-guard"] != "1":
        raise SystemExit(f"--mem-guard takes no value, not {opt['mem-guard']!r}; refuse.")
    mem_guard_trip = None
    if "mem-guard-trip" in opt:
        if "mem-guard" not in opt:
            raise SystemExit("--mem-guard-trip (test-only) forces a trip of the memory guard and "
                             "needs --mem-guard; refuse.")
        m = re.fullmatch(r"([a-z]+\d*\.[A-Za-z][A-Za-z0-9]*):(\d+)(?:@(\d+(?:\.\d+)?))?",
                         opt["mem-guard-trip"])
        if not m or int(m.group(2)) >= N:
            raise SystemExit(f"--mem-guard-trip=<tag>.<STEP>:<shard>[@<seconds>] with shard < N = {N} "
                             f"and seconds >= 0, not {opt['mem-guard-trip']!r}; refuse.")
        mem_guard_trip = (m.group(1), int(m.group(2)), float(m.group(3) or 0))
    # l13_memory NZ: the loop-(L-1) input's kind, refused here before anything starts
    input_kind = opt.get("input", "full")
    if input_kind not in ("full", "nonzero"):
        raise SystemExit(f"--input={input_kind!r}: full or nonzero (l13_memory NZ); refuse.")
    if "input-audit" in opt and input_kind != "nonzero":
        raise SystemExit("--input-audit checks the nonzero input against the full one and needs "
                         "--input=nonzero; refuse.")
    # l13_memory R2-fix F1: an int, never the command line's string (the wave guard's `== 1`)
    try:
        tpc = sh.normalize_tpc(opt.get("shard-threads-per-core"))
    except sh.ShardRefusal as e:
        raise SystemExit(str(e))
    launcher = opt.get("shard-launcher", "local")
    if launcher not in ("local", "srun"):
        raise SystemExit("--shard-launcher must be local or srun")
    kill = None
    if "shard-kill" in opt:
        st, sd = opt["shard-kill"].split(",")
        kill = (st, int(sd))
    expect = None
    if "expect-shas" in opt:
        expect = dict(zip(("system", "content", "status", "values"), opt["expect-shas"].split(",")))
    reclaim_kill = None
    if "reclaim-kill" in opt:
        b_, _, pt = opt["reclaim-kill"].rpartition(".")
        if pt not in RC.KILL_POINTS or not RC._ROUND_RE.match(b_):
            raise SystemExit(f"--reclaim-kill=<round dir>.<{'|'.join(RC.KILL_POINTS)}>, not {opt['reclaim-kill']!r}")
        if "reclaim" not in opt and pt != "after-state":
            raise SystemExit("--reclaim-kill at a transaction point needs --reclaim")
        reclaim_kill = opt["reclaim-kill"]
    step_kill = opt.get("step-kill")
    if step_kill is not None and not re.fullmatch(r"[a-z]+\d*\.[A-Za-z][A-Za-z0-9]*", step_kill):
        raise SystemExit(f"--step-kill=<tag>.<STEP> (e.g. r0.AV, s1.BV), not {step_kill!r}")
    run = OwnerRun(L, N, opt["shard-dir"], launcher=launcher, nodes=int(opt.get("shard-nodes", 1)),
                   cpus=opt.get("shard-cpus"), shard_procs=int(opt["shard-procs"]) if "shard-procs" in opt else None,
                   procs=int(opt.get("procs", 8)), sweeps=int(opt.get("sweeps", 1)), exhaust="exhaust" in opt,
                   budget=int(opt.get("budget", 1)), truth="no-truth" not in opt, emit=opt.get("emit"),
                   resume="resume" in opt, expect=expect, out_tag=opt.get("out-tag", ""), kill=kill,
                   memprof=os.environ.get("BOOTSTRAP_RULES_MEMPROF") == "1", argv=argv,
                   tpc=tpc, emit_expected=opt.get("emit-expected"),
                   census="no-census" not in opt, reclaim="reclaim" in opt, reclaim_kill=reclaim_kill,
                   inject_values=opt.get("inject-values"), post_s_sweep="post-s-sweep" in opt,
                   sweep_sample=sweep_sample, diag_unswept="diag-unswept" in opt,
                   presat="presat" in opt, step_kill=step_kill, stop_after=opt.get("stop-after"),
                   presat_audit="presat-audit" in opt, r0_stripes=r0_stripes,
                   input_kind=input_kind, input_audit="input-audit" in opt,
                   accept_uncensused="accept-uncensused" in opt,
                   mem_guard="mem-guard" in opt, mem_guard_trip=mem_guard_trip,
                   stop_file=opt.get("stop-file"), late_inject=opt.get("late-inject"))
    if "checkpoint" in opt:
        # v18 stub: the recovery point is the shard directory's CLOSED chain. Written only
        # AFTER the constructor accepted the run -- run.json compared and, on a resume, the
        # chain preflight passed (both happen in OwnerRun.__init__) -- so a refused resume
        # no longer overwrites the locator (B-9 plan WP-1, Astra, 2026-09-29)
        with open(opt["checkpoint"], "w") as fh:
            fh.write(json.dumps({"version": 18, "mode": "owner_resident", "shard_dir": opt["shard-dir"], "loop": L}) + "\n")
    r = run.run()
    if r == "stopped":
        return 0
    return 0 if r else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
