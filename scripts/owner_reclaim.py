#!/usr/bin/env python
"""owner_reclaim.py -- the RECLAIM TRANSACTION of the owner-resident pipeline
(`scripts/owner_pipeline.py --reclaim`): T2_DESIGN section 7.2 as amended by
`scientific_log/reclaim_transaction/PLAN.md` section 3 (RC-2, RC-3;
2026-09-20).

Nothing here deletes outside a committed record. After barrier b's
CLOSED.json is written, the coordinator computes the TARGETS the rules
allow, writes `<b>/RECLAIMED.json` (the tombstone: every path it will
delete with the bytes and sha its manifest declares and the CLOSED.json
that bound it) as temp -> fsync -> link-noreplace -> fsync, THEN deletes,
and the NEXT CLOSED.json (or CERTIFIED.json) binds the tombstone's sha in
its `reclaimed` list. The tombstone is the recovery authority: a resume
that finds one validates its identity (its barrier is closed, its
`closed_sha` is that barrier's, its sha is what the binding says when it
is bound), checks every target against the ALLOWLIST below, and completes
the deletions idempotently; an attempt named by CLOSED.json whose bytes
are absent is accepted iff a validated tombstone names it (same dir, same
manifest sha), else refused, naming the path.

The rules (what a close may reclaim; "kept" = never through this code):
  attempts   the closed barrier's `pull` / `A` / `B` / `R` / `C<g>` / `tail`
             attempts' ROLE FILES -- the manifest and the markers stay
             (PLAN 3 (B)), so `_attempts_record` and the merge.json
             comparison keep working;
  state      NOTHING, since barrier_floor F-4 (2026-09-23): the state snapshot
             is `state/manifest.json`, a manifest of BINDINGS to the K slices,
             and a manifest is never a target. PLAN 3 (E) -- the two key files
             the coordinator used to materialise -- has no subject any more;
  slice      the `K` attempts' files of the barrier TWO closes back
             (rule 1's margin; `K(b)` is read by `b+1` only) -- which is what
             now RETAINS the state of the round after it, because the state
             IS those slices;
  kept       the state manifest, `elim`, `inject` (C-1) and `X` attempts, the `A` step's `drivers_shard*.bin`
             (K-4: the coordinator rebuilds `dispatched` from them on a
             resume), every `manifest.json`, every marker / task / log /
             merge.json, `CLOSED.json`, `RECLAIMED.json`, `run.json`,
             `CERTIFIED.json`, the genesis, everything under
             `<run>/segments/`, and anything not under the run directory.

The ALLOWLIST is structural, not a string prefix: a target is a tuple
(barrier, step, attempt, file) whose barrier is a closed barrier of the
chain, whose step is one of the reclaimable steps (`K` only for a slice
target two closes back; `state` no longer names any file at all), whose
attempt name parses as `shard<i>.a<j>`, whose file is one of the EXACT
role names the executor expects for that step (`sharded.roles_for`) and
never `manifest.json`, and whose `bound_by` is the chain's own
(barrier, CLOSED sha). No component may contain a path separator. The
deleter never builds a pathname: it opens the run directory, the round,
the step and the attempt as directories (O_DIRECTORY | O_NOFOLLOW), opens
the file O_NOFOLLOW and requires a regular file, then unlinks by name
relative to the attempt's descriptor. A symlink anywhere on the way is a
refusal before any deletion; the whole target list is validated before
the first unlink.

Kill points for the RC-4 tests (`--reclaim-kill=<barrier>.<point>`):
`before-rename` (the temp file written and fsynced), `after-rename` (the
tombstone published, nothing deleted), `mid-delete` (half the targets
gone), `before-bind` (every target gone, the next CLOSED.json not yet
written), and `after-state` (the round's state published, nothing else of
it yet -- a crash inside a barrier, for the deferred-deletion legs). Each
is `SIGKILL` on the coordinator itself.
"""
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import sharded as sh                                                      # noqa: E402
import owner_resident as OR                                               # noqa: E402

RECLAIM_VERSION = 1
# The CLOSED.json record's version, defined HERE -- in the module that validates the
# record -- and written from here by `owner_pipeline`. It used to be defined in the
# writer and hard-coded in this reader, which is the class of bug that once made the
# binary refuse a checkpoint it had itself written (the project notes, `_CKPT_VERSION`): the
# F-4 bump to 3 was caught by the first kill/resume leg, not by a test.
#   2: reclaim_transaction RC-1 -- the producer attempts bound in `attempts`, the state
#      snapshot in `state`, the survey's drivers in `drivers_files`, the barrier's
#      allocated bytes in `bytes`.
#   3: barrier_floor F-4 (N-2) -- the state snapshot is the N K slices themselves, so
#      `state` binds a directory holding ONE manifest of bindings and its `bytes` is 0
#      (the keys are counted in the `K` group that published them).
#   4: l13_memory M-5 -- every spec the barrier's files carry (drivers runs, K
#      slices, inserts, triples) is in the compact codec (`spec_codec`), so a run
#      written before it is never adopted by a coordinator after it.
#   5: l13_memory M-4 -- the AV steps' vrows are 40-byte rows (entry index + digest
#      prefix in place of the digest and the byte offset).
#   6: l13_memory M-6a -- every record (the equations) is n u8 / counts u16.
#   7: l13_memory M-6a.1 -- the record's n is u16 (a raw fibre record reached 264 members at L = 12).
CLOSED_VERSION = 7
TOMBSTONE = "RECLAIMED.json"
TERMINAL_RECORDS = ("CERTIFIED.json", "CORE_CERTIFIED.json", "FAILED.json")
_DRIVERS_RE = re.compile(r"^drivers_shard\d+\.bin$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
# barrier_floor F-4 (N-2): EMPTY. The state snapshot is `manifest.json` and nothing
# else -- the keys it binds are the K slices', counted and retained under the `slice`
# rule -- and a manifest is never a target. So the transaction's state group is gone:
# `plan_close` proposes no state file, `check_state` has none to look for, and a
# tombstone that names one was written by a build older than F-4.
STATE_FILES = ()
KILL_POINTS = ("before-rename", "after-rename", "mid-delete", "before-bind", "after-state")
_ROUND_RE = re.compile(r"^round(\d{3})_([a-z0-9]+)$")
_ATTEMPT_STEP_RE = re.compile(r"^(pull|A|B|AV|BV|D0|R0K|B0V|R|C\d+|tail)$")   # AV/BV: barren_fibres B-9 (--presat)


class ReclaimRefusal(sh.ShardRefusal):
    pass


def _refuse(msg):
    raise ReclaimRefusal(f"reclaim: {msg}; refuse.")


# ------------------------------------------------------------------ descriptors

def _open_dir(name, dir_fd, what):
    if not name or "/" in name or name in (".", ".."):
        _refuse(f"{what}: {name!r} is not a plain directory name")
    return sh.open_dir(name, dir_fd=dir_fd, what=f"reclaim: {what}")


def _read_json(dir_fd, name, what):
    """A regular file, read through a descriptor opened O_NOFOLLOW; -> (obj, sha, bytes) or None if absent."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except FileNotFoundError:
        return None
    except OSError as e:
        _refuse(f"{what}: cannot open {name} ({e})")
    try:
        sh.fstat_regular(fd, f"reclaim: {what}: {name}")
        raw = sh.read_all(fd)
    finally:
        os.close(fd)
    try:
        obj = json.loads(raw)
    except ValueError as e:
        _refuse(f"{what}: {name} is not JSON ({e})")
    if not isinstance(obj, dict):
        _refuse(f"{what}: {name} is not a JSON object (a record)")
    return obj, sh.sha256_bytes(raw), len(raw)


def _file_present(dir_fd, name, what):
    """-> the size of a REGULAR file `name` under `dir_fd`, None when absent; a
    symlink or a non-regular entry is a refusal."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except FileNotFoundError:
        return None
    except OSError as e:
        _refuse(f"{what}: {name} cannot be opened ({e}); a symlink or an unreadable entry")
    try:
        st = sh.fstat_regular(fd, f"reclaim: {what}: {name}")
        return st.st_size
    finally:
        os.close(fd)


# ------------------------------------------------------------------ the chain

class Chain:
    """The CLOSED chain of a run directory and its tombstones, read through
    descriptors and validated (RC-3's recovery authority). `closed`: the
    records in index order, each with `sha` (of its CLOSED.json bytes) and
    `name`; `tombstones`: {barrier: {"rec", "sha", "bound_by"}}; `named`:
    {(barrier, step, attempt, file): tombstone barrier} over every validated
    tombstone; `pending`: the unbound tombstones' binding entries in chain
    order, which the next CLOSED.json / CERTIFIED.json binds."""

    def __init__(self, run_dfd, N):
        self.dfd = run_dfd
        self.N = int(N)
        self.closed = []
        self.by_name = {}
        self.tombstones = {}
        self.named = {}
        self.pending = []
        self.certified = None
        self.certificate_name = None         # the terminal record's name, set by scan() (None on a fresh run)
        self._manifests = {}                 # (barrier, step, attempt) -> declared files, for the target checks

    # -- reading
    def scan(self):
        names = sorted(n for n in os.listdir(f"/proc/self/fd/{self.dfd}") if _ROUND_RE.match(n))
        expected = 0
        gap = None
        for name in names:
            idx = int(_ROUND_RE.match(name).group(1))
            rfd = _open_dir(name, self.dfd, f"round {name}")
            try:
                got = _read_json(rfd, "CLOSED.json", name)
                tomb = _read_json(rfd, TOMBSTONE, name)
            finally:
                os.close(rfd)
            if got is None:
                if tomb is not None:
                    _refuse(f"{name}/{TOMBSTONE} exists but {name} has no CLOSED.json: a tombstone of an "
                            f"unclosed barrier (impossible by rule 1)")
                if gap is None:
                    gap = name
                continue
            if gap is not None:
                _refuse(f"{name} is closed but {gap} before it is not: the CLOSED chain is not a prefix")
            rec, sha, _n = got
            if rec.get("kind") != "CLOSED" or rec.get("barrier") != name:
                _refuse(f"{name}/CLOSED.json is not this barrier's CLOSED record")
            if rec.get("closed_version") != CLOSED_VERSION:
                _refuse(f"{name}/CLOSED.json has closed_version {rec.get('closed_version')!r}; this coordinator "
                        f"adopts version {CLOSED_VERSION} only. Version 2 is a run whose state snapshot was the two "
                        f"materialised key files (before barrier_floor F-4); there is no converter -- rerun, do not "
                        f"resume")
            if idx != expected or rec.get("index") != idx:
                _refuse(f"{name}: index {rec.get('index')} where {expected} is expected")
            prev = self.closed[-1]["sha"] if self.closed else None
            if rec.get("prev_closed_sha") != prev:
                _refuse(f"{name}/CLOSED.json's prev_closed_sha does not continue the chain")
            check_closed_shape(rec, name, self.N)
            rec = dict(rec, sha=sha, name=name)
            self.closed.append(rec)
            self.by_name[name] = rec
            expected += 1
            if tomb is not None:
                trec, tsha, _n = tomb
                self.tombstones[name] = {"rec": trec, "sha": tsha, "bound_by": None}
        # the TERMINAL record of a run -- certify() writes exactly one of these, each
        # write-or-compare, each carrying the tombstones it bound (review round 2, finding 1:
        # FAILED.json is one of them)
        self.certificate_name = None
        for cname in TERMINAL_RECORDS:
            cert = _read_json(self.dfd, cname, "run")
            if cert is not None:
                if self.certified is not None:
                    _refuse(f"both {self.certificate_name} and {cname} exist")
                self.certified, self.certificate_name = cert[0], cname
        # the bindings: every `reclaimed` entry of the chain (and of the certificate, of
        # either kind) names a tombstone that must exist and hash as bound; a tombstone is
        # bound at most once
        binders = [(c["name"], c.get("reclaimed") or []) for c in self.closed]
        if self.certified is not None:
            binders.append((self.certificate_name, self.certified.get("reclaimed") or []))
        for binder, lst in binders:
            if not isinstance(lst, list):
                _refuse(f"{binder}: `reclaimed` is not a list")
            for e in lst:
                if not isinstance(e, dict) or not isinstance(e.get("barrier"), str) or not isinstance(e.get("sha"), str):
                    _refuse(f"{binder}: a `reclaimed` entry is malformed ({e!r})")
                b = e.get("barrier")
                t = self.tombstones.get(b)
                if t is None:
                    _refuse(f"{binder} binds a tombstone of {b} that does not exist ({b}/{TOMBSTONE} missing)")
                if t["sha"] != e.get("sha"):
                    _refuse(f"{b}/{TOMBSTONE} hashes to {t['sha'][:16]}, {binder} bound {str(e.get('sha'))[:16]}")
                if t["bound_by"] is not None:
                    _refuse(f"{b}/{TOMBSTONE} is bound twice ({t['bound_by']} and {binder})")
                t["bound_by"] = binder
        # validate every tombstone against the chain and the allowlist, in chain order
        for c in self.closed:
            t = self.tombstones.get(c["name"])
            if t is None:
                continue
            self._validate_tombstone(c["name"], t["rec"])
            for tg in t["rec"]["targets"]:
                self.named[target_key(tg)] = c["name"]
            if t["bound_by"] is None:
                self.pending.append(binding_entry(c["name"], t["sha"], t["rec"]))
        return self

    def _validate_tombstone(self, b, trec):
        if trec.get("kind") != "RECLAIMED" or trec.get("reclaim_version") != RECLAIM_VERSION:
            _refuse(f"{b}/{TOMBSTONE} is not a version-{RECLAIM_VERSION} tombstone")
        if trec.get("barrier") != b:
            _refuse(f"{b}/{TOMBSTONE} names barrier {trec.get('barrier')!r}")
        if trec.get("closed_sha") != self.by_name[b]["sha"]:
            _refuse(f"{b}/{TOMBSTONE} was written under a CLOSED.json ({str(trec.get('closed_sha'))[:16]}) "
                    f"that is not the one on disk ({self.by_name[b]['sha'][:16]})")
        targets = trec.get("targets")
        if not isinstance(targets, list) or trec.get("n_targets") != len(targets):
            _refuse(f"{b}/{TOMBSTONE}: the target list does not match n_targets")
        if not isinstance(trec.get("bytes"), int):
            _refuse(f"{b}/{TOMBSTONE}: `bytes` is not an integer")
        # round 5 (LOW 4): and it must be the SUM of the targets it names. It was only
        # type-checked, so a tombstone could carry any aggregate and the next CLOSED record
        # or the certificate would copy that number into the run's durable byte accounting.
        if all(isinstance(t, dict) and isinstance(t.get("bytes"), int) for t in targets) \
                and trec["bytes"] != sum(t["bytes"] for t in targets):
            _refuse(f"{b}/{TOMBSTONE}: `bytes` is {trec['bytes']}, its {len(targets)} targets sum to "
                    f"{sum(t['bytes'] for t in targets)}")
        seen = set()
        for tg in targets:
            self.validate_target(b, tg)
            k = target_key(tg)
            if k in seen:
                _refuse(f"{b}/{TOMBSTONE} names {k} twice")
            seen.add(k)

    def index_of(self, name):
        for i, c in enumerate(self.closed):
            if c["name"] == name:
                return i
        return None

    def validate_target(self, b, tg):
        """The ALLOWLIST (module docstring): structural, before any deletion."""
        if not isinstance(tg, dict):
            _refuse(f"{b}/{TOMBSTONE}: a target is not a record")
        kind, barrier, step, attempt, file = (tg.get(k) for k in ("kind", "barrier", "step", "attempt", "file"))
        for comp in (barrier, step, file) + ((attempt,) if attempt is not None else ()):
            if not isinstance(comp, str) or not comp or "/" in comp or comp in (".", ".."):
                _refuse(f"{b}/{TOMBSTONE}: target component {comp!r} is not a plain name")
        if not _ROUND_RE.match(barrier) or barrier not in self.by_name:
            _refuse(f"{b}/{TOMBSTONE}: target barrier {barrier!r} is not a closed barrier of this run")
        ib, it = self.index_of(b), self.index_of(barrier)
        bound = tg.get("bound_by")
        if not isinstance(bound, dict):
            _refuse(f"{b}/{TOMBSTONE}: target {barrier}/{step}/{attempt}/{file} has no `bound_by` record")
        if not isinstance(tg.get("bytes"), int) or tg["bytes"] < 0 or not _SHA_RE.match(str(tg.get("sha256", ""))) \
                or not _SHA_RE.match(str(tg.get("manifest_sha", ""))):
            _refuse(f"{b}/{TOMBSTONE}: target {barrier}/{step}/{attempt}/{file} lacks its bytes, sha256 or manifest sha")
        if bound.get("barrier") != barrier or bound.get("sha") != self.by_name[barrier]["sha"]:
            _refuse(f"{b}/{TOMBSTONE}: target {barrier}/{step}/{attempt}/{file} is not bound by {barrier}'s own CLOSED.json")
        if kind == "attempt":
            if it != ib or not _ATTEMPT_STEP_RE.match(step):
                _refuse(f"{b}/{TOMBSTONE}: attempt target {barrier}/{step} is not a reclaimable step of barrier {b}")
        elif kind == "slice":
            if step != "K" or it != ib - 2:
                _refuse(f"{b}/{TOMBSTONE}: slice target {barrier}/{step} is not the K slice two closes before {b}")
        elif kind == "state":
            if not STATE_FILES:
                _refuse(f"{b}/{TOMBSTONE}: names a state target ({barrier}/{step}/{file}), but since barrier_floor "
                        f"F-4 the state snapshot is one manifest of bindings and is NEVER reclaimed; this tombstone "
                        f"was written by an earlier build")
            if it != ib or step != "state" or attempt is not None or file not in STATE_FILES:
                _refuse(f"{b}/{TOMBSTONE}: state target {barrier}/{step}/{file} is not {b}'s own state snapshot")
            st = self.by_name[barrier].get("state") or {}
            if tg["manifest_sha"] != st.get("manifest_sha"):
                _refuse(f"{b}/{TOMBSTONE}: state target {barrier}/state/{file} is named under a manifest CLOSED.json did not bind")
            self._check_declared(b, tg, ("state",), barrier, "state", None)
            return
        else:
            _refuse(f"{b}/{TOMBSTONE}: target kind {kind!r}")
        if attempt is None or not sh._parse_attempt(attempt):
            _refuse(f"{b}/{TOMBSTONE}: {attempt!r} is not an attempt directory name")
        if file == "manifest.json" or file not in sh.roles_for(sh.kind_of_step(step), self.N):
            _refuse(f"{b}/{TOMBSTONE}: {file!r} is not a role file of step {step}")
        # review round 1, finding 3: the target must be an attempt the barrier's CLOSED.json
        # ACCEPTED, under the manifest sha it bound -- a syntactically valid name of a
        # redundant, orphaned or invented attempt is not a target
        bound_sha = self.bound_manifest_sha(barrier, step, attempt)
        if bound_sha is None:
            _refuse(f"{b}/{TOMBSTONE}: {barrier}/{step}/{attempt} is not an attempt {barrier}/CLOSED.json accepted")
        if tg["manifest_sha"] != bound_sha:
            _refuse(f"{b}/{TOMBSTONE}: {barrier}/{step}/{attempt} is named under manifest {tg['manifest_sha'][:16]}, "
                    f"CLOSED.json bound {bound_sha[:16]}")
        self._check_declared(b, tg, (step, attempt), barrier, step, attempt)

    def _check_declared(self, b, tg, _key, barrier, step, attempt):
        """review round 2, finding 4: the target's (file, bytes, sha256) must be what
        the bound manifest DECLARES -- read once per attempt through descriptors and
        cached; a role the manifest does not declare is not a target."""
        ck = (barrier, step, attempt)
        m = self._manifests.get(ck)
        if m is None:
            rfd = _open_dir(barrier, self.dfd, "scan: round")
            try:
                sfd = _open_dir(step, rfd, f"scan: step {step}")
                try:
                    afd = _open_dir(attempt, sfd, f"scan: attempt {attempt}") if attempt is not None else os.dup(sfd)
                finally:
                    os.close(sfd)
            finally:
                os.close(rfd)
            try:
                got = _read_json(afd, "manifest.json", f"{barrier}/{step}/{attempt or ''}")
            finally:
                os.close(afd)
            if got is None:
                _refuse(f"{barrier}/{step}/{attempt or ''}/manifest.json is missing (manifests are never reclaimed)")
            mrec, msha, _n = got
            if msha != tg["manifest_sha"]:
                _refuse(f"{barrier}/{step}/{attempt or ''}/manifest.json hashes to {msha[:16]}, the tombstone of {b} names {tg['manifest_sha'][:16]}")
            try:
                if step == "state":
                    files = {k: {"bytes": v["bytes"], "sha": v["sha256"]} for k, v in mrec.items()
                             if isinstance(v, dict) and "bytes" in v and "sha256" in v}
                else:
                    files = OR.files_of(mrec)
                if not isinstance(files, dict) or not all(isinstance(v, dict) and isinstance(v.get("bytes"), int)
                                                          and isinstance(v.get("sha"), str) for v in files.values()):
                    raise TypeError("declared files")
            except (KeyError, TypeError, AttributeError, ValueError):
                _refuse(f"{barrier}/{step}/{attempt or ''}/manifest.json is malformed")
            m = self._manifests[ck] = files
        f = m.get(tg["file"])
        if not isinstance(f, dict) or f.get("bytes") != tg["bytes"] or f.get("sha") != tg["sha256"]:
            _refuse(f"{b}/{TOMBSTONE}: target {barrier}/{step}/{attempt or ''}/{tg['file']} is not what its manifest declares "
                    f"(declared {f!r}, named bytes {tg['bytes']} sha {tg['sha256'][:16]})")

    def bound_manifest_sha(self, barrier, step, attempt):
        """The manifest sha CLOSED.json bound for (step, attempt) of `barrier`, or
        None when the barrier accepted no such attempt (malformed records refuse)."""
        rec = self.by_name[barrier]
        try:
            att = rec.get("attempts") or {}
            if step.startswith("C") and step[1:].isdigit():
                lst = (att.get("C") or {}).get(step[1:]) or []
            else:
                e = att.get(step)
                lst = e if isinstance(e, list) else ([e] if e else [])
            for e in lst:
                if os.path.basename(str(e["dir"]).rstrip("/")) == attempt:
                    return str(e["manifest_sha"])
        except (AttributeError, KeyError, TypeError) as exc:
            _refuse(f"{barrier}/CLOSED.json: the attempts binding is malformed ({exc!r})")
        return None


def _is_bind(e):
    return isinstance(e, dict) and isinstance(e.get("dir"), str) and _SHA_RE.match(str(e.get("manifest_sha", "")))


def check_closed_shape(rec, name, N):
    """Every field a resume reads from a CLOSED record has the shape the
    coordinator writes (review round 2, finding 5: a malformed record is a
    refusal naming the barrier, never a raw exception)."""
    def bad(what):
        _refuse(f"{name}/CLOSED.json is malformed: {what}")
    att = rec.get("attempts")
    if not isinstance(att, dict):
        bad("`attempts` is not a record")
    for step, v in att.items():
        if not isinstance(step, str) or "/" in step:
            bad(f"attempts step {step!r}")
        if step == "C":
            if not isinstance(v, dict) or not all(g.isdigit() and isinstance(l, list) and all(_is_bind(e) for e in l)
                                                  for g, l in v.items()):
                bad("`attempts.C`")
        elif step in ("tail", "elim", "inject"):
            if not _is_bind(v):
                bad(f"`attempts.{step}`")
        elif not isinstance(v, list) or not all(_is_bind(e) for e in v):
            bad(f"`attempts.{step}`")
    st = rec.get("state")
    if not _is_bind(st) or not isinstance(st.get("bytes"), int):
        bad("`state`")
    if not isinstance(rec.get("segments"), list):
        bad("`segments` is not a list")
    for sg in rec["segments"]:
        if not (isinstance(sg, dict) and isinstance(sg.get("path"), str) and _SHA_RE.match(str(sg.get("sha", "")))
                and isinstance(sg.get("bytes"), int) and isinstance(sg.get("owner"), int)):
            bad("a segment entry")
        path = sg["path"]
        parts = path.split("/")
        if path.startswith("/") or ".." in parts or len(parts) != 4 or parts[0] != "segments" or parts[1] != name \
                or not (_ATTEMPT_STEP_RE.match(parts[2]) or parts[2] == "tail") or parts[3] != f"owner{sg['owner']}.stream":
            bad(f"segment path {path!r} is not segments/{name}/<step>/owner<o>.stream")
    dfs = rec.get("drivers_files")
    if not isinstance(dfs, list):
        bad("`drivers_files` is not a list")
    for d in dfs:
        if not (isinstance(d, dict) and isinstance(d.get("name"), str) and _DRIVERS_RE.match(d["name"])
                and _SHA_RE.match(str(d.get("sha", ""))) and isinstance(d.get("bytes"), int) and isinstance(d.get("count"), int)):
            bad("a drivers_files entry")
    if not isinstance(rec.get("reclaimed", []), list):
        bad("`reclaimed` is not a list")
    if not isinstance(rec.get("tag"), str) or not isinstance(rec.get("counters"), dict):
        bad("`tag` is not a string or `counters` is not a record")


def target_key(tg):
    return (tg["barrier"], tg["step"], tg.get("attempt"), tg["file"])


def binding_entry(barrier, sha, trec):
    return {"barrier": barrier, "sha": sha, "n_targets": trec["n_targets"], "bytes": trec["bytes"]}


# ------------------------------------------------------------------ targets

def _bind_targets(dfd, b, step, binds, bound_by, kind, N, what):
    """The declared role files of the bound attempts of one step -> targets;
    every attempt's manifest must hash to its binding (through descriptors)."""
    out = []
    rfd = _open_dir(b, dfd, f"{what}: round")
    try:
        sfd = _open_dir(step, rfd, f"{what}: step {step}")
        try:
            for e in binds:
                aname = os.path.basename(e["dir"].rstrip("/"))
                if os.path.dirname(e["dir"].rstrip("/")) != os.path.join(str(_run_path(dfd)), b, step):
                    _refuse(f"{what}: {b}/{step} binds an attempt outside this run directory ({e['dir']}): the "
                            f"directory was moved or copied, or the run was started with a relative --shard-dir")
                afd = _open_dir(aname, sfd, f"{what}: attempt {aname}")
                try:
                    got = _read_json(afd, "manifest.json", f"{b}/{step}/{aname}")
                    if got is None:
                        _refuse(f"{b}/{step}/{aname}/manifest.json is missing")
                    m, msha, _n = got
                    if msha != e["manifest_sha"]:
                        _refuse(f"{b}/{step}/{aname}/manifest.json hashes to {msha[:16]}, CLOSED.json bound {e['manifest_sha'][:16]}")
                    try:
                        files = OR.files_of(m)
                        items = sorted(files.items())
                        if not all(isinstance(f, dict) and isinstance(f.get("bytes"), int) and isinstance(f.get("sha"), str)
                                   for _n, f in items):
                            raise TypeError("declared files")
                    except (KeyError, TypeError, AttributeError, ValueError):
                        _refuse(f"{b}/{step}/{aname}/manifest.json is malformed")
                    for name, f in items:
                        out.append({"kind": kind, "barrier": b, "step": step, "attempt": aname, "file": name,
                                    "bytes": f["bytes"], "sha256": f["sha"], "manifest_sha": msha,
                                    "bound_by": dict(bound_by)})
                finally:
                    os.close(afd)
        finally:
            os.close(sfd)
    finally:
        os.close(rfd)
    return out


def _run_path(dfd):
    return Path(os.readlink(f"/proc/self/fd/{dfd}"))


def strands_k_slice(k_flags):
    """`k_flags`: for every closed barrier in chain order up to and including the one being
    closed, whether it published a K slice. True iff that close would STRAND a slice: it
    publishes K, the two closes before it publish none, and an older close published one.
    That older slice was skipped when it was two closes back (no newer slice existed then:
    the live state) and the rule never looks at it again. Round 14, finding 5: unreachable
    today -- Phase P's zero-work fixpoint ends its loop and the closure audit is the last
    close -- so it is refused rather than handled."""
    return (len(k_flags) >= 4 and bool(k_flags[-1]) and not k_flags[-2] and not k_flags[-3]
            and any(k_flags[:-3]))


def compute_targets(chain, b):
    """The targets rule 1 (as amended) allows at the close of barrier `b`: its
    attempts' role files, its state files, and the K slice two closes back when a
    newer slice exists (B-9 WP-3: never the live state).
    `b` is normally the last closed barrier (a live close); on a resume that
    turns `--reclaim` on for a directory whose earlier barriers closed without
    it, the adoption runs the same transaction for each of them in chain
    order (the targets of different closes are disjoint by construction)."""
    rec = chain.by_name.get(b)
    if rec is None:
        _refuse(f"{b} is not a closed barrier of this run")
    ib = chain.index_of(b)
    if strands_k_slice([bool((chain.closed[j].get("attempts") or {}).get("K")) for j in range(ib + 1)]):
        _refuse(f"{b} publishes a K slice after two closes that published none: the K slice before them would "
                f"never be reclaimed (round 14, finding 5). This chain shape is not supported under --reclaim")
    bound_b = {"barrier": b, "sha": rec["sha"]}
    N = chain.N
    targets = []
    att = rec.get("attempts") or {}
    for step in sorted(att):
        if step == "C":
            for g in sorted(att["C"], key=int):
                targets += _bind_targets(chain.dfd, b, f"C{g}", att["C"][g], bound_b, "attempt", N, "targets")
        elif _ATTEMPT_STEP_RE.match(step):
            binds = att[step] if isinstance(att[step], list) else [att[step]]
            targets += _bind_targets(chain.dfd, b, step, binds, bound_b, "attempt", N, "targets")
        # K, elim: kept at this close
    st = rec.get("state")
    if st:
        rfd = _open_dir(b, chain.dfd, "targets: round")
        try:
            sfd = _open_dir("state", rfd, "targets: state")
            try:
                got = _read_json(sfd, "manifest.json", f"{b}/state")
                if got is None:
                    _refuse(f"{b}/state/manifest.json is missing")
                m, msha, _n = got
                if msha != st["manifest_sha"]:
                    _refuse(f"{b}/state/manifest.json hashes to {msha[:16]}, CLOSED.json bound {st['manifest_sha'][:16]}")
                for name in STATE_FILES:
                    f = m.get(name)
                    if not isinstance(f, dict) or not isinstance(f.get("bytes"), int) or not isinstance(f.get("sha256"), str):
                        _refuse(f"{b}/state/manifest.json is malformed ({name})")
                    targets.append({"kind": "state", "barrier": b, "step": "state", "attempt": None, "file": name,
                                    "bytes": f["bytes"], "sha256": f["sha256"], "manifest_sha": msha,
                                    "bound_by": dict(bound_b)})
            finally:
                os.close(sfd)
        finally:
            os.close(rfd)
    if ib >= 2:
        old = chain.closed[ib - 2]
        # B-9 WP-3 (2026-10-01, found by the L = 11 gate job 25071824): the K slice two closes
        # back is reclaimed only when a NEWER one exists -- one of the two closes since
        # published K. Two zero-work closes in a row (Phase P's fixpoint, then the closure
        # audit) publish none, and b-2's slice is then the LIVE state certify reads: the rule
        # as written deleted it. Every chain without two K-less closes in a row is unchanged.
        newer_k = any((chain.closed[j].get("attempts") or {}).get("K") for j in (ib - 1, ib))
        if (old.get("attempts") or {}).get("K") and newer_k:
            targets += _bind_targets(chain.dfd, old["name"], "K", old["attempts"]["K"],
                                     {"barrier": old["name"], "sha": old["sha"]}, "slice", N, "targets")
    targets.sort(key=lambda t: (t["barrier"], t["step"], t["attempt"] or "", t["file"]))
    return targets


# ------------------------------------------------------------------ the transaction

def kill_point(point, kill):
    """The public form of the kill hook (the coordinator's own points)."""
    _kill(point, kill)


def _kill(point, kill):
    if kill == point:
        print(f"  reclaim: KILL POINT {point} -- SIGKILL on the coordinator (pid {os.getpid()})", flush=True)
        sys.stdout.flush()
        os.kill(os.getpid(), signal.SIGKILL)


def _publish_tombstone(rfd, b, data, kill):
    """publish_bytes with the two kill points inside it."""
    tmp = f"{TOMBSTONE}.tmp-{os.uname().nodename}-{os.getpid()}"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=rfd)
    except FileExistsError:
        _refuse(f"{b}/{tmp} already exists (a temp file a killed run left behind, its pid reused); rm it by hand "
                f"once no run holds this directory")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        _kill(f"{b}.before-rename", kill)
        sh.link_noreplace(tmp, TOMBSTONE, rfd)
        os.fsync(rfd)
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=rfd)
        except OSError:
            pass
        raise
    _kill(f"{b}.after-rename", kill)
    return sh.sha256_bytes(data)


def _delete(chain, b, targets, kill=None, log=print):
    """Delete the (already validated) targets through descriptors, idempotently;
    -> (deleted, already_absent, bytes_freed). The list is re-validated here,
    before the first unlink, whatever the caller did."""
    for tg in targets:
        chain.validate_target(b, tg)
    dirs = {}           # (barrier, step, attempt) -> fd, for the fsyncs

    def dir_fd_of(tg):
        key = (tg["barrier"], tg["step"], tg.get("attempt"))
        if key in dirs:
            return dirs[key]
        rfd = _open_dir(tg["barrier"], chain.dfd, "delete: round")
        try:
            sfd = _open_dir(tg["step"], rfd, f"delete: step {tg['step']}")
        finally:
            os.close(rfd)
        if tg.get("attempt") is None:
            dirs[key] = sfd
            return sfd
        try:
            afd = _open_dir(tg["attempt"], sfd, f"delete: attempt {tg['attempt']}")
        finally:
            os.close(sfd)
        dirs[key] = afd
        return afd
    deleted = absent = freed = 0
    try:
        # pass 1, no mutation: hold EVERY directory on the way to every target (a symlink
        # anywhere is a refusal here) and look at every file (a symlink or a non-regular
        # entry is a refusal here); only then pass 2 unlinks
        sizes = []
        for tg in targets:
            dfd = dir_fd_of(tg)
            sizes.append(_file_present(dfd, tg["file"], f"delete: {tg['barrier']}/{tg['step']}/{tg.get('attempt') or ''}"))
        half = len(targets) // 2
        for i, (tg, size) in enumerate(zip(targets, sizes)):
            if i == half and half:
                _kill(f"{b}.mid-delete", kill)
            if size is None:
                absent += 1
                continue
            try:
                os.unlink(tg["file"], dir_fd=dir_fd_of(tg))
            except FileNotFoundError:
                absent += 1
                continue
            deleted += 1
            freed += size
        for fd in dirs.values():
            os.fsync(fd)
    finally:
        for fd in dirs.values():
            os.close(fd)
    return deleted, absent, freed


def plan_close(chain, b):
    """The MUTATION-FREE half of the transaction for barrier `b`: the targets by
    the rules, validated against the allowlist, every one present at its
    declared size (an absent or resized one was touched outside a tombstone).
    -> the target list `execute_close` takes."""
    if b in chain.tombstones:
        _refuse(f"{b}/{TOMBSTONE} already exists for a barrier this run is about to reclaim")
    targets = compute_targets(chain, b)
    for tg in targets:
        chain.validate_target(b, tg)
    for tg in targets:
        afd = _open_dir(tg["barrier"], chain.dfd, "close: round")
        try:
            sfd = _open_dir(tg["step"], afd, "close: step")
            try:
                if tg.get("attempt") is None:
                    size = _file_present(sfd, tg["file"], f"close: {tg['barrier']}/{tg['step']}")
                else:
                    xfd = _open_dir(tg["attempt"], sfd, "close: attempt")
                    try:
                        size = _file_present(xfd, tg["file"], f"close: {tg['barrier']}/{tg['step']}/{tg['attempt']}")
                    finally:
                        os.close(xfd)
            finally:
                os.close(sfd)
        finally:
            os.close(afd)
        if size is None:
            _refuse(f"{tg['barrier']}/{tg['step']}/{tg.get('attempt') or ''}/{tg['file']} is already absent at the "
                    f"close of {b}: deleted outside a tombstone")
        if size != tg["bytes"]:
            _refuse(f"{tg['barrier']}/{tg['step']}/{tg.get('attempt') or ''}/{tg['file']} is {size} B, its manifest "
                    f"declares {tg['bytes']}")
    return targets


def reclaim_after_close(chain, b, kill=None, log=print, targets=None):
    """The transaction for barrier `b` (just closed, or adopted without a
    tombstone under --reclaim): `plan_close` (no mutation) unless the caller
    already ran it, THEN the tombstone published, THEN the deletions, and the
    binding entry the next CLOSED.json carries. The allowlist gate runs again
    before the first unlink."""
    t0 = time.time()
    if targets is None:
        targets = plan_close(chain, b)
    elif b in chain.tombstones:
        _refuse(f"{b}/{TOMBSTONE} already exists for a barrier this run is about to reclaim")
    rfd = _open_dir(b, chain.dfd, "close: round")
    try:
        trec = {"kind": "RECLAIMED", "reclaim_version": RECLAIM_VERSION, "barrier": b,
                "closed_sha": chain.by_name[b]["sha"], "n_targets": len(targets),
                "bytes": sum(t["bytes"] for t in targets), "targets": targets,
                # round 5 (LOW 2): this text is DURABLE audit metadata -- the next CLOSED record or
                # the certificate binds this tombstone's sha -- so it must describe the transaction
                # that actually happened. Under F-4 nothing in `state/` is ever a target.
                "rules": ("attempts: the closed barrier's pull/A/B/R/C*/tail role files; slice: the K files of "
                          "the barrier two closes back; state: NOTHING (since barrier_floor F-4 the state "
                          "snapshot is one manifest of bindings to the K slices and is retained); manifests, "
                          "markers, drivers, elim, X, segments, CLOSED.json and RECLAIMED.json stay"),
                "written_by": {"host": os.uname().nodename, "pid": os.getpid(),
                               "job_id": os.environ.get("SLURM_JOB_ID"), "time": round(time.time(), 3)}}
        data = sh.json_dumps_canonical(trec).encode()
        tsha = _publish_tombstone(rfd, b, data, kill)
    finally:
        os.close(rfd)
    chain.tombstones[b] = {"rec": trec, "sha": tsha, "bound_by": None}
    for tg in targets:
        chain.named[target_key(tg)] = b
    deleted, absent, freed = _delete(chain, b, targets, kill=kill, log=log)
    entry = binding_entry(b, tsha, trec)
    chain.pending.append(entry)
    log(f"  reclaim {b}: tombstone {tsha[:16]} over {len(targets)} targets ({trec['bytes'] / 2**20:,.0f} MiB): "
        f"{deleted} deleted, {absent} already absent, {freed / 2**20:,.0f} MiB freed ({time.time() - t0:.1f} s)")
    _kill(f"{b}.before-bind", kill)
    return entry


def complete_tombstone(chain, b, log=print):
    """A tombstone the scan validated: finish its deletions idempotently (a
    resume after a kill between the rename and the last unlink)."""
    t = chain.tombstones[b]
    deleted, absent, freed = _delete(chain, b, t["rec"]["targets"], log=log)
    log(f"  reclaim {b}: existing tombstone {t['sha'][:16]} ({'bound by ' + t['bound_by'] if t['bound_by'] else 'UNBOUND, bound at the next close'}): "
        f"{deleted} deleted now, {absent} already gone, {freed / 2**20:,.0f} MiB freed")
    return deleted


def check_attempt(chain, b, step, e, what, verify=True):
    """RC-3 (C): an attempt CLOSED.json binds, on a resume: its manifest must
    hash to the binding; each declared role file is either present and
    verified through its descriptor (`verify`), or absent AND named by a
    validated tombstone with the same manifest sha -- else a refusal naming
    the path. -> (present, tombstoned) file counts."""
    aname = os.path.basename(e["dir"].rstrip("/"))
    rfd = _open_dir(b, chain.dfd, f"{what}: round")
    try:
        sfd = _open_dir(step, rfd, f"{what}: step {step}")
        try:
            afd = _open_dir(aname, sfd, f"{what}: attempt {aname}")
        finally:
            os.close(sfd)
    finally:
        os.close(rfd)
    present = tombstoned = 0
    try:
        got = _read_json(afd, "manifest.json", f"{b}/{step}/{aname}")
        if got is None:
            _refuse(f"{b}/{step}/{aname}/manifest.json is missing (manifests are never reclaimed)")
        m, msha, _n = got
        if msha != e["manifest_sha"]:
            _refuse(f"{b}/{step}/{aname}/manifest.json hashes to {msha[:16]}, CLOSED.json bound {e['manifest_sha'][:16]}")
        try:
            items = sorted(OR.files_of(m).items())
            if not all(isinstance(f, dict) and isinstance(f.get("bytes"), int) and isinstance(f.get("sha"), str) for _n, f in items):
                raise TypeError("declared files")
        except (KeyError, TypeError, AttributeError, ValueError):
            _refuse(f"{b}/{step}/{aname}/manifest.json is malformed")
        for name, f in items:
            size = _file_present(afd, name, f"{what}: {b}/{step}/{aname}")
            if size is None:
                tb = chain.named.get((b, step, aname, name))
                if tb is None:
                    _refuse(f"{b}/{step}/{aname}/{name} is absent and no tombstone names it: deleted outside the transaction")
                tg = next(t for t in chain.tombstones[tb]["rec"]["targets"] if target_key(t) == (b, step, aname, name))
                if tg["manifest_sha"] != msha:
                    _refuse(f"{b}/{step}/{aname}/{name}: the tombstone of {tb} names it under manifest {tg['manifest_sha'][:16]}, "
                            f"the directory holds {msha[:16]}")
                tombstoned += 1
                continue
            if verify:
                fd = sh.open_verified(afd, name, f["sha"], f["bytes"], f"reclaim: {what}: {b}/{step}/{aname}")
                os.close(fd)
            present += 1
    finally:
        os.close(afd)
    return present, tombstoned


def check_state(chain, b, st, what):
    """RC-3 (E): the state snapshot of a closed barrier: the manifest must hash
    to the binding; each state file present or tombstoned -- and since F-4
    there are none, so this is the manifest alone (`STATE_FILES`)."""
    rfd = _open_dir(b, chain.dfd, f"{what}: round")
    try:
        sfd = _open_dir("state", rfd, f"{what}: state")
    finally:
        os.close(rfd)
    present = tombstoned = 0
    try:
        got = _read_json(sfd, "manifest.json", f"{b}/state")
        if got is None:
            _refuse(f"{b}/state/manifest.json is missing")
        m, msha, _n = got
        if msha != st["manifest_sha"]:
            _refuse(f"{b}/state/manifest.json hashes to {msha[:16]}, CLOSED.json bound {st['manifest_sha'][:16]}")
        for name in STATE_FILES:
            if not isinstance(m.get(name), dict) or not isinstance(m[name].get("bytes"), int) or not isinstance(m[name].get("sha256"), str):
                _refuse(f"{b}/state/manifest.json is malformed ({name})")
            size = _file_present(sfd, name, f"{what}: {b}/state")
            if size is None:
                tb = chain.named.get((b, "state", None, name))
                if tb is None:
                    _refuse(f"{b}/state/{name} is absent and no tombstone names it")
                tg = next(t for t in chain.tombstones[tb]["rec"]["targets"] if target_key(t) == (b, "state", None, name))
                if tg["manifest_sha"] != msha:
                    _refuse(f"{b}/state/{name}: the tombstone of {tb} names it under manifest {tg['manifest_sha'][:16]}, "
                            f"the directory holds {msha[:16]}")
                tombstoned += 1
                continue
            fd = sh.open_verified(sfd, name, m[name]["sha256"], m[name]["bytes"], f"reclaim: {what}: {b}/state")
            os.close(fd)
            present += 1
    finally:
        os.close(sfd)
    return present, tombstoned
