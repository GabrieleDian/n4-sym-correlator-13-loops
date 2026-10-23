#!/usr/bin/env python
"""owner_bytes_ledger.py -- the storage ledger of an owner-resident run
directory (`scripts/owner_pipeline.py`), from the MANIFESTS, not from `du`
(reclaim_transaction RC-1, 2026-09-20; T2_DESIGN section 9.2 "record
allocated bytes per stage").

For every round the run directory holds, the bytes of every attempt are
read from its `manifest.json` (the declared role files: `projection.roles`
for the executor's schema, `files` for the standalone owner schema), the
state snapshot from `state/manifest.json`, the segments from the round's
`CLOSED.json` (or the segment directory when the round has none), the
coordinator's drivers files and the small coordinator files (tasks,
markers, logs, merge.json) by ONE stat each from the step directory's
listing -- a few thousand stats, not a walk of every attempt's role files.

Two figures per item: `apparent` (the logical bytes the manifests declare)
and `alloc` (what the file system charges against the quota, by the
allocation model measured on DUST on 2026-09-20: a file of at most
`--inline-max` bytes lives in its inode and is charged `--inline-cost`
bytes, an empty file 0, anything larger rounds up to a whole number of
`--subblock` bytes -- 128 KiB subblocks of the 16 MiB GPFS block). `alloc`
is the figure `du -sk` and `my-quota` report; the RC-0 ledger
(`scientific_log/reclaim_transaction/evidence/bytes_ledger_L11_op11_24764407_N16.json`)
was measured with `du -sk`.

The `--reclaim-sim` block replays T2_DESIGN section 7.2 as amended by
`reclaim_transaction/PLAN.md` section 3 over the CLOSED chain: after
barrier b closes, its attempts' role files (NOT the A step's drivers --
K-4, the coordinator's `dispatched` set is rebuilt from them on a resume)
and its state snapshot go, and the K slice two barriers back; the
retained bytes after every close and their peak are what RC-5 measures.

  python scripts/owner_bytes_ledger.py <run_dir> [--out=ledger.json]
        [--reference=<du ledger json>] [--du=<du -k --max-depth=2 output>] [--tolerance=0.02]
        [--subblock=131072 --inline-max=3584 --inline-cost=512]

With `--reference`, the `by_role` and `total` of the RC-0 ledger (MiB, du
blocks) are compared with this ledger's `alloc` figures and the exit code
is 1 if any role or the total is off by more than `--tolerance`.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import sharded as sh                                                      # noqa: E402
import owner_resident as OR                                               # noqa: E402

_ROUND_RE = re.compile(r"^round(\d{3})_([A-Za-z0-9]+)$")
_STEP_RE = re.compile(r"^(pull|A|B|AV|BV|D0|R0K|B0V|R|C\d+|tail|K|X|elim|inject)$")   # AV/BV: B-9 (--presat)
# B-9 round-12 S11: a --presat survey's values files are retained with its drivers files
# (bound in CLOSED.json as `values_files`, verified on resume) and are counted with them
_DRIVERS_RE = re.compile(r"^(drivers|values)_shard\d+\.bin$")

# the allocation model measured on DUST (GPFS, 16 MiB blocks), 2026-09-20:
#   size 55 B -> 512 B charged; 2,084 B -> 512 B; 3,952 B -> 512 B (in the
#   inode); 5,603 B -> 131,072 B; 20,288 -> 131,072; 596,528 B -> 655,360 B
#   (5 x 128 KiB); 1,112,301 -> 1,179,648 (9 x 128 KiB); 21,102,660 ->
#   21,233,664 (162 x 128 KiB); 0 -> 0; and 3,977 B -> 131,072, so the
#   inline bound lies in [3,952, 3,977): 3,968 = a 4 KiB inode minus a 128 B
#   header is the model's value. Files the instrument stats anyway are
#   charged by their real st_blocks, and `calibration` reports where the
#   model and st_blocks differ (0 of 7,911 files on the L = 11 run).
SUBBLOCK = 131072
INLINE_MAX = 3968
INLINE_COST = 512


def alloc_of(size, subblock=SUBBLOCK, inline_max=INLINE_MAX, inline_cost=INLINE_COST):
    if size <= 0:
        return 0
    if size <= inline_max:
        return inline_cost
    return -(-size // subblock) * subblock


class Ledger:
    def __init__(self, run_dir, subblock=SUBBLOCK, inline_max=INLINE_MAX, inline_cost=INLINE_COST):
        self.run = Path(run_dir)
        self.model = {"subblock": subblock, "inline_max": inline_max, "inline_cost": inline_cost}
        self.rounds = []
        self.stats = 0                       # stat calls made
        self.manifests = 0                   # manifests read
        self.calibration = {}                # model vs st_blocks over the stat'd files
        self._last_blocks = 0
        self._gone = {}                      # (barrier, step, attempt, file) -> bytes, over every tombstone
        self.dirs = 0                        # directories counted
        self.dirs_total = {"apparent": 0, "alloc": 0}

    def _alloc(self, n):
        return alloc_of(n, **self.model)

    def _stat_file(self, path):
        """-> the size of a regular file (None if absent / not a file); the real
        charge (st_blocks) is remembered for `_stat_item` and the calibration."""
        self.stats += 1
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return None
        if not os.path.isfile(path) or os.path.islink(path):
            return None
        self._last_blocks = st.st_blocks * 512
        m = self._alloc(st.st_size)
        if m != self._last_blocks:
            self.calibration.setdefault("mismatches", []).append(
                {"path": str(path), "size": st.st_size, "st_blocks_bytes": self._last_blocks, "model": m})
        self.calibration["stat_files"] = self.calibration.get("stat_files", 0) + 1
        return st.st_size

    def _stat_item(self, size):
        """An item the instrument has just stat'd: charged by its real st_blocks."""
        return {"apparent": size, "alloc": self._last_blocks}

    def _dir_item(self, path):
        """A directory's own blocks (du counts them; ~4-32 KiB each on GPFS)."""
        self.stats += 1
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return {"apparent": 0, "alloc": 0}
        self.dirs += 1
        self.dirs_total["apparent"] += st.st_size
        self.dirs_total["alloc"] += st.st_blocks * 512
        return {"apparent": st.st_size, "alloc": st.st_blocks * 512}

    def _item(self, apparent):
        return {"apparent": apparent, "alloc": self._alloc(apparent)}

    def _sum(self, items):
        out = {"apparent": 0, "alloc": 0}
        for it in items:
            out["apparent"] += it["apparent"]
            out["alloc"] += it["alloc"]
        return out

    # ------------------------------------------------------------ pieces
    def attempt(self, adir):
        """One attempt directory: the manifest's declared files + the manifest itself."""
        mpath = adir / "manifest.json"
        try:
            raw = OR.read_bytes(mpath)
        except FileNotFoundError:
            return None
        self.manifests += 1
        m = json.loads(raw)
        files = OR.files_of(m)
        per = {name: self._item(int(v["bytes"])) for name, v in files.items()}
        roles = self._sum(per.values())
        per["manifest.json"] = self._item(len(raw))
        tot = self._sum(per.values())
        return {"files": per, "n_files": len(per), "roles_apparent": roles["apparent"], "roles_alloc": roles["alloc"], **tot}

    def orphan(self, adir):
        """An attempt directory without a manifest (a killed attempt): its files by stat."""
        per = {}
        for name in sorted(os.listdir(adir)):
            n = self._stat_file(adir / name)
            if n is not None:
                per[name] = self._stat_item(n)
        return {"files": per, "n_files": len(per), **self._sum(per.values())}

    def step(self, sdir):
        attempts, orphans, small, drivers = {}, {}, {}, {}
        for name in sorted(os.listdir(sdir)):
            p = sdir / name
            if sh._parse_attempt(name):
                a = self.attempt(p)
                if a is None:
                    orphans[name] = self.orphan(p)
                else:
                    attempts[name] = a
            elif _DRIVERS_RE.match(name):
                n = self._stat_file(p)
                drivers[name] = self._stat_item(n) if n is not None else self._item(0)
            else:
                n = self._stat_file(p)
                if n is not None:
                    small[name] = self._stat_item(n)
        att = self._sum(attempts.values())
        dirs = self._sum([self._dir_item(sdir)] + [self._dir_item(sdir / k) for k in list(attempts) + list(orphans)])
        return {"directories": dirs,
                "attempts": {k: {"apparent": v["apparent"], "alloc": v["alloc"], "n_files": v["n_files"],
                                 "roles_apparent": v["roles_apparent"], "roles_alloc": v["roles_alloc"]}
                             for k, v in attempts.items()},
                "attempts_total": att,
                "orphans": {k: {"apparent": v["apparent"], "alloc": v["alloc"], "n_files": v["n_files"]}
                            for k, v in orphans.items()},
                "orphans_total": self._sum(orphans.values()),
                "drivers": drivers, "drivers_total": self._sum(drivers.values()),
                "small_files": len(small), "small_total": self._sum(small.values()),
                "total": self._sum([att, self._sum(orphans.values()), self._sum(drivers.values()),
                                    self._sum(small.values()), dirs])}

    def state(self, sdir):
        try:
            raw = OR.read_bytes(sdir / "manifest.json")
        except FileNotFoundError:
            return None
        self.manifests += 1
        m = json.loads(raw)
        if m.get("state_format") == sh.STATE_FORMAT:
            # barrier_floor F-4: the state snapshot ALLOCATES its manifest and nothing
            # else. Its `known` / `opened` blocks declare the bytes of the K slices'
            # files, which the `K` group of the barrier that published them already
            # counts; counting them here too would double the state's weight and hide
            # that the group is gone.
            per = {}
        else:
            per = {k: self._item(int(v["bytes"])) for k, v in m.items() if isinstance(v, dict) and "bytes" in v}
        files_apparent = sum(v["apparent"] for v in per.values())
        per["manifest.json"] = self._item(len(raw))
        per["."] = self._dir_item(sdir)
        return {"files": per, "files_apparent": files_apparent, **self._sum(per.values())}

    def segments_of(self, rname, closed):
        """The round's segments: from CLOSED.json's ledger when it exists, else by stat."""
        per = {}
        if closed and closed.get("segments"):
            for e in closed["segments"]:
                per[e["path"]] = self._item(int(e["bytes"]))
        else:
            sd = self.run / "segments" / rname
            if sd.is_dir():
                for step in sorted(os.listdir(sd)):
                    for name in sorted(os.listdir(sd / step)):
                        n = self._stat_file(sd / step / name)
                        if n is not None:
                            per[f"segments/{rname}/{step}/{name}"] = self._stat_item(n)
        n_seg = len(per)
        files_apparent = sum(v["apparent"] for v in per.values())
        sd = self.run / "segments" / rname
        if sd.is_dir():
            per["."] = self._sum([self._dir_item(sd)] + [self._dir_item(sd / st) for st in os.listdir(sd) if (sd / st).is_dir()])
        return {"n": n_seg, "files_apparent": files_apparent, **self._sum(per.values())}

    def tombstone(self, rdir):
        """The round's RECLAIMED.json (reclaim_transaction RC-2), if any: its targets by
        (step, attempt, file) with the declared bytes, and how many are still present
        (one stat each -- a reclaimed file is what the retained figure subtracts)."""
        tp = rdir / "RECLAIMED.json"
        try:
            raw = OR.read_bytes(tp)
        except FileNotFoundError:
            return None
        t = json.loads(raw)
        gone, present, gone_apparent, gone_alloc = {}, 0, 0, 0
        for tg in t.get("targets", []):
            p = self.run / tg["barrier"] / tg["step"] / (tg.get("attempt") or "") / tg["file"]
            self.stats += 1
            if os.path.lexists(p):
                present += 1
                continue
            key = (tg["barrier"], tg["step"], tg.get("attempt"), tg["file"])
            gone[key] = int(tg["bytes"])
            gone_apparent += int(tg["bytes"])
            gone_alloc += self._alloc(int(tg["bytes"]))
        return {"sha": sh.sha256_bytes(raw), "n_targets": len(t.get("targets", [])), "bytes_declared": int(t.get("bytes", 0)),
                "closed_sha": t.get("closed_sha"), "gone": gone, "present": present,
                "reclaimed": {"apparent": gone_apparent, "alloc": gone_alloc}, "tombstone_json": self._item(len(raw))}

    def round(self, rname):
        rdir = self.run / rname
        closed = None
        cpath = rdir / "CLOSED.json"
        if cpath.exists():
            closed = json.loads(OR.read_bytes(cpath))
        tomb = self.tombstone(rdir) if closed is not None else None
        steps = {}
        for name in sorted(os.listdir(rdir)):
            if _STEP_RE.match(name) and (rdir / name).is_dir():
                steps[name] = self.step(rdir / name)
        st = self.state(rdir / "state") if (rdir / "state").is_dir() else None
        segs = self.segments_of(rname, closed)
        n_closed = self._stat_file(cpath) if closed is not None else None
        closed_item = self._stat_item(n_closed) if n_closed is not None else None
        parts = [s["total"] for s in steps.values()] + ([st] if st else []) + [segs]
        coord = [closed_item] if closed_item is not None else []
        if tomb is not None:
            coord.append(tomb["tombstone_json"])
        coord.append(self._dir_item(rdir))
        parts += coord
        rec = {"name": rname, "closed": closed is not None,
               "closed_sha": sh.sha256_bytes(OR.read_bytes(cpath)) if closed is not None else None,
               "steps": steps, "state": st, "segments": segs,
               "closed_json": closed_item, "coordinator": self._sum(coord),
               "total": self._sum(parts),
               "tombstone": ({k: v for k, v in tomb.items() if k != "gone"} if tomb else None),
               "reclaimed_here": (tomb["reclaimed"] if tomb else {"apparent": 0, "alloc": 0}),
               "bound_reclaimed": list(closed.get("reclaimed") or []) if closed else []}
        self._gone.update(tomb["gone"] if tomb else {})
        # the bytes block the coordinator wrote at the close (RC-1), when present
        if closed is not None and "bytes" in closed:
            rec["closed_bytes_block"] = closed["bytes"]
            rec["closed_bytes_agree"] = self._agree(rec, closed["bytes"])
        return rec

    def _agree(self, rec, blk):
        """The coordinator's block counts ACCEPTED attempts' declared files (without
        the manifests), the drivers, the state files and the segments -- compare on
        exactly those."""
        got = {}
        for step, s in rec["steps"].items():
            # the coordinator names the lowest accepted attempt; the ledger cannot tell a
            # redundant valid attempt from the accepted one without the merge, so it
            # compares against the SUM over attempts with a manifest -- equal unless a
            # redundant attempt exists (then reported here as a difference, not an error)
            if s["attempts"]:
                got[step] = sum(v["roles_apparent"] for v in s["attempts"].values())
        mine = {"attempts": {k: v for k, v in got.items() if k != "X"},
                "drivers": sum(s["drivers_total"]["apparent"] for s in rec["steps"].values()),
                "state": rec["state"]["files_apparent"] if rec["state"] else 0,
                "segments": rec["segments"]["files_apparent"]}
        theirs = {"attempts": {k: v for k, v in blk.get("attempts", {}).items()},
                  "drivers": blk.get("drivers", 0), "state": blk.get("state", 0),
                  "segments": blk.get("segments", 0)}
        return {"equal": mine == theirs, "ledger": mine, "closed": theirs}

    # ------------------------------------------------------------ whole run
    def build(self):
        t0 = time.time()
        run_json = json.loads(OR.read_bytes(self.run / "run.json")) if (self.run / "run.json").exists() else {}
        names = sorted(n for n in os.listdir(self.run) if _ROUND_RE.match(n) and (self.run / n).is_dir())
        self.rounds = [self.round(n) for n in names]
        genesis = {"apparent": 0, "alloc": 0, "n": 0}
        g = self.run / "genesis" / "K"
        if g.is_dir():
            for it in (self._dir_item(g.parent), self._dir_item(g)):
                genesis["apparent"] += it["apparent"]
                genesis["alloc"] += it["alloc"]
            for o in sorted(os.listdir(g)):
                a = self.attempt(g / o)
                if a:
                    it = self._dir_item(g / o)
                    genesis["apparent"] += a["apparent"] + it["apparent"]
                    genesis["alloc"] += a["alloc"] + it["alloc"]
                    genesis["n"] += 1
        top = {".": self._sum([self._dir_item(self.run), self._dir_item(self.run / "segments")])}
        for name in ("run.json", "CERTIFIED.json", "CORE_CERTIFIED.json", "FAILED.json", "census.json", "coordinator.lock"):
            n = self._stat_file(self.run / name)
            if n is not None:
                top[name] = self._stat_item(n)
        # by role, over the run (the RC-0 ledger's grouping: pull, A, B, R, C1.., tail, K, X, state, segments, genesis)
        by_role = {}

        def add(role, it):
            r = by_role.setdefault(role, {"apparent": 0, "alloc": 0})
            r["apparent"] += it["apparent"]
            r["alloc"] += it["alloc"]
        for rec in self.rounds:
            for step, s in rec["steps"].items():
                add(step, s["total"])
            if rec["state"]:
                add("state", rec["state"])
            add("segments", rec["segments"])
            add("coordinator", rec["coordinator"])       # CLOSED.json, RECLAIMED.json, the round directory
        add("genesis", genesis)
        for it in top.values():
            add("coordinator", it)
        total = self._sum(list(by_role.values()))
        # retained = allocated minus what the tombstones removed (RC-2): the figure du and the
        # quota see on a reclaimed directory
        gone_by = {}
        for (barrier, step, _a, _f), n in self._gone.items():
            role = "state" if step == "state" else step
            g = gone_by.setdefault(role, {"apparent": 0, "alloc": 0})
            g["apparent"] += n
            g["alloc"] += self._alloc(n)
        retained_by_role = {k: {"apparent": v["apparent"] - gone_by.get(k, {"apparent": 0})["apparent"],
                                "alloc": v["alloc"] - gone_by.get(k, {"alloc": 0})["alloc"]} for k, v in by_role.items()}
        retained_total = self._sum(list(retained_by_role.values()))
        gone_by_round = {}
        for (barrier, step, _a, _f), n in self._gone.items():
            g = gone_by_round.setdefault(barrier, {"apparent": 0, "alloc": 0})
            g["apparent"] += n
            g["alloc"] += self._alloc(n)
        retained_by_round = {r["name"]: {"apparent": r["total"]["apparent"] - gone_by_round.get(r["name"], {"apparent": 0})["apparent"],
                                         "alloc": r["total"]["alloc"] - gone_by_round.get(r["name"], {"alloc": 0})["alloc"]}
                             for r in self.rounds}
        k_per_round = {r["name"]: r["steps"]["K"]["total"] for r in self.rounds if "K" in r["steps"]}
        groups = {
            "attempts_pull_A_B_R_C_tail_elim": self._sum([v for k, v in by_role.items()
                                                          if k in ("pull", "A", "B", "AV", "BV", "D0", "R0K", "B0V", "R", "tail", "elim", "inject") or re.match(r"^C\d+$", k)]),
            "K_slices": by_role.get("K", {"apparent": 0, "alloc": 0}),
            "state_snapshots": by_role.get("state", {"apparent": 0, "alloc": 0}),
            "segments": by_role.get("segments", {"apparent": 0, "alloc": 0}),
            "X": by_role.get("X", {"apparent": 0, "alloc": 0}),
            "genesis_and_coordinator_files": self._sum([by_role.get("genesis", {"apparent": 0, "alloc": 0}),
                                                        by_role.get("coordinator", {"apparent": 0, "alloc": 0})]),
        }
        out = {"run_dir": str(self.run), "loop": run_json.get("loop"), "N": run_json.get("N"),
               "method": ("manifests (declared role bytes) + one stat per coordinator file; alloc by the DUST "
                          "allocation model; no du"),
               "allocation_model": self.model,
               "by_role": by_role, "by_round": {r["name"]: r["total"] for r in self.rounds},
               "K_per_round": k_per_round, "groups": groups, "total": total,
               "directories": {"n": self.dirs, **self.dirs_total},
               "tombstones": {r["name"]: r["tombstone"] for r in self.rounds if r.get("tombstone")},
               "retained": {"by_role": retained_by_role, "by_round": retained_by_round, "total": retained_total,
                            "reclaimed_total": self._sum([r["reclaimed_here"] for r in self.rounds])},
               "reclaim_measured": self.reclaim_measured(),
               "orphans_total": self._sum([s["orphans_total"] for r in self.rounds for s in r["steps"].values()]),
               "small_files": sum(s["small_files"] for r in self.rounds for s in r["steps"].values()),
               "small_total": self._sum([s["small_total"] for r in self.rounds for s in r["steps"].values()]),
               "closed_bytes_blocks": {r["name"]: r.get("closed_bytes_agree") for r in self.rounds if "closed_bytes_block" in r},
               "reclaim_sim": self.reclaim_sim(),
               "rounds": self.rounds, "genesis": genesis, "top": top,
               "calibration": {"stat_files": self.calibration.get("stat_files", 0),
                               "model_mismatches": len(self.calibration.get("mismatches", [])),
                               "examples": self.calibration.get("mismatches", [])[:20]},
               "cost": {"manifests_read": self.manifests, "stats": self.stats, "directories": self.dirs,
                        "wall_s": round(time.time() - t0, 1)}}
        return out

    def reclaim_sim(self):
        """Replay the reclaim rules over the CLOSED chain: what stays on disk after
        every close, and the peak (T2 7.2 as amended by reclaim_transaction PLAN 3).
        Per closed barrier b: its non-K attempts' role files and its two state
        files go at its close, its K attempts' role files at the close two later;
        everything else it holds (manifests, markers, tasks, logs, merge.json,
        orphans, the drivers files, elim / X attempts, CLOSED.json, RECLAIMED.json,
        the directories) and every segment stay."""
        closed = [r for r in self.rounds if r["closed"]]
        open_rounds = [r for r in self.rounds if not r["closed"]]
        parts = []
        for r in closed:
            att = drv = k = 0
            for step, s in r["steps"].items():
                roles = sum(v["roles_alloc"] for v in s["attempts"].values())
                if step == "K":
                    k += roles
                elif step not in ("elim", "inject", "X"):
                    att += roles
                drv += s["drivers_total"]["alloc"]
            st = sum(self._alloc(v["apparent"]) for n_, v in (r["state"]["files"].items() if r["state"] else [])
                     if n_ not in ("manifest.json", "."))
            seg_i = r["segments"]["alloc"]
            parts.append((r["name"], att, drv, k, st, seg_i, r["total"]["alloc"] - att - drv - k - st - seg_i))
        # R2-fix F3: every LIVE K slice, by owner_reclaim's rule (replay_k)
        kr = replay_k([p[3] for p in parts])
        timeline = []
        segs = cum_kept = 0
        for (name, att, drv, k, st, seg_i, kept_i), ks in zip(parts, kr):
            segs += seg_i
            cum_kept += kept_i + drv
            before = cum_kept + segs + att + st + ks["k_before"]
            after = cum_kept + segs + ks["k_after"]
            timeline.append({"barrier": name, "before_close": before, "after_close": after,
                             "attempts_reclaimed": att, "state_reclaimed": st,
                             "K_reclaimed": ks["k_reclaimed"],
                             "drivers_kept": drv, "kept_other": kept_i})
        tail = sum(r["total"]["alloc"] for r in open_rounds)
        peak = max([t["before_close"] for t in timeline] + [0])
        end = (timeline[-1]["after_close"] if timeline else 0) + tail
        return {"rule": ("after barrier b closes: the role files of its pull/A/B/R/C*/tail attempts, its state files and "
                         "the K role files of b-2 are reclaimed when b-1 or b published K (a slice skipped then stays live: R2-fix F3); "
                         "manifests, markers, tasks, logs, merge.json, orphans, the A drivers files (K-4), elim, X, segments, "
                         "directories and every live slice stay; open rounds stay"),
                "peak_alloc": peak, "end_alloc": end, "open_rounds_alloc": tail, "timeline": timeline}

    def reclaim_measured(self):
        """When the directory holds tombstones (a --reclaim run): the retained bytes
        after every close from the barriers' own bytes and their tombstones, and
        the peak just before each close -- a MEASUREMENT of the transaction, to
        set against `reclaim_sim`'s replay of the rules."""
        closed = [r for r in self.rounds if r["closed"]]
        if not any(r.get("tombstone") for r in closed):
            return None
        timeline = []
        retained = 0
        for r in closed:
            before = retained + r["total"]["alloc"]
            retained = before - r["reclaimed_here"]["alloc"]
            timeline.append({"barrier": r["name"], "before_close": before, "after_close": retained,
                             "allocated": r["total"]["alloc"], "reclaimed": r["reclaimed_here"]["alloc"],
                             "targets_still_present": r["tombstone"]["present"] if r["tombstone"] else None,
                             "tombstone": bool(r["tombstone"])})
        tail = sum(r["total"]["alloc"] for r in self.rounds if not r["closed"])
        return {"peak_alloc": max(t["before_close"] for t in timeline), "end_alloc": retained + tail,
                "open_rounds_alloc": tail, "timeline": timeline,
                "note": "before_close = retained after the previous close + everything this barrier allocated; "
                        "a barrier's tombstone may also remove the K slice two closes back (counted at this close)"}


def replay_k(k_roles):
    """l13_memory R2-fix F3 (review round 2): the K slices' part of the reclaim replay.
    `k_roles[i]` = the K bytes closed barrier i published (0 for a K-less close).
    Mirrors `owner_reclaim.compute_targets`: at the close of barrier i the slice of
    i - 2 is reclaimed only when i - 1 or i published K (B-9 WP-3: never the live
    state); a slice skipped then is never reclaimed later, so it stays LIVE. The
    replay used to count only the last two slices, which dropped the live slice
    after three or more K-less closes in a row (the striped audits).
    -> per close {"k_before": live slices + this close's K, "k_after", "k_reclaimed"}."""
    live, rows = {}, []
    for i, k in enumerate(k_roles):
        k_before = sum(live.values()) + k
        if k:
            live[i] = k
        rec = 0
        if i >= 2 and (i - 2) in live and (k_roles[i - 1] or k):
            rec = live.pop(i - 2)
        rows.append({"k_before": k_before, "k_after": sum(live.values()), "k_reclaimed": rec})
    return rows


def _mib(n):
    return n / (1 << 20)


def compare_du(ledger, du_path, tol):
    """`du -k --max-depth=2 <run>` output (KiB per directory, blocks) against the
    ledger's alloc figures per round and in total; lines of other runs and the
    `APPARENT`-prefixed lines a paired `--apparent-size` run adds are ignored."""
    run = ledger["run_dir"].rstrip("/")
    base = os.path.basename(run)
    by_dir = {}
    for line in OR.read_bytes(du_path).decode().splitlines():
        parts = line.split("\t")
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        kib, path = int(parts[0]), parts[1].rstrip("/")
        if path == base or path == run:
            by_dir[""] = kib
        elif path.startswith(base + "/") or path.startswith(run + "/"):
            rel = path[len(base) + 1:] if path.startswith(base + "/") else path[len(run) + 1:]
            by_dir[rel] = kib
    rows, ok = [], True
    ret = ledger["retained"]
    for r in ledger["rounds"]:
        if r["name"] not in by_dir:
            continue
        ref = by_dir[r["name"]] * 1024
        # the round's segments live under <run>/segments/<round>, outside the round directory;
        # what a tombstone removed (possibly from an EARLIER round's K) is subtracted per round
        mine = ret["by_round"][r["name"]]["alloc"] - r["segments"]["alloc"]
        rel = (mine - ref) / ref if ref else 0.0
        within = abs(rel) <= tol or abs(mine - ref) <= 2 * ledger["allocation_model"]["subblock"]
        ok &= within
        rows.append({"dir": r["name"], "du_MiB": round(_mib(ref), 2), "ledger_MiB": round(_mib(mine), 2),
                     "rel": round(rel, 4), "within": within})
    if "segments" in by_dir:
        ref = by_dir["segments"] * 1024
        mine = ledger["by_role"].get("segments", {"alloc": 0})["alloc"]
        rel = (mine - ref) / ref if ref else 0.0
        within = abs(rel) <= tol or abs(mine - ref) <= 2 * ledger["allocation_model"]["subblock"]
        ok &= within
        rows.append({"dir": "segments", "du_MiB": round(_mib(ref), 2), "ledger_MiB": round(_mib(mine), 2),
                     "rel": round(rel, 4), "within": within})
    total = None
    if "" in by_dir:
        ref = by_dir[""] * 1024
        mine = ret["total"]["alloc"]
        rel = (mine - ref) / ref
        ok &= abs(rel) <= tol
        total = {"du_MiB": round(_mib(ref), 2), "ledger_MiB": round(_mib(mine), 2), "rel": round(rel, 4), "within": abs(rel) <= tol}
    return {"tolerance": tol, "ok": ok, "rows": rows, "total": total, "du_file": du_path}


def compare(ledger, ref, tol):
    """The RC-0 ledger (MiB, du -sk) against this ledger's alloc figures."""
    rows = []
    ok = True
    ref_roles = ref["by_role_MiB"]
    mine = ledger["by_role"]
    for role, r_mib in ref_roles.items():
        m_mib = _mib(mine.get(role, {"alloc": 0})["alloc"])
        rel = (m_mib - r_mib) / r_mib if r_mib else (0.0 if m_mib == 0 else float("inf"))
        # roles the du ledger counted under a different name are flagged, not failed
        # (genesis 0 MiB: the du ledger rounded it away)
        small = r_mib < 0.01 * ref["total_MiB"]
        fail = abs(rel) > tol and not small
        ok &= not fail
        rows.append({"role": role, "reference_MiB": r_mib, "ledger_MiB": round(m_mib, 1), "rel": round(rel, 4),
                     "within": abs(rel) <= tol, "gated": not small})
    r_tot, m_tot = ref["total_MiB"], _mib(ledger["total"]["alloc"])
    rel = (m_tot - r_tot) / r_tot
    ok &= abs(rel) <= tol
    return {"tolerance": tol, "ok": ok, "rows": rows,
            "total": {"reference_MiB": r_tot, "ledger_MiB": round(m_tot, 1), "rel": round(rel, 4), "within": abs(rel) <= tol},
            "by_round": {k: {"reference_MiB": v, "ledger_MiB": round(_mib(ledger["by_round"].get(k, {"alloc": 0})["alloc"]), 1)}
                         for k, v in ref.get("by_round_MiB", {}).items()}}


def main(argv):
    if not argv or argv[0].startswith("--"):
        raise SystemExit(__doc__)
    opt = {}
    for a in argv[1:]:
        k, _, v = a[2:].partition("=")
        opt[k] = v
    led = Ledger(argv[0], subblock=int(opt.get("subblock", SUBBLOCK)), inline_max=int(opt.get("inline-max", INLINE_MAX)),
                 inline_cost=int(opt.get("inline-cost", INLINE_COST)))
    out = led.build()
    rc = 0
    if "reference" in opt:
        ref = json.loads(OR.read_bytes(opt["reference"]))
        out["reference_check"] = compare(out, ref, float(opt.get("tolerance", 0.02)))
        rc = 0 if out["reference_check"]["ok"] else 1
    if "du" in opt:
        out["du_check"] = compare_du(out, opt["du"], float(opt.get("tolerance", 0.02)))
        rc = rc or (0 if out["du_check"]["ok"] else 1)
    if "out" in opt:
        with open(opt["out"], "w") as fh:
            json.dump(out, fh, indent=1)
    t = out["total"]
    print(f"{out['run_dir']}: L = {out['loop']}, N = {out['N']}, {len(out['rounds'])} rounds; apparent {_mib(t['apparent']):,.0f} MiB, "
          f"alloc {_mib(t['alloc']):,.0f} MiB ({out['cost']['manifests_read']} manifests, {out['cost']['stats']} stats incl. "
          f"{out['cost']['directories']} directories, {out['cost']['wall_s']} s)")
    for role, v in out["by_role"].items():
        print(f"  {role:>10}: {_mib(v['alloc']):>10,.1f} MiB alloc  ({_mib(v['apparent']):,.1f} apparent)")
    g = out["groups"]
    print("  groups: " + ", ".join(f"{k} {_mib(v['alloc']):,.0f}" for k, v in g.items()))
    cal = out["calibration"]
    print(f"  allocation model vs st_blocks on the {cal['stat_files']} stat'd files: {cal['model_mismatches']} mismatches")
    sim = out["reclaim_sim"]
    print(f"  reclaim simulation (the rules replayed): peak {_mib(sim['peak_alloc']):,.0f} MiB, end {_mib(sim['end_alloc']):,.0f} MiB "
          f"(open rounds {_mib(sim['open_rounds_alloc']):,.0f})")
    if out["tombstones"]:
        m = out["reclaim_measured"]
        still = sum(t["present"] for t in out["tombstones"].values())
        print(f"  reclaim MEASURED ({len(out['tombstones'])} tombstones, {still} targets still present): retained now "
              f"{_mib(out['retained']['total']['alloc']):,.0f} MiB of {_mib(t['alloc']):,.0f} allocated; peak {_mib(m['peak_alloc']):,.0f} MiB, "
              f"end {_mib(m['end_alloc']):,.0f} MiB")
    if out["closed_bytes_blocks"]:
        bad = [k for k, v in out["closed_bytes_blocks"].items() if not v["equal"]]
        print(f"  CLOSED.json bytes blocks: {len(out['closed_bytes_blocks'])} present, {len(bad)} disagree{(' ' + str(bad)) if bad else ''}")
    if "reference_check" in out:
        c = out["reference_check"]
        for r in c["rows"]:
            print(f"    {r['role']:>10}: ref {r['reference_MiB']:>8,} MiB  ledger {r['ledger_MiB']:>10,.1f}  {r['rel']:+.2%} "
                  f"{'ok' if r['within'] else 'OFF'}{'' if r['gated'] else ' (under 1 % of the total: reported, not gated)'}")
        print(f"  REFERENCE {'OK' if c['ok'] else 'FAIL'}: total ref {c['total']['reference_MiB']:,} MiB, ledger {c['total']['ledger_MiB']:,.1f} "
              f"({c['total']['rel']:+.2%}, tolerance {c['tolerance']:.0%})")
    if "du_check" in out:
        c = out["du_check"]
        for r in c["rows"]:
            print(f"    {r['dir']:>14}: du {r['du_MiB']:>10,.2f} MiB  ledger {r['ledger_MiB']:>10,.2f}  {r['rel']:+.2%} {'ok' if r['within'] else 'OFF'}")
        if c["total"]:
            t_ = c["total"]
            print(f"  DU {'OK' if c['ok'] else 'FAIL'}: total du {t_['du_MiB']:,.2f} MiB, ledger {t_['ledger_MiB']:,.2f} ({t_['rel']:+.2%}, tolerance {c['tolerance']:.0%})")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
