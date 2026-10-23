#!/usr/bin/env python
"""M12-D.2 gate: diff a SHARDED run's artifact against its single-node
PARITY REFERENCE (the single-node run under BOOTSTRAP_RULES_DEFER_SOLVE=1
with --barrier-shas; since 2026-09-11 the residual solve is a separate opt-in
that is NOT sha-preserving at L = 11, M12D4_PLAN.md section 9) and check the sharded run's own ledger
(scientific_log/loop12_campaign/M12D2_PLAN.md sections 4.1, 4.2, 4.4).

    python scripts/sharded_parity.py <sharded.json> <reference.json>
        [--det=<sharded det dump> --ref-det=<reference det dump>]
        [--four=system,content,status,values]   the recorded four shas
        [--memprof-ref=<reference.json>]         gate 4's per-step limit
        [--n=<N>]                                expected shard count
        [--resumed]                              the sharded run was resumed
        [--memprof-gate]                         gate the memory criterion (owner-approved)
        [--legacy-mode=step0|step1]              REQUIRED for artifacts written before
                                                 2026-09-16, which declare neither `step1`
                                                 nor `shard_format_version`; never guessed

Exit 0 only if every check passes; every failed check is printed. Nothing
here recomputes a sha -- it compares what the runs wrote.
"""
import json
import re
import sys
from pathlib import Path

FOUR = ("system_sha", "content_sha", "status_sha", "final_values_sha")


def _roles_for(kind, n, step1):
    """Duplicated from sharded.roles_for ON PURPOSE (the checker's own
    statement of the contract -- it must not import the thing it checks).

    M12-D.6 step 1 adds the `checked` and `proposals` roles, and since
    2026-09-16 it is an OPT-IN (default off), so the expected role list
    depends on the mode. The checker does NOT read the flag from its own
    environment -- that would let a mis-set shell pass a run that used the
    other layout. It takes `step1` from the ARTIFACT's recorded
    `format_version` (2 = step-1 roles, 3 = step-0 roles), which is the
    run's own declaration of what it wrote."""
    if kind == "pull":
        base = ([f"to{o}.records" for o in range(n)]
                + [f"to{o}.inserts" for o in range(n)])
        return (base + [f"to{o}.checked" for o in range(n)]
                + [f"to{o}.proposals" for o in range(n)]) if step1 else base
    if kind == "survey":
        return [f"to{o}.triples" for o in range(n)]
    if kind == "open":
        base = ["records.bin"] + [f"to{o}.inserts" for o in range(n)]
        return base + ["checked.bin", "proposals.bin"] if step1 else base
    return None


_FORMAT_STEP1 = {2: True, 3: False, 4: True, 5: False, 6: True, 7: False, 8: True, 9: False,
                 10: True, 11: False}   # format -> mode
#                (4 / 5: compact specs, l13_memory M-5; 6 / 7: the 40-byte vrow, M-4; 8 / 9: records, M-6a;
#                 10 / 11: n u16, M-6a.1)


def _load(p):
    return json.loads(Path(p).read_text())


# Gate 4's limit (plan section 4.4), RESTATED after the first measurement:
# the pre-registered strict "shard worker <= reference worker" failed at
# L = 8 by 1-3 MiB on every step (9.8 vs 7.1, 25.7 vs 24.9, 5.8 vs 3.3
# MiB ...) -- a fresh interpreter's own baseline, not a copy-on-write
# regression, which is a x5-x50 effect (F8: 19-23 GiB at L = 11). The
# limit applied from the L = 10 job on is reference + this allowance,
# stated here before that job ran (notes.md, M12-D.2).
MEMPROF_ALLOWANCE = 16 << 20


def _short(host):
    return (host or "").split(".")[0]


def _cpu_set(mask):
    out = set()
    for part in (mask or "").split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def d4_columns(sharded):
    """M12-D.4 (plan v3 §1, §2.4): per step, the shards' hosts and CPU
    masks (pairwise disjoint on a node), the start-before-finish check
    (no waves), the launch-to-done and startup/work columns, the
    straggler spread on the end-to-end wall and on work, the
    node-aligned tree-PSS peak per node, and the component rows. Returns
    (failures, rows)."""
    fails, rows = [], []
    sh = sharded.get("sharded") or {}
    for m in sh.get("ledger", []):
        acc = m["accepted"]
        hosts = {}
        starts, dones, l2d, startup, work = [], [], [], [], []
        for i, a in acc.items():
            meta = a.get("meta") or {}
            hosts.setdefault(meta.get("host"), []).append((i, meta.get("cpus_allowed")))
            if meta.get("t_start") is not None:
                starts.append(meta["t_start"]); dones.append(meta["t_done"])
            startup.append(meta.get("startup_s")); work.append(meta.get("work_s"))
            lt = (m.get("launch") or {}).get(i, {})
            l2d.append(lt.get("launch_to_done_s"))
        top = sh.get("launcher")
        if top == "srun" and m.get("launcher") != "srun":
            fails.append(f"{m['step']}: the artifact's launcher is srun but this "
                         f"step's record says {m.get('launcher')!r}")
        if m.get("launcher") == "srun":
            # round 21 HIGH 3: the checker REQUIRES the topology it reports.
            # The allocation record names the job, the coordinator's node
            # and the requested mask size; every attempt that ran -- the
            # accepted ones (manifest) and the killed / crashed ones (their
            # started marker, ledger "attempts") -- must be in that job, on
            # a shard node, with a non-empty mask of the requested size; and
            # two attempts on one node whose execution intervals overlap
            # must not share a CPU (a requeue that starts after the others
            # finished may legitimately reuse their cores).
            alloc = sh.get("allocation") or {}
            need = ("R", "shard_nodes")
            lacking = [k for k in need if alloc.get(k) in (None, "")]
            if lacking:
                fails.append(f"{m['step']}: launcher srun but the allocation "
                             f"record lacks {lacking}")
            # the mask a task can run on has R CPUs -- the requested
            # --cpus-per-task -- whatever the charge: under
            # --threads-per-core=1 SLURM charges R x ThreadsPerCore logical
            # CPUs (`logical_per_step`) but binds the task to one thread
            # per core (job 24644115: masks of 8 on a 16-logical charge)
            lps = alloc.get("R")
            lps_set = set(lps.values()) if isinstance(lps, dict) else {lps}
            # every attempt is bound to the launch that issued it: its job
            # id and the launching coordinator's host. An accepted attempt
            # WITHOUT a launch record was found published on a resume (the
            # crashed allocation launched it, this one consumed it): its
            # job and host are reported, not judged (job 24644167).
            ran = []      # (shard, attempt, host, mask, t_start, t_done, job, launched_by)
            for i, a in acc.items():
                meta = a.get("meta") or {}
                ran.append((i, a.get("attempt"), meta.get("host"),
                            meta.get("cpus_allowed"), meta.get("t_start"),
                            meta.get("t_done"), meta.get("slurm_job"),
                            a.get("launched_by")))
            for i, lst in (m.get("attempts") or {}).items():
                for r in lst or []:
                    if r.get("class") == "done":
                        continue          # its manifest is the accepted entry
                    st = r.get("started")
                    if not st:
                        continue          # never reached the task: a launch failure
                    t_done = (r.get("result") or {}).get("t_done") or r.get("done_wall")
                    ran.append((i, r.get("attempt"), st.get("host"),
                                st.get("cpus_allowed"), st.get("t_start"),
                                t_done, st.get("slurm_job"),
                                {"job_id": r.get("job_id"),
                                 "coordinator_host": r.get("coordinator_host")}))
            if not lacking:
                names = alloc.get("node_names") or []
                K = int(alloc["shard_nodes"])
                for i, a, host, mask, t0, t1, job, lb in ran:
                    who = f"{m['step']}: shard {i} attempt {a}"
                    if lb is None:
                        # round 24 HIGH 2/HIGH 1: every attempt is bound to
                        # its issuance record, resumed ones included
                        fails.append(f"{who} has no launch/issuance record")
                        continue
                    if not host or host == lb.get("coordinator_host"):
                        fails.append(f"{who} ran on {host!r} (the launching "
                                     f"coordinator's node or none)")
                    if job != lb.get("job_id"):
                        fails.append(f"{who} ran in SLURM job {job!r}, its "
                                     f"launch was issued by {lb.get('job_id')!r}")
                    # round 24 HIGH 1: the exact node -- shard i on
                    # node_names[1 + (i mod K)] of the launching allocation
                    exp = lb.get("target_host")
                    if exp is None and names:
                        exp = names[1 + (int(i) % K)] if len(names) > 1 + (int(i) % K) else None
                    # scontrol names nodes by their SHORT name, a task by its
                    # FQDN (job 24647648): compared on the short name
                    if exp is not None and _short(host) != _short(exp):
                        fails.append(f"{who} ran on {host!r}, its launch targeted {exp!r}")
                    cs = _cpu_set(mask)
                    if not cs:
                        fails.append(f"{who} has an empty CPU mask")
                    elif len(cs) not in lps_set:
                        fails.append(f"{who} mask has {len(cs)} CPUs, the step "
                                     f"requested {sorted(lps_set)}")
                hosts_ran = {_short(h) for _i, _a, h, *_r in ran if h}
                if len(hosts_ran) > int(alloc["shard_nodes"]):
                    fails.append(f"{m['step']}: attempts ran on {len(hosts_ran)} "
                                 f"nodes, the allocation has {alloc['shard_nodes']} shard node(s)")
            by_host = {}
            for e in ran:
                by_host.setdefault(e[2], []).append(e)
            for host, lst in by_host.items():
                for x in range(len(lst)):
                    for y in range(x + 1, len(lst)):
                        ex, ey = lst[x], lst[y]
                        if None in (ex[4], ex[5], ey[4], ey[5]):
                            continue
                        overlap = max(ex[4], ey[4]) < min(ex[5], ey[5])
                        if overlap and _cpu_set(ex[3]) & _cpu_set(ey[3]):
                            fails.append(f"{m['step']}: shard {ex[0]} attempt {ex[1]} "
                                         f"and shard {ey[0]} attempt {ey[1]} ran at "
                                         f"the same time on {host} and share CPUs")
            # every first attempt of the barrier started before any
            # finished (no second wave): shard clocks on ONE node are
            # comparable
            first = {i for i, a in acc.items() if a.get("attempt") == 0}
            requeued = sorted(set(acc) - first)
            if requeued:
                print(f"  D4 {m['step']}: shards {requeued} are requeued "
                      f"attempts -- judged on host, job, mask and overlap, "
                      f"not on the wave rule")
            for host, lst in hosts.items():
                ts = [(acc[i]["meta"]["t_start"], acc[i]["meta"]["t_done"]) for i, _ in lst
                      if i in first and acc[i]["meta"].get("t_start") is not None]
                if ts and max(t[0] for t in ts) > min(t[1] for t in ts):
                    fails.append(f"{m['step']}: on {host} a shard started after "
                                 f"another finished (a wave)")
        # node-aligned tree PSS: sum the shards' series per host at 2 s bins
        node_peak = {}
        for host, lst in hosts.items():
            bins = {}
            for i, _ in lst:
                for t, pss, pd, mx, np_ in (acc[i]["meta"].get("memprof") or {}).get("series", []):
                    b = int(t // 2)
                    bins[b] = bins.get(b, 0) + pss
            node_peak[host] = max(bins.values()) if bins else 0
        vals = [v for v in l2d if v is not None]
        w = [v for v in work if v is not None]
        rows.append({"step": m["step"], "hosts": {h: [i for i, _ in l] for h, l in hosts.items()},
                     "launch_to_done_s": vals, "startup_s": startup, "work_s": work,
                     "spread_wall": (max(vals) - min(vals)) / max(vals) if vals and max(vals) else None,
                     "spread_work": (max(w) - min(w)) / max(w) if w and max(w) else None,
                     "node_tree_pss_peak": node_peak,
                     "components": {i: (a.get("meta") or {}).get("components") for i, a in acc.items()},
                     "coordinator_io_delta": m.get("coordinator_io_delta")})
    return fails, rows


def check(sharded, ref, det=None, ref_det=None, four=None, memprof_ref=None,
          n=None, resumed=False, memprof_gate=False, legacy_mode=None):
    """`resumed`: the sharded artifact is a RESUMED run's, whose parity
    record starts at the barrier after the crash; its entries are compared
    by tag and the ledger (rebuilt from disk, so complete) is cross-bound
    to the REFERENCE's barriers (plan section 4.3, leg 2)."""
    fails = []
    ok = lambda c, msg: (fails.append(msg) if not c else None)  # noqa: E731

    # ---- 4.1: the four shas, against the reference and the record
    for k in FOUR:
        ok(sharded.get(k) == ref.get(k),
           f"{k}: sharded {sharded.get(k)} vs reference {ref.get(k)}")
    if four:
        want = dict(zip(FOUR, four))
        for k in FOUR:
            ok(sharded.get(k) == want[k],
               f"{k}: sharded {sharded.get(k)} vs recorded {want[k]}")
    ok(sharded.get("wrong") in (0, None) and sharded.get("unmapped") in (0, None)
       and sharded.get("opened_residual_failures") == 0
       and sharded.get("missing_nonzero_nondtless") in (0, None),
       "EXACT: wrong/unmapped/residual/missing not all 0")
    ok(sharded.get("record_stream") is True and sharded.get("content_sha"),
       "the record stream must be on (content_sha computed)")
    ok(sharded.get("fibres") == ref.get("fibres")
       and sharded.get("opened") == ref.get("opened"),
       f"fibres/opened: {sharded.get('fibres')} {sharded.get('opened')} vs "
       f"{ref.get('fibres')} {ref.get('opened')}")

    # ---- 4.2: the parity record, as a SEQUENCE
    bs, br = sharded.get("barriers") or [], ref.get("barriers") or []
    ok(sharded.get("barrier_shas") and ref.get("barrier_shas"),
       "both runs must carry --barrier-shas")
    if resumed:
        rtags = [b["tag"] for b in br]
        stags = [b["tag"] for b in bs]
        ok(stags and stags == rtags[len(rtags) - len(stags):],
           f"resumed barrier sequence {stags} is not a tail of {rtags}")
        pairs = [(x, next((y for y in br if y["tag"] == x["tag"]), {}))
                 for x in bs]
    else:
        ok([b["tag"] for b in bs] == [b["tag"] for b in br],
           f"barrier sequence: {[b['tag'] for b in bs]} vs "
           f"{[b['tag'] for b in br]}")
        pairs = list(zip(bs, br))
    for x, y in pairs:
        diff = {k: (x.get(k), y.get(k)) for k in set(x) | set(y)
                if x.get(k) != y.get(k)}
        ok(not diff, f"barrier {x.get('tag')}: {diff}")
    # the ledger below is cross-bound to a COMPLETE barrier sequence
    bs_full = br if resumed else bs
    ok(all("next_drivers_sha" in b and "values_sha" in b and
           "status_sha" in b and "blocked_sha" in b for b in bs),
       "a barrier record lacks one of the four parity shas")

    # ---- the determination dumps
    if det is not None and ref_det is not None:
        ok(det.get("entry") == ref_det.get("entry"),
           "det entry differs")
        ok(det.get("rounds") == ref_det.get("rounds"),
           "det rounds differ")
        ok(det.get("final_values_sha") == ref_det.get("final_values_sha"),
           "det final values sha differs")

    # ---- 4.4: the ledger
    sh = sharded.get("sharded")
    ok(sh is not None, "no `sharded` block in the artifact")
    # The SHARD-DIRECTORY layout the run DECLARES (see the artifact comment on
    # `shard_format_version`). Taken from the artifact, never from this
    # process's environment: a mis-set shell must not be able to pass a run
    # that wrote the other layout. Artifacts written before 2026-09-16 carry
    # neither field -- and they are NOT all step-1: those before 38816ec
    # (2026-09-13) are step-0 (review, T1 review, MEDIUM 6: the m12d4f
    # artifacts at 43f0577 carry only step-0 roles). So there is no guess:
    # a legacy artifact needs `--legacy-mode=step0|step1` from the caller,
    # and a declared `step1` must agree with the declared format.
    _step1 = (sh or {}).get("step1")
    _fmt = (sh or {}).get("shard_format_version")
    if _step1 is None and _fmt is not None:
        _step1 = _FORMAT_STEP1.get(_fmt)
        ok(_step1 is not None, f"unknown shard_format_version {_fmt!r}")
    elif _step1 is not None and _fmt is not None:
        ok(_FORMAT_STEP1.get(_fmt) == bool(_step1),
           f"artifact declares step1={_step1!r} but shard_format_version={_fmt!r}")
    if _step1 is not None and legacy_mode is not None:
        # Third reader, LOW 7: a flag given for an artifact that
        # DECLARES its mode must not be silently ignored when they disagree
        ok((legacy_mode == "step1") == bool(_step1),
           f"--legacy-mode={legacy_mode} contradicts the artifact's own "
           f"declaration (step1={_step1!r})")
    if _step1 is None:
        ok(legacy_mode in ("step0", "step1"),
           "the artifact declares neither `step1` nor `shard_format_version` "
           "(written before 2026-09-16); pass --legacy-mode=step0 (before "
           "38816ec, 2026-09-13) or --legacy-mode=step1 -- the checker will "
           "not guess")
        _step1 = legacy_mode == "step1"
    if sh:
        N = n or sh["N"]
        ok(sh["N"] == N, f"N {sh['N']} != {N}")
        ledger = sh["ledger"]
        steps = [m["step"] for m in ledger]
        sweeps = [b["tag"] for b in bs_full if b["tag"].startswith("s")]
        want = ["r0.pull"] + [x for s in sweeps for x in (f"{s}.A", f"{s}.B")]
        ok(steps == want, f"ledger steps {steps} != implied {want}")
        want_keys = {str(i) for i in range(N)}
        for m in ledger:
            ok(m.get("merge_complete") is True,
               f"{m['step']}: merge not complete")
            # finding 3 (round 19): EXACT shard keys 0..N-1 on both the
            # tasks and the accepted attempts, a 64-hex task sha each, and
            # for every attempt EXACTLY the role set its step kind derives
            ok(set(m["accepted"]) == want_keys,
               f"{m['step']}: accepted shards {sorted(m['accepted'])} != "
               f"{sorted(want_keys)}")
            ok(set(m.get("tasks", {})) == want_keys
               and all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
                       for v in m.get("tasks", {}).values()),
               f"{m['step']}: task shas missing or malformed")
            kind = ("pull" if m["step"].endswith(".pull")
                    else "survey" if m["step"].endswith(".A")
                    else "open" if m["step"].endswith(".B") else None)
            want_roles = _roles_for(kind, N, _step1) if kind else None
            ok(want_roles is not None, f"{m['step']}: unknown step kind")
            total = 0
            seen = set()
            for i, a in m["accepted"].items():
                ok(want_roles is not None
                   and sorted(a["roles"]) == sorted(want_roles),
                   f"{m['step']}: shard {i} roles {sorted(a['roles'])} != "
                   f"{want_roles}")
                for role, r in a["roles"].items():
                    ok((i, role) not in seen, f"{m['step']}: role twice")
                    seen.add((i, role))
                    c, acc = r.get("consumed"), r["accepted"]
                    ok(c is not None and (c["sha256"], c["bytes"], c["count"])
                       == (acc["sha256"], acc["bytes"], acc["count"]),
                       f"{m['step']}: shard {i} {role} consumed != accepted")
                    total += acc["bytes"]
            # a PRODUCTIVE step must have moved bytes through the files (a
            # bypass would leave them empty); a dry sweep legitimately
            # routes nothing. Productivity is cross-bound to the barrier
            # record: a sweep's B step absorbs exactly the barrier's
            # `fresh` records, and its A step routes >= that many triples.
            c = m["counters"]
            tag = m["step"].split(".")[0]
            bar = next((b for b in bs_full if b["tag"] == tag), None)
            if m["step"] == "r0.pull":
                ok(bar is not None and c.get("records_absorbed") == bar["fresh"]
                   and total > 0,
                   f"{m['step']}: absorbed {c.get('records_absorbed')} vs "
                   f"barrier fresh {bar and bar['fresh']}, bytes {total}")
            elif m["step"].endswith(".B"):
                ok(bar is not None and c.get("records_absorbed") == bar["fresh"],
                   f"{m['step']}: absorbed {c.get('records_absorbed')} vs "
                   f"barrier fresh {bar and bar['fresh']}")
                ok(bar is None or bar["fresh"] == 0 or total > 0,
                   f"{m['step']}: productive but zero bytes (a bypass?)")
            elif m["step"].endswith(".A"):
                ok(bar is not None and c.get("triples_routed", 0) >= bar["fresh"],
                   f"{m['step']}: routed {c.get('triples_routed')} < barrier "
                   f"fresh {bar and bar['fresh']}")
                ok(c.get("triples_routed", 0) == 0 or total > 0,
                   f"{m['step']}: productive but zero bytes (a bypass?)")
        # G2 / G3a, printed for the notes
        for m in ledger:
            c = m["counters"]
            if "inserts_received" in c:
                print(f"  G2 {m['step']}: inserts {c['inserts_received']}/"
                      f"{c['inserts_accepted']} = "
                      f"{c['duplicate_insert_ratio']}; records "
                      f"{c['records_received']}->{c['records_absorbed']}; "
                      f"G3a merge {m['walls'].get('merge_s')} s, "
                      f"merge+absorb {m['walls'].get('merge_absorb_s')} s, "
                      f"wait {m['walls'].get('wait_s')} s, publish "
                      f"{m['state_publish']}")
            else:
                print(f"  {m['step']}: {c}; wait {m['walls'].get('wait_s')} s")
        if N == 1:
            for m in ledger:
                c = m["counters"]
                if "inserts_received" in c:
                    ok(c["inserts_received"] == c["inserts_accepted"],
                       f"{m['step']}: N = 1 must give ratio 1.0")
        # gate 4: per-step worker private peak against the reference's
        # per-phase one (pull vs r0, A/B vs the sweep)
        if memprof_ref is not None:
            refw = (memprof_ref.get("memprof_workers") or {}).get(
                "worker_max_private_dirty_by_phase") or {}
            mine = sh.get("max_worker_private_dirty_by_step") or {}
            ok(bool(refw) and bool(mine), "memprof figures missing on a side")
            # finding 3 (round 19): an entry for EVERY ledger step, and
            # every accepted attempt sampled at least once with zero
            # unreadable workers
            ok(set(mine) == set(steps),
               f"memprof: steps {sorted(mine)} != ledger steps {steps}")
            for m in ledger:
                for i, a in m["accepted"].items():
                    mp = (a.get("meta") or {}).get("memprof") or {}
                    ok(mp.get("clean_samples", 0) >= 1,
                       f"memprof {m['step']}: shard {i} has no clean sample "
                       f"({mp})")
            for step, v in mine.items():
                ph = "r0" if step.startswith("r0") else step.split(".")[0]
                lim = refw.get(ph)
                if lim is None:
                    fails.append(f"memprof: reference has no phase {ph}")
                    continue
                within = v <= lim + MEMPROF_ALLOWANCE
                # M12-D.4: the amended criterion is REPORTED, and gated
                # only if the caller says the owner approved it
                if memprof_gate:
                    ok(within, f"memprof {step}: shard worker private-dirty "
                               f"{v} > reference {lim} + {MEMPROF_ALLOWANCE} "
                               f"allowance")
                print(f"  memprof {step}: {v / 2**20:.1f} MiB vs reference "
                      f"{lim / 2**20:.1f} MiB (+{MEMPROF_ALLOWANCE >> 20} "
                      f"MiB allowance) {'ok' if within else 'ABOVE'}"
                      + ("" if memprof_gate else "  [reported, not gated: "
                         "amended criterion awaiting the owner]"))
    if sh:
        d4f, rows = d4_columns(sharded)
        fails.extend(d4f)
        for r in rows:
            print(f"  D4 {r['step']}: hosts {r['hosts']} launch->done "
                  f"{[round(x, 1) for x in r['launch_to_done_s']]} s, startup "
                  f"{[round(x, 1) for x in r['startup_s'] if x is not None]} s, work "
                  f"{[round(x, 1) for x in r['work_s'] if x is not None]} s, spread wall "
                  f"{None if r['spread_wall'] is None else round(r['spread_wall'], 3)} work "
                  f"{None if r['spread_work'] is None else round(r['spread_work'], 3)}, node tree-PSS peak "
                  f"{ {h: round(v / 2**30, 2) for h, v in r['node_tree_pss_peak'].items()} } GiB, "
                  f"coordinator io {r['coordinator_io_delta']}")
    return fails


def main(argv):
    pos = [a for a in argv if not a.startswith("--")]
    opt = dict((a[2:].split("=", 1) if "=" in a else (a[2:], "1"))
               for a in argv if a.startswith("--"))
    if len(pos) != 2:
        raise SystemExit(__doc__)
    sharded, ref = _load(pos[0]), _load(pos[1])
    det = _load(opt["det"]) if "det" in opt else None
    ref_det = _load(opt["ref-det"]) if "ref-det" in opt else None
    four = opt["four"].split(",") if "four" in opt else None
    mref = _load(opt["memprof-ref"]) if "memprof-ref" in opt else None
    n = int(opt["n"]) if "n" in opt else None
    fails = check(sharded, ref, det, ref_det, four, mref, n,
                  resumed="resumed" in opt, memprof_gate="memprof-gate" in opt,
                  legacy_mode=opt.get("legacy-mode"))
    for f in fails:
        print("FAIL:", f)
    print("PARITY " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
