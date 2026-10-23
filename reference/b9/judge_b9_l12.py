"""barren_fibres B-9: the judge of the certified L = 12 --presat run (WP-5 / WP-6), against
evidence/b9_plan/wp4/expected_B9_L12.json (manifest-pinned) and its ERRATA.md. Read-only.

  rg    the resource gate (--stop-after=r0): run.json's identity; exactly round000_d0 and
        round001_r0 CLOSED and no certificate; the d0 and r0 counters EXACT against the census
        numbers; the d0 registered root at N = 32; the r0 AV rows' bytes; the memory kills (every
        shard step's SLURM MaxRSS from an sacct dump, the coordinator's MaxRSS from its
        /usr/bin/time file). Reported: r0's close time against F-5's 7,904 s, the AV collect, the
        B0V spec fetch, B0V's rss and the drivers bytes it read, keys_failed / r0_pulled /
        opened_via_triple.
  full  the resumed run: d0 and r0 adopted (never re-driven), EXACT, CERTIFIED (erratum 1),
        residual 0, the one CLOSED chain (disk = artifact = both certificates), the injection
        (fingerprint, published 2, skipped 2), the closure audit (keys_failed 0, one trailing
        zero-work barrier), the in-run census residue (0 non-DT-less, the DT-less pair, 0 extra,
        positive control), the projection against F-5's emit (identical nonzero sets), and
        K-B9(12) against F-5's wall.
Round 14 (2026-10-01): `full` also binds the stopped artifact to the run (its closed chain a prefix
of the disk's); `rg` fails closed on a numbered sacct step with no MaxRSS (memory_every_step_sampled).
Exit 0 PASS, 1 FAIL, 2 malformed.

Usage:
  judge_b9_l12.py rg   RUN_DIR STOPPED_ARTIFACT RUN_LOG SACCT_TXT COORD_TIME EXPECTED [--out=JSON]
  judge_b9_l12.py full RUN_DIR ARTIFACT STOPPED_ARTIFACT PROJECTION_JSON EXPECTED [--out=JSON]
"""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from b9_run_identities import identities, Malformed      # noqa: E402

KNOWN_FLAGS = {"rulec", "rulec_member", "memprof", "eliminate_each_round", "owner_resident", "inject_values",
               "post_s_sweep", "sweep_sample", "presat", "budget", "sweeps", "exhaust", "presat_audit"}
F5_WALL_S = 81849.6
F5_R0_CLOSE_S = 7904


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_expected(p):
    raw = Path(p).read_bytes()
    man = (Path(p).parent / "MANIFEST_B9_L12.sha256").read_text()
    if hashlib.sha256(raw).hexdigest() not in man:
        raise Malformed("expected_B9_L12.json does not hash to its manifest")
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def flags_ok(rj, exp):
    f = rj["flags"]
    return {
        "flags_known": set(f) <= KNOWN_FLAGS,
        "flags_presat_and_audit": f.get("presat") is True and f.get("presat_audit") is True,
        "flags_budget_0": type(f.get("budget")) is int and f["budget"] == 0,
        "flags_no_sweeps_exhaust": "sweeps" not in f and "exhaust" not in f,
        "flags_post_s_sweep": f.get("post_s_sweep") is True and f.get("sweep_sample") == 0,
        "flags_injection": f.get("inject_values") == exp["launch"]["inject_values"]["fingerprint"],
        "flags_fixed": (f.get("owner_resident") is True and f.get("rulec") is True and f.get("rulec_member") is False
                        and f.get("eliminate_each_round") is False and type(f.get("memprof")) is bool),
        "loop_12": rj.get("loop") == 12,
    }


def closed(run_dir, name):
    return json.loads((Path(run_dir) / name / "CLOSED.json").read_text())


def bound_manifests(rec, step):
    out = []
    for e in (rec.get("attempts") or {}).get(step) or []:
        mp = Path(e["dir"]) / "manifest.json"
        raw = mp.read_bytes()
        if hashlib.sha256(raw).hexdigest() != e["manifest_sha"]:
            raise Malformed(f"{mp} does not hash to its CLOSED binding")
        out.append(json.loads(raw))
    return out


def gib(kb_str):
    m = re.fullmatch(r"([\d.]+)([KMGT]?)", kb_str.strip())
    if not m:
        return None
    v, u = float(m.group(1)), m.group(2)
    return v * {"": 1 / 2 ** 30, "K": 1 / 2 ** 20, "M": 1 / 2 ** 10, "G": 1, "T": 2 ** 10}[u]


def parse_sacct(text):
    """-> ([(step, MaxRSS GiB)], [unsampled steps]) over the NUMBERED steps (job.N). A line keeps
    sacct's '|' separators when the dump has them (the launcher keeps them since round 14);
    otherwise it is whitespace-split, where a blank MaxRSS shifts the next field into its place.
    Either way a numbered step whose MaxRSS is blank or unparseable is UNSAMPLED (round 14,
    finding 6: it was silently skipped, so it could not count toward the memory kill)."""
    steps, unsampled = [], []
    for ln in text.splitlines():
        parts = [x.strip() for x in ln.split("|")] if "|" in ln else ln.split()
        if not parts or not re.fullmatch(r"\d+\.\d+", parts[0]):
            continue
        g = gib(parts[1]) if len(parts) > 1 and parts[1] else None
        if g is None:
            unsampled.append(parts[0])
        else:
            steps.append((parts[0], round(g, 2)))
    return steps, unsampled


def judge_rg(run_dir, stopped_p, log_p, sacct_p, time_p, exp):
    rg = exp["resource_gate"]
    rj = json.loads((Path(run_dir) / "run.json").read_text())
    rounds = sorted(p.name for p in Path(run_dir).iterdir() if re.fullmatch(r"round\d{3}_\w+", p.name))
    d0, r0 = closed(run_dir, "round000_d0"), closed(run_dir, "round001_r0")
    ids = identities(run_dir)
    root = ids["barriers"][0]["roots"]["registered"] if ids["barriers"][0]["roots"] else None
    av = bound_manifests(r0, "AV")
    b0v = bound_manifests(r0, "B0V")
    vrows_bytes = sum(v["bytes"] for m in av for k, v in m["projection"]["roles"].items() if k.endswith(".vrows"))
    comp = [(m["attempt"].get("components") or {}) for m in b0v]
    steps, unsampled = parse_sacct(Path(sacct_p).read_text())
    coord = None
    for ln in Path(time_p).read_text().splitlines():
        if "Maximum resident set size" in ln:
            coord = round(int(ln.split(":")[-1]) / 2 ** 20, 2)
    log = Path(log_p).read_text()
    t = {m.group(1): int(m.group(2)) for m in re.finditer(r"round\d+_(d0|r0): .*\((\d+)s\)", log)}
    merge = json.loads((Path(run_dir) / "round001_r0" / "AV" / "merge.json").read_text())
    c0, c1 = d0["counters"], r0["counters"]
    checks = {
        **flags_ok(rj, exp),
        "stopped_line": "STOPPED after r0" in log,
        "rounds_exactly_d0_r0": rounds == ["round000_d0", "round001_r0"],
        "no_certificate": not any((Path(run_dir) / f).exists() for f in ("CERTIFIED.json", "CORE_CERTIFIED.json")),
        "d0_records": c0["records"] == rg["d0"]["records"],
        "d0_parents": d0.get("d0_parents") == rg["d0"]["d0_parents"],
        "d0_pulled": d0.get("d0_pulled") == rg["d0"]["d0_pulled"],
        "d0_unregistered": d0.get("d0_unregistered") == rg["d0"]["d0_unregistered"],
        "d0_new_nz": c0.get("new_nz") == rg["d0"]["new_nz"] and c0.get("n_registered") == rg["d0"]["n_registered"],
        "d0_registered_root_N32": ids["N"] == 32 and root == rg["d0"]["registered_root_N32"],
        "r0_drivers": r0.get("drivers") == rg["r0"]["drivers"],
        "r0_triples": r0.get("triples") == rg["r0"]["triples"],
        "r0_r0items": r0.get("r0items") == rg["r0"]["r0items"],
        "r0_AV_vrows_bytes": vrows_bytes == rg["r0"]["AV_vrows_bytes"],
        "memory_every_step_sampled": bool(steps) and not unsampled,
        "memory_shard_steps_le_60GiB": bool(steps) and max(g for _s, g in steps) <= rg["memory_kill"]["max_shard_rss_GiB"],
        "memory_coordinator_le_100GiB": coord is not None and coord <= rg["memory_kill"]["coordinator_maxrss_GiB"],
    }
    reported = {
        "r0_closed_s": t.get("r0"), "d0_closed_s": t.get("d0"), "f5_r0_closed_s": F5_R0_CLOSE_S,
        "r0_vs_f5_ratio": round(t["r0"] / F5_R0_CLOSE_S, 3) if t.get("r0") else None,
        "r0_within_1.5x_f5 (predicted)": bool(t.get("r0")) and t["r0"] <= 1.5 * F5_R0_CLOSE_S,
        "AV_collect_s": merge["intervals"]["collect_s"], "AV_shards_s": merge["intervals"]["shards_s"],
        "B0V_spec_fetch_s_max": max((c.get("spec_fetch_s") or 0) for c in comp) if comp else None,
        "B0V_spec_entries_scanned_max": max((c.get("spec_entries_scanned") or 0) for c in comp) if comp else None,
        "B0V_rss_after_work_max_GiB": round(max((c.get("rss_after_work") or 0) for c in comp) / 2 ** 30, 3) if comp else None,
        "keys_failed": r0.get("keys_failed"), "keys_balanced": r0.get("keys_balanced"),
        "r0_pulled": r0.get("r0_pulled"), "opened_via_triple": r0.get("opened_via_triple"),
        "shard_step_maxrss_GiB_top5": sorted(steps, key=lambda x: -x[1])[:5], "coordinator_maxrss_GiB": coord,
        "shard_steps_sampled": len(steps), "shard_steps_unsampled": unsampled[:20],
        "stopped_wall_s": json.loads(Path(stopped_p).read_text()).get("wall_s"),
    }
    return checks, reported


def judge_full(run_dir, art_p, stopped_p, proj_p, exp):
    fr = exp["full_run"]
    a = json.loads(Path(art_p).read_text())
    cert = a["certified"]
    rj = json.loads((Path(run_dir) / "run.json").read_text())
    disk_cert = json.loads((Path(run_dir) / "CERTIFIED.json").read_text())
    ids = identities(run_dir)
    chain = [[b["barrier"], sha256(Path(run_dir) / b["barrier"] / "CLOSED.json")] for b in ids["barriers"]]

    def as_chain(xs):
        return [[c.get("barrier"), c.get("sha")] for c in xs or []]
    census = cert.get("census") or {}
    cj = json.loads(Path(census["out"]).read_text()) if census.get("out") and Path(census["out"]).exists() else {}
    camp = cj.get("campaign") or {}
    proj = json.loads(Path(proj_p).read_text())
    inj = (a.get("inject") or {})
    st = inj.get("stats") or {}
    last = ids["barriers"][-1]
    audit_rec = closed(run_dir, last["barrier"])
    stopped = json.loads(Path(stopped_p).read_text())
    rg_wall = stopped.get("wall_s")
    total = (rg_wall or 0) + (a.get("wall_s") or 0)
    # round 14, finding 3: the stopped artifact is THIS run's -- its closed chain is a prefix of the disk's
    st_chain = as_chain(stopped.get("closed"))
    stopped_ok = (stopped.get("stopped_after") == "r0" and len(st_chain) >= 2
                  and st_chain == chain[:len(st_chain)] and all(x[1] for x in st_chain))
    checks = {
        **flags_ok(rj, exp),
        "adopted_d0_r0": {"round000_d0", "round001_r0"} <= set(a.get("adopted") or []),
        "stopped_artifact_is_this_run": stopped_ok,
        "certified": cert.get("kind") == "CERTIFIED",
        "residual_nonzero_0": (cert.get("counters") or {}).get("residual_nonzero") == 0,
        "chain_disk_eq_artifact": as_chain(a.get("closed")) == chain and bool(chain),
        "chain_disk_eq_certs": as_chain(cert.get("closed_chain")) == chain == as_chain(disk_cert.get("closed_chain")),
        "certificate_on_disk_agrees": all(disk_cert.get(k) == cert.get(k) for k in ("kind", "shas", "counters", "census")),
        "inject_fingerprint": inj.get("fingerprint") == exp["launch"]["inject_values"]["fingerprint"],
        "inject_published_2_skipped_2": st.get("published") == 2 and st.get("skipped_undiscovered") == 2,
        "audit_last_barrier": last["tag"] == "audit" and last["records"] == 0 and audit_rec.get("zero_work") is True,
        "audit_keys_failed_0": (a.get("presat_audit") or {}).get("keys_failed") == 0
                               and (audit_rec.get("audit") or {}).get("keys_failed") == 0,
        "census_ok_in_run": census.get("ok") is True,
        "census_residue": camp.get("dataset_nonzero_not_in_campaign") == 0
                          and camp.get("dataset_nonzero_not_in_campaign_dtless") == 2
                          and camp.get("campaign_nonzero_not_in_dataset") == 0
                          and {m["digest"] for m in camp.get("missing_list") or []}
                          == {"1a4288ab6ca6491056e7cfa7bee30870", "5f51da708477c34e30c5a94156be7df9"},
        "census_positive_control": (cj.get("positive_control") or {}).get("detected") is True
                                   and cj.get("reproduces_published") is True,
        "nonzero_rows_35503733": camp.get("emit_nonzero") == 35503733,
        "projection_identical_nonzero": proj.get("ok") is True and proj.get("value_diff") == 0
                                        and proj.get("only_ref_nonzero") == 0 and proj.get("only_run_nonzero") == 0,
        "K_B9_12_ge_15pct": bool(rg_wall) and (F5_WALL_S - total) / F5_WALL_S >= 0.15,
    }
    reported = {
        "opened_records": (cert.get("counters") or {}).get("records"), "f5_opened_records": 594770539,
        "opened_ratio": round(cert["counters"]["records"] / 594770539, 4) if cert.get("counters") else None,
        "wall_rg_s": rg_wall, "wall_resume_s": a.get("wall_s"), "wall_total_s": total, "f5_wall_s": F5_WALL_S,
        "K_B9_12_pct": round(100 * (total - F5_WALL_S) / F5_WALL_S, 1) if rg_wall else None,
        "phase_P": a.get("post_s"), "audit": a.get("presat_audit"), "shas": cert.get("shas"),
        "census_verdict": census.get("verdict"), "projection_status_diff": proj.get("status_diff"),
    }
    return checks, reported


def main(argv):
    opts = dict(x.split("=", 1) for x in argv if x.startswith("--") and "=" in x)
    pos = [x for x in argv if not x.startswith("--")]
    try:
        if pos and pos[0] == "rg" and len(pos) == 7:
            exp, esha = load_expected(pos[6])
            checks, rep = judge_rg(*pos[1:6], exp)
        elif pos and pos[0] == "full" and len(pos) == 6:
            exp, esha = load_expected(pos[5])
            checks, rep = judge_full(*pos[1:5], exp)
        else:
            print(__doc__)
            return 2
    except (OSError, ValueError, KeyError, Malformed) as e:
        print(f"MALFORMED: {e}")
        return 2
    rec = {"mode": pos[0], "argv": pos[1:], "expected_sha256": esha, "judge_sha256": sha256(__file__),
           "checks": checks, "reported": rep, "PASS": all(checks.values())}
    if "--out" in opts:
        Path(opts["--out"]).write_text(json.dumps(rec, indent=1, default=str))
    print(("PASS " if rec["PASS"] else "FAIL ") + json.dumps(checks))
    print("reported: " + json.dumps(rep, default=str))
    return 0 if rec["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
