"""barren_fibres B-9 judge, revision 6 (B-9 WP-3, 2026-09-30).

Revision 5 plus the closure audit (--presat-audit, expected_WP3.json):
  --audit=on|off (default off) is given by the GATE, never read from the run.
  on:  run.json flags presat_audit: true; the LAST closed barrier is tagged
       'audit', with records 0 and no K (roots null), and its CLOSED record's
       audit.keys_failed = 0; every barrier before it equals the prediction;
       the artifact's presat_audit.keys_failed = 0.
  off: no presat_audit flag and no barrier tagged 'audit' (revision 5's
       checks exactly).
Everything else is revision 5 (judge_b9_v5.py): one CLOSED chain -- disk,
artifact and both certificates as (barrier, sha) -- the whole run.json flag
set (an unknown flag is a FAIL), and revision 4's per-barrier identities,
final opened count, system_sha, CERTIFIED, census OK, residual_nonzero 0.
Fail-closed: exit 0 PASS, 1 FAIL, 2 malformed input.

Usage: judge_b9_v6.py POLICY ARTIFACT RUN_DIR PREDICTION [--audit=on|off] [--manifest=M] [--out=JSON]
"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from b9_run_identities import identities, Malformed      # noqa: E402

DEFAULT_MANIFEST = HERE / "wp1v3" / "MANIFEST_v3.sha256"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pinned(pred_path, manifest):
    want = {}
    for line in Path(manifest).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        h, name = line.split(None, 1)
        want[Path(name.strip()).name] = h
    name = Path(pred_path).name
    if name not in want:
        raise Malformed(f"{name} is not pinned in {manifest}")
    if sha256(pred_path) != want[name]:
        raise Malformed(f"{name} does not hash to its pinned sha256 in {manifest}")
    return want[name]


def chain_named(run_dir):
    """[barrier, sha256] of every round*/CLOSED.json of RUN_DIR, in index order
    (what the artifact's `closed[i]` and a certificate's `closed_chain[i]`
    record)."""
    run_dir = Path(run_dir)
    names = sorted((int(m.group(1)), n) for n in os.listdir(run_dir)
                   if (m := re.match(r"^round(\d{3})_\w+$", n)) and (run_dir / n / "CLOSED.json").is_file())
    return [[n, sha256(run_dir / n / "CLOSED.json")] for _i, n in names]


def as_chain(entries):
    return [[c.get("barrier"), c.get("sha")] for c in entries or []]


# run.json flags: the keys the owner pipeline writes (owner_pipeline.OwnerRun), and
# the ones present only when not at their default
KNOWN_FLAGS = frozenset(("rulec", "rulec_member", "memprof", "eliminate_each_round", "owner_resident",
                         "inject_values", "post_s_sweep", "sweep_sample", "presat", "budget", "sweeps",
                         "exhaust", "presat_audit"))


def flag_checks(flags, policy, pred, audit=False):
    b, s_, ex = int(pred["budget"]), int(pred.get("sweeps", 1)), bool(pred.get("exhaust", False))
    return {
        "run_json_flags_known": set(flags) <= KNOWN_FLAGS,
        "run_json_presat": (flags.get("presat") is True) == (policy == "owner_presat_d0")
                           and ("presat" not in flags or flags["presat"] is True),
        "run_json_budget": (("budget" not in flags) if b == 1
                            else (type(flags.get("budget")) is int and flags["budget"] == b)),
        "run_json_sweeps": (("sweeps" not in flags) if s_ == 1
                            else (type(flags.get("sweeps")) is int and flags["sweeps"] == s_)),
        "run_json_exhaust": (flags.get("exhaust") is True) if ex else ("exhaust" not in flags),
        "run_json_presat_audit": (flags.get("presat_audit") is True) if audit else ("presat_audit" not in flags),
        "run_json_sweep_sample": type(flags.get("sweep_sample")) is int
                                 and flags["sweep_sample"] == int(pred["sweep_sample"]),
        "run_json_post_s_sweep": flags.get("post_s_sweep") is True,
        "run_json_fixed": (flags.get("owner_resident") is True and flags.get("rulec") is True
                           and flags.get("rulec_member") is False and flags.get("eliminate_each_round") is False
                           and "inject_values" in flags and flags["inject_values"] is None
                           and type(flags.get("memprof")) is bool),
    }


def argv_opt(argv, key, default):
    for a in argv or []:
        m = re.fullmatch(rf"--{key}=(.*)", str(a))
        if m:
            return m.group(1)
    return default


def main(argv):
    opts = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in argv if a.startswith("--") and "=" in a}
    pos = [a for a in argv if not a.startswith("--")]
    if len(pos) != 4 or pos[0] not in ("std", "owner_presat_d0"):
        print(__doc__)
        return 2
    policy, art_p, run_dir, pred_p = pos
    manifest = opts.get("--manifest", str(DEFAULT_MANIFEST))
    if opts.get("--audit", "off") not in ("on", "off"):
        print("MALFORMED: --audit=on|off")
        return 2
    audit = opts.get("--audit", "off") == "on"
    try:
        pin = pinned(pred_p, manifest)
        pred_all = json.loads(Path(pred_p).read_text())
        pred = pred_all["policies"][policy]
        a = json.loads(Path(art_p).read_text())
        cert = a["certified"]
        ids = identities(run_dir)
        rj = json.loads((Path(run_dir) / "run.json").read_text())
        flags = rj["flags"]
        disk_cert = json.loads((Path(run_dir) / "CERTIFIED.json").read_text())
        chain = chain_named(run_dir)
    except (OSError, ValueError, KeyError, Malformed) as e:
        print(f"MALFORMED: {e}")
        return 2
    N = str(ids["N"])
    if N not in [str(x) for x in pred.get("owners", [])]:
        print(f"MALFORMED: the prediction has no roots for N = {N}")
        return 2
    argv_run = (a.get("provenance") or {}).get("argv") or []
    real = [[b["tag"], b["records"], b["roots"]] for b in ids["barriers"]]
    # revision 6: the closure audit is ONE trailing zero-work barrier, present iff the gate expects it
    audit_tags = [i for i, b in enumerate(real) if b[0] == "audit"]
    audit_rec = None
    if audit:
        audit_ok = audit_tags == [len(real) - 1] and real[-1][1] == 0 and real[-1][2] is None
        if audit_ok:
            try:
                audit_rec = json.loads((Path(run_dir) / ids["barriers"][-1]["barrier"] / "CLOSED.json").read_text())
            except (OSError, ValueError) as e:
                print(f"MALFORMED: {e}")
                return 2
        real = real[:-1] if audit_ok else real
    else:
        audit_ok = not audit_tags
    want = [[b["tag"], b["records"], None if b["roots"] is None else {r: v[N] for r, v in b["roots"].items()}]
            for b in pred["barriers"]]
    diffs = [i for i, (x, y) in enumerate(zip(real, want)) if x != y]
    checks = {
        "certified": cert.get("kind") in ("CERTIFIED", "CORE_CERTIFIED"),
        "census_ok": bool((cert.get("census") or {}).get("ok")),
        "residual_nonzero_0": (cert.get("counters") or {}).get("residual_nonzero") == 0,
        "loop_matches": a.get("loop") == pred_all.get("loop"),
        "presat_flag": (a.get("presat") is True) == (policy == "owner_presat_d0"),
        "budget_matches": int(argv_opt(argv_run, "budget", 1)) == int(pred["budget"]),
        "sweep_sample_matches": int(a.get("sweep_sample") or 0) == int(pred["sweep_sample"]),
        # revision 4: the artifact is THIS run directory's, and its configuration is the run's identity;
        # revision 5: ONE chain -- disk, artifact, and both certificates -- as (barrier, sha)
        "artifact_chain_is_run_dir_chain": as_chain(a.get("closed")) == chain and bool(chain),
        "certificate_chain_is_run_dir_chain": as_chain(cert.get("closed_chain")) == chain,
        "disk_certificate_chain_is_run_dir_chain": as_chain(disk_cert.get("closed_chain")) == chain,
        "certificate_on_disk_agrees": all(disk_cert.get(k) == cert.get(k)
                                          for k in ("kind", "shas", "closed_chain", "counters", "census")),
        **flag_checks(flags, policy, pred, audit),
        "audit_barrier_as_expected": audit_ok,
        **({"audit_closed_keys_failed_0": bool(audit_rec) and audit_rec.get("zero_work") is True
                                          and (audit_rec.get("audit") or {}).get("keys_failed") == 0
                                          and audit_rec.get("keys_failed") == 0,
            "artifact_audit_keys_failed_0": (a.get("presat_audit") or {}).get("keys_failed") == 0}
           if audit else {"artifact_has_no_audit": "presat_audit" not in a}),
        "run_json_loop": rj.get("loop") == pred_all.get("loop") == a.get("loop"),
        "n_barriers_equal": len(real) == len(want),
        "barrier_identities_equal": len(real) == len(want) and not diffs,
        "opened_equal": int(cert["counters"]["records"]) == int(pred["opened"]),
        "system_sha_equal": cert["shas"]["system"] == pred["system_sha"],
    }
    rec = {"policy": policy, "audit_expected": audit, "artifact": art_p, "artifact_sha256": sha256(art_p), "run_dir": run_dir,
           "prediction": pred_p, "prediction_sha256": pin, "manifest": manifest,
           "manifest_sha256": sha256(manifest), "judge_sha256": sha256(__file__), "N": ids["N"],
           "checks": checks, "first_diffs": [{"i": i, "real": real[i], "pred": want[i]} for i in diffs[:3]],
           "PASS": all(checks.values())}
    if "--out" in opts:
        Path(opts["--out"]).write_text(json.dumps(rec, indent=1))
    print(("PASS" if rec["PASS"] else "FAIL") + " " + json.dumps(checks))
    return 0 if rec["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
