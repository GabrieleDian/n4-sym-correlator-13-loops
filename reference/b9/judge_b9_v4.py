"""barren_fibres B-9 judge, revision 4 (B-9 plan WP-1, 2026-09-30).

Revision 3 (round-12 fixes S4 and S7) plus the BINDINGS the planning round
found missing (evidence/b9_plan/COMPARISON.md; the review's package 3):
  * the artifact belongs to the run directory it is judged with: the
    artifact's CLOSED shas equal sha256 of the run directory's own
    round*/CLOSED.json files, in index order, and the certificate on disk
    (CERTIFIED.json) agrees with the artifact's on kind, shas, closed_chain,
    counters and census;
  * the configuration is read from the run's own run.json (the identity a
    resume is compared against), not only from the invocation's argv:
    `presat` present iff the policy is owner_presat_d0; the budget
    (flags.budget, absent = the default 1) equal to the prediction's AND to
    the argv's; sweep_sample and post_s_sweep equal to the prediction's; the
    loop equal to the prediction's.
A run made before WP-1 carries no `budget` in run.json, so a budget-0 run of
that code FAILS here by design; such runs were judged by revision 3.

Revision 3's checks are unchanged: barrier by barrier the tag, the fresh
records and the opened / registered / dropped roots (from the run's K
manifests, `b9_run_identities.py`, at the run's owner count N); the final
opened count and system_sha; CERTIFIED, the census OK, residual_nonzero 0.
The prediction must hash to its entry in MANIFEST_v3.sha256 (or in a
manifest given with --manifest=, e.g. a sealed gate directory's copy).
Fail-closed: exit 0 PASS, 1 FAIL, 2 malformed input.

Usage: judge_b9_v4.py POLICY ARTIFACT RUN_DIR PREDICTION [--manifest=M] [--out=JSON]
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


def chain_shas(run_dir):
    """sha256 of every round*/CLOSED.json of RUN_DIR, in index order (what the
    artifact's `closed[i].sha` records)."""
    run_dir = Path(run_dir)
    names = sorted((int(m.group(1)), n) for n in os.listdir(run_dir)
                   if (m := re.match(r"^round(\d{3})_\w+$", n)) and (run_dir / n / "CLOSED.json").is_file())
    return [sha256(run_dir / n / "CLOSED.json") for _i, n in names]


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
        chain = chain_shas(run_dir)
    except (OSError, ValueError, KeyError, Malformed) as e:
        print(f"MALFORMED: {e}")
        return 2
    N = str(ids["N"])
    if N not in [str(x) for x in pred.get("owners", [])]:
        print(f"MALFORMED: the prediction has no roots for N = {N}")
        return 2
    argv_run = (a.get("provenance") or {}).get("argv") or []
    real = [[b["tag"], b["records"], b["roots"]] for b in ids["barriers"]]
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
        # revision 4: the artifact is THIS run directory's, and its configuration is the run's identity
        "artifact_chain_is_run_dir_chain": [c.get("sha") for c in a.get("closed") or []] == chain and bool(chain),
        "certificate_on_disk_agrees": all(disk_cert.get(k) == cert.get(k)
                                          for k in ("kind", "shas", "closed_chain", "counters", "census")),
        "run_json_presat": (flags.get("presat") is True) == (policy == "owner_presat_d0"),
        "run_json_budget": int(flags.get("budget", 1)) == int(pred["budget"]) == int(argv_opt(argv_run, "budget", 1)),
        "run_json_sweep_sample": int(flags.get("sweep_sample") or 0) == int(pred["sweep_sample"]),
        "run_json_post_s_sweep": flags.get("post_s_sweep") is True,
        "run_json_loop": rj.get("loop") == pred_all.get("loop") == a.get("loop"),
        "n_barriers_equal": len(real) == len(want),
        "barrier_identities_equal": len(real) == len(want) and not diffs,
        "opened_equal": int(cert["counters"]["records"]) == int(pred["opened"]),
        "system_sha_equal": cert["shas"]["system"] == pred["system_sha"],
    }
    rec = {"policy": policy, "artifact": art_p, "artifact_sha256": sha256(art_p), "run_dir": run_dir,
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
