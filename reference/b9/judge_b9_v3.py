"""barren_fibres B-9 judge, revision 3 (round-12 fixes S4 and S7, 2026-09-29).

One owner-resident leg against its FROZEN v3 prediction
(`scripts/probe_b9_predict_v3.py`), BARRIER BY BARRIER, on:
  * the tag and the fresh records;
  * the state identities opened_root / registered_root / dropped_root,
    read from the run's own K manifests (`b9_run_identities.py`) and
    compared at the run's owner count N;
  * the final opened count and system_sha;
  * CERTIFIED, the census OK, residual_nonzero 0;
  * the configuration: `presat` present iff the policy is owner_presat_d0,
    and --budget and --sweep-sample equal to the prediction's.
The prediction must hash to its entry in MANIFEST_v3.sha256 (or in a
manifest given with --manifest=, e.g. a sealed gate directory's copy).
Fail-closed: exit 0 PASS, 1 FAIL, 2 malformed input.

Usage: judge_b9_v3.py POLICY ARTIFACT RUN_DIR PREDICTION [--manifest=M] [--out=JSON]
"""
import hashlib
import json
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
