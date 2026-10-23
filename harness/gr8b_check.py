"""gpu_rewrite GR-8b (GR8B_PREREG.md): the end-game's stage checks and the gate's judge.

    python gr8b_check.py fv <closure log> --expect=PASS|REFUSED|MISMATCH
          FV's stage check: the closure's own line decides. PASS: "RECHECK L=..: k/k ... -> PASS"; MISMATCH:
          "RECHECK L=..: ... -> MISMATCH"; REFUSED: "triangle_closure: REFUSED --". Exit 0 iff it is the expected one.
    python gr8b_check.py free <stopped closure json>
          prints the number of free unknowns (0: FV and NF have nothing to re-check)
    python gr8b_check.py nffiles <stopped closure json> <inj_S.tsv> <outdir> <NF-2 run path>
          NF-1 / NF-2's files: clo_S_swapped.json (the wrong split, the same run path: NF-1), clo_S_swapped_nf2.json
          (the same, its run / free_from = <NF-2 run path>: the real NF-2), inj_S_swapped.tsv (the late file's lines
          with the wrong split, for the real NF-2's resume); the change by gr8b_adapt.nf_change
    python gr8b_check.py judge --dir=<gate output dir> --out=<verdict json>
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def fv_outcome(log):
    txt = open(log, errors="replace").read()
    if "triangle_closure: REFUSED --" in txt:
        return "REFUSED"
    m = re.findall(r"RECHECK L=\d+: (\d+)/(\d+) injected free value\(s\) re-derived[^\n]*-> (PASS|MISMATCH)", txt)
    if m:
        k, n, v = m[-1]
        if v == "PASS" and k == n and int(n) > 0:
            return "PASS"
        return "MISMATCH" if v == "MISMATCH" else "OTHER"
    if re.search(r"RECHECK L=\d+: 0/\d+ injected free value\(s\) re-derived, the system is not solved", txt):
        return "MISMATCH"
    return "NONE"


def cmd_fv(argv):
    log = argv[0]
    want = next(a.split("=", 1)[1] for a in argv[1:] if a.startswith("--expect="))
    got = fv_outcome(log)
    print(json.dumps({"fv_check": log, "expect": want, "got": got}))
    return 0 if got == want else 1


def cmd_free(argv):
    cj = json.load(open(argv[0]))
    print(sum(1 for u in cj["unknowns"].values() if u.get("kind") == "free"))
    return 0


def cmd_nffiles(argv):
    from gr8b_adapt import nf_change
    cj_path, inj, outdir, nf2_run = argv[:4]
    cj = json.load(open(cj_path))
    new, how = nf_change(cj)
    a = json.loads(json.dumps(cj))
    for h, v in new.items():
        a["unknowns"][h]["value"] = v
    json.dump(a, open(os.path.join(outdir, "clo_S_swapped.json"), "w"), indent=1)
    b = json.loads(json.dumps(a))
    b["run"] = b["free_from"] = os.path.realpath(nf2_run)
    json.dump(b, open(os.path.join(outdir, "clo_S_swapped_nf2.json"), "w"), indent=1)
    with open(os.path.join(outdir, "inj_S_swapped.tsv"), "w") as fh:
        for ln in open(inj):
            h, v = ln.rstrip("\n").split("\t")
            fh.write(f"{h}\t{new.get(h, v)}\n")
    print(json.dumps({"nf_change": how, "changed": new}))
    return 0


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "judge":
        from gr8b_judge import judge
        return judge(sys.argv[2:])
    fn = {"fv": cmd_fv, "free": cmd_free, "nffiles": cmd_nffiles}.get(cmd)
    if fn is None:
        raise SystemExit(__doc__)
    return fn(sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
