"""gpu_rewrite GR-11 (GR11_PREREG.md): the new stages' checks and the judges.

    python gr11_check.py dtless <dtless_final.json>
          dtlessF's check: the system consistent and every DT-less unknown it reaches determined. Exit 0 iff so.
    python gr11_check.py tri <pltri json> <gr9_dtless json> [<dtless json>]
          trifinal's check: no site sees a parameter, and every violation is a DT-less equation closed by its values
          (gr9_dtless.py's all_match_and_close), the reconciliation made from these inputs. Exit 0 iff so.
    python gr11_check.py l13 --dir=<the end-game directory, $D> --out=<verdict json> [--since=<ISO time>]
          the L = 13 verdict: PASS / PARTIAL / FAIL by the pre-registered rule, and the reported items
"""
import json
import os
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GIB = 1 << 30


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def text(p):
    return open(p, errors="replace").read()


def check(c, name, fn):
    try:
        c[name] = bool(fn())
    except Exception as err:  # noqa: BLE001
        c[name] = False
        c[name + "_text"] = f"{type(err).__name__}: {err}"


def ok_of(c):
    return all(v for k, v in c.items() if not k.endswith("_text"))


def dtless_ok(j):
    s = j["system"]
    return (not s["inconsistent"]) and len(s["determined_dtless"]) == j["n_dtless_unknowns"]


def cmd_dtless(argv):
    j = json.load(open(argv[0]))
    ok = dtless_ok(j)
    print(json.dumps({"dtless_check": argv[0], "candidates": j["n_candidates"], "unknowns": j["n_dtless_unknowns"],
                      "equations": j["n_equations"], "rank": j["system"]["rank"], "inconsistent": j["system"]["inconsistent"],
                      "determined": j["system"]["determined_dtless"], "ok": ok}))
    return 0 if ok else 1


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def tri_ok(p, q, p_path, g_path=None):
    """pltri's report sees no family parameter, and the DT-less reconciliation closes every violation and was made from
    this very report (and, given, this DT-less file): a reconciliation of another report is refused."""
    inp = q.get("inputs") or {}
    return (p["seeing"] == 0 and q["all_match_and_close"] and q["violations_outside"] == 0
            and inp.get("l13_sha256") == sha256_file(p_path)
            and (g_path is None or inp.get("gr8j_sha256") == sha256_file(g_path)))


def cmd_tri(argv):
    p, q = json.load(open(argv[0])), json.load(open(argv[1]))
    ok = tri_ok(p, q, argv[0], argv[2] if len(argv) > 2 else None)
    print(json.dumps({"tri_check": argv[0], "sites": p["sites"], "violations": p["violations"], "seeing": p["seeing"],
                      "violations_at_dtless_sites": q["violations_at_gr8j_sites"], "violations_outside": q["violations_outside"],
                      "all_match_and_close": q["all_match_and_close"], "table_sha256": p["table_sha256"], "ok": ok}))
    return 0 if ok else 1


def steps(d):
    out = {}
    for x in jl(f"{d}/steps.jsonl"):
        out.setdefault(x["step"], []).append(x)
    return out


def done(d):
    return set(text(f"{d}/stages.done").split())


def summary_ok(s):
    return s["audit_failed"] == 0 and s["hash_collisions"] == 0 and not any(s["errors"]) and s["graphs_not_in_dataset"] == 0


# ------------------------------------------------------------------ the L = 11 gate


# ------------------------------------------------------------------ the L = 13 verdict

def cmd_l13(argv):
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    D = o["dir"]
    st = steps(D); dn = done(D)
    a = {}
    fs = lambda: json.load(open(f"{D}/famS.json"))  # noqa: E731
    check(a, "famS", lambda: fs()["entries"] == 1238225 and fs()["kinds"] == {"1": 1238225}
          and fs()["digests_recomputed_equal"] == 1238225 and fs()["V_equal"] == 1238225 and not fs()["known_ok"]
          and fs()["nonzero"] == {"large": 1208017, "small": 64, "all": 1208081} and fs()["zero"] == 30144
          and fs()["s_large"] == "-1/2" and fs()["s_small"] == "-7/4")
    check(a, "nfmut", lambda: st["eg.nfmut"][-1]["exit"] == 3 and "nfmut" in dn
          and "would have every member valued with a residual of" in text(f"{D}/plrun.nfmut.log")
          and text(f"{D}/nfmut_ckpt_before.txt") == text(f"{D}/nfmut_ckpt_after.txt"))
    lr = lambda: text(f"{D}/plrun.resume.log")  # noqa: E731
    check(a, "late_dry_run", lambda: "late inject: dry run: 1238225 pairs, 1238225 to publish, 0 equal repeats, 0 undiscovered"
          in lr() and "undetermined 1238225 -> 0" in lr())
    check(a, "late_run_end", lambda: "P(L) RUN END" in lr() and summary_ok(json.load(open(f"{D}/plrun/summary.json"))))
    check(a, "cert", lambda: json.load(open(f"{D}/cert.json"))["verdict"] == "PASS")
    check(a, "dtlessF", lambda: dtless_ok(json.load(open(f"{D}/dtless_final.json"))))
    check(a, "trifinal", lambda: tri_ok(json.load(open(f"{D}/tri_final.json")), json.load(open(f"{D}/tri_final_dtless.json")),
                                        f"{D}/tri_final.json", f"{D}/dtless_final.json"))
    fc = lambda: json.load(open(f"{D}/famcheck.json"))  # noqa: E731
    check(a, "famcheck", lambda: fc()["verdict"] == "PASS" and fc()["equal"] == 1238225 and fc()["barrier_rows"] == 1238225
          and fc()["barrier_values_multiset_equal"])
    check(a, "stages_done", lambda: {"famS", "nfmut", "cleanS", "late", "cert", "cleanck", "adaptF", "dtlessF", "trifinal",
                                     "famcheck", "cleanrecs"} <= dn)
    gated = ok_of(a)

    # reported: the dry run's parked records, Phase P, the DT-less graphs, the triangle sites, memory, disk
    rep = {}
    m = re.search(r"late inject: dry run: [^\n]*?(\d+) of (\d+) parked record\(s\) closed by it", lr() if os.path.exists(f"{D}/plrun.resume.log") else "")
    rep["parked_closed"] = [int(m.group(1)), int(m.group(2))] if m else None
    bl = jl(f"{D}/plrun/barriers.jsonl")
    k = next((i for i, x in enumerate(bl) if x.get("tag") == "inj"), None)
    rep["phase_P"] = [{f: x.get(f) for f in ("barrier", "tag", "drivers", "keys", "failed", "records", "new_graphs", "new_nz",
                                             "new_unknown", "valued")} for x in (bl[k:] if k is not None else [])]
    rep["phase_P_new_nonzero"] = sum((x.get("new_nz") or 0) for x in (bl[k + 1:] if k is not None else []))
    rep["gr10_inputs_unchanged"] = rep["phase_P_new_nonzero"] == 0
    try:
        s = json.load(open(f"{D}/plrun/summary.json"))
        rep["final"] = {f: s.get(f) for f in ("nonzero", "registered", "discovered", "records", "barriers")}
    except Exception:  # noqa: BLE001
        rep["final"] = None
    try:
        dt = json.load(open(f"{D}/dtless_final.json"))
        rep["dtless"] = {"determined": dt["system"]["determined_dtless"], "equations": dt["n_equations"],
                         "equal_to_gr8j": dt["system"]["determined_dtless"] == {"0772ad1e1057b34c420e3b8cfd9bf511": "3/4",
                                                                                "27554eb464d76784d814c96bd0829d6c": "4",
                                                                                "b5bb9e6f6d0238a39169f3dc0c48be86": "-15/4"}
                         and dt["n_equations"] == 11}
    except Exception:  # noqa: BLE001
        rep["dtless"] = None
    try:
        p = json.load(open(f"{D}/tri_final.json"))
        rep["tri"] = {"sites": p["sites"], "violations": p["violations"], "seeing": p["seeing"],
                      "as_predicted": p["sites"] <= 1561717962 and p["violations"] == 11,   # (Amendment 1, item 3)
                      "maxrss_gib": max(w["maxrss_gib"] for w in p["walls"])}
    except Exception:  # noqa: BLE001
        rep["tri"] = None
    # memory: plrun's anonymous peak per stage line of the late resume (chunks.jsonl, after the injection barrier's first line)
    try:
        ch = jl(f"{D}/plrun/chunks.jsonl")
        b0 = bl[k]["barrier"] if k is not None else None
        anon = [x.get("stage_anon_hwm_kb") or 0 for x in ch if b0 is not None and (x.get("barrier") or 0) >= b0]
        rep["plrun_anon_peak_gib"] = round(max(anon) * 1024 / GIB, 1) if anon else None
    except Exception:  # noqa: BLE001
        rep["plrun_anon_peak_gib"] = None
    try:   # the apparent sizes after each stage (reported)
        dk = jl(f"{D}/disk.jsonl")
        peak = max(sum(v for n, v in x["items"].items() if "/" not in n) for x in dk)
        rep["run_dir_apparent_peak_tb"] = round(peak / 1e12, 3)
    except Exception:  # noqa: BLE001
        rep["run_dir_apparent_peak_tb"] = None
    try:   # (Amendment 1, item 2) the judged figure: real blocks, monitor.jsonl's run_kb (du -sk every 15 minutes)
        mon = jl(f"{D}/monitor.jsonl")
        # the samples from --since on (the paper's run: --since=2026-10-19T09:02, the end-game link's start); all by default
        t0 = min(x["t"] for x in mon if x["t"] >= o.get("since", ""))
        rep["run_dir_peak_tb"] = round(max(x["run_kb"] for x in mon if x["t"] >= t0) * 1024 / 1e12, 3)
    except Exception:  # noqa: BLE001
        rep["run_dir_peak_tb"] = None
    mem_ok = rep["plrun_anon_peak_gib"] is not None and rep["plrun_anon_peak_gib"] <= 631
    disk_ok = rep["run_dir_peak_tb"] is not None and rep["run_dir_peak_tb"] <= 0.80
    new_nz_ok = rep["phase_P_new_nonzero"] == 0          # (Amendment 1, item 1) else PARTIAL, the label held
    verdict = "FAIL" if not gated else ("PASS" if mem_ok and disk_ok and new_nz_ok else "PARTIAL")
    label = "CORE_CERTIFIED" if gated and new_nz_ok else ("held: GR-10 / GR-10b to be re-run on the completed vector"
                                                          if gated else "none")
    json.dump({"programme": "gpu_rewrite GR-11 L = 13 verdict", "dir": D, "gated": a, "gated_ok": gated,
               "memory_ok": mem_ok, "disk_ok": disk_ok, "phase_P_no_new_nonzero": new_nz_ok, "label": label,
               "reported": rep, "verdict": verdict}, open(o["out"], "w"), indent=1)
    print(json.dumps({"gated_ok": gated, "memory_ok": mem_ok, "disk_ok": disk_ok, "phase_P_no_new_nonzero": new_nz_ok}),
          "->", verdict, "| label:", label)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    cmds = {"dtless": cmd_dtless, "tri": cmd_tri, "l13": cmd_l13}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    sys.exit(cmds[sys.argv[1]](sys.argv[2:]))
