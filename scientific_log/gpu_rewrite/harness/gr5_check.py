"""gpu_rewrite GR-5: the shas of one leg, and the judge (GR5_PREREG.md).

    python gr5_check.py shas <outdir> <L> --name=<leg> [--first-exit=N] [--resume-exit=N] [--message=...] ...
        one json line: the leg's emit.bin / records.bin / barriers.jsonl-without-wall sha256 and whether they equal the
        expected ones (absent outputs: present false, match false)
    python gr5_check.py judge --dir=<$S/gr5> --expected=<evidence/gr5/expected_gr5.json>
        G5-a  L<L>/{cpu,gpu}_full: the shas, gr3_check PASS (check_L<L>_<be>_full.json), every pass in one chunk
        G5-b  L<L>/{cpu,gpu}_chunk: the shas, gr3_check PASS, the L = 11 chunk minimums; L11/{cpu,gpu}_p4: the shas
        G5-c  kill/kill.jsonl + kill/kill_gpu.jsonl: every listed leg resumed to the shas
        G5-d  ctl/controls.jsonl: N1-N3 refused, N4 / M1 / M2 caught (non-zero exit or other shas), F1-F3 refused
        G5-e  the GPU chunked legs completed under the 4 GiB cap; the CPU chunked leg at L = 11 <= the RSS bar
"""
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXPECTED = f"{ROOT}/scientific_log/gpu_rewrite/evidence/gr5/expected_gr5.json"


def jl(path):
    return [json.loads(x) for x in open(path) if x.strip()] if os.path.exists(path) else []


def shas(d):
    r = {}
    for f in ("emit.bin", "records.bin"):
        p = f"{d}/{f}"
        if not os.path.exists(p):
            return None
        r[f] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    lines = []
    for x in open(f"{d}/barriers.jsonl"):
        y = json.loads(x)
        y.pop("wall", None)
        lines.append(json.dumps(y, sort_keys=True))
    r["barriers_nowall"] = hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
    return r


def leg_shas(d, L, exp):
    s = shas(d) if os.path.isdir(d) else None
    match = s is not None and all(s[k] == exp["legs"][str(L)][k] for k in s)
    return s, bool(match)


def rss_kb(timefile):
    if not os.path.exists(timefile):
        return None
    m = re.search(r"(\d+) KB max RSS", open(timefile).read())
    return int(m.group(1)) if m else None


def cmd_shas(argv):
    d, L = argv[0], int(argv[1])
    opt = dict(x[2:].split("=", 1) for x in argv[2:] if x.startswith("--"))
    exp = json.load(open(EXPECTED))
    s, match = leg_shas(d, L, exp)
    out = {"name": opt.get("name"), "L": L, "present": s is not None, "match": match, "shas": s}
    for k in ("first-exit", "resume-exit"):
        if k in opt:
            out[k.replace("-", "_")] = int(opt[k])
    for k in ("message", "first-args", "resume-args"):
        if k in opt:
            out[k.replace("-", "_")] = opt[k]
    print(json.dumps(out))


def chunk_lines(d):
    return jl(f"{d}/chunks.jsonl")


def max_call_chunks(lines, tag, pas):
    best = 0
    for x in lines:
        if x.get("tag") == tag and pas in x.get("passes", {}):
            best = max(best, x["passes"][pas]["max_call_chunks"])
    return best


def cmd_judge(argv):
    opt = dict(x[2:].split("=", 1) for x in argv if x.startswith("--"))
    D, exp = opt["dir"], json.load(open(opt["expected"]))
    out = {}
    # G5-a
    ok, res = True, {}
    for L in (8, 9, 10, 11):
        for be in ("cpu", "gpu"):
            d = f"{D}/L{L}/{be}_full"
            s, match = leg_shas(d, L, exp)
            chk = json.load(open(f"{D}/L{L}/check_{be}_full.json")) if os.path.exists(f"{D}/L{L}/check_{be}_full.json") else {}
            lines = chunk_lines(d)
            one = all(v["max_call_chunks"] <= 1 and v["splits"] == 0 for x in lines for v in x.get("passes", {}).values())
            good = match and chk.get("verdict") == "PASS" and bool(lines) and one
            ok &= good
            res[f"L{L}_{be}"] = {"shas_match": match, "gr3_check": chk.get("verdict"), "one_chunk_per_pass": one, "pass": good}
    out["G5-a"] = {"pass": bool(ok), "legs": res}
    # G5-b
    ok, res = True, {}
    mins = exp["chunked"]["min_chunks_L11"]
    for L in (8, 9, 10, 11):
        for be in ("cpu", "gpu"):
            d = f"{D}/L{L}/{be}_chunk"
            s, match = leg_shas(d, L, exp)
            chk = json.load(open(f"{D}/L{L}/check_{be}_chunk.json")) if os.path.exists(f"{D}/L{L}/check_{be}_chunk.json") else {}
            good = match and chk.get("verdict") == "PASS"
            r = {"shas_match": match, "gr3_check": chk.get("verdict")}
            if L == 11:
                lines = chunk_lines(d)
                got = {"d0_parents_survey": max_call_chunks(lines, "d0", "d0_survey"),
                       "r0_survey": max_call_chunks(lines, "r0", "survey"),
                       "r0_open": max_call_chunks(lines, "r0", "open"),
                       "audit_survey": max_call_chunks(lines, "audit", "survey"),
                       "r0_table": max_call_chunks(lines, "setup", "r0_table")}
                r["chunks"] = got
                r["chunk_minimums"] = all(got[k] >= mins[k] for k in mins)
                good &= r["chunk_minimums"]
            r["pass"] = bool(good)
            ok &= good
            res[f"L{L}_{be}"] = r
    for be in ("cpu", "gpu"):
        d = f"{D}/L11/{be}_p4"
        s, match = leg_shas(d, 11, exp)
        chk = json.load(open(f"{D}/L11/check_{be}_p4.json")) if os.path.exists(f"{D}/L11/check_{be}_p4.json") else {}
        summ = json.load(open(f"{d}/summary.json")) if os.path.exists(f"{d}/summary.json") else {}
        good = match and summ.get("test_passes") == exp["chunked"]["test_passes_leg"] and chk.get("verdict") == "PASS"
        res[f"L11_{be}_p4"] = {"shas_match": match, "test_passes": summ.get("test_passes"), "gr3_check": chk.get("verdict"), "pass": bool(good)}
        ok &= good
    out["G5-b"] = {"pass": bool(ok), "legs": res}
    # G5-c
    kl = {x["name"]: x for x in jl(f"{D}/kill/kill.jsonl") + jl(f"{D}/kill/kill_gpu.jsonl")}
    nb = json.load(open(f"{D}/L10/cpu_chunk/summary.json"))["barriers"] if os.path.exists(f"{D}/L10/cpu_chunk/summary.json") else 0
    need = [f"cpu_L10_stop{k}" for k in range(nb)]
    need += [f"cpu_L11_kill_{k}" for k in ("1_open", "1_stream", "1_ckpt", "2_stream", "6_open", "6_ckpt")]
    need += ["gpu_L11_stop0", "gpu_L11_kill_1_stream"]
    res, ok = {}, nb > 0
    for n in need:
        x = kl.get(n)
        if not x:
            res[n] = {"pass": False, "missing": True}
            ok = False
            continue
        stop = "stop" in n
        first_ok = x.get("first_exit") == 0 if stop else x.get("first_exit", 0) != 0
        good = first_ok and x.get("resume_exit") == 0 and x["match"]
        res[n] = {"first_exit": x.get("first_exit"), "resume_exit": x.get("resume_exit"), "match": x["match"], "pass": bool(good)}
        ok &= good
    out["G5-c"] = {"pass": bool(ok), "barriers_L10": nb, "legs": res}
    # G5-d
    cl = {x.get("control", x.get("name")): x for x in jl(f"{D}/ctl/controls.jsonl")}
    res, ok = {}, True
    for n in ("N1", "N2", "N3"):
        x = cl.get(n, {})
        good = x.get("verdict") == "CAUGHT"
        res[n] = {"exit": x.get("exit"), "message": x.get("message"), "caught": good}
        ok &= good
    for n in ("N4", "M1", "M2"):
        x = cl.get(n)
        if not x:
            res[n] = {"caught": False, "missing": True}
            ok = False
            continue
        ex = x.get("resume_exit", x.get("first_exit"))
        good = (ex != 0) or not x["match"]
        res[n] = {"first_exit": x.get("first_exit"), "resume_exit": x.get("resume_exit"), "match": x["match"],
                  "message": x.get("message"), "caught": bool(good)}
        ok &= good
    for n in ("F1", "F2", "F3"):
        x = cl.get(n, {})
        good = x.get("first_exit") == 3 and "fill/count" in (x.get("message") or "")
        res[n] = {"exit": x.get("first_exit"), "message": x.get("message"), "caught": bool(good)}
        ok &= good
    out["G5-d"] = {"pass": bool(ok), "controls": res}
    # G5-e
    cap = 4 << 30
    res, ok = {}, True
    for L in (8, 9, 10, 11):
        d = f"{D}/L{L}/gpu_chunk"
        summ = json.load(open(f"{d}/summary.json")) if os.path.exists(f"{d}/summary.json") else {}
        s, match = leg_shas(d, L, exp)
        good = summ.get("device_cap") == cap and match
        res[f"gpu_L{L}"] = {"device_cap": summ.get("device_cap"), "completed": match, "device_peak_sampled": summ.get("device_peak"),
                            "pass": bool(good)}
        ok &= good
    rss = rss_kb(f"{D}/L11/cpu_chunk.time")
    bar = exp["rss_bar_cpu_chunked_L11_GB"] * 1e6
    rss_ok = rss is not None and rss <= bar
    res["cpu_L11_chunk_rss_kb"] = rss
    res["rss_bar_kb"] = bar
    out["G5-e"] = {"pass": bool(ok and rss_ok), "gpu_under_cap": bool(ok), "cpu_rss_ok": bool(rss_ok), "legs": res}
    # reported
    rep = {}
    for L in (8, 9, 10, 11):
        for kind in ("full", "chunk", "p4"):
            for be in ("cpu", "gpu"):
                d = f"{D}/L{L}/{be}_{kind}"
                if not os.path.exists(f"{d}/summary.json"):
                    continue
                summ = json.load(open(f"{d}/summary.json"))
                g = f"{d}.gpumem"
                rep[f"L{L}_{be}_{kind}"] = {"seconds_total": summ.get("seconds_total"), "rss_kb": rss_kb(f"{d}.time"),
                                            "device_peak_sampled": summ.get("device_peak"),
                                            "nvidia_smi_max_mib": int(open(g).read().split()[0]) if os.path.exists(g) else None}
    lines = chunk_lines(f"{D}/L11/cpu_chunk")
    if lines:
        hb = {}
        for x in lines:
            for k, v in x.get("host_bytes", {}).items():
                hb[k] = max(hb.get(k, 0), v)
        growth = {"graphs": 45499293 / 2507063, "opened": 94768839 / 5385336, "r0": 296137232 / 17652105, "prev": 2048262 / 136433,
                  "active": 45499293 / 2507063}
        test_rows_l12 = 799208773 + (296137232 - 52040593)
        rep["host_bytes_L11_max"] = hb
        rep["projection_L12_bytes"] = {k: int(v * growth.get(k, 1)) for k, v in hb.items()}
        rep["projection_L12_r0_test_store_bytes"] = test_rows_l12 * 32 + 799208773 * 24
        rep["hwm_kb_L11_chunk"] = max(x.get("hwm_kb", 0) for x in lines)
    out["reported"] = rep
    a, b, c, d, e = (out[k]["pass"] for k in ("G5-a", "G5-b", "G5-c", "G5-d", "G5-e"))
    if a and b and c and d and e:
        v = "PASS"
    elif a and b and c and d and out["G5-e"]["gpu_under_cap"] and not out["G5-e"]["cpu_rss_ok"]:
        v = "PARTIAL"
    else:
        v = "FAIL"
    out["verdict"] = v
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "shas":
        cmd_shas(sys.argv[2:])
    elif sys.argv[1] == "judge":
        cmd_judge(sys.argv[2:])
    else:
        sys.exit("usage: gr5_check.py shas|judge ...")
