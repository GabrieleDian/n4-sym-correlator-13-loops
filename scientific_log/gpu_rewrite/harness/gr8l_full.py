"""gpu_rewrite GR-8l (GR8L_PREREG.md): the triangle rule on every site of the free families.

    python gr8l_full.py run <L> --run=<adapted run> --family=<family.npz> --out=<json> [--table=<sites.tsv.gz>]
                                [--gr8k=<GR-8k L13.json.gz>] [--procs=N] [--chunks=K] [--rows-per-task=R]
    python gr8l_full.py ctlfamily --sample=<sample.json> --out=<prefix>      (G8l-a: x0 = run values, n = +1 / -1)

run (read-only on the run):
  pass A'  every triangle orbit of every family member (unknown.run) -> each site M (every image reached) gets
           B_L(M), B_S(M) = sum of w n over each family's orbits onto M, X0(M) = sum of w x0, and the orbit count; summed
           per site inside each task (w = aut / sym, production's functions)
  pass A   every triangle orbit of every nonzero loop-L graph (nz.run, mapped) whose image is a site -> known(M) = sum w v
  pass B   every edge orbit of every nonzero loop-(L-1) graph whose collapse is a site -> rhs(M) = sum 2 w c
  then A(M) = known + X0 - rhs and GR-8k's outcome rules on every site. The sites are a sorted array of digests (not a
  Python set: 256 forked workers would copy its pages). --gr8k compares GR-8k's sites, exactly.
"""
import gzip
import hashlib
import json
import mmap
import os
import sys
import time
from fractions import Fraction
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/scripts", HERE, f"{ROOT}/scientific_log/gpu_feasibility/probes"]

t0 = time.time()


def log(s):
    print(f"[{time.time() - t0:8.1f}s] {s}", flush=True)


def opts_of(argv):
    args = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))
    return args, opts


def refuse(s):
    raise SystemExit(f"refusal: {s}")


# ------------------------------------------------------------------ workers (state set in the parent before the fork)

W = {}


def _drivers(path, cnt):
    fh = open(path, "rb")
    raw = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) if os.path.getsize(path) else b""
    return W["tc"].sh.iter_run(raw, "drivers", cnt, path)


def _member(di):
    """di in the sites: a binary search on the sorted 16-byte digests (one bytes object, never a per-entry object)"""
    blob, n = W["sites_blob"], W["n_sites"]
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) >> 1
        if blob[16 * mid:16 * mid + 16] < di:
            lo = mid + 1
        else:
            hi = mid
    return lo < n and blob[16 * lo:16 * lo + 16] == di


def _wU(task):
    tc = W["tc"]
    path, cnt, k, K = task
    acc, ng, no, missing = {}, 0, 0, 0
    for i, (d, spec) in enumerate(_drivers(path, cnt)):
        if i % K != k:
            continue
        ng += 1
        f = W["fam"](d)
        if f is None:
            missing += 1
            continue
        fam, x0, nv = f
        F = tc.FGraph(*tc.unpack_spec(spec))
        _, orbits = tc.highlight_orbits(F, "triangle")
        for o in orbits:
            no += 1
            img = tc.shrink_triangle(F, o.rep)
            di = tc.cert_digest(img.cert)
            w = Fraction(img.aut, int(o.sym))
            a = acc.get(di)
            if a is None:
                a = acc[di] = [Fraction(0), Fraction(0), Fraction(0), 0]
            a[fam] += w * nv
            a[2] += w * x0
            a[3] += 1
    return "U", acc, ng, no, missing


def _wA(task):
    tc = W["tc"]
    path, cnt, k, K = task
    acc, ng, no, hits = {}, 0, 0, 0
    for i, (d, spec) in enumerate(_drivers(path, cnt)):
        if i % K != k:
            continue
        ng += 1
        F = tc.FGraph(*tc.unpack_spec(spec))
        _, orbits = tc.highlight_orbits(F, "triangle")
        v = None
        for o in orbits:
            no += 1
            img = tc.shrink_triangle(F, o.rep)
            di = tc.cert_digest(img.cert)
            if not _member(di):
                continue
            if v is None:
                v = W["reg"].value(d)
                if v is None:
                    raise SystemExit(f"refusal: {d.hex()} in nz.run is unvalued")
            acc[di] = acc.get(di, Fraction(0)) + Fraction(img.aut, int(o.sym)) * v
            hits += 1
    return "A", acc, ng, no, hits


def _wB(task):
    tc = W["tc"]
    lo, hi = task
    dlm1 = W["dlm1"]
    acc, ng, no, hits = {}, 0, 0, 0
    for i in range(lo, hi):
        c = dlm1.coeffs[i]
        if c == 0:
            continue
        ng += 1
        G = dlm1.fgraphs[i]
        _, orbits = tc.highlight_orbits(G, "edge")
        for o in orbits:
            no += 1
            img = tc.collapse_edge(G, o.rep)
            di = tc.cert_digest(img.cert)
            if not _member(di):
                continue
            acc[di] = acc.get(di, Fraction(0)) + Fraction(2 * img.aut, int(o.sym)) * Fraction(c)
            hits += 1
    return "B", acc, ng, no, hits


def _dispatch(item):
    tag, task = item
    return {"U": _wU, "A": _wA, "B": _wB}[tag](task)


# ------------------------------------------------------------------ run

def cmd_run(argv):
    args, opts = opts_of(argv)
    L = int(args[0])
    import triangle_closure as tc
    import gr8k_target as gk
    procs = int(opts.get("procs", os.cpu_count() or 1))
    K = int(opts.get("chunks", 16))
    rows_per = int(opts.get("rows-per-task", 20000))
    engine = os.environ.get("BOOTSTRAP_RULES_ENGINE")
    run_dir = opts["run"]
    rj = json.load(open(os.path.join(run_dir, "run.json")))
    if rj.get("loop") != L or engine != rj.get("engine"):
        refuse(f"the run is L = {rj.get('loop')} / engine {rj.get('engine')}, this is L = {L} / {engine}")
    cert, slices = tc.final_slices(run_dir)
    reg = tc.Registry(slices)
    pk, dlm1 = tc.bind_input(rj, L)
    files = {}
    for role in ("nz.run", "unknown.run"):
        fl = []
        for sdir, mf in slices:
            ent = mf["projection"]["roles"][role]
            path = os.path.join(sdir, role)
            if os.path.getsize(path) != ent["bytes"] or tc._sha256_file(path) != ent["sha256"]:
                refuse(f"{path} differs from its manifest")
            fl.append((path, ent["count"]))
        files[role] = fl
    fam_sha = hashlib.sha256(open(opts["family"], "rb").read()).hexdigest()
    F = gk.load_family(opts["family"])

    def famf(d):
        i = F["index"].get(d)
        if i is None:
            return None
        return (int(F["fam"][i]), Fraction(int(F["x0n"][i]), int(F["x0d"][i])), Fraction(int(F["nn"][i]), int(F["nd"][i])))
    W.update(tc=tc, fam=famf, reg=reg, dlm1=dlm1)
    log(f"run {run_dir}: L = {L}; family file {opts['family']} (sha256 {fam_sha[:16]}, {len(F['digest']):,} members); "
        f"procs {procs}, chunks {K}")
    stat = {t: [0, 0, 0] for t in ("U", "A", "B")}
    ctx = get_context("fork")
    # ---- pass A': the sites and their family sums
    sites = {}
    t = time.time()
    with ctx.Pool(procs) as pool:
        for tag, acc, ng, no, x in pool.imap_unordered(_dispatch, [("U", (p, c, k, K)) for p, c in files["unknown.run"]
                                                                   for k in range(K)]):
            stat["U"][0] += ng; stat["U"][1] += no; stat["U"][2] += x
            for di, a in acc.items():
                s = sites.get(di)
                if s is None:
                    sites[di] = a
                else:
                    s[0] += a[0]; s[1] += a[1]; s[2] += a[2]; s[3] += a[3]
    if stat["U"][2]:
        refuse(f"{stat['U'][2]} undetermined graphs without a family")
    seeing_U = {"large": sum(1 for a in sites.values() if a[0] != 0), "small": sum(1 for a in sites.values() if a[1] != 0)}
    log(f"pass A': {stat['U'][0]:,} members, {stat['U'][1]:,} triangle orbits -> {len(sites):,} sites; seeing: large "
        f"{seeing_U['large']:,}, small {seeing_U['small']:,} ({time.time() - t:.0f} s)")
    # ---- passes A and B with every site as a target
    W["sites_blob"] = b"".join(sorted(sites))
    W["n_sites"] = len(sites)
    known, rhs = {}, {}
    tasks = [("A", (p, c, k, K)) for p, c in files["nz.run"] for k in range(K)] + \
            [("B", (lo, min(lo + rows_per, len(dlm1)))) for lo in range(0, len(dlm1), rows_per)]
    t = time.time()
    with ctx.Pool(procs) as pool:
        for done, (tag, acc, ng, no, hits) in enumerate(pool.imap_unordered(_dispatch, tasks), 1):
            stat[tag][0] += ng; stat[tag][1] += no; stat[tag][2] += hits
            dst = known if tag == "A" else rhs
            for di, v in acc.items():
                dst[di] = dst.get(di, Fraction(0)) + v
            if done % max(1, len(tasks) // 20) == 0:
                log(f"  scans {done}/{len(tasks)} tasks")
    log(f"pass A: {stat['A'][0]:,} graphs, {stat['A'][1]:,} orbits, {stat['A'][2]:,} hits at {len(known):,} sites; "
        f"pass B: {stat['B'][0]:,} graphs, {stat['B'][1]:,} orbits, {stat['B'][2]:,} hits at {len(rhs):,} sites "
        f"({time.time() - t:.0f} s)")
    # ---- every site: A = known + X0 - rhs; the classes; the table
    n_seeing = {"large": 0, "small": 0}
    contra, seeing_rows, nontriv = [], [], 0
    h = hashlib.sha256()
    out_tab = gzip.open(opts["table"], "wt") if "table" in opts else None
    for di in sorted(sites):
        bl, bs, x0s, cnt = sites[di]
        kn, rh = known.get(di, Fraction(0)), rhs.get(di, Fraction(0))
        A = kn + x0s - rh
        line = f"{di.hex()}\t{bl}\t{bs}\t{x0s}\t{kn}\t{rh}\t{cnt}\n"
        h.update(line.encode())
        if out_tab:
            out_tab.write(line)
        if bl != 0:
            n_seeing["large"] += 1
        if bs != 0:
            n_seeing["small"] += 1
        if bl == 0 and bs == 0:
            if A != 0:
                contra.append(di.hex())
            elif x0s != 0 or kn != 0 or rh != 0:
                nontriv += 1
        else:
            seeing_rows.append((di.hex(), {k: v for k, v in (("s_large", bl), ("s_small", bs)) if v != 0}, -A))
    if out_tab:
        out_tab.close()
    sol, rank, inc = tc.solve_exact(seeing_rows, ["s_large", "s_small"]) if seeing_rows else (None, 0, False)
    det = {}
    if seeing_rows and not inc:
        import gr8j_dtless as gj
        _, _, det = gj.rank_report([(r[1], r[2]) for r in seeing_rows], ["s_large", "s_small"])
    outcome = {}
    for fam in ("large", "small"):
        if contra or inc:
            outcome[fam] = "O2"
        elif not n_seeing[fam]:
            outcome[fam] = "O3"
        elif f"s_{fam}" in det:
            outcome[fam] = "O1"
        else:
            outcome[fam] = "seen, not determined"
    res = {"programme": "gpu_rewrite GR-8l whole-family triangle scan", "loop": L, "run": run_dir, "family": opts["family"],
           "family_sha256": fam_sha, "procs": procs, "chunks": K,
           "passes": {"A'": {"graphs": stat["U"][0], "orbits": stat["U"][1]},
                      "A": {"graphs": stat["A"][0], "orbits": stat["A"][1], "hits": stat["A"][2], "sites": len(known)},
                      "B": {"graphs": stat["B"][0], "orbits": stat["B"][1], "hits": stat["B"][2], "sites": len(rhs)}},
           "n_sites": len(sites), "n_seeing": n_seeing, "n_contradiction": len(contra), "contradictions": contra[:1000],
           "blind_nontrivial": nontriv, "seeing_sites": [r[0] for r in seeing_rows][:1000], "rank": rank, "inconsistent": inc,
           "s": {k[2:]: v for k, v in det.items()}, "outcome": outcome, "table_sha256": h.hexdigest(),
           "table": opts.get("table")}
    if len(sites) <= 100000:
        res["sites_full"] = {di.hex(): {"B_large": str(a[0]), "B_small": str(a[1]), "X0": str(a[2]), "orbits": a[3],
                                        "known": str(known.get(di, 0)), "rhs": str(rhs.get(di, 0))} for di, a in sorted(sites.items())}
    if "gr8k" in opts:
        G = json.load(gzip.open(opts["gr8k"], "rt"))
        bad, missing = 0, 0
        for s in G["sites"]:
            di = bytes.fromhex(s["image"])
            a = sites.get(di)
            if a is None:
                missing += 1
                continue
            A = known.get(di, Fraction(0)) + a[2] - rhs.get(di, Fraction(0))
            bad += (str(a[0]), str(a[1]), str(A), str(known.get(di, Fraction(0))), str(rhs.get(di, Fraction(0)))) != \
                   (s["B_large"], s["B_small"], s["A"], s["known_sum"], s["rhs_sum"])
        res["gr8k_sites"] = {"n": len(G["sites"]), "missing": missing, "differ": bad}
        log(f"GR-8k's {len(G['sites'])} sites: {missing} missing, {bad} differ")
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(opts["out"], "w"), indent=1)
    log(f"GR-8l L = {L}: {len(sites):,} sites; seeing large {n_seeing['large']:,} / small {n_seeing['small']:,}; "
        f"contradictions {len(contra)}; blind non-trivial {nontriv:,}; outcome {outcome} -> {opts['out']}")
    return 0


def cmd_ctlfamily(argv):
    """G8l-a: the control's family file -- x0 = the 20 graphs' run values, n = +1 / -1 alternately (by digest)"""
    import numpy as np
    _, opts = opts_of(argv)
    S = sorted(json.load(open(opts["sample"]))["members"], key=lambda m: m["digest"])
    x0 = [Fraction(m["x0"]) for m in S]
    np.savez(opts["out"] + ".npz", gid=np.full(len(S), -1, dtype=np.int64),
             digest=np.array([list(bytes.fromhex(m["digest"])) for m in S], dtype=np.uint8).reshape(len(S), 16),
             fam=np.zeros(len(S), dtype=np.uint8), tree=np.zeros(len(S), dtype=np.int64),
             x0n=np.array([x.numerator for x in x0], dtype=np.int64), x0d=np.array([x.denominator for x in x0], dtype=np.int64),
             nn=np.array([1 if i % 2 == 0 else -1 for i in range(len(S))], dtype=np.int64), nd=np.ones(len(S), dtype=np.int64))
    log(f"ctlfamily: {len(S)} graphs, x0 = their run values, n = +1 / -1 alternately")
    return 0


def cmd_ctlpairs(argv):
    """G8l-a (Amendment 1): the 20 controls (n = +1 / -1 by digest) plus ten partners -- at the ten smallest images of
    the 20 holding a known co-member and exactly one control, the smallest co-member v not yet chosen, n_v = -w_u n_u / w_v,
    so that B = 0 there; x0 = every moved graph's run value. Writes <out>_sample.json and <out>.npz."""
    import numpy as np
    import triangle_closure as tc
    _, opts = opts_of(argv)
    Aj = json.load(open(opts["a"]))
    S = sorted(json.load(open(opts["sample"]))["members"], key=lambda m: m["digest"])
    nval = {m["digest"]: Fraction(1 if i % 2 == 0 else -1) for i, m in enumerate(S)}
    _, slices = tc.final_slices(opts["run"])
    reg = tc.Registry(slices)
    chosen, notes = {}, []
    for e in sorted(Aj["equations"], key=lambda e: e["image"]):
        if len(chosen) == 10:
            break
        ctl = [h for h in e["unknown_terms"] if h in nval]
        if len(ctl) != 1 or not e.get("known_members"):
            continue
        u = ctl[0]
        cands = [(d, Fraction(w)) for d, w in e["known_members"] if d not in nval and d not in chosen]
        if not cands:
            continue
        v, wv = min(cands)
        wu = Fraction(e["unknown_terms"][u])
        chosen[v] = -wu * nval[u] / wv
        notes.append({"site": e["image"], "control": u, "w_u": str(wu), "n_u": str(nval[u]), "partner": v, "w_v": str(wv),
                      "n_v": str(chosen[v])})
    if len(chosen) < 10:
        refuse(f"only {len(chosen)} partners found")
    specs = {d.hex(): sp for d, sp in tc.read_drivers(slices, "nz.run") if d.hex() in chosen}
    members = [dict(m, n=str(nval[m["digest"]])) for m in S]
    for v, nv in sorted(chosen.items()):
        members.append({"digest": v, "family": "control-partner", "tree": 0, "x0": str(reg.value(bytes.fromhex(v))),
                        "n": str(nv), "spec": bytes(specs[v]).hex()})
    members.sort(key=lambda m: m["digest"])
    json.dump({"rule": "GR8L_PREREG.md Amendment 1", "partners": notes, "members": members},
              open(opts["out"] + "_sample.json", "w"), indent=1)
    x0 = [Fraction(m["x0"]) for m in members]
    nn = [Fraction(m["n"]) for m in members]
    np.savez(opts["out"] + ".npz", gid=np.full(len(members), -1, dtype=np.int64),
             digest=np.array([list(bytes.fromhex(m["digest"])) for m in members], dtype=np.uint8).reshape(len(members), 16),
             fam=np.zeros(len(members), dtype=np.uint8), tree=np.zeros(len(members), dtype=np.int64),
             x0n=np.array([x.numerator for x in x0], dtype=np.int64), x0d=np.array([x.denominator for x in x0], dtype=np.int64),
             nn=np.array([x.numerator for x in nn], dtype=np.int64), nd=np.array([x.denominator for x in nn], dtype=np.int64))
    log(f"ctlpairs: {len(S)} controls + {len(chosen)} partners -> {opts['out']}_sample.json, {opts['out']}.npz")
    return 0


if __name__ == "__main__":
    cmds = {"run": cmd_run, "ctlfamily": cmd_ctlfamily, "ctlpairs": cmd_ctlpairs}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    sys.exit(cmds[sys.argv[1]](sys.argv[2:]))
