"""gpu_rewrite GR-8j (GR8J_PREREG.md): the DT-less graphs of a stopped run and their triangle equations, with production's
closure stage (scripts/triangle_closure.py, C-4) imported unchanged.

    python gr8j_dtless.py run <L> --run=<adapted stopped run> --out=<json> [--small=<tsv>] [--procs=N] [--chunks=K]
                                  [--rows-per-task=R] [--worker=mmap|read]
    python gr8j_dtless.py small --rows=<rows.npz> --plrun=<plrun dir> --out=<tsv>

run (read-only on the run): pass A (every triangle of every nonzero loop-L graph, nz.run), pass A' (the same worker over
  the undetermined graphs, unknown.run), pass B (every edge of every nonzero loop-(L-1) graph of the input), pass C (the
  DT-less pre-images of every F1 image). The DT-less unknowns are the candidates the run does not hold (production's
  rule). Each one's own triangle terms give its equations, one per image; each equation's known nonzero co-members (A),
  undetermined co-members (A', with their family: the --small digests or the large one) and right-hand side (B) are
  reported, and the exact rank of the system in the DT-less unknowns and the undetermined co-members. --worker=read uses
  production's _scan_L itself (G8j-a's reference for the mmap worker, which maps nz.run instead of reading it whole).
small: the small family's digests -- the components of the det13 elimination system (rows.npz: the cached rows of
  l13_elim_probe), the one with < 100 unknowns, mapped to graphs.seg's rows and their records in recs.seg, each record
  to production's digest as the adapter does (gr8b_adapt._conv).
"""
import hashlib
import json
import mmap
import os
import struct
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


# ------------------------------------------------------------------ workers (fork: tc imported in the parent)

tc = None


def _scan_mm(task):
    """triangle_closure._scan_L with the drivers file mapped instead of read (the same per-graph code)."""
    path, cnt, k, K = task
    fh = open(path, "rb")
    raw = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) if os.path.getsize(path) else b""
    targets = tc._G["targets"]
    hits, sites = [], {}
    n_graphs = n_orbits = 0
    for i, (d, spec) in enumerate(tc.sh.iter_run(raw, "drivers", cnt, path)):
        if i % K != k:
            continue
        n_graphs += 1
        F = tc.FGraph(*tc.unpack_spec(spec))
        _, orbits = tc.highlight_orbits(F, "triangle")
        for o in orbits:
            n_orbits += 1
            img = tc.shrink_triangle(F, o.rep)
            di = tc.cert_digest(img.cert)
            f1 = not tc.v_free_double_triangle(img.fg, img.merged)
            if f1 or di in targets:
                hits.append((di, d, img.aut, int(o.sym)))
                if f1 and di not in sites:
                    sites[di] = (tc.pack_spec(img.fg.n, sorted(img.fg.adj.items())), img.merged)
    if isinstance(raw, mmap.mmap):
        raw.close()
    fh.close()
    return "A", hits, sites, n_graphs, n_orbits


def _dispatch(item):
    tag, worker, task = item
    if tag == "B":
        r = tc._scan_Lm1(task)
    else:
        r = (_scan_mm if worker == "mmap" else tc._scan_L)(task)
    return (tag,) + tuple(r[1:])


def rank_report(rows, cols):
    """rows: [({col: Fraction}, rhs)]; exact reduced row echelon form -> rank, consistency, determined columns."""
    idx = {c: j for j, c in enumerate(cols)}
    A = [dict((idx[c], w) for c, w in r.items() if w != 0) for r, _ in rows]
    b = [rhs for _, rhs in rows]
    piv = []                                     # (row, col)
    r = 0
    for j in range(len(cols)):
        p = next((i for i in range(r, len(A)) if A[i].get(j, 0) != 0), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]; b[r], b[p] = b[p], b[r]
        pv = A[r][j]
        A[r] = {q: w / pv for q, w in A[r].items()}; b[r] = b[r] / pv
        for i in range(len(A)):
            if i != r and A[i].get(j, 0) != 0:
                f = A[i][j]
                for q, w in A[r].items():
                    z = A[i].get(q, 0) - f * w
                    if z == 0:
                        A[i].pop(q, None)
                    else:
                        A[i][q] = z
                b[i] = b[i] - f * b[r]
        piv.append((r, j))
        r += 1
    inconsistent = any(not A[i] and b[i] != 0 for i in range(len(A)))
    det = {cols[j]: str(b[i]) for i, j in piv if set(A[i]) == {j}}
    return r, inconsistent, det


def cmd_run(argv):
    global tc
    args, opts = opts_of(argv)
    L = int(args[0])
    import triangle_closure as tc_mod
    tc = tc_mod
    procs = int(opts.get("procs", os.cpu_count() or 1))
    K = int(opts.get("chunks", 16))
    rows_per = int(opts.get("rows-per-task", 20000))
    worker = opts.get("worker", "mmap")
    engine = os.environ.get("BOOTSTRAP_RULES_ENGINE")
    run_dir = opts["run"]
    rj = json.load(open(os.path.join(run_dir, "run.json")))
    if rj.get("loop") != L or engine != rj.get("engine"):
        raise SystemExit(f"refusal: the run is L = {rj.get('loop')} / engine {rj.get('engine')}, this is L = {L} / {engine}")
    cert, slices = tc.final_slices(run_dir)
    reg = tc.Registry(slices)
    pk, dlm1 = tc.bind_input(rj, L)
    log(f"run {run_dir}: {'stopped' if cert is None else cert['kind']}, L = {L}, N = {len(slices)}; input {pk}: "
        f"{len(dlm1):,} loop-{L - 1} graphs; worker {worker}, procs {procs}, chunks {K}")
    files = {}
    for role in ("nz.run", "unknown.run"):
        fl = []
        for sdir, mf in slices:
            ent = mf["projection"]["roles"][role]
            path = os.path.join(sdir, role)
            if os.path.getsize(path) != ent["bytes"] or tc._sha256_file(path) != ent["sha256"]:
                raise SystemExit(f"refusal: {path} differs from its manifest")
            fl.append((path, ent["count"]))
        files[role] = fl
        log(f"{role}: {sum(c for _, c in fl):,} graphs in {len(fl)} files, hashed to their manifests")
    small = set()
    small_found = None
    if "small" in opts:
        small = {bytes.fromhex(ln.split()[0]) for ln in open(opts["small"]) if ln.strip()}
        und_all = {d for d, _ in tc.read_drivers(slices, "unknown.run")}
        small_found = len(small & und_all)
        log(f"small family: {len(small)} digests, {small_found} of them among the run's {len(und_all):,} undetermined graphs")
    tc._G["targets"] = set()
    tc._G["dlm1"] = dlm1
    tasks = [("A", worker, (p, c, k, K)) for p, c in files["nz.run"] for k in range(K)] + \
            [("U", worker, (p, c, k, K)) for p, c in files["unknown.run"] for k in range(K)] + \
            [("B", worker, (lo, min(lo + rows_per, len(dlm1)))) for lo in range(0, len(dlm1), rows_per)]
    hits = {"A": [], "U": [], "B": []}
    sites_by = {"A": {}, "U": {}, "B": {}}
    stat = {t: [0, 0] for t in hits}
    ctx = get_context("fork")
    with ctx.Pool(procs) as pool:
        t = time.time()
        for done, (tag, h, st, ng, no) in enumerate(pool.imap_unordered(_dispatch, tasks), 1):
            hits[tag].extend(h)
            for di, s in st.items():
                sites_by[tag].setdefault(di, s)
            stat[tag][0] += ng
            stat[tag][1] += no
            if done % max(1, len(tasks) // 20) == 0:
                log(f"  scans {done}/{len(tasks)} tasks")
        wall_scan = time.time() - t
        sites = {}
        for tag in ("A", "B", "U"):
            for di, s in sites_by[tag].items():
                sites.setdefault(di, s)
        log(f"pass A: {stat['A'][0]:,} graphs, {stat['A'][1]:,} orbits, {len(hits['A']):,} kept; pass A': {stat['U'][0]:,} "
            f"graphs, {stat['U'][1]:,} orbits, {len(hits['U']):,} kept; pass B: {stat['B'][0]:,} graphs, {stat['B'][1]:,} "
            f"orbits, {len(hits['B']):,} kept; F1 images A {len(sites_by['A']):,}, A' {len(sites_by['U']):,}, "
            f"B {len(sites_by['B']):,}, union {len(sites):,} ({wall_scan:.0f} s)")
        t = time.time()
        cand, cost = {}, []
        for di, out, dt in pool.imap_unordered(tc._dtless_site, sorted(sites.items())):
            cost.append(dt)
            for d, spec, aut in out:
                c = cand.setdefault(d.hex(), {"spec": spec, "aut": aut, "sites": []})
                c["sites"].append(di.hex())
        wall_C = time.time() - t
    log(f"pass C: {len(sites):,} F1 images -> {len(cand)} DT-less candidates ({wall_C:.0f} s; slowest {max(cost, default=0):.1f} s)")

    site_src = {}
    for tag in ("A", "U", "B"):
        for di in sites_by[tag]:
            site_src.setdefault(di.hex(), set()).add(tag)
    dtless, unknowns = {}, {}
    for h, c in sorted(cand.items()):
        st, val = reg.get(bytes.fromhex(h))
        srcs = set().union(*(site_src[s] for s in c["sites"]))
        dtless[h] = {"aut": c["aut"], "sites": sorted(set(c["sites"])), "in_run": st,
                     "run_value": None if val is None else str(val), "site_passes": sorted(srcs),
                     "only_through_A'": srcs == {"U"}}
        if st == "absent":
            unknowns[h] = c["spec"]
    own = {}
    for h, spec in unknowns.items():
        terms, f1 = tc._own_terms(spec)
        bad = [di.hex() for di, ok in f1.items() if not ok]
        if bad:
            raise SystemExit(f"refusal: Theorem A violated: DT-less {h} has an image with a v-free DT: {bad}")
        own[h] = terms
    site_set = {di for h in own for di in own[h]}
    unk_b = {bytes.fromhex(h) for h in unknowns}
    known, und = {}, {}
    for di, d, aut, sym in hits["A"]:
        if di in site_set and d not in unk_b:
            known.setdefault(di, {}).setdefault(d, Fraction(0))
            known[di][d] += Fraction(aut, sym)
    for di, d, aut, sym in hits["U"]:
        if di in site_set:
            und.setdefault(di, {}).setdefault(d, Fraction(0))
            und[di][d] += Fraction(aut, sym)
    rhs = {}
    for di, row, aut, sym, c in hits["B"]:
        if di in site_set:
            rhs.setdefault(di, []).append((row, Fraction(2 * aut, sym), Fraction(c)))
    eqs, sysrows = [], []
    fam_count = {"large": 0, "small": 0, "none": 0}
    for di in sorted(site_set):
        coef = {h: own[h][di] for h in own if di in own[h]}
        s_known = Fraction(0)
        for d, w in sorted(known.get(di, {}).items()):
            v = reg.value(d)
            if v is None:
                raise SystemExit(f"refusal: {d.hex()} in nz.run is unvalued in the registry")
            s_known += w * v
        s_rhs = sum((w * c for _, w, c in rhs.get(di, [])), Fraction(0))
        u = und.get(di, {})
        fams = sorted({"small" if d in small else "large" for d in u})
        for f in fams:
            fam_count[f] += 1
        if not u:
            fam_count["none"] += 1
        eqs.append({"image": di.hex(), "unknown_terms": {h: str(x) for h, x in sorted(coef.items())},
                    "known_lhs_terms": len(known.get(di, {})), "known_lhs_sum": str(s_known),
                    "rhs_terms": len(rhs.get(di, [])), "rhs_sum": str(s_rhs),
                    "undetermined_terms": len(u), "undetermined_families": fams,
                    "undetermined": [[d.hex(), str(w), "small" if d in small else "large"] for d, w in sorted(u.items())][:200],
                    "constant": str(s_rhs - s_known)})
        r = dict(coef)
        for d, w in u.items():
            r["u:" + d.hex()] = r.get("u:" + d.hex(), 0) + w
        sysrows.append((r, s_rhs - s_known))
    cols = sorted(own) + sorted({c for r, _ in sysrows for c in r if c.startswith("u:")})
    rank, inconsistent, det = rank_report(sysrows, cols) if sysrows else (0, False, {})
    site_digests = sorted(di.hex() for di in sites)
    res = {"programme": "gpu_rewrite GR-8j DT-less census", "loop": L, "run": run_dir, "engine": engine,
           "worker": worker, "procs": procs, "chunks": K,
           "passes": {"A": {"graphs": stat["A"][0], "orbits": stat["A"][1], "kept": len(hits["A"]), "F1_images": len(sites_by["A"])},
                      "A'": {"graphs": stat["U"][0], "orbits": stat["U"][1], "kept": len(hits["U"]), "F1_images": len(sites_by["U"])},
                      "B": {"graphs": stat["B"][0], "orbits": stat["B"][1], "kept": len(hits["B"]), "F1_images": len(sites_by["B"])},
                      "F1_images_AB": len(set(sites_by["A"]) | set(sites_by["B"])), "F1_images": len(sites),
                      "F1_sites_AB_sha256": hashlib.sha256("".join(sorted(di.hex() for di in set(sites_by["A"]) | set(sites_by["B"]))).encode()).hexdigest(),
                      "F1_sites_sha256": hashlib.sha256("".join(site_digests).encode()).hexdigest(),
                      "hits_A_sha256": hashlib.sha256(repr(sorted((di.hex(), d.hex(), a, s) for di, d, a, s in hits["A"])).encode()).hexdigest(),
                      "wall_scan_s": round(wall_scan, 1), "wall_C_s": round(wall_C, 1), "slowest_site_s": round(max(cost, default=0), 2)},
           "dtless_generated": dtless, "n_candidates": len(cand), "n_dtless_unknowns": len(unknowns),
           "only_through_A'": sorted(h for h, x in dtless.items() if x["only_through_A'"]),
           "unknowns": {h: {"images": sorted(di.hex() for di in own[h]), "spec": bytes(unknowns[h]).hex()} for h in sorted(unknowns)},
           "n_equations": len(eqs), "equations": eqs, "equations_by_family": fam_count,
           "small_family_given": len(small), "small_family_found": small_found,
           "system": {"columns": len(cols), "dtless_columns": len(own), "undetermined_columns": len(cols) - len(own),
                      "rank": rank, "inconsistent": inconsistent,
                      "determined_dtless": {c: v for c, v in det.items() if not c.startswith("u:")},
                      "determined_undetermined": len([c for c in det if c.startswith("u:")])},
           "wall_s": round(time.time() - t0, 1)}
    json.dump(res, open(opts["out"], "w"), indent=1)
    log(f"GR-8j L = {L}: {len(cand)} DT-less candidates, {len(unknowns)} unknowns, {len(eqs)} equations "
        f"(touching the large family {fam_count['large']}, the small {fam_count['small']}, neither {fam_count['none']}); "
        f"system rank {rank} of {len(cols)} columns{', INCONSISTENT' if inconsistent else ''}; "
        f"DT-less determined {len(res['system']['determined_dtless'])} of {len(own)} -> {opts['out']}")
    return 0


def cmd_small(argv):
    """the small family's digests (GR8J_PREREG.md §2)"""
    import numpy as np
    _, opts = opts_of(argv)
    import gr4_adapt
    gr4_adapt.setup("nauty")
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    from residue import nonmap_fg, rec_to_fg
    z = np.load(opts["rows"])
    NT, G, KN = z["NT"], z["G"], z["KN"].astype(bool)
    RID = np.repeat(np.arange(len(NT)), NT)
    ug, C = np.unique(G[~KN], return_inverse=True)
    R = RID[~KN]
    o = np.lexsort((C, R)); Rs, Cs = R[o], C[o]
    same = Rs[1:] == Rs[:-1]
    ea, eb = Cs[:-1][same], Cs[1:][same]
    par = np.arange(len(ug))
    while True:
        ra, rb = par[ea], par[eb]
        while True:
            nra, nrb = par[ra], par[rb]
            if (nra == ra).all() and (nrb == rb).all():
                break
            ra, rb = nra, nrb
        dd = ra != rb
        if not dd.any():
            break
        np.minimum.at(par, np.maximum(ra[dd], rb[dd]), np.minimum(ra[dd], rb[dd]))
        while True:
            npar = par[par]
            if (npar == par).all():
                break
            par = npar
    labs, sz = np.unique(par, return_counts=True)
    smalls = labs[sz < 100]
    if len(smalls) != 1:
        raise SystemExit(f"refusal: {len(smalls)} components under 100 unknowns, expected one")
    gids = ug[par == smalls[0]]
    gs = open(os.path.join(opts["plrun"], "ckpt", "graphs.seg"), "rb")
    rs = open(os.path.join(opts["plrun"], "ckpt", "recs.seg"), "rb")
    REC = gr4_adapt.REC
    with open(opts["out"], "w") as fh:
        for g in sorted(int(x) for x in gids):
            gs.seek(g * 24); row = gs.read(24)
            slot = struct.unpack_from("<I", row, 20)[0]
            rs.seek(slot * REC); rec = rs.read(REC)
            fg = nonmap_fg(rec) if rec[0] == 0 and rec[1] == 0xFE else rec_to_fg(rec)
            fh.write(f"{cert_digest(graph_key(fg)[0]).hex()}\t{g}\t{row[:16].hex()}\t{slot}\n")
    log(f"small family: {len(gids)} graphs -> {opts['out']} (components: {len(labs)}, sizes {sorted(sz.tolist(), reverse=True)})")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "small"):
        raise SystemExit(__doc__)
    sys.exit(cmd_run(sys.argv[2:]) if sys.argv[1] == "run" else cmd_small(sys.argv[2:]))
