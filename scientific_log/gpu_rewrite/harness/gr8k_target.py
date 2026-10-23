"""gpu_rewrite GR-8k (GR8K_PREREG.md): the families' parameters from the triangle rule, by one targeted scan.

    python gr8k_target.py family --plrun=<plrun dir> --run=<adapted run> --out=<prefix>
    python gr8k_target.py sample --family=<prefix>.npz --run=<adapted run> --out=<sample.json>
    python gr8k_target.py prodsample --prod=<closure json> --out=<sample.json>
    python gr8k_target.py ctlexport --export=<export dir> --run=<adapted run> --sample=<sample.json> --out=<export dir>
    python gr8k_target.py ctlfamily --sample=<sample.json> --out=<prefix>
    python gr8k_target.py scan <L> --run=<adapted run> --sample=<sample.json> --mode=family|unknowns
                               [--family=<prefix>.npz] --out=<json> [--procs=N] [--chunks=K] [--worker=mmap|read]

family: the run's undetermined graphs as families, exact. The checkpoint's active records (read-only) -> the components,
  the pair forest, the affine forms alpha + beta t (Fractions), the parameter system reduced exactly and its RREF; x0 = the
  solution with each component's free parameter at 0, n = the kernel with it at 1; every row checked exactly
  (sum c x0 = rhs, sum c n = 0, in integers); each member's checkpoint id -> its digest through graphs.seg's (h1, h2)
  and the adapted run's ident.bin (each must be an undetermined row). Writes <prefix>.npz and <prefix>.json.
sample: the pre-registered sample (GR8K_PREREG.md §2) with its members' structures from unknown.run.
prodsample: production's --as-unknown controls of a closure json as the sample (G8k-a), with their run values.
ctlexport: a copy of a stopped run's export with the sample's graphs moved from nz.bin to unknown.bin (G8k-b).
ctlfamily: a family file for the moved graphs: x0 = their run values, n = 1 (G8k-b).
scan: GR-8j's passes A / A' / B over the adapted run with the sample's triangle images as targets. Per image, mode
  unknowns: production's closure equation in the sample as unknowns (G8k-a); mode family: every undetermined co-member
  replaced by x0 + s n of its family, A + s_L B_L + s_S B_S = 0, then the outcome rules O1 / O2 / O3 per family.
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
FAM = {0: "large", 1: "small"}


def log(s):
    print(f"[{time.time() - t0:8.1f}s] {s}", flush=True)


def opts_of(argv):
    args = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))
    return args, opts


def refuse(s):
    raise SystemExit(f"refusal: {s}")


# ------------------------------------------------------------------ family

def cmd_family(argv):
    import numpy as np
    _, opts = opts_of(argv)
    D, run_dir, out = opts.get("plrun"), opts.get("run"), opts["out"]
    if "rows" in opts:                           # development: GR-8i's cached det13 rows, no digest mapping
        z = np.load(opts["rows"])
        NT, RHSV, RDEN, G, A, KN, VK = (z[k] for k in ("NT", "RHSV", "RDEN", "G", "A", "KN", "VK"))
        KN = KN.astype(bool)
        nact, TOT = len(NT), int(NT.sum())
        tstart = np.cumsum(NT) - NT
        log(f"rows from {opts['rows']}: {nact:,} records, {TOT:,} terms (development)")
    else:
        NT = None
    if NT is None:
        NT, RHSV, RDEN, G, A, KN, VK, nact, TOT, tstart = load_active(D)
    return family_core(NT, RHSV, RDEN, G, A, KN, VK, nact, TOT, tstart, D, run_dir, out, "rows" in opts)


def load_active(D):
    import numpy as np
    H = 680
    ck = np.memmap(f"{D}/ckpt/ckpt.bin", dtype=np.uint8, mode="r")
    n, nkeys, rec_bytes, nrecords, logb, nact, tn, nrecs = struct.unpack_from("<8q", bytes(ck[:H]), 424)
    known = ck[H:H + n]
    val = np.memmap(f"{D}/ckpt/ckpt.bin", dtype=np.int32, mode="r", offset=H + n, shape=(n,))
    off = H + n * 8 + (tn + 7) // 8
    pos = np.frombuffer(bytes(ck[off:off + nact * 8]), dtype=np.int64).copy()
    pos.sort()
    st = np.memmap(f"{D}/ckpt/records.seg", dtype=np.uint8, mode="r")

    def gather(p, k):
        return st[(p[:, None] + np.arange(k)).ravel()].reshape(-1, k).copy()
    hb = gather(pos, 16)
    NT = hb[:, 0:4].copy().view(np.int32).ravel().astype(np.int64)
    RHSV = hb[:, 4:12].copy().view(np.int64).ravel()
    RDEN = hb[:, 12:16].copy().view(np.int32).ravel().astype(np.int64)
    TOT = int(NT.sum())
    tstart = np.cumsum(NT) - NT
    tpos = np.repeat(pos + 36, NT) + 12 * (np.arange(TOT) - np.repeat(tstart, NT))
    tb = gather(tpos, 12)
    G = tb[:, 0:8].copy().view(np.int64).ravel()
    A = tb[:, 8:12].copy().view(np.int32).ravel().astype(np.int64)
    ugall, inv = np.unique(G, return_inverse=True)
    KN = np.asarray(known[ugall]).astype(bool)[inv]
    VK = np.where(KN, np.asarray(val[ugall]).astype(np.int64)[inv], 0)
    log(f"checkpoint {D}: {nact:,} active records, {TOT:,} terms")
    return NT, RHSV, RDEN, G, A, KN, VK, nact, TOT, tstart


def family_core(NT, RHSV, RDEN, G, A, KN, VK, nact, TOT, tstart, D, run_dir, out, dev):
    import numpy as np
    if ((RHSV * 48) % RDEN).any() or (48 % A).any():
        refuse("a coefficient outside a in {1, 2, 4}, rden in 1..4")
    RID = np.repeat(np.arange(nact), NT)
    ug = np.unique(G[~KN])
    U = len(ug)
    uidx = np.full(TOT, -1, dtype=np.int64)
    uidx[~KN] = np.searchsorted(ug, G[~KN])
    key = np.unique(RID[~KN] * (1 << 22) + uidx[~KN])
    cnt = np.bincount(key >> 22, minlength=nact)
    if (cnt < 2).any() or key.size != (~KN).sum():
        refuse("an active record with < 2 unknowns, or a repeated unknown in a row")
    # components (union over each row's unknowns)
    Rs, Cs = key >> 22, key & ((1 << 22) - 1)
    same = Rs[1:] == Rs[:-1]
    ea, eb = Cs[:-1][same], Cs[1:][same]
    par = np.arange(U)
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
    labs, csz = np.unique(par, return_counts=True)
    compu = np.searchsorted(labs, par)            # each unknown's component, 0..
    log(f"{U:,} unknowns in {len(labs)} components: {sorted(csz.tolist(), reverse=True)}")
    # the pair forest (BFS, roots = the smallest unknown index of each pair component)
    pr = np.nonzero(cnt == 2)[0]
    kk = key[np.isin(key >> 22, pr)]
    pa, pb = (kk[0::2] & ((1 << 22) - 1)), (kk[1::2] & ((1 << 22) - 1))
    prow = kk[0::2] >> 22
    deg = np.bincount(np.concatenate([pa, pb]), minlength=U)
    nbr_off = np.concatenate([[0], np.cumsum(deg)])
    o2 = np.argsort(np.concatenate([pa, pb]), kind="stable")
    nbr = np.concatenate([pb, pa])[o2]
    nrow = np.concatenate([prow, prow])[o2]
    parent = np.full(U, -2, dtype=np.int64)
    prow_of = np.full(U, -1, dtype=np.int64)
    tree = np.full(U, -1, dtype=np.int64)
    bfs = []
    for r in range(U):
        if parent[r] != -2:
            continue
        parent[r] = -1; tree[r] = r
        front = np.array([r]); bfs.append(front)
        while len(front):
            s_ = nbr_off[front]; e_ = nbr_off[front + 1]
            ln = e_ - s_
            idx = np.repeat(s_, ln) + (np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln))
            cand, crow = nbr[idx], nrow[idx]
            src = np.repeat(front, ln)
            new = parent[cand] == -2
            cand, crow, src = cand[new], crow[new], src[new]
            cand, first = np.unique(cand, return_index=True)
            parent[cand] = src[first]; prow_of[cand] = crow[first]; tree[cand] = r
            front = cand
            if len(front):
                bfs.append(front)
    roots = np.nonzero(parent == -1)[0]
    log(f"forest: {len(roots)} trees")
    tsl, ntl, Al, KNl, VKl, UIl = tstart.tolist(), NT.tolist(), A.tolist(), KN.tolist(), VK.tolist(), uidx.tolist()
    RHl, RDl = RHSV.tolist(), RDEN.tolist()
    winv = {1: Fraction(1), 2: Fraction(1, 2), 4: Fraction(1, 4)}

    def row_eq(e):
        a = tsl[e]; b = a + ntl[e]
        rhs = Fraction(RHl[e], 65536 * RDl[e])
        c = {}
        for t in range(a, b):
            w = winv[Al[t]]
            if KNl[t]:
                if VKl[t]:
                    rhs -= w * Fraction(VKl[t], 65536)
            else:
                c[UIl[t]] = w
        return c, rhs
    alpha = [None] * U; beta = [None] * U
    for r in roots.tolist():
        alpha[r] = Fraction(0); beta[r] = Fraction(1)
    par_l, prow_l = parent.tolist(), prow_of.tolist()
    for front in bfs:
        for v in front.tolist():
            p = par_l[v]
            if p == -1:
                continue
            c, rhs = row_eq(prow_l[v])
            alpha[v] = (rhs - c[p] * alpha[p]) / c[v]
            beta[v] = (-c[p] * beta[p]) / c[v]
    log("affine forms")
    # the parameter system: every non-tree row, sum_T k_T t_T = r, reduced exactly (insertion-order echelon)
    tree_rows = np.zeros(nact, dtype=bool); tree_rows[prow_of[prow_of >= 0]] = True
    treel, tree_l = tree_rows.tolist(), tree.tolist()
    basis, border = {}, []
    for e in range(nact):
        if treel[e]:
            continue
        c, rhs = row_eq(e)
        k = {}
        r = rhs
        for u, w in c.items():
            r -= w * alpha[u]
            q = tree_l[u]; k[q] = k.get(q, 0) + w * beta[u]
        k = {q: w for q, w in k.items() if w != 0}
        for pv in border:
            if pv in k:
                bk, br = basis[pv]
                f = k[pv] / bk[pv]
                for q, w in bk.items():
                    k[q] = k.get(q, 0) - f * w
                r -= f * br
                k = {q: w for q, w in k.items() if w != 0}
        if k:
            pv = min(k); basis[pv] = (k, r); border.append(pv)
        elif r != 0:
            refuse(f"row {e}: the families' system is inconsistent")
    log(f"parameter system: rank {len(basis)} of {len(roots)}")
    # RREF over the parameters in increasing order; each component's one free parameter
    cols = sorted(int(x) for x in roots)
    M = [dict(basis[pv][0]) for pv in border]; bvec = [basis[pv][1] for pv in border]
    piv = []
    for j in cols:
        p = next((i for i in range(len(piv), len(M)) if M[i].get(j, 0) != 0), None)
        if p is None:
            continue
        i0 = len(piv)
        M[i0], M[p] = M[p], M[i0]; bvec[i0], bvec[p] = bvec[p], bvec[i0]
        f = M[i0][j]
        M[i0] = {q: w / f for q, w in M[i0].items()}; bvec[i0] /= f
        for i in range(len(M)):
            if i != i0 and M[i].get(j, 0) != 0:
                g = M[i][j]
                for q, w in M[i0].items():
                    z = M[i].get(q, 0) - g * w
                    if z == 0:
                        M[i].pop(q, None)
                    else:
                        M[i][q] = z
                bvec[i] -= g * bvec[i0]
        piv.append(j)
    free = [j for j in cols if j not in piv]
    free_by_comp = {}
    for j in free:
        free_by_comp.setdefault(int(compu[j]), []).append(j)
    if any(len(v) != 1 for v in free_by_comp.values()):
        refuse(f"a component with {max(len(v) for v in free_by_comp.values())} free parameters: one per family expected")
    # the families: the components with a free parameter, the largest first (0 large, 1 small); the rest are determined
    fcomps = sorted(free_by_comp, key=lambda c: -int(csz[c]))
    if len(fcomps) != 2 or (not dev and len(labs) != 2):
        refuse(f"{len(fcomps)} families among {len(labs)} components; two families are expected")
    fam_of_comp = {c: k for k, c in enumerate(fcomps)}
    famu = np.array([fam_of_comp.get(int(c), 255) for c in compu], dtype=np.uint8)
    free_by_fam = {fam_of_comp[c]: v for c, v in free_by_comp.items()}
    t0v, kv = {}, {}
    for fam, (fj,) in free_by_fam.items():
        t0v[fj] = Fraction(0); kv[fj] = Fraction(1)
    for i, j in enumerate(piv):
        fl = free_by_fam.get(int(famu[j]))
        fj = fl[0] if fl else None               # (a determined component's parameters: no free one)
        t0v[j] = bvec[i]                         # (the free parameters at 0)
        kv[j] = -M[i].get(fj, Fraction(0)) if fj is not None else Fraction(0)
        if any(q not in (j, fj) for q in M[i]):
            refuse("an RREF row holds another component's free parameter")
    for j in cols:          # parameters of a family that are not pivots and not its free one cannot exist
        if j not in t0v:
            refuse(f"parameter {j} neither pivot nor free")
    x0 = [alpha[u] + beta[u] * t0v[tree_l[u]] for u in range(U)]
    nn = [beta[u] * kv[tree_l[u]] for u in range(U)]
    log("x0 and n")
    # every row checked in integers: 48 (sum c x - rhs) * 65536
    X0 = [x * 65536 for x in x0]
    if any(x.denominator != 1 for x in X0):
        refuse("an x0 not in 2^-16 Z")
    Dn = 1
    for x in nn:
        Dn = Dn * x.denominator // __import__("math").gcd(Dn, x.denominator)
    X0i = np.array([int(x) for x in X0], dtype=np.int64)
    Ni = np.array([int(x * Dn) for x in nn], dtype=np.int64)
    w48 = 48 // A
    termv = np.where(KN, VK, X0i[np.clip(uidx, 0, None)])
    s1 = np.add.reduceat(w48 * termv, tstart) - RHSV * (48 // RDEN)
    terms2 = np.where(KN, 0, Ni[np.clip(uidx, 0, None)])
    s2 = np.add.reduceat(w48 * terms2, tstart)
    rowfam = famu[Cs[np.r_[True, Rs[1:] != Rs[:-1]]]]          # each row's family (its first unknown's)
    infam = rowfam != 255
    bad1, bad2 = int((s1[infam] != 0).sum()), int((s2[infam] != 0).sum())
    log(f"the families' rows checked: {int(infam.sum()):,}; sum c x0 != rhs: {bad1}; sum c n != 0: {bad2}")
    if bad1 or bad2:
        refuse("the family form fails a row")
    keep = famu != 255
    zeros = {FAM[f]: int(sum(1 for u in range(U) if famu[u] == f and x0[u] == 0)) for f in (0, 1)}
    sizes = {FAM[f]: int((famu == f).sum()) for f in (0, 1)}
    if dev:
        json.dump({"dev": True, "rows": int(nact), "family_rows": int(infam.sum()), "sizes": sizes, "x0_zeros": zeros,
                   "bad_x0": bad1, "bad_n": bad2, "n_denominator_lcm": Dn}, open(out + ".json", "w"), indent=1)
        log(f"development: sizes {sizes}, x0 zeros {zeros}")
        return 0
    # checkpoint ids -> digests (graphs.seg's (h1, h2), ident.bin's undetermined rows)
    gdt = np.dtype([("h1", "<u8"), ("h2", "<u8"), ("stat", "u1"), ("dropped", "u1"), ("born", "<i2"), ("ridx", "<u4")])
    gs = np.memmap(f"{D}/ckpt/graphs.seg", dtype=gdt, mode="r")
    if not keep.all():
        refuse("an unknown outside the two families in the run's checkpoint")
    gh = gs[ug]
    idt = np.dtype([("d", "V16"), ("h1", "<u8"), ("h2", "<u8"), ("k", "u1"), ("s", "<u4")])
    idm = np.memmap(os.path.join(run_dir, "ident.bin"), dtype=idt, mode="r")
    uh1, uh2, ud = [], [], []
    B = 1 << 24
    for i in range(0, len(idm), B):
        blk = idm[i:i + B]
        m = blk["k"] == 1
        uh1.append(blk["h1"][m]); uh2.append(blk["h2"][m]); ud.append(blk["d"][m])
    uh1, uh2, ud = np.concatenate(uh1), np.concatenate(uh2), np.concatenate(ud)
    if len(ud) != U:
        refuse(f"ident.bin holds {len(ud):,} undetermined rows, the families {U:,}")
    o3 = np.lexsort((uh2, uh1))
    uh1, uh2, ud = uh1[o3], uh2[o3], ud[o3]
    q = np.lexsort((gh["h2"], gh["h1"]))
    if not ((uh1 == gh["h1"][q]).all() and (uh2 == gh["h2"][q]).all()):
        refuse("the families' (h1, h2) are not ident.bin's undetermined rows")
    dig = np.empty(U, dtype="V16"); dig[q] = ud
    log("digests mapped: every member an undetermined row of the adapted run")
    x0n = np.array([x.numerator for x in x0], dtype=object); x0d = np.array([x.denominator for x in x0], dtype=object)
    nnum = np.array([x.numerator for x in nn], dtype=object); nden = np.array([x.denominator for x in nn], dtype=object)
    np.savez(out + ".npz", gid=ug, digest=np.frombuffer(dig.tobytes(), dtype=np.uint8).reshape(U, 16), fam=famu, tree=np.array(tree_l),
             x0n=x0n.astype(np.int64), x0d=x0d.astype(np.int64), nn=nnum.astype(np.int64), nd=nden.astype(np.int64))
    summ = {"active_records": int(nact), "terms": TOT, "unknowns": U, "components": sorted(csz.tolist(), reverse=True),
            "trees": len(roots), "rank": len(basis), "free": {FAM[f]: v[0] for f, v in free_by_fam.items()},
            "rows_checked": int(infam.sum()), "bad_x0": bad1, "bad_n": bad2, "n_denominator_lcm": Dn,
            "sizes": sizes, "x0_zeros": zeros,
            "trees_by_family": {FAM[f]: len({tree_l[u] for u in range(U) if famu[u] == f}) for f in (0, 1)},
            "npz_sha256": hashlib.sha256(open(out + ".npz", "rb").read()).hexdigest()}
    json.dump(summ, open(out + ".json", "w"), indent=1)
    log(json.dumps(summ))
    return 0


def load_family(path):
    """a family file -> arrays, digests as 16-byte Python bytes (raw: a numpy S16 would drop trailing zero bytes), and an
    index digest -> row"""
    import numpy as np
    z = np.load(path, allow_pickle=False)
    F = {k: z[k] for k in ("fam", "tree", "x0n", "x0d", "nn", "nd", "gid")}
    F["digest"] = [bytes(r) for r in z["digest"]]
    F["index"] = {d: i for i, d in enumerate(F["digest"])}
    if len(F["index"]) != len(F["digest"]):
        refuse(f"{path}: a digest twice")
    return F


def fam_lookup(F, d):
    i = F["index"].get(d)
    if i is None:
        return None
    return (int(F["fam"][i]), Fraction(int(F["x0n"][i]), int(F["x0d"][i])), Fraction(int(F["nn"][i]), int(F["nd"][i])),
            int(F["tree"][i]))


# ------------------------------------------------------------------ samples

def cmd_sample(argv):
    import numpy as np
    _, opts = opts_of(argv)
    import triangle_closure as tc
    F = load_family(opts["family"])
    _, slices = tc.final_slices(opts["run"])
    specs = dict(tc.read_drivers(slices, "unknown.run"))
    U = len(F["digest"])
    nabs = [abs(Fraction(int(F["nn"][i]), int(F["nd"][i]))) for i in range(U)]
    pick = set()
    small = [i for i in range(U) if F["fam"][i] == 1]
    pick.update(small)
    trees = {}
    for i in range(U):
        if F["fam"][i] == 0:
            trees.setdefault(int(F["tree"][i]), []).append(i)
    off = 0
    for t, mem in trees.items():
        cnt = {}
        for i in mem:
            cnt[nabs[i]] = cnt.get(nabs[i], 0) + 1
        mode = max(cnt.items(), key=lambda x: (x[1], -x[0]))[0]
        o = [i for i in mem if nabs[i] != mode]
        off += len(o)
        pick.update(o)
        pick.update(sorted(mem, key=lambda i: hashlib.blake2b(F["digest"][i], digest_size=8).digest())[:20])
    members = []
    for i in sorted(pick, key=lambda i: F["digest"][i]):
        d = F["digest"][i]
        if d not in specs:
            refuse(f"{d.hex()} has no structure in unknown.run")
        members.append({"digest": d.hex(), "family": FAM[int(F["fam"][i])], "tree": int(F["tree"][i]),
                        "x0": str(Fraction(int(F["x0n"][i]), int(F["x0d"][i]))),
                        "n": str(Fraction(int(F["nn"][i]), int(F["nd"][i]))), "spec": bytes(specs[d]).hex()})
    res = {"rule": "GR8K_PREREG.md §2", "small": len(small), "off_mode_large": off, "trees": len(trees),
           "per_tree": 20, "members": members}
    json.dump(res, open(opts["out"], "w"), indent=1)
    log(f"sample: {len(members)} members (small {len(small)}, large off-mode {off}, 20 per tree over {len(trees)} trees)")
    return 0


def cmd_prodsample(argv):
    _, opts = opts_of(argv)
    P = json.load(open(opts["prod"]))
    members = [{"digest": h, "family": "control", "tree": 0, "x0": u["truth"], "n": "1", "spec": u["spec"]}
               for h, u in sorted(P["unknowns"].items()) if u["kind"] == "control"]
    json.dump({"rule": "production's --as-unknown controls", "members": members}, open(opts["out"], "w"), indent=1)
    log(f"prodsample: {len(members)} controls")
    return 0


def cmd_ctlfamily(argv):
    import numpy as np
    _, opts = opts_of(argv)
    S = json.load(open(opts["sample"]))["members"]
    x0 = [Fraction(m["x0"]) for m in S]
    np.savez(opts["out"] + ".npz", gid=np.full(len(S), -1, dtype=np.int64),
             digest=np.array([list(bytes.fromhex(m["digest"])) for m in S], dtype=np.uint8).reshape(len(S), 16),
             fam=np.zeros(len(S), dtype=np.uint8),
             tree=np.zeros(len(S), dtype=np.int64), x0n=np.array([x.numerator for x in x0], dtype=np.int64),
             x0d=np.array([x.denominator for x in x0], dtype=np.int64), nn=np.ones(len(S), dtype=np.int64),
             nd=np.ones(len(S), dtype=np.int64))
    log(f"ctlfamily: {len(S)} graphs, x0 = their run values, n = 1")
    return 0


def cmd_ctlexport(argv):
    import numpy as np
    _, opts = opts_of(argv)
    import gr8b_adapt as g8
    src, dst = opts["export"], opts["out"]
    S = json.load(open(opts["sample"]))["members"]
    fh = open(os.path.join(opts["run"], "ident.bin"), "rb")
    idm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    hh = set()
    for m in S:
        hit = g8.ident_lookup(idm, bytes.fromhex(m["digest"]))
        if hit is None or hit[1] != 0:
            refuse(f"{m['digest']} is not a nonzero row of the run")
        hh.add(bytes(hit[0]))
    os.makedirs(dst)
    nz = np.fromfile(os.path.join(src, "nz.bin"), dtype=np.dtype([("hh", "V16"), ("V", "<i4"), ("slot", "<u4")]))
    un = np.fromfile(os.path.join(src, "unknown.bin"), dtype=np.dtype([("hh", "V16"), ("slot", "<u4")]))
    mv = np.array([bytes(x) in hh for x in nz["hh"]])
    if mv.sum() != len(S):
        refuse(f"{mv.sum()} rows of nz.bin match the {len(S)} graphs")
    moved = np.zeros(int(mv.sum()), dtype=un.dtype); moved["hh"] = nz["hh"][mv]; moved["slot"] = nz["slot"][mv]
    nz[~mv].tofile(os.path.join(dst, "nz.bin"))
    np.concatenate([un, moved]).tofile(os.path.join(dst, "unknown.bin"))
    with open(os.path.join(src, "zero.bin"), "rb") as a, open(os.path.join(dst, "zero.bin"), "wb") as b:
        b.write(a.read())
    ej = json.load(open(os.path.join(src, "export.json")))
    for name in ("nz.bin", "unknown.bin", "zero.bin"):
        p = os.path.join(dst, name)
        ej["files"][name]["bytes"] = os.path.getsize(p)
        ej["files"][name]["blake2b256"] = g8.b2_file(p)
    ej["n_nonzero"] -= int(mv.sum()); ej["n_unknown"] += int(mv.sum())
    ej["control"] = f"GR-8k G8k-b: {int(mv.sum())} nonzero graphs moved to unknown.bin"
    json.dump(ej, open(os.path.join(dst, "export.json"), "w"))
    log(f"ctlexport: {int(mv.sum())} rows moved nz.bin -> unknown.bin, export.json re-bound -> {dst}")
    return 0


# ------------------------------------------------------------------ scan

def cmd_scan(argv):
    args, opts = opts_of(argv)
    L = int(args[0])
    import triangle_closure as tc
    import gr8j_dtless as gj
    gj.tc = tc
    procs = int(opts.get("procs", os.cpu_count() or 1))
    K = int(opts.get("chunks", 16))
    rows_per = int(opts.get("rows-per-task", 20000))
    worker = opts.get("worker", "mmap")
    mode = opts["mode"]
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
    S = json.load(open(opts["sample"]))["members"]
    sample = {bytes.fromhex(m["digest"]): m for m in S}
    own = {}
    for d, m in sample.items():
        terms, f1 = tc._own_terms(bytes.fromhex(m["spec"]))
        if tc._spec_digest(bytes.fromhex(m["spec"])) != d:
            refuse(f"{d.hex()}: the sample's structure does not hash to its digest")
        own[d] = terms
    targets = {di for d in own for di in own[d]}
    log(f"run {run_dir}: L = {L}, mode {mode}; sample {len(sample)} graphs, {len(targets):,} target images")
    F = load_family(opts["family"]) if mode == "family" else None
    tc._G["targets"] = targets
    tc._G["dlm1"] = dlm1
    tasks = [("A", worker, (p, c, k, K)) for p, c in files["nz.run"] for k in range(K)] + \
            [("U", worker, (p, c, k, K)) for p, c in files["unknown.run"] for k in range(K)] + \
            [("B", worker, (lo, min(lo + rows_per, len(dlm1)))) for lo in range(0, len(dlm1), rows_per)]
    hits = {"A": [], "U": [], "B": []}
    stat = {t: [0, 0] for t in hits}
    with get_context("fork").Pool(procs) as pool:
        t = time.time()
        for done, (tag, h, _st, ng, no) in enumerate(pool.imap_unordered(gj._dispatch, tasks), 1):
            hits[tag].extend(x for x in h if x[0] in targets)
            stat[tag][0] += ng; stat[tag][1] += no
            if done % max(1, len(tasks) // 20) == 0:
                log(f"  scans {done}/{len(tasks)} tasks")
        wall = time.time() - t
    log(f"pass A {stat['A'][0]:,} graphs / {len(hits['A']):,} target hits; A' {stat['U'][0]:,} / {len(hits['U']):,}; "
        f"B {stat['B'][0]:,} / {len(hits['B']):,} ({wall:.0f} s)")
    co = {"A": {}, "U": {}}
    for tag in ("A", "U"):
        for di, d, aut, sym in hits[tag]:
            co[tag].setdefault(di, {}).setdefault(d, Fraction(0))
            co[tag][di][d] += Fraction(aut, sym)
    rhs = {}
    for di, row, aut, sym, c in hits["B"]:
        rhs.setdefault(di, []).append((row, Fraction(2 * aut, sym), Fraction(c)))
    # every sample member must meet itself at each of its images, with its own coefficient (a self-check of the scan)
    self_bad = 0
    for d, terms in own.items():
        for di, w in terms.items():
            got = co["A"].get(di, {}).get(d, 0) + co["U"].get(di, {}).get(d, 0)
            self_bad += got != w
    res = {"programme": "gpu_rewrite GR-8k targeted scan", "loop": L, "run": run_dir, "mode": mode, "worker": worker,
           "sample": len(sample), "targets": len(targets),
           "passes": {"A": {"graphs": stat["A"][0], "orbits": stat["A"][1], "target_hits": len(hits["A"])},
                      "A'": {"graphs": stat["U"][0], "orbits": stat["U"][1], "target_hits": len(hits["U"])},
                      "B": {"graphs": stat["B"][0], "orbits": stat["B"][1], "target_hits": len(hits["B"])}, "wall_s": round(wall, 1)},
           "self_check_mismatch": self_bad}
    if mode == "unknowns":
        rows, eqs = [], []
        for di in sorted(targets):
            coef = {d.hex(): own[d][di] for d in own if di in own[d]}
            kn = {d: w for d, w in co["A"].get(di, {}).items() if d not in sample}
            s_known = Fraction(0)
            for d, w in sorted(kn.items()):
                v = reg.value(d)
                if v is None:
                    refuse(f"{d.hex()} in nz.run is unvalued")
                s_known += w * v
            s_rhs = sum((w * c for _, w, c in rhs.get(di, [])), Fraction(0))
            rows.append((di.hex(), coef, s_rhs - s_known))
            eqs.append({"image": di.hex(), "unknown_terms": {h: str(x) for h, x in sorted(coef.items())},
                        "known_lhs_terms": len(kn), "known_lhs_sum": str(s_known), "rhs_terms": len(rhs.get(di, [])),
                        "rhs_sum": str(s_rhs), "undetermined_terms": len(co["U"].get(di, {})),
                        "known_members": [[d.hex(), str(w)] for d, w in sorted(kn.items())][:200]})   # (GR-8l's control)
        sol, rank, inc = tc.solve_exact(rows, [d.hex() for d in sample])
        res.update(equations=eqs, rank=rank, inconsistent=inc,
                   values=None if sol is None else {h: str(v) for h, v in sorted(sol.items())},
                   values_equal_run=None if sol is None else all(Fraction(sample[bytes.fromhex(h)]["x0"]) == v for h, v in sol.items()))
        log(f"unknowns mode: {len(eqs)} equations, rank {rank} of {len(sample)}, "
            f"{'solved, values = the run' if res['values_equal_run'] else 'NOT as expected'}")
    else:
        sites, nofam = [], 0
        for di in sorted(targets):
            kn = co["A"].get(di, {})
            s_known = Fraction(0)
            for d, w in sorted(kn.items()):
                v = reg.value(d)
                if v is None:
                    refuse(f"{d.hex()} in nz.run is unvalued")
                s_known += w * v
            x0s, Bs = Fraction(0), {0: Fraction(0), 1: Fraction(0)}
            members = []
            for d, w in sorted(co["U"].get(di, {}).items()):
                f = fam_lookup(F, d)
                if f is None:
                    nofam += 1
                    continue
                fam, x0, nv, tr = f
                x0s += w * x0; Bs[fam] += w * nv
                members.append([d.hex(), FAM[fam], str(w), str(x0), str(nv)])
            s_rhs = sum((w * c for _, w, c in rhs.get(di, [])), Fraction(0))
            Acst = s_known + x0s - s_rhs
            sites.append({"image": di.hex(), "known_terms": len(kn), "known_sum": str(s_known), "rhs_terms": len(rhs.get(di, [])),
                          "rhs_sum": str(s_rhs), "undetermined_terms": len(members), "A": str(Acst),
                          "B_large": str(Bs[0]), "B_small": str(Bs[1]), "members": members[:100]})
        if nofam:
            refuse(f"{nofam} undetermined co-members without a family")
        res.update(sites=sites, **outcome(sites, tc))
        log(f"family mode: {len(sites)} sites; seeing {res['n_seeing']}, contradictions {res['n_contradiction']}; "
            f"outcome {res['outcome']}")
        if F is not None and "s" in res:
            res["values_report"] = values_report(F, res["s"])
    res["wall_total_s"] = round(time.time() - t0, 1)
    json.dump(res, open(opts["out"], "w"), indent=1)
    log(f"-> {opts['out']}")
    return 0


def outcome(sites, tc):
    """GR8K_PREREG.md §4: contradiction sites, the seeing sites' exact solve, O1 / O2 / O3 per family"""
    contra = [s["image"] for s in sites if Fraction(s["B_large"]) == 0 and Fraction(s["B_small"]) == 0 and Fraction(s["A"]) != 0]
    seeing = [s for s in sites if Fraction(s["B_large"]) != 0 or Fraction(s["B_small"]) != 0]
    rows = [(s["image"], {k: Fraction(s[b]) for k, b in (("s_large", "B_large"), ("s_small", "B_small")) if Fraction(s[b]) != 0},
             -Fraction(s["A"])) for s in seeing]
    seen = {"large": any(Fraction(s["B_large"]) != 0 for s in seeing), "small": any(Fraction(s["B_small"]) != 0 for s in seeing)}
    sol, rank, inc = tc.solve_exact(rows, ["s_large", "s_small"]) if rows else (None, 0, False)
    per = {}
    det = {}
    if rows and not inc:
        # a parameter is determined iff the system restricted to its family's single-family rows, or the whole system, fixes it
        cols = ["s_large", "s_small"]
        import gr8j_dtless as gj
        r_, i_, dd = gj.rank_report([(r[1], r[2]) for r in rows], cols)
        det = dd
    single = {}
    for s in seeing:
        bl, bs = Fraction(s["B_large"]), Fraction(s["B_small"])
        if (bl != 0) != (bs != 0):
            fam = "large" if bl != 0 else "small"
            single.setdefault(fam, {}).setdefault(str(-Fraction(s["A"]) / (bl if bl != 0 else bs)), []).append(s["image"])
    for fam in ("large", "small"):
        if contra or inc:
            per[fam] = "O2"
        elif not seen[fam]:
            per[fam] = "O3"
        elif f"s_{fam}" in det:
            per[fam] = "O1"
        else:
            per[fam] = "seen, not determined"
    out = {"n_sites": len(sites), "n_seeing": len(seeing), "n_contradiction": len(contra), "contradictions": contra[:50],
           "seeing_by_family": {f: sum(1 for s in seeing if Fraction(s[f"B_{f}"]) != 0) for f in ("large", "small")},
           "rank": rank, "inconsistent": inc, "single_family_s": {f: {k: len(v) for k, v in d.items()} for f, d in single.items()},
           "outcome": per}
    if det:
        out["s"] = {k[2:]: v for k, v in det.items()}
    if inc:
        # a minimal disagreement among the single-family sites: two images giving different s
        out["disagreement"] = {f: [v[0] for v in d.values()][:2] for f, d in single.items() if len(d) > 1}
    return out


def values_report(F, s):
    """the families' values at the s found: zeros, dyadic, int32 range"""
    rep = {}
    for fam, name in FAM.items():
        if name not in s:
            continue
        sv = Fraction(s[name])
        zeros = nondy = 0
        tot = 0
        for i in range(len(F["digest"])):
            if F["fam"][i] != fam:
                continue
            tot += 1
            x = Fraction(int(F["x0n"][i]), int(F["x0d"][i])) + sv * Fraction(int(F["nn"][i]), int(F["nd"][i]))
            zeros += x == 0
            V = x * 65536
            nondy += V.denominator != 1 or abs(V) >= 2 ** 31
        rep[name] = {"s": str(sv), "members": tot, "zero": zeros, "nonzero": tot - zeros, "non_dyadic_or_out_of_range": nondy}
    return rep


if __name__ == "__main__":
    cmds = {"family": cmd_family, "sample": cmd_sample, "prodsample": cmd_prodsample, "ctlexport": cmd_ctlexport,
            "ctlfamily": cmd_ctlfamily, "scan": cmd_scan}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    sys.exit(cmds[sys.argv[1]](sys.argv[2:]))
