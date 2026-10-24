"""(exact_solve3: exact_solve2 + the analysis of a rank-deficient parameter system.)
Read-only exact solve of the L = 13 run's elimination system (the checkpoint after det13), a reference for GR-8i.

    python exact_solve2.py <plrun run dir> <out dir>

(exact_solve.py stalled in its affine forms: one random read of the 10.6 GB value table per known member, on GPFS.
Here the known members' values are gathered once, in sorted order, and the rows' arrays cached in <out>/rows.npz.)

Every active record of the checkpoint is a row  sum_t (1/a_t) x_{g_t} = rhsV / (2^16 rden), x in units of c (the value),
the known members substituted (val / 2^16). The rows with exactly two unknowns give a spanning forest (BFS from the
smallest unknown id of each pair component): every unknown becomes alpha + beta * t_c (exact Fractions). The other rows
are linear equations over the forest's parameters t_c, solved exactly; then EVERY row is checked exactly with the
solved values. Writes the values (dyadic V = 2^16 c) of the unknowns and a summary json.
"""
import hashlib
import json
import os
import struct
import sys
import time
from fractions import Fraction as F

import numpy as np

D, OUT = sys.argv[1], sys.argv[2]
H = 680
t0 = time.time()
def say(s): print(f"{s} [{time.time() - t0:.0f} s]", flush=True)

ck = np.memmap(f"{D}/ckpt/ckpt.bin", dtype=np.uint8, mode="r")
n, nkeys, rec_bytes, nrecords, logb, nact, tn, nrecs = struct.unpack_from("<8q", bytes(ck[:H]), 424)
cache = f"{OUT}/rows.npz"
# the cache is a function of the checkpoint: bound to ckpt.bin's sha256 and records.seg's size and mtime (a change
# detector for the segment, which is too large to hash here); a cache of another checkpoint, or of none, is refused
_h = hashlib.sha256()
with open(f"{D}/ckpt/ckpt.bin", "rb") as _f:
    for _b in iter(lambda: _f.read(1 << 24), b""):
        _h.update(_b)
_st = os.stat(f"{D}/ckpt/records.seg")
INPUTS = {"ckpt.bin_sha256": _h.hexdigest(), "records.seg": [_st.st_size, _st.st_mtime_ns]}
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


if os.path.exists(cache):
    side = json.load(open(cache + ".inputs.json")) if os.path.exists(cache + ".inputs.json") else {}
    if {k: side.get(k) for k in INPUTS} != INPUTS or side.get("rows.npz_sha256") != _sha(cache):
        sys.exit(f"{cache} is not the cache this checkpoint wrote ({cache}.inputs.json); remove it or use another <out dir>")
    z = np.load(cache)
    NT, RHSV, RDEN, G, A, KN, VK = (z[k] for k in ("NT", "RHSV", "RDEN", "G", "A", "KN", "VK"))
    say(f"rows from the cache {cache}")
else:
    known = ck[H:H + n]
    val = np.memmap(f"{D}/ckpt/ckpt.bin", dtype=np.int32, mode="r", offset=H + n, shape=(n,))
    off = H + n * 8 + (tn + 7) // 8
    pos = np.frombuffer(bytes(ck[off:off + nact * 8]), dtype=np.int64).copy()
    pos.sort()
    st = np.memmap(f"{D}/ckpt/records.seg", dtype=np.uint8, mode="r")
    def gather(p, k): return st[(p[:, None] + np.arange(k)).ravel()].reshape(-1, k).copy()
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
    say("records read")
    ug_all, inv = np.unique(G, return_inverse=True)            # sorted: the gathers below read the tables in order
    KN = np.asarray(known[ug_all]).astype(bool)[inv]
    VK = np.where(KN, np.asarray(val[ug_all]).astype(np.int64)[inv], 0)
    say("known flags and values gathered")
    np.savez(cache, NT=NT, RHSV=RHSV, RDEN=RDEN, G=G, A=A, KN=KN, VK=VK)
    json.dump(dict(INPUTS, **{"rows.npz_sha256": _sha(cache)}), open(cache + ".inputs.json", "w"))
TOT = int(NT.sum())
tstart = np.cumsum(NT) - NT
RID = np.repeat(np.arange(nact), NT)
say(f"{nact} rows, {TOT} terms; distinct a: {np.unique(A).size} (min {A.min()}, max {A.max()}); rden range {RDEN.min()}..{RDEN.max()}")

ug = np.unique(G[~KN])
U = len(ug)
uidx = np.full(TOT, -1, dtype=np.int64)
uidx[~KN] = np.searchsorted(ug, G[~KN])
key = np.unique(RID[~KN] * (1 << 22) + uidx[~KN])
cnt = np.bincount(key >> 22, minlength=nact)
dup = int((~KN).sum() - key.size)
say(f"{U} unknowns; rows by unknowns: 2: {(cnt == 2).sum()}, 3+: {(cnt >= 3).sum()}, <2: {(cnt < 2).sum()}; repeated unknown terms {dup}")

# per-row Python lists for the exact loops (numpy scalar indexing is slow)
tsl, ntl = tstart.tolist(), NT.tolist()
Al, KNl, VKl, UIl = A.tolist(), KN.tolist(), VK.tolist(), uidx.tolist()
RHl, RDl = RHSV.tolist(), RDEN.tolist()
inv_a = {}
def w_of(a):
    w = inv_a.get(a)
    if w is None: w = inv_a[a] = F(1, a)
    return w
def row_eq(e):
    """the exact row: ({unknown index: coefficient}, rhs); the known members substituted"""
    a = tsl[e]; b = a + ntl[e]
    rhs = F(RHl[e], 65536 * RDl[e])
    c = {}
    for t in range(a, b):
        w = w_of(Al[t])
        if KNl[t]:
            if VKl[t]: rhs -= w * F(VKl[t], 65536)
        else:
            u = UIl[t]; c[u] = c.get(u, 0) + w
    z = [u for u, w in c.items() if w == 0]
    if z: print(f"  row {e}: {len(z)} unknown(s) with a zero net coefficient", flush=True)
    return {u: w for u, w in c.items() if w != 0}, rhs

# the pair rows' graph and a BFS forest (numpy), roots = the smallest unknown index of each pair component
pr = np.nonzero(cnt == 2)[0]
kk = key[np.isin(key >> 22, pr)]
pa, pb = (kk[0::2] & ((1 << 22) - 1)), (kk[1::2] & ((1 << 22) - 1))
prow = kk[0::2] >> 22
deg = np.bincount(np.concatenate([pa, pb]), minlength=U)
nbr_off = np.concatenate([[0], np.cumsum(deg)])
order = np.argsort(np.concatenate([pa, pb]), kind="stable")
nbr = np.concatenate([pb, pa])[order]
nrow = np.concatenate([prow, prow])[order]
parent = np.full(U, -2, dtype=np.int64)     # -2 unvisited, -1 root
prow_of = np.full(U, -1, dtype=np.int64)
comp = np.full(U, -1, dtype=np.int64)
depth = np.zeros(U, dtype=np.int64)
bfs = []
for r in range(U):
    if parent[r] != -2:
        continue
    parent[r] = -1; comp[r] = r
    front = np.array([r]); bfs.append(front); d = 0
    while len(front):
        s_ = nbr_off[front]; e_ = nbr_off[front + 1]
        ln = e_ - s_
        idx = np.repeat(s_, ln) + (np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln))
        cand, crow = nbr[idx], nrow[idx]
        src = np.repeat(front, ln)
        new = parent[cand] == -2
        cand, crow, src = cand[new], crow[new], src[new]
        cand, first = np.unique(cand, return_index=True)
        d += 1
        parent[cand] = src[first]; prow_of[cand] = crow[first]; comp[cand] = r; depth[cand] = d
        front = cand
        if len(front): bfs.append(front)
roots = np.nonzero(parent == -1)[0]
say(f"forest: {len(roots)} roots, max depth {depth.max()}, mean depth {depth.mean():.1f}")

# affine forms along the forest, in BFS order (exact): x_v = alpha_v + beta_v t_{comp(v)}
alpha = [None] * U; beta = [None] * U
for r in roots.tolist():
    alpha[r] = F(0); beta[r] = F(1)
par_l, prow_l = parent.tolist(), prow_of.tolist()
bits = lambda x: max(abs(x.numerator).bit_length(), x.denominator.bit_length())
done = 0; mb = 0
for front in bfs:
    for v in front.tolist():
        p = par_l[v]
        if p == -1:
            continue
        c, rhs = row_eq(prow_l[v])
        alpha[v] = (rhs - c[p] * alpha[p]) / c[v]
        beta[v] = (-c[p] * beta[p]) / c[v]
        done += 1
        if done % 200000 == 0:
            mb = max(mb, max(bits(alpha[v]), bits(beta[v])))
            say(f"  {done} affine forms; bits at the sample {bits(alpha[v])}/{bits(beta[v])}, sampled max {mb}")
big_a = max(bits(x) for x in alpha); big_b = max(bits(x) for x in beta)
say(f"affine forms: largest alpha {big_a} bits, beta {big_b} bits")

# the parameters: every row not in the forest gives sum_c k_c t_c = r; reduce against a growing basis (exact)
tree = np.zeros(nact, dtype=bool); tree[prow_of[prow_of >= 0]] = True
treel = tree.tolist(); comp_l = comp.tolist()
basis = {}   # pivot comp -> ({comp: coef}, rhs), each row reduced by the earlier ones (echelon in insertion order)
border = []
checks = 0
for e in range(nact):
    if treel[e]:
        continue
    c, rhs = row_eq(e)
    k = {}
    r = rhs
    for u, w in c.items():
        r -= w * alpha[u]
        cc = comp_l[u]; k[cc] = k.get(cc, 0) + w * beta[u]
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
        say(f"  row {e}: parameter rank {len(basis)} of {len(roots)}")
    elif r != 0:
        say(f"INCONSISTENT row {e}"); sys.exit(2)
    else:
        checks += 1
    if e % 2000000 == 0:
        say(f"  row {e}: rank {len(basis)}, {checks} rows consistent")
rank = len(basis)
say(f"parameter system: rank {rank} of {len(roots)}, {checks} rows consistent")


import pickle
pickle.dump({"border": border, "basis": basis, "roots": roots.tolist()}, open(f"{OUT}/param_basis.pkl", "wb"))
# which parameters are determined: the reduced row echelon form of the basis over the 51 parameters
P = [int(r) for r in roots]
rows_ = [dict(basis[pv][0]) | {"_": basis[pv][1]} for pv in border]
piv = []
for i in range(len(rows_)):
    r = rows_[i]
    p = min(q for q in r if q != "_" and r[q] != 0)
    f = r[p]
    rows_[i] = r = {q: w / f for q, w in r.items() if w != 0}
    for j in range(len(rows_)):
        if j != i and p in rows_[j] and rows_[j][p] != 0:
            g = rows_[j][p]
            rows_[j] = {q: rows_[j].get(q, 0) - g * r.get(q, 0) for q in set(rows_[j]) | set(r)}
            rows_[j] = {q: w for q, w in rows_[j].items() if w != 0}
    piv.append(p)
det = {}
for i, p in enumerate(piv):
    r = rows_[i]
    if all(q == p or q == "_" for q in r):
        det[p] = r.get("_", F(0))
free = [p for p in P if p not in det]
size = {int(r): 0 for r in roots}
for c in comp_l:
    size[c] += 1
# the union-find components of the whole system (rows join their unknowns)
par = list(range(U))
def find(x):
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
for e in range(nact):
    a = tsl[e]; b = a + ntl[e]
    us = [UIl[t] for t in range(a, b) if not KNl[t]]
    for u in us[1:]:
        ra, rb = find(us[0]), find(u)
        if ra != rb: par[max(ra, rb)] = min(ra, rb)
croot = [find(u) for u in range(U)]
csize = {}
for c in croot: csize[c] = csize.get(c, 0) + 1
tree_comp = {p: croot[p] for p in P}
out = {"params": len(P), "rank": len(border), "determined_params": len(det), "free_params": len(free),
       "free_trees": [{"root": p, "unknowns": size[p], "component_unknowns": csize[tree_comp[p]]} for p in free],
       "components": sorted(csize.values(), reverse=True),
       "determined_unknowns": sum(size[p] for p in det), "undetermined_unknowns": sum(size[p] for p in free)}
# the determined unknowns' values; every row whose unknowns are all determined checked exactly
X = {u: alpha[u] + beta[u] * det[comp_l[u]] for u in range(U) if comp_l[u] in det}
bad = 0; checked = 0
for e in range(nact):
    c, rhs = row_eq(e)
    if all(u in X for u in c):
        checked += 1
        if sum(w * X[u] for u, w in c.items()) != rhs: bad += 1
dy = sum(1 for x in X.values() if (x * 65536).denominator != 1)
out |= {"rows_all_determined": checked, "bad_rows": bad, "non_dyadic": dy,
        "nonzero_determined": sum(1 for x in X.values() if x != 0)}
uu = sorted(X)
np.save(f"{OUT}/det_unknown_gids.npy", ug[uu]); np.save(f"{OUT}/det_values_V.npy", np.array([int(X[u] * 65536) if (X[u] * 65536).denominator == 1 else 0 for u in uu], dtype=np.int64))
say(json.dumps(out))
json.dump(out, open(f"{OUT}/exact_solve3.json", "w"), indent=1)
