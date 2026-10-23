"""Read-only exact solve of the L = 13 run's elimination system (the checkpoint after det13), a reference for GR-8i.

    python exact_solve.py <plrun run dir> <out dir>

Every active record of the checkpoint is a row  sum_t (1/a_t) x_{g_t} = rhsV / (2^16 rden), x in units of c (the value),
the known members substituted (val / 2^16). The rows with exactly two unknowns give a spanning forest (BFS from the
smallest unknown id of each pair component): every unknown becomes alpha + beta * t_c (exact Fractions). The other rows
are linear equations over the components' parameters t_c, solved exactly; then EVERY row is checked exactly with the
solved values. Writes the values (dyadic V = 2^16 c, int32) of the unknowns and a summary json.
"""
import json
import struct
import sys
import time
from fractions import Fraction as F

import numpy as np

D, OUT = sys.argv[1], sys.argv[2]
H = 680
t0 = time.time()
ck = np.memmap(f"{D}/ckpt/ckpt.bin", dtype=np.uint8, mode="r")
hdr = bytes(ck[:H])
n, nkeys, rec_bytes, nrecords, logb, nact, tn, nrecs = struct.unpack_from("<8q", hdr, 424)
known = np.asarray(ck[H:H + n])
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
RID = np.repeat(np.arange(nact), NT)
KN = known[G].astype(bool)
print(f"read {nact} rows, {TOT} terms, {time.time() - t0:.0f} s", flush=True)

# unknown variables and per-row unknown counts
ug = np.unique(G[~KN])
U = len(ug)
uidx = np.full(TOT, -1, dtype=np.int64)
uidx[~KN] = np.searchsorted(ug, G[~KN])
key = np.unique(RID[~KN] * (1 << 22) + uidx[~KN])
cnt = np.bincount(key >> 22, minlength=nact)
print(f"{U} unknowns; rows by unknowns: 2: {(cnt == 2).sum()}, 3+: {(cnt >= 3).sum()}, <2: {(cnt < 2).sum()}", flush=True)


def row_eq(e):
    """the exact row: ({unknown index: coefficient}, rhs)"""
    a, b = tstart[e], tstart[e] + NT[e]
    rhs = F(int(RHSV[e]), 65536 * int(RDEN[e]))
    c = {}
    for t in range(a, b):
        w = F(1, int(A[t]))
        if KN[t]:
            rhs -= w * F(int(val[G[t]]), 65536)
        else:
            u = int(uidx[t]); c[u] = c.get(u, 0) + w
    return {u: w for u, w in c.items() if w != 0}, rhs


# the pair rows' graph and a BFS forest (numpy), roots = the smallest unknown index of each component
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
bfs = []
for r in range(U):
    if parent[r] != -2:
        continue
    parent[r] = -1; comp[r] = r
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
        parent[cand] = src[first]; prow_of[cand] = crow[first]; comp[cand] = r
        front = cand
        if len(front): bfs.append(front)
roots = np.nonzero(parent == -1)[0]
print(f"forest: {len(roots)} roots, {time.time() - t0:.0f} s", flush=True)

# affine forms along the forest, in BFS order (exact)
alpha = {}; beta = {}
for r in roots:
    alpha[int(r)] = F(0); beta[int(r)] = F(1)
for front in bfs:
    for v in front.tolist():
        if parent[v] == -1:
            continue
        p = int(parent[v]); c, rhs = row_eq(int(prow_of[v]))
        # c[p] x_p + c[v] x_v = rhs
        alpha[v] = (rhs - c[p] * alpha[p]) / c[v]
        beta[v] = (-c[p] * beta[p]) / c[v]
big = max(max(abs(x.numerator).bit_length(), x.denominator.bit_length()) for x in list(beta.values()) + list(alpha.values()))
print(f"affine forms: largest numerator / denominator {big} bits, {time.time() - t0:.0f} s", flush=True)

# the parameters: every row not in the forest gives sum_c k_c t_c = r; reduce against a growing basis (exact)
tree = set(prow_of[prow_of >= 0].tolist())
basis = []   # (pivot comp, {comp: coef}, rhs)
checks = 0
for e in range(nact):
    if e in tree:
        continue
    c, rhs = row_eq(e)
    k = {}
    r = rhs
    for u, w in c.items():
        r -= w * alpha[u]
        cc = int(comp[u]); k[cc] = k.get(cc, 0) + w * beta[u]
    k = {q: w for q, w in k.items() if w != 0}
    for pv, bk, br in basis:
        if pv in k:
            f = k[pv] / bk[pv]
            for q, w in bk.items():
                k[q] = k.get(q, 0) - f * w
            r -= f * br
            k = {q: w for q, w in k.items() if w != 0}
    if k:
        basis.append((min(k), k, r))
    elif r != 0:
        print(f"INCONSISTENT row {e}", flush=True); sys.exit(2)
    else:
        checks += 1
    if len(basis) == len(roots) and e % 1000000 == 0:
        print(f"  row {e}: rank {len(basis)} (full), {checks} checks, {time.time() - t0:.0f} s", flush=True)
rank = len(basis)
print(f"parameter system: rank {rank} of {len(roots)}, {checks} rows consistent, {time.time() - t0:.0f} s", flush=True)

summary = {"unknowns": U, "rows": int(nact), "terms": TOT, "forest_roots": int(len(roots)), "param_rank": rank,
           "consistent_rows": checks, "affine_max_bits": big}
if rank == len(roots):
    # back-substitute the parameters (the basis is triangular in its pivots)
    T = {}
    for pv, bk, br in reversed(basis):
        s = br - sum(w * T[q] for q, w in bk.items() if q != pv)
        T[pv] = s / bk[pv]
    X = {u: alpha[u] + beta[u] * T[int(comp[u])] for u in alpha}
    # EVERY row checked exactly
    bad = 0
    for e in range(nact):
        c, rhs = row_eq(e)
        if sum(w * X[u] for u, w in c.items()) != rhs:
            bad += 1
    dy = [u for u, x in X.items() if (x * 65536).denominator != 1 or abs(x * 65536) >= 2 ** 31]
    V = np.array([int(X[u] * 65536) if u not in set(dy) else 0 for u in range(U)], dtype=np.int64)
    np.save(f"{OUT}/unknown_gids.npy", ug); np.save(f"{OUT}/values_V.npy", V)
    nz = int((V != 0).sum())
    summary |= {"all_rows_exact": bad == 0, "bad_rows": bad, "non_dyadic": len(dy), "nonzero_values": nz,
                "zero_values": U - nz, "values_sha256_note": "values_V.npy beside unknown_gids.npy"}
print(json.dumps(summary), flush=True)
json.dump(summary, open(f"{OUT}/exact_solve.json", "w"), indent=1)
