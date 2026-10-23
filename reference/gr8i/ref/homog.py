"""Are the L = 13 elimination system's components homogeneous (every row's rhs, known members substituted, = 0)?
Exact integers: rhs * 65536 * 48 = rhsV * 48 / rden - sum_known V * 48 / a  (rden in 1..4, a in {1, 2, 4})."""
import json, sys, time
import numpy as np
OUT = sys.argv[1]
t0 = time.time()
z = np.load(f"{OUT}/rows.npz")
NT, RHSV, RDEN, G, A, KN, VK = (z[k] for k in ("NT", "RHSV", "RDEN", "G", "A", "KN", "VK"))
nact = len(NT); TOT = int(NT.sum())
RID = np.repeat(np.arange(nact), NT)
assert ((RHSV * 48) % RDEN == 0).all() and ((48 % A) == 0).all()
r48 = RHSV * 48 // RDEN - np.bincount(RID, weights=None, minlength=nact) * 0
kn = KN.astype(bool)
sub = np.zeros(nact, dtype=np.int64)
np.add.at(sub, RID[kn], VK[kn] * (48 // A[kn]))
r48 = r48 - sub
# components by the unknowns (union-find, vectorised)
ug, ui = np.unique(G[~kn], return_inverse=True)
R = RID[~kn]; C = ui
o = np.lexsort((C, R)); Rs, Cs = R[o], C[o]
same = Rs[1:] == Rs[:-1]
ea, eb = Cs[:-1][same], Cs[1:][same]
par = np.arange(len(ug))
while True:
    ra, rb = par[ea], par[eb]
    while True:
        nra, nrb = par[ra], par[rb]
        if (nra == ra).all() and (nrb == rb).all(): break
        ra, rb = nra, nrb
    d = ra != rb
    if not d.any(): break
    np.minimum.at(par, np.maximum(ra[d], rb[d]), np.minimum(ra[d], rb[d]))
    while True:
        npar = par[par]
        if (npar == par).all(): break
        par = npar
rowroot = np.full(nact, -1); rowroot[Rs] = par[Cs]
labs, csz = np.unique(par, return_counts=True)
res = []
for lab, sz in sorted(zip(labs, csz), key=lambda x: -x[1]):
    m = rowroot == lab
    res.append({"unknowns": int(sz), "rows": int(m.sum()), "rows_rhs_nonzero": int((r48[m] != 0).sum()),
                "rows_with_known_members": int(np.bincount(RID[kn], minlength=nact)[m].astype(bool).sum())})
nzv = int((VK[kn] != 0).sum())
print(json.dumps({"components": res, "known_terms": int(kn.sum()), "known_terms_nonzero_value": nzv, "wall_s": round(time.time() - t0)}))
