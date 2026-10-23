"""The structure of the cusp equations left undetermined at thirteen loops (paper section 5, "Two one-parameter
families"), read from the rows of the elimination system.

    python harness/family_structure.py <rows.npz>

<rows.npz>: the active rows of the run's checkpoint before the exact solution by components, with the known members
substituted, as cached by reference/gr8i/ref/exact_solve2.py (docs/REPRODUCE.md, step 4). Every row is
    sum_t (1/a_t) x_{g_t} = rhs,   a_t in {1, 2, 4}.

Prints:
  - the unknowns and the rows, and the connected components of the system (sizes, rows);
  - per component, the rows with exactly two unknowns (pair rows), how many of them have equal weights, and whether
    the graph of the pair rows is bipartite;
  - on a bipartite component: the kernel restricted to a pair row is n_w = -(a_w / a_u) n_u, so the kernel vector
    alternates in sign between the two sides, with ratios powers of two.
"""
import sys
import time

import numpy as np

t0 = time.time()


def say(s):
    print(f"{s} [{time.time() - t0:.0f} s]", flush=True)


def connected_components(n, a, b):
    """labels of the components of the graph on n vertices with edges (a[i], b[i]); min-label hooking + pointer
    jumping"""
    par = np.arange(n)
    while True:
        ra, rb = par[a], par[b]
        while True:
            nra, nrb = par[ra], par[rb]
            if (nra == ra).all() and (nrb == rb).all():
                break
            ra, rb = nra, nrb
        diff = ra != rb
        if not diff.any():
            break
        lo = np.minimum(ra[diff], rb[diff])
        hi = np.maximum(ra[diff], rb[diff])
        np.minimum.at(par, hi, lo)
        while True:
            npar = par[par]
            if (npar == par).all():
                break
            par = npar
    while True:
        npar = par[par]
        if (npar == par).all():
            break
        par = npar
    labs, inv = np.unique(par, return_inverse=True)
    return len(labs), inv


def main(argv):
    z = np.load(argv[0])
    NT, G, A, KN = (z[k] for k in ("NT", "G", "A", "KN"))
    nact = len(NT)
    RID = np.repeat(np.arange(nact), NT)
    unk = ~KN
    ug, uidx = np.unique(G[unk], return_inverse=True)
    U = len(ug)
    cnt = np.bincount(RID[unk], minlength=nact)
    say(f"{U:,} unknowns in {nact:,} rows; the weights a of the unknown terms: {np.unique(A[unk]).tolist()}")

    # the components of the whole system: the unknowns joined through their rows
    lr = RID[unk]
    first = np.zeros(nact, dtype=np.int64)
    np.maximum.at(first, lr, uidx + 1)
    first -= 1
    ncomp, comp = connected_components(U, uidx, first[lr])
    csz = np.bincount(comp)
    order = np.argsort(-csz)
    rcomp = np.full(nact, -1, dtype=np.int64)
    rcomp[lr] = comp[uidx]
    say(f"{ncomp} components, sizes {csz[order].tolist()}")

    # the pair rows and their 2-colouring (the doubled graph (u,0)-(w,1), (u,1)-(w,0))
    pm = (cnt == 2)[RID] & unk
    pu = uidx[pm[unk]]
    pw = A[pm]
    pa, pb, wa, wb = pu[0::2], pu[1::2], pw[0::2], pw[1::2]
    prow = RID[pm][0::2]
    ntree, tree = connected_components(U, pa, pb)
    nd, lab = connected_components(2 * U, np.concatenate([pa, pa + U]), np.concatenate([pb + U, pb]))
    root = np.full(ntree, -1)
    fst = np.unique(tree, return_index=True)[1]
    root[tree[fst]] = fst
    sigma = np.where(lab[:U] == lab[root[tree]], 1, -1)
    same = sigma[pa] == sigma[pb]
    say(f"pair rows: {len(pa):,}, forming {ntree} trees of the pair graph")
    for c in order:
        rows_c = rcomp == c
        pr = rcomp[prow] == c
        say(f"component of {csz[c]:,} unknowns: {int(rows_c.sum()):,} rows, of which {int(pr.sum()):,} pair rows "
            f"({int((pr & (wa == wb)).sum()):,} with equal weights) and {int((rows_c & (cnt >= 3)).sum()):,} with "
            f"three or more unknowns; pair rows joining the same side: {int((pr & same).sum()):,} "
            f"({'bipartite' if not (pr & same).any() else 'not bipartite'})")
    say("done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
