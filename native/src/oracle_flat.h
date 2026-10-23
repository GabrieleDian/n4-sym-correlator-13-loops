// gpu_rewrite GR-2: the ORACLE restructured as flat arrays (PLAN.md §4 GR-2). G-3's oracle() walks a member's square
// images serially in one thread with ~2 KB of local state; here every square image is one thread:
//   O1  per member: the number of square instances (z, pairing) -> offsets
//   O2  per member: the instances (member, z, the 4-cycle)
//   O3  per instance: the face rule (square_rule), and for a planar image kappa3, its map code and the lookup -> an
//       outcome and a value
//   O4  per member: the instances reduced IN ORDER exactly as oracle() does (status, value, flags, image count)
// oracle_flat() must equal oracle() member by member (status, value, flags, nimg): the gate checks it.
#pragma once
#include "bulk.h"

#define OI_SKIP 0      // a double pole: production skips the square
#define OI_ZERO 1      // a non-planar image
#define OI_VALUE 2     // a planar image: value (0 if kappa < 3 or absent from the table)
#define OI_FALLBACK 3  // the face rule undecided (flag 4)
#define OI_BOUND 4     // a bound (flag 16)
#define OI_AUTOVF 8    // or-ed: Aut storage overflow while canonicalising the image (flag 8)

HD inline int square_instances(const FG &F, int mode, uint8_t *oz, uint8_t *ou, long cap)
{
    int k = 0;
    for (int z = 0; z < F.n; z++) {
        if (F.deg[z] != 4) continue;
        uint8_t nb[4];
        for (int t = 0; t < 4; t++) nb[t] = F.nbr[F.off[z] + t];
        for (int p = 1; p < 4; p++) { uint8_t x = nb[p]; int q = p; while (q > 0 && nb[q - 1] > x) { nb[q] = nb[q - 1]; q--; } nb[q] = x; }
        const int pr[3][4] = {{0, 2, 1, 3}, {0, 1, 2, 3}, {0, 3, 1, 2}};
        for (int pp = 0; pp < 3; pp++) {
            int P_ = nb[pr[pp][0]], Q_ = nb[pr[pp][1]], R_ = nb[pr[pp][2]], S_ = nb[pr[pp][3]];
            if (!(is_solid(F, P_, R_) && is_solid(F, R_, Q_) && is_solid(F, Q_, S_) && is_solid(F, S_, P_))) continue;
            if (mode == 1 && k < cap) { oz[k] = z; ou[4 * k] = P_; ou[4 * k + 1] = R_; ou[4 * k + 2] = Q_; ou[4 * k + 3] = S_; }
            k++;
        }
    }
    return k;
}

// ---------------------------------------------------------------- GR-2b: the lean map code (G-1's GPU kernel)
// gpu_feasibility/probes/g1/mapcanon_gpu.cu's k_canon as a host/device function: the code of core.h's canon() without
// the automorphism storage (no Canon struct); the inverse darts computed in place; the dashed decoration computed at
// every root that ties or beats the running solid minimum. Returns |Aut(f)| (the roots attaining both minima), or
// -1 for a rotation that is not symmetric or a map that is not connected (the BFS cannot number every vertex).
struct LCtx {
    const uint8_t *deg, *nbr;
    uint8_t off[MAXN + 1], inv[MAXE], number[MAXN], order[MAXN], sedge[MAXN];
    int nv;
};

HD inline int lscan(LCtx &c, int v0, int i0, int mirror, uint8_t *rep)
{
    const int nv = c.nv;
    for (int v = 0; v < nv; v++) c.number[v] = 0;
    int w0 = c.nbr[c.off[v0] + i0];
    c.number[v0] = 1; c.number[w0] = 2;
    c.order[0] = v0; c.order[1] = w0;
    c.sedge[1] = c.inv[c.off[v0] + i0];
    int last = 2, act = 1, better = 0, pos = 0, tv = v0, ti = i0;
    for (;;) {
        const int dg = c.deg[tv], base = c.off[tv];
        int idx = ti;
        for (int k = 1; k < dg; k++) {
            if (mirror) idx = idx == 0 ? dg - 1 : idx - 1;
            else idx = idx == dg - 1 ? 0 : idx + 1;
            const int w = c.nbr[base + idx];
            int val;
            if (!c.number[w]) { c.sedge[last] = c.inv[base + idx]; c.order[last] = w; last++; c.number[w] = last; val = COLOFF + c.deg[w]; }
            else val = c.number[w];
            if (better) rep[pos] = val;
            else if (val > rep[pos]) return 0;
            else if (val < rep[pos]) { better = 1; rep[pos] = val; }
            pos++;
        }
        if (rep[pos] != 0) { better = 1; rep[pos] = 0; }
        pos++;
        if (act >= nv) break;
        if (act >= last) return 3;                  // not connected
        const int d = c.sedge[act];
        tv = c.order[act]; ti = d - c.off[tv]; act++;
    }
    return better ? 2 : 1;
}

HD inline int canon_lean(int nv, const uint8_t *deg, const uint8_t *nbr, int nd, const uint8_t *du, const uint8_t *dv, uint8_t *out)
{
    if (nv < 2 || nv > MAXN || nd > MAXD) return -1;
    LCtx c;
    c.nv = nv; c.deg = deg; c.nbr = nbr;
    c.off[0] = 0;
    for (int v = 0; v < nv; v++) { c.off[v + 1] = c.off[v] + deg[v]; if (c.off[v + 1] > MAXE) return -1; }
    const int ne = c.off[nv];
    for (int v = 0; v < nv; v++)
        for (int i = c.off[v]; i < c.off[v + 1]; i++) {
            const int w = nbr[i];
            int j = c.off[w];
            while (j < c.off[w + 1] && nbr[j] != v) j++;
            if (j == c.off[w + 1]) return -1;
            c.inv[i] = j;
        }
    int minstart = 255, maxend = -1;
    for (int v = 0; v < nv; v++) if (COLOFF + deg[v] < minstart) minstart = COLOFF + deg[v];
    for (int v = 0; v < nv; v++)
        if (COLOFF + deg[v] == minstart)
            for (int i = c.off[v]; i < c.off[v + 1]; i++) if (COLOFF + deg[nbr[i]] > maxend) maxend = COLOFF + deg[nbr[i]];
    for (int k = 0; k < CODE; k++) out[k] = 0;
    uint8_t *rep = out + 4;
    for (int k = 0; k < ne; k++) rep[k] = 255;
    uint16_t bestD[MAXD], D[MAXD];
    int cnt_f = 0;
    for (int v = 0; v < nv; v++) {
        if (COLOFF + deg[v] != minstart) continue;
        for (int i = 0; i < deg[v]; i++) {
            if (COLOFF + deg[nbr[c.off[v] + i]] != maxend) continue;
            for (int mirror = 0; mirror < 2; mirror++) {
                const int t = lscan(c, v, i, mirror, rep);
                if (t == 3) return -1;
                if (t == 0) continue;
                relabel_pairs(du, dv, nd, c.number, D);
                if (t == 2) { cnt_f = 1; for (int k = 0; k < nd; k++) bestD[k] = D[k]; }
                else {
                    int cmp = cmp16(D, bestD, nd);
                    if (cmp < 0) { cnt_f = 1; for (int k = 0; k < nd; k++) bestD[k] = D[k]; }
                    else if (cmp == 0) cnt_f++;
                }
            }
        }
    }
    out[0] = nv; out[1] = nd; out[2] = minstart; out[3] = maxend;
    for (int k = 0; k < nd; k++) { out[4 + ne + 2 * k] = bestD[k] >> 8; out[5 + ne + 2 * k] = bestD[k] & 255; }
    for (int k = 4 + ne + 2 * nd; k < CODE; k++) out[k] = 0;
    return cnt_f;
}

// the image of a square with k <= 1 new diagonals (core.h square_image with through = 3) as flat arrays: degrees,
// the rotation (CSR), the dashed pairs. No inverse darts (canon_lean computes them).
HD inline void square_image_lean(const FG &F, int z, const uint8_t *u, int new1, int new2, int &n, uint8_t *deg,
                                 uint8_t *nbr, int &nd, uint8_t *du, uint8_t *dv)
{
    int dmark1 = !new1, dmark2 = !new2, o = 0;
    n = F.n - 1;
    for (int x = 0; x < F.n; x++) {
        if (x == z) continue;
        int xi = x - (x > z), o0 = o;
        for (int i = F.off[x]; i < F.off[x + 1]; i++) {
            int y = F.nbr[i];
            if (y == z) {
                int other = -1;
                if (new1 && (x == u[0] || x == u[2])) other = x == u[0] ? u[2] : u[0];
                if (new2 && (x == u[1] || x == u[3])) other = x == u[1] ? u[3] : u[1];
                if (other >= 0) nbr[o++] = other - (other > z);
                continue;
            }
            nbr[o++] = y - (y > z);
        }
        deg[xi] = o - o0;
    }
    nd = 0;
    int a1 = u[0] < u[2] ? u[0] : u[2], b1 = u[0] < u[2] ? u[2] : u[0];
    int a2 = u[1] < u[3] ? u[1] : u[3], b2 = u[1] < u[3] ? u[3] : u[1];
    for (int k = 0; k < F.nd; k++) {
        int a = F.du[k], b = F.dv[k];
        if (dmark1 && a == a1 && b == b1) { dmark1 = 0; continue; }
        if (dmark2 && a == a2 && b == b2) { dmark2 = 0; continue; }
        du[nd] = a - (a > z); dv[nd] = b - (b > z); nd++;
    }
}

// one square instance's outcome (OI_*) and value; lean = 1 takes the lean path for k <= 1 (canon_lean, no kappa test:
// a non-3-connected image cannot share a code with a table entry, so its lookup gives oracle()'s 0)
HD inline int image_outcome(const FG &F, int z, const uint8_t *u, const Lookup &T, int hmode, int lean, int32_t *val)
{
    *val = 0;
    if (lean && !is_solid(F, u[0], u[2]) && !is_solid(F, u[1], u[3])) {
        int new1 = dashed_mult(F, u[0], u[2]) == 0, new2 = dashed_mult(F, u[1], u[3]) == 0;
        if (new1 + new2 <= 1) {
            int n, nd;
            uint8_t deg[MAXN], nbr[MAXE], du[MAXD], dv[MAXD], code[CODE];
            square_image_lean(F, z, u, new1, new2, n, deg, nbr, nd, du, dv);
            int na = canon_lean(n, deg, nbr, nd, du, dv, code);
            if (na < 0) return OI_BOUND;
            int32_t v = 0;
            if (!lookup(T, code, hmode, &v)) v = 0;
            *val = v;
            return OI_VALUE | (na > MAXROOT ? OI_AUTOVF : 0);
        }
    }
    FG I;
    int r = square_rule(F, z, u, I);
    if (r == -3) return OI_SKIP;
    if (r == -1) return OI_FALLBACK;
    if (r == -2) return OI_BOUND;
    if (r == 0) return OI_ZERO;
    int o = OI_VALUE;
    if (kappa3_any(I)) {
        Canon cc;
        canon(I, cc);
        if (cc.overflow) o |= OI_AUTOVF;
        int32_t v = 0;
        if (!lookup(T, cc.code, hmode, &v)) v = 0;
        *val = v;
    }
    return o;
}

// the per-member reduction of its instances, in order, exactly as core.h oracle() accumulates them
HD inline void reduce_outcomes(const uint8_t *ot, const int32_t *iv, long n, uint8_t *status, int32_t *value, int *flags_out)
{
    int known_set = 0, zero = 0, flags = 0;
    int32_t known = 0;
    for (long i = 0; i < n; i++) {
        int o = ot[i] & 7;
        if (ot[i] & OI_AUTOVF) flags |= 8;
        if (o == OI_SKIP) continue;
#ifdef PL_MUTANT_REDUCE_NOFALLBACK
        if (o == OI_FALLBACK) continue;
#else
        if (o == OI_FALLBACK) { flags |= 4; continue; }
#endif
        if (o == OI_BOUND) { flags |= 16; continue; }
        if (o == OI_ZERO) { zero = 1; continue; }
        if (known_set && known != iv[i]) flags |= 1;
        known = iv[i]; known_set = 1;
    }
    int s;
    if (known_set) { if (zero && known != 0) flags |= 2; s = known == 0 ? 2 : 3; }
    else { known = 0; s = zero ? 1 : 0; }
    *status = (uint8_t)s; *value = known; *flags_out = flags;
}

// per member, lean: oracle()'s square scan with the lean per-image path, reduced by reduce_outcomes
HD inline int oracle_member_lean(const FG &F, const Lookup &T, int hmode, int32_t *val, int *flags, int *nimg)
{
    uint8_t oz[64], ou[256], ot[64];
    int32_t iv[64];
    int k = square_instances(F, 1, oz, ou, 64);
    if (k > 64) { *flags = 16; *val = 0; *nimg = k; return 0; }
    for (int i = 0; i < k; i++) ot[i] = (uint8_t)image_outcome(F, oz[i], ou + 4 * i, T, hmode, 1, iv + i);
    uint8_t st;
    reduce_outcomes(ot, iv, k, &st, val, flags);
    *nimg = k;
    return st;
}

struct FlatOracleTimes { double count = 0, fill = 0, images = 0, reduce = 0; };

inline void oracle_members_lean(const device_vector<uint8_t> &crec, const device_vector<long> &rep, long NM,
                                const Table &T, int hmode, Members &M)
{
    M.n = NM;
    M.stat.resize(NM); M.val.resize(NM); M.flags.resize(NM); M.nimg.resize(NM);
    const uint8_t *cr = RAW(crec); const long *rp = RAW(rep); Lookup LT = T.view();
    uint8_t *st = RAW(M.stat); int32_t *va = RAW(M.val); int *fl = RAW(M.flags), *ni = RAW(M.nimg); int hm = hmode;
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NM), [=] HD (long m) {
        FG F; fg_from_rec(cr + rp[m] * REC, F);
        int f, n; int32_t v;
        st[m] = (uint8_t)oracle_member_lean(F, LT, hm, &v, &f, &n);
        va[m] = v; fl[m] = f; ni[m] = n; });
}

// members: their records (crec, the candidate rows rep[m]); T the loop-(L-1) table
// ec (optional): the run's counters -- the fill pass is capped at the count pass and checked against it (GR-5, the GR-3
// review's finding 1): a disagreement bumps E_SURVEY_FILL and its instances are not imaged
inline void oracle_flat(const device_vector<uint8_t> &crec, const device_vector<long> &rep, long NM, const Table &T,
                        int hmode, Members &M, FlatOracleTimes &tm, long *ninst, int lean = 0, ull *ec = nullptr)
{
    double t = pl_now();
    device_vector<int> cnt(NM);
    const uint8_t *cr = RAW(crec); const long *rp = RAW(rep); int *cn = RAW(cnt);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NM), [=] HD (long m) {
        FG F; fg_from_rec(cr + rp[m] * REC, F);
        cn[m] = square_instances(F, 0, 0, 0, 0); });
    device_vector<long> off(NM + 1, 0);
    thrust::inclusive_scan(cnt.begin(), cnt.end(), off.begin() + 1);
    long NI = off[NM];
    *ninst = NI;
    pl_sync(); tm.count = pl_now() - t; t = pl_now();
    device_vector<int> im(NI, -1);
    device_vector<uint8_t> iz(NI), iu((size_t)NI * 4);
    const long *of = RAW(off); int *imm = RAW(im); uint8_t *izz = RAW(iz), *iuu = RAW(iu);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NM), [=] HD (long m) {
        FG F; fg_from_rec(cr + rp[m] * REC, F);
        long o = of[m], cap = of[m + 1] - o;
        int k = square_instances(F, 1, izz + o, iuu + 4 * o, cap);
#ifdef PL_MUTANT_FILL_SQUARE
        k = k > 0 ? k - 1 : k;
#endif
        if (k != cap && ec) bump(ec, E_SURVEY_FILL);
        for (int j = 0; j < k && j < cap; j++) imm[o + j] = (int)m; });
    pl_sync(); tm.fill = pl_now() - t; t = pl_now();
    device_vector<uint8_t> out(NI);
    device_vector<int32_t> ival(NI);
    uint8_t *ot = RAW(out); int32_t *iv = RAW(ival); Lookup LT = T.view(); int hm = hmode, ln = lean;
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NI), [=] HD (long i) {
        if (imm[i] < 0) { ot[i] = 0; iv[i] = 0; return; }       // an instance its fill did not write (counted)
        FG F; fg_from_rec(cr + rp[imm[i]] * REC, F);
        int32_t v;
        ot[i] = (uint8_t)image_outcome(F, izz[i], iuu + 4 * i, LT, hm, ln, &v);
        iv[i] = v; });
    pl_sync(); tm.images = pl_now() - t; t = pl_now();
    M.n = NM;
    M.stat.resize(NM); M.val.resize(NM); M.flags.resize(NM); M.nimg.resize(NM);
    uint8_t *st = RAW(M.stat); int32_t *va = RAW(M.val); int *fl = RAW(M.flags), *ni = RAW(M.nimg);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NM), [=] HD (long m) {
        reduce_outcomes(ot + of[m], iv + of[m], of[m + 1] - of[m], st + m, va + m, fl + m);
        ni[m] = (int)(of[m + 1] - of[m]); });
    pl_sync(); tm.reduce = pl_now() - t;
}
