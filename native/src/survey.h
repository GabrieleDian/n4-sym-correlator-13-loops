// gpu_rewrite GR-1: the survey (GR1_PREREG.md). A driver's DT orbits, the pinch of each orbit's representative on
// the driver's rotation system (the image's embedding DERIVED by an edge contraction, not computed), the image's class
// and its fibre key, the weight data (|Aut(image, cusp)|) and the contribution v_d / sym.
#pragma once
#include "bulk.h"

#define MAXRAWDT 512
#define KEY_KIND 184          // fibre key layout: [0, 176) the host map's code, [184] the kind, [185, 189) the cusp
#define KEY_DECO 185          // decoration (GR1_PREREG.md); 4 + MAXE + 2 MAXD = 172 <= 176
static_assert(4 + MAXE + 2 * MAXD <= 176, "the map code must fit below the key's tail");

// image classes (G-2's fclass numbering where production has one)
#define PC_DIRECT 0           // planar, simple, connected, 3-connected: key = the image's code
#define PC_H0 1               // the chord is new and not cofacial, H0 3-connected: non-planar, key = H0's code
#define PC_DP 2               // a double pole
#define PC_DISC 3             // disconnected
#define PC_PK 4               // planar with kappa < 3
#define PC_UNDEC 8            // chord not cofacial in the derived embedding, H0 not 3-connected: undecided on the GPU
#define PC_ERR 9              // an embedding or bound error
HD inline int pc_keyable(int c) { return c == PC_DIRECT || c == PC_H0; }

// the fibre key of a host map g (canonical form c) with the cusp (apex; w1, w2); kind 1 = the image itself, 2 = H0 of
// a sideways image (the chord is (w1, w2)). Returns |Aut(host, cusp)| (the decoration's stabiliser), or -1.
HD inline int fibre_key(const FG &g, const Canon &c, int apex, int w1, int w2, int kind, uint8_t *key)
{
    if (4 + g.ne + 2 * g.nd > 176) return -1;
    for (int k = 0; k < CODE; k++) key[k] = k < 176 ? c.code[k] : 0;
    uint8_t hu[2] = {(uint8_t)apex, (uint8_t)apex}, hv[2] = {(uint8_t)w1, (uint8_t)w2}, o4[4];
    int stab = tagged_min(g, c, hu, hv, 2, o4);
    key[KEY_KIND] = (uint8_t)kind;
    for (int t = 0; t < 4; t++) key[KEY_DECO + t] = o4[t];
    return stab;
}

HD inline uint32_t adjmask(const FG &g, int v)
{
    uint32_t m = 0;
    for (int i = g.off[v]; i < g.off[v + 1]; i++) m |= 1u << g.nbr[i];
    return m;
}

// DT orbits of g in production's order (highlights.raw_double_triangles over a sorted adjacency: solid edges (u, v),
// u < v ascending, then the pairs w1 < w2 of common solid neighbours ascending); an orbit's representative is its first
// raw DT, sym = |Aut(g, DT)|. mode 0 counts, 1 writes up to cap orbits. Returns the orbit count, or -1 beyond MAXRAWDT.
HD inline int dt_orbits(const FG &g, const Canon &c, int mode, uint8_t *ou, uint8_t *ov, uint8_t *ow1, uint8_t *ow2,
                        uint16_t *osym, int cap)
{
    uint64_t key[MAXRAWDT];
    uint16_t st[MAXRAWDT];
    uint8_t rr[MAXRAWDT][4];
    uint32_t adj[MAXN];
    for (int v = 0; v < g.n; v++) adj[v] = adjmask(g, v);
    int R = 0;
    for (int u = 0; u < g.n; u++)
        for (int v = u + 1; v < g.n; v++) {
            if (!((adj[u] >> v) & 1u)) continue;
            uint32_t com = adj[u] & adj[v];
            for (int a = 0; a < g.n; a++) {
                if (!((com >> a) & 1u)) continue;
                for (int b = a + 1; b < g.n; b++) {
                    if (!((com >> b) & 1u)) continue;
                    if (R >= MAXRAWDT) return -1;
                    uint8_t dt[4] = {(uint8_t)u, (uint8_t)v, (uint8_t)a, (uint8_t)b}, o10[10];
                    st[R] = (uint16_t)dt_key(g, c, dt, o10);
                    uint64_t k = 0;
                    for (int t = 0; t < 10; t++) k = (k << 5) | (o10[t] & 31);
                    key[R] = k;
                    rr[R][0] = u; rr[R][1] = v; rr[R][2] = a; rr[R][3] = b;
                    R++;
                }
            }
        }
    int no = 0;
    for (int r = 0; r < R; r++) {
        int rep = 1;
        for (int q = 0; q < r && rep; q++) if (key[q] == key[r]) rep = 0;
        if (!rep) continue;
        if (mode == 1 && no < cap) { ou[no] = rr[r][0]; ov[no] = rr[r][1]; ow1[no] = rr[r][2]; ow2[no] = rr[r][3]; osym[no] = st[r]; }
        no++;
    }
    return no;
}

// the solid components of g, with an optional extra edge (x, y) (x < 0: none)
HD inline int components(const FG &g, int x, int y)
{
    uint32_t seen = 0;
    int comps = 0;
    for (int s = 0; s < g.n; s++) {
        if ((seen >> s) & 1u) continue;
        comps++;
        uint32_t fr = 1u << s;
        seen |= fr;
        while (fr) {
            uint32_t nx = 0;
            for (int t = 0; t < g.n; t++) if ((fr >> t) & 1u) {
                nx |= adjmask(g, t);
                if (x >= 0 && t == x) nx |= 1u << y;
                if (x >= 0 && t == y) nx |= 1u << x;
            }
            nx &= ~seen;
            seen |= nx; fr = nx;
        }
    }
    return comps;
}

// The pinch of the DT (u, v; w1, w2) of F (u < v, w1 < w2) on F's rotation system (pinch.pinch_double_triangle):
// consume (u, v), (v, w1), (v, w2), merge v into u with net multiplicities summed, +1 on (w1, w2), relabel without v.
// H = the contracted graph (no chord), embedded: u's rotation with its v-entry replaced by v's rotation after u, the
// consumed and cancelled darts deleted. I = the image (H + the chord inserted in the face holding both wings, or H
// when the chord is cancelled). Returns the class; apex, a, b = the cusp in the image's labels.
HD inline int pinch_embed(const FG &F, int u, int v, int w1, int w2, FG &H, FG &I, int &apex, int &a, int &b)
{
    const int n = F.n;
    if (n < 4 || n > MAXN) return PC_ERR;
    int8_t net[MAXN][MAXN];
    for (int x = 0; x < n; x++) for (int y = 0; y < n; y++) net[x][y] = 0;
    for (int x = 0; x < n; x++) for (int i = F.off[x]; i < F.off[x + 1]; i++) net[x][F.nbr[i]] += 1;
    for (int k = 0; k < F.nd; k++) { net[F.du[k]][F.dv[k]] -= 1; net[F.dv[k]][F.du[k]] -= 1; }
    uint8_t solidu[MAXN], solidv[MAXN];
    for (int x = 0; x < n; x++) { solidu[x] = net[u][x] == 1; solidv[x] = net[v][x] == 1; }
    if (net[u][v] != 1 || net[u][w1] != 1 || net[u][w2] != 1 || net[v][w1] != 1 || net[v][w2] != 1) return PC_ERR;
    net[u][v] = net[v][u] = 0;
    net[v][w1] = net[w1][v] = 0;
    net[v][w2] = net[w2][v] = 0;
    for (int x = 0; x < n; x++) {
        if (x == u || x == v) continue;
        net[u][x] += net[v][x]; net[x][u] = net[u][x];
        net[v][x] = net[x][v] = 0;
    }
    net[w1][w2] += 1; net[w2][w1] = net[w1][w2];
    for (int x = 0; x < n; x++) for (int y = 0; y < n; y++) if (net[x][y] >= 2) return PC_DP;
    // which darts survive: a dart of u (resp. v) to x survives iff it was solid and the final net is 1
#ifdef PL_SAFE
#define keep_u(x) (solidu[x] && (x) != v && net[u][x] == 1)
#define keep_v(x) (solidv[x] && (x) != u && (x) != w1 && (x) != w2 && net[u][x] == 1)
#define rl(x) ((x) - ((x) > v))
#else
    auto keep_u = [&](int x) { return solidu[x] && x != v && net[u][x] == 1; };
    auto keep_v = [&](int x) { return solidv[x] && x != u && x != w1 && x != w2 && net[u][x] == 1; };
#endif
    const int nn = n - 1;
#ifndef PL_SAFE
    auto rl = [&](int x) { return x - (x > v); };
#endif
    int o = 0;
    for (int x = 0; x < n; x++) {
        if (x == v) continue;
        int xi = rl(x);
        H.off[xi] = o;
        if (x == u) {
            int iu = -1, iv = -1;
            for (int i = F.off[u]; i < F.off[u + 1]; i++) if (F.nbr[i] == v) iu = i - F.off[u];
            for (int i = F.off[v]; i < F.off[v + 1]; i++) if (F.nbr[i] == u) iv = i - F.off[v];
            if (iu < 0 || iv < 0) return PC_ERR;
            int du = F.deg[u], dv = F.deg[v];
            for (int k = 1; k < dv; k++) { int y = F.nbr[F.off[v] + (iv + k) % dv]; if (keep_v(y)) { if (o >= MAXE) return PC_ERR; H.nbr[o++] = rl(y); } }
            for (int k = 1; k < du; k++) { int y = F.nbr[F.off[u] + (iu + k) % du]; if (keep_u(y)) { if (o >= MAXE) return PC_ERR; H.nbr[o++] = rl(y); } }
        } else {
            for (int i = F.off[x]; i < F.off[x + 1]; i++) {
                int y = F.nbr[i];
                if (y == u) { if (!keep_u(x)) continue; }
                else if (y == v) { if (!keep_v(x)) continue; y = u; }
                if (o >= MAXE) return PC_ERR;
                H.nbr[o++] = rl(y);
            }
        }
        H.deg[xi] = o - H.off[xi];
    }
    H.n = nn; H.off[nn] = o; H.ne = o;
    H.nd = 0;
    for (int x = 0; x < n; x++) for (int y = x + 1; y < n; y++) {
        if (x == v || y == v) continue;
        for (int m = net[x][y]; m < 0; m++) { if (H.nd >= MAXD) return PC_ERR; H.du[H.nd] = rl(x); H.dv[H.nd] = rl(y); H.nd++; }
    }
    // the solid chord is not in H: drop its dashed bookkeeping (net (w1, w2) = 1 means a solid chord, no dashed)
    for (int x = 0; x < nn; x++)
        for (int i = H.off[x]; i < H.off[x + 1]; i++) {
            int w = H.nbr[i], j = H.off[w];
            while (j < H.off[w + 1] && H.nbr[j] != x) j++;
            if (j == H.off[w + 1]) return PC_ERR;
            H.inv[i] = j;
        }
    for (int x = 0; x < nn; x++) {           // the derived rotation must list exactly the final solid pairs
        int cnt = 0;
        for (int y = 0; y < n; y++) if (y != v && y != x + (x >= v) && net[x + (x >= v)][y] == 1 &&
                                         !((x + (x >= v) == w1 && y == w2) || (x + (x >= v) == w2 && y == w1))) cnt++;
        if (cnt != H.deg[x]) return PC_ERR;
    }
    if (!euler_ok(H)) { if (components(H, -1, -1) == 1) return PC_ERR; }
    apex = rl(u); a = rl(w1); b = rl(w2);
    int chord = net[w1][w2] == 1;
    int comps = components(H, chord ? a : -1, b);
    if (comps > 1) return PC_DISC;
    if (!chord) {
        I = H;
        return kappa3_any(I) == 1 ? PC_DIRECT : PC_PK;
    }
    if (components(H, -1, -1) > 1) {          // the chord bridges two components: planar, not 3-connected
        return PC_PK;
    }
    int p = insert_cofacial(H, a, b, I);
    if (p < 0) return PC_ERR;
    if (p == 1) { if (!euler_ok(I)) return PC_ERR; return kappa3_any(I) == 1 ? PC_DIRECT : PC_PK; }
    return kappa3_any(H) == 1 ? PC_H0 : PC_UNDEC;
#ifdef PL_SAFE
#undef keep_u
#undef keep_v
#undef rl
#endif
}

// ---------------------------------------------------------------- the survey of a driver set
struct Survey {
    long np = 0;                          // (driver, orbit) pairs
    device_vector<int> drv;               // driver (local index)
    device_vector<uint8_t> u, v, w1, w2;  // the orbit's representative (driver labels)
    device_vector<uint16_t> sym;          // |Aut(F, DT)|
    device_vector<uint8_t> cls;           // PC_*
    device_vector<uint16_t> imgaut;       // |Aut(image, cusp)| (keyable classes)
    device_vector<uint8_t> key;           // 192 bytes per pair (keyable classes; zero otherwise)
    device_vector<uint64_t> h1, h2;
    device_vector<uint8_t> host;          // REC bytes per pair: the image (PC_DIRECT) or H0 (PC_H0), for opening
    device_vector<uint8_t> hapex, ha, hb;  // the cusp in the host's labels
};

// max_rows >= 0 (GR-5): if the drivers' orbits exceed it, return after the count pass with only S.np set (the caller
// splits its chunk)
inline void survey(const device_vector<uint8_t> &drec, const Canonical &dc, int L, int hmode, Survey &S,
                   device_vector<ull> &cnt, bool keep_host, long max_rows = -1)
{
    long ND = dc.n;
    device_vector<int> oc(ND);
    const uint8_t *r = RAW(drec); const Canon *cn = RAW(dc.can); int *occ = RAW(oc); ull *ec = RAW(cnt);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(ND), [=] HD (long i) {
        FG g;
        if (fg_from_rec(r + i * REC, g)) { occ[i] = 0; return; }
        int k = dt_orbits(g, cn[i], 0, 0, 0, 0, 0, 0, 0);
        if (k < 0) { bump(ec, E_CUSP_RAW); k = 0; }
        occ[i] = k;
    });
    pl_trace("survey: dt_orbits count");
    device_vector<long> off(ND + 1, 0);
    thrust::inclusive_scan(oc.begin(), oc.end(), off.begin() + 1);
    long NPR = off[ND];
    S.np = NPR;
    if (max_rows >= 0 && NPR > max_rows) return;
    S.drv.resize(NPR); S.u.resize(NPR); S.v.resize(NPR); S.w1.resize(NPR); S.w2.resize(NPR); S.sym.resize(NPR);
    S.cls.resize(NPR); S.imgaut.resize(NPR); S.key.resize((size_t)NPR * CODE); S.h1.resize(NPR); S.h2.resize(NPR);
    S.hapex.resize(NPR); S.ha.resize(NPR); S.hb.resize(NPR);
    if (keep_host) S.host.resize((size_t)NPR * REC);
    thrust::fill(S.drv.begin(), S.drv.end(), -1);        // every pair must be claimed by its driver (checked)
    const long *of = RAW(off); int *dv = RAW(S.drv); uint8_t *pu = RAW(S.u), *pv = RAW(S.v), *pa = RAW(S.w1), *pb = RAW(S.w2);
    uint16_t *ps = RAW(S.sym);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(ND), [=] HD (long i) {
        if (occ[i] == 0) return;
        FG g; fg_from_rec(r + i * REC, g);
        long s = of[i];
        int k = dt_orbits(g, cn[i], 1, pu + s, pv + s, pa + s, pb + s, ps + s, (int)(of[i + 1] - s));
        if (k != (int)(of[i + 1] - s)) bump(ec, E_SURVEY_FILL);      // the fill must reproduce the count
        for (int t = 0; t < k && t < (int)(of[i + 1] - s); t++) dv[s + t] = (int)i;
    });
    pl_trace("survey: dt_orbits fill");
    uint8_t *pc = RAW(S.cls), *key = RAW(S.key), *hr = keep_host ? RAW(S.host) : nullptr;
    uint8_t *hx = RAW(S.hapex), *hxa = RAW(S.ha), *hxb = RAW(S.hb);
    uint16_t *ia = RAW(S.imgaut); uint64_t *k1 = RAW(S.h1), *k2 = RAW(S.h2);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NPR), [=] HD (long p) {
#ifdef PL_SAFE
        FG F = {}, H = {}, I = {};
#else
        FG F, H, I;
#endif
        if (dv[p] < 0 || dv[p] >= ND) { bump(ec, E_SURVEY_FILL); pc[p] = PC_ERR; return; }
        fg_from_rec(r + (long)dv[p] * REC, F);
        int apex = 0, a = 0, b = 0;
        int c = pinch_embed(F, pu[p], pv[p], pa[p], pb[p], H, I, apex, a, b);
        if (c == PC_ERR) bump(ec, E_EULER);
        pc[p] = (uint8_t)c;
        for (int t = 0; t < CODE; t++) key[p * CODE + t] = 0;
        k1[p] = k2[p] = 0; ia[p] = 0; hx[p] = apex; hxa[p] = a; hxb[p] = b;
        if (!pc_keyable(c)) { if (hr) for (int t = 0; t < REC; t++) hr[p * REC + t] = 0; return; }
        const FG &host = c == PC_DIRECT ? I : H;
        Canon cc;
        canon(host, cc);
        if (cc.overflow) bump(ec, E_CAND_AUT);
        int st = fibre_key(host, cc, apex, a, b, c == PC_DIRECT ? 1 : 2, key + p * CODE);
        if (st < 0) { bump(ec, E_BUILD_BOUND); pc[p] = PC_ERR; return; }
        ia[p] = (uint16_t)st;
        key128(key + p * CODE, hmode, k1[p], k2[p]);
        if (hr) rec_from_fg(host, hr + p * REC, L - 1);
    });
    pl_trace("survey: pinch + keys");
}

// the round-0 keys: every cusp orbit of the loop-(L-1) graphs (GR-0's cusp_fibres), keyed by fibre_key (kind 1)
inline void r0_keys(const device_vector<uint8_t> &prec, const Canonical &pc, const Fibres &F, int hmode,
                    device_vector<uint8_t> &key, device_vector<uint64_t> &h1, device_vector<uint64_t> &h2,
                    device_vector<uint16_t> &aut, device_vector<ull> &cnt)
{
    long NF = F.n;
    key.resize((size_t)NF * CODE); h1.resize(NF); h2.resize(NF); aut.resize(NF);
    const uint8_t *r = RAW(prec); const Canon *cn = RAW(pc.can); const int *ho = RAW(F.host);
    const uint8_t *fu = RAW(F.u), *fa = RAW(F.w1), *fb = RAW(F.w2); uint8_t *k = RAW(key); uint64_t *a = RAW(h1), *b = RAW(h2);
    uint16_t *au = RAW(aut); ull *ec = RAW(cnt);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NF), [=] HD (long f) {
        FG g; fg_from_rec(r + (long)ho[f] * REC, g);
        int st = fibre_key(g, cn[ho[f]], fu[f], fa[f], fb[f], 1, k + f * CODE);
        if (st < 0) { bump(ec, E_BUILD_BOUND); st = 0; }
        au[f] = (uint16_t)st;
        key128(k + f * CODE, hmode, a[f], b[f]);
    });
}

// a sorted key set with its full keys (lookups compare all 192 bytes)
struct KeySet {
    long n = 0;
    device_vector<uint64_t> h1, h2;
    device_vector<uint8_t> key;
    device_vector<long> src;              // the source row of each sorted entry
};

inline void build_keyset(const device_vector<uint8_t> &key, const device_vector<uint64_t> &h1, const device_vector<uint64_t> &h2,
                         long n, KeySet &K, device_vector<int> &collide, long *ndistinct)
{
    K.n = n;
    K.src.resize(n);
    lexsort(K.src, {&h1, &h2});
    K.h1.resize(n); K.h2.resize(n); K.key.resize((size_t)n * CODE);
    thrust::gather(K.src.begin(), K.src.end(), h1.begin(), K.h1.begin());
    thrust::gather(K.src.begin(), K.src.end(), h2.begin(), K.h2.begin());
    const uint8_t *s = RAW(key); uint8_t *d = RAW(K.key); const long *pm = RAW(K.src);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(n), [=] HD (long i) {
        for (int k = 0; k < CODE; k++) d[i * CODE + k] = s[pm[i] * CODE + k]; });
    device_vector<int> first(n, 0);
    const uint64_t *a = RAW(K.h1), *b = RAW(K.h2); int *fs = RAW(first); int *col = RAW(collide);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(n), [=] HD (long i) {
        if (i == 0 || a[i] != a[i - 1] || b[i] != b[i - 1]) { fs[i] = 1; return; }
        int same = 1;
        for (int k = 0; k < CODE && same; k++) same = d[i * CODE + k] == d[(i - 1) * CODE + k];
        if (!same) aadd32(col, 1);
        fs[i] = !same;
    });
    *ndistinct = thrust::reduce(first.begin(), first.end(), 0L);
}

HD inline int keyset_find(const uint64_t *h1, const uint64_t *h2, const uint8_t *keys, long n, const uint8_t *key,
                          uint64_t a, uint64_t b)
{
    long lo = 0, hi = n;
    while (lo < hi) { long mid = (lo + hi) / 2; if (h1[mid] < a || (h1[mid] == a && h2[mid] < b)) lo = mid + 1; else hi = mid; }
    for (long i = lo; i < n && h1[i] == a && h2[i] == b; i++) {
        int eq = 1;
        for (int k = 0; k < CODE && eq; k++) eq = keys[i * CODE + k] == key[k];
        if (eq) return 1;
    }
    return 0;
}
