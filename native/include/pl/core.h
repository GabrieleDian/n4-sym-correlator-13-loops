// gpu_rewrite (native/): the graph kernels of a bulk round, host/device (one source for CUDA and for OpenMP).
// Ported from gpu_feasibility/probes/g3/core.h (G-3, 505597c) with the GR-0 fixes (GR0_PREREG.md F2, F4, F6, F7):
// every builder checks n <= MAXN, ne <= MAXE, nd <= MAXD and returns an error instead of overrunning; the key hash
// lives in hash.h (MurmurHash3_x64_128, or G-3's legacy mix for the byte-identity control). The PL_MUTANT_* macros
// exist for the unit tests' negative controls only (tests/CMakeLists.txt); a production build never defines them.
//
// Everything works on rotation systems (clockwise, 0-based, CSR) of f-graphs, in fixed-size structs:
//   canon()        the rooted-map code of PLAN.md §4 (G-1's: plantri's start set, both orientations, the dashed
//                  decoration), which ALSO returns the f-graph's automorphisms as its minimal roots, so a highlighted
//                  edge set's canonical form and stabiliser come from tagged_min() without a second canonicalisation
//                  (production's (base cert, minimal tagged set), symmetry.tagged_set_key);
//   sweep()        the chain of apex faces from one wing round to the other (embedding_cusp.walk / bigface);
//   split_count / split_build   the embedding vertex split (embedding_cusp._split_candidates; with chord_adj = 0 the
//                  H0 split of sideways_embed._h0_split_candidates), building each candidate's rotation system
//                  from the host's: the apex keeps the upper boundary path, the new vertex the lower one, fan edges
//                  go into the faces' corners, cancelled edges are deleted;
//   oracle()       square_faces + apply_square + the face rule of G-2 + the image's map code (the lookup is the
//                  caller's);
//   kappa3()       vertex-3-connectivity by the bitset test of G-0.
#pragma once
#include <stdint.h>
#include <string.h>
#include "hash.h"

#define REC 192
#define CODE 192
#define MAXN 20
#define MAXE 108          // darts
#define MAXD 30           // dashed factors (multiplicity counted)
#define MAXROOT 128       // automorphisms kept (|Aut| <= 56 at L <= 12)
#define COLOFF 32

// F6: the static bounds for L <= 13 (n = L + 4 <= 17 for a member, 16 for a loop-12 image): a planar simple graph has
// at most 3n - 6 edges, i.e. 2(3n - 6) = 90 darts at n = 17; weight 4 everywhere gives dashed = E - 2n <= n - 6 = 11;
// dt_key packs vertex labels (<= n + 1 = 18) into 5 bits; the record layout holds MAXN degrees, MAXE darts and
// MAXD dashed pairs in 192 bytes; the code holds 4 + MAXE + 2 MAXD bytes.
static_assert(MAXN >= 18 && MAXN <= 31, "MAXN must hold n = 17 (+1 for a split) and fit dt_key's 5-bit labels");
static_assert(MAXE >= 2 * (3 * 17 - 6), "MAXE must hold a planar graph's darts at n = 17");
static_assert(MAXD >= 17 - 6, "MAXD must hold the dashed factors at n = 17");
static_assert(4 + MAXN + MAXE + 2 * MAXD <= REC, "the record layout");
static_assert(4 + MAXE + 2 * MAXD <= CODE, "the code layout");

struct FG {
    int n, nd, ne;
    uint8_t deg[MAXN];
    uint8_t off[MAXN + 1];
    uint8_t nbr[MAXE];
    uint8_t inv[MAXE];
    uint8_t du[MAXD], dv[MAXD];
};

// ---------------------------------------------------------------- records <-> FG
// 0 ok, 1 the rotation is not symmetric, 3 a bound (n, darts, dashed, a label) exceeded (F2)
HD inline int fg_from_rec(const uint8_t *r, FG &g)
{
    g.n = r[0]; g.nd = r[1];
    if (g.n > MAXN || g.nd > MAXD) { g.n = 0; g.nd = 0; g.ne = 0; g.off[0] = 0; return 3; }
    int o = 0;
    for (int v = 0; v < g.n; v++) { g.deg[v] = r[4 + v]; g.off[v] = o; o += g.deg[v]; if (o > MAXE) { g.n = 0; g.ne = 0; g.nd = 0; g.off[0] = 0; return 3; } }
    g.off[g.n] = o; g.ne = o;
    for (int i = 0; i < o; i++) { g.nbr[i] = r[24 + i]; if (g.nbr[i] >= g.n) { g.n = 0; g.ne = 0; g.nd = 0; g.off[0] = 0; return 3; } }
    for (int k = 0; k < g.nd; k++) if (r[132 + 2 * k] >= g.n || r[133 + 2 * k] >= g.n) { g.n = 0; g.ne = 0; g.nd = 0; g.off[0] = 0; return 3; }
    for (int k = 0; k < g.nd; k++) { g.du[k] = r[132 + 2 * k]; g.dv[k] = r[133 + 2 * k]; }
    for (int v = 0; v < g.n; v++)
        for (int i = g.off[v]; i < g.off[v + 1]; i++) {
            int w = g.nbr[i], j = g.off[w];
            while (j < g.off[w + 1] && g.nbr[j] != v) j++;
            if (j == g.off[w + 1]) return 1;           // rotation not symmetric
            g.inv[i] = j;
        }
    return 0;
}

HD inline void rec_from_fg(const FG &g, uint8_t *r, int L)
{
    for (int k = 0; k < REC; k++) r[k] = 0;
    r[0] = g.n; r[1] = g.nd; r[2] = L;
    for (int v = 0; v < g.n; v++) r[4 + v] = g.deg[v];
    for (int i = 0; i < g.ne; i++) r[24 + i] = g.nbr[i];
    for (int k = 0; k < g.nd; k++) { r[132 + 2 * k] = g.du[k]; r[133 + 2 * k] = g.dv[k]; }
}

HD inline int dart_from(const FG &g, int v) { return g.off[v]; }
HD inline int dart_tail(const FG &g, int d) { int v = 0; while (g.off[v + 1] <= d) v++; return v; }
// the face successor of dart a->b: b -> succ_b(a)   (embedding_cusp.trace_faces' nxt)
HD inline int face_next(const FG &g, int d)
{
    int j = g.inv[d], b = g.nbr[d];
    int k = j + 1 == g.off[b + 1] ? g.off[b] : j + 1;
    (void)b;
    return k;
}

// ---------------------------------------------------------------- the map code
struct Canon {
    uint8_t code[CODE];
    int naut;                 // |Aut(f)|: the roots attaining both minima
    int nroot;                // stored (= naut unless overflow)
    uint8_t rd[MAXROOT], rm[MAXROOT];   // root dart, mirror flag
    int overflow;
};

#define STEPD(g, x, base, dg, mirror) ((mirror) ? ((x) == 0 ? (dg) - 1 : (x) - 1) : ((x) == (dg) - 1 ? 0 : (x) + 1))

// scan one root against rep[0..ne): 0 worse, 1 equal, 2 better (rep rewritten); number[] complete on 1/2
HD inline int cscan(const FG &g, int d0, int mirror, uint8_t *rep, uint8_t *number)
{
    uint8_t order[MAXN], sedge[MAXN];
    const int nv = g.n;
    for (int v = 0; v < nv; v++) number[v] = 0;
    int v0 = dart_tail(g, d0), w0 = g.nbr[d0];
    number[v0] = 1; number[w0] = 2; order[0] = v0; order[1] = w0; sedge[1] = g.inv[d0];
    int last = 2, act = 1, better = 0, pos = 0, tv = v0, ti = d0 - g.off[v0];
    for (;;) {
        const int dg = g.deg[tv], base = g.off[tv];
        int idx = ti;
        for (int k = 1; k < dg; k++) {
            idx = STEPD(g, idx, base, dg, mirror);
            const int w = g.nbr[base + idx];
            int val;
            if (!number[w]) { sedge[last] = g.inv[base + idx]; order[last] = w; last++; number[w] = last;
                              val = COLOFF + g.deg[w]; }
            else val = number[w];
            if (better) rep[pos] = val;
            else if (val > rep[pos]) return 0;
            else if (val < rep[pos]) { better = 1; rep[pos] = val; }
            pos++;
        }
        if (rep[pos] != 0) { better = 1; rep[pos] = 0; }
        pos++;
        if (act >= nv) break;
        int d = sedge[act]; tv = order[act]; ti = d - g.off[tv]; act++;
    }
    return better ? 2 : 1;
}

HD inline void numbering(const FG &g, int d0, int mirror, uint8_t *number)
{
    uint8_t order[MAXN], sedge[MAXN];
    for (int v = 0; v < g.n; v++) number[v] = 0;
    int v0 = dart_tail(g, d0), w0 = g.nbr[d0];
    number[v0] = 1; number[w0] = 2; order[0] = v0; order[1] = w0; sedge[1] = g.inv[d0];
    int last = 2, act = 1, tv = v0, ti = d0 - g.off[v0];
    while (last < g.n) {
        const int dg = g.deg[tv], base = g.off[tv];
        int idx = ti;
        for (int k = 1; k < dg; k++) {
            idx = STEPD(g, idx, base, dg, mirror);
            const int w = g.nbr[base + idx];
            if (!number[w]) { sedge[last] = g.inv[base + idx]; order[last] = w; last++; number[w] = last; }
        }
        int d = sedge[act]; tv = order[act]; ti = d - g.off[tv]; act++;
    }
}

// sorted relabelled pair list (a << 8 | b, a < b) of n pairs
HD inline void relabel_pairs(const uint8_t *pu, const uint8_t *pv, int np, const uint8_t *number, uint16_t *out)
{
    for (int k = 0; k < np; k++) {
        int a = number[pu[k]], b = number[pv[k]];
        uint16_t key = a < b ? (uint16_t)(a << 8 | b) : (uint16_t)(b << 8 | a);
        int j = k;
        while (j > 0 && out[j - 1] > key) { out[j] = out[j - 1]; j--; }
        out[j] = key;
    }
}

HD inline int cmp16(const uint16_t *a, const uint16_t *b, int n)
{
    for (int k = 0; k < n; k++) if (a[k] != b[k]) return a[k] < b[k] ? -1 : 1;
    return 0;
}

HD inline void canon(const FG &g, Canon &c)
{
    const int nv = g.n, ne = g.ne;
    uint8_t number[MAXN];
    uint16_t D[MAXD], bestD[MAXD];
    int minstart = 255, maxend = -1;
    for (int v = 0; v < nv; v++) if (COLOFF + g.deg[v] < minstart) minstart = COLOFF + g.deg[v];
    for (int v = 0; v < nv; v++) if (COLOFF + g.deg[v] == minstart)
        for (int i = g.off[v]; i < g.off[v + 1]; i++)
            if (COLOFF + g.deg[g.nbr[i]] > maxend) maxend = COLOFF + g.deg[g.nbr[i]];
    for (int k = 0; k < CODE; k++) c.code[k] = 0;
    uint8_t *rep = c.code + 4;
    for (int k = 0; k < ne; k++) rep[k] = 255;
    c.naut = 0; c.nroot = 0; c.overflow = 0;
    for (int v = 0; v < nv; v++) {
        if (COLOFF + g.deg[v] != minstart) continue;
        for (int i = g.off[v]; i < g.off[v + 1]; i++) {
            if (COLOFF + g.deg[g.nbr[i]] != maxend) continue;
#ifdef PL_MUTANT_ONE_ROOT
            if (c.naut) break;
#endif
#ifdef PL_MUTANT_NO_MIRROR
            for (int mirror = 0; mirror < 1; mirror++) {
#else
            for (int mirror = 0; mirror < 2; mirror++) {
#endif
                int t = cscan(g, i, mirror, rep, number);
                if (t == 0) continue;
#ifdef PL_MUTANT_NO_DASHED
                for (int k = 0; k < g.nd; k++) D[k] = 0;
#else
                relabel_pairs(g.du, g.dv, g.nd, number, D);
#endif
                int cmp = t == 2 ? -1 : (c.naut ? cmp16(D, bestD, g.nd) : -1);
                if (cmp < 0) {
                    for (int k = 0; k < g.nd; k++) bestD[k] = D[k];
                    c.naut = 1; c.nroot = 1; c.rd[0] = i; c.rm[0] = mirror;
                } else if (cmp == 0) {
                    if (c.nroot < MAXROOT) { c.rd[c.nroot] = i; c.rm[c.nroot] = mirror; c.nroot++; }
                    else c.overflow = 1;
                    c.naut++;
                }
            }
        }
    }
    c.code[0] = nv; c.code[1] = g.nd; c.code[2] = minstart; c.code[3] = maxend;
    for (int k = 0; k < g.nd; k++) { c.code[4 + ne + 2 * k] = bestD[k] >> 8; c.code[5 + ne + 2 * k] = bestD[k] & 255; }
}

// canonical form of a highlighted edge set under Aut(f): the minimal sorted relabelled list over the automorphisms,
// and the stabiliser's order (the roots attaining it). Returns the stabiliser order; out = 2*nh bytes.
HD inline int tagged_min(const FG &g, const Canon &c, const uint8_t *hu, const uint8_t *hv, int nh, uint8_t *out)
{
    uint8_t number[MAXN];
    uint16_t cur[8], best[8];
    int cnt = 0;
    for (int r = 0; r < c.nroot; r++) {
        numbering(g, c.rd[r], c.rm[r], number);
        relabel_pairs(hu, hv, nh, number, cur);
        int cmp = cnt ? cmp16(cur, best, nh) : -1;
        if (cmp < 0) { for (int k = 0; k < nh; k++) best[k] = cur[k]; cnt = 1; }
        else if (cmp == 0) cnt++;
    }
    for (int k = 0; k < nh; k++) { out[2 * k] = best[k] >> 8; out[2 * k + 1] = best[k] & 255; }
    return cnt;
}

// ---------------------------------------------------------------- 3-connectivity (bitset, G-0)
HD inline int kappa3_adj(int n, const uint32_t *m)
{
    if (n < 4) return 0;
    uint32_t full = n == 32 ? 0xFFFFFFFFu : ((1u << n) - 1);
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            uint32_t alive = full & ~((1u << i) | (1u << j));
            int s = 0; while (s == i || s == j) s++;
            uint32_t reach = 1u << s, frontier = reach;
            while (frontier) {
                uint32_t nxt = 0;
                for (int v = 0; v < n; v++) if ((frontier >> v) & 1u) nxt |= m[v];
                nxt &= alive & ~reach;
                reach |= nxt; frontier = nxt;
            }
            if (reach != alive) return 0;
        }
    return 1;
}

HD inline int kappa3_bitset(const FG &g)
{
    uint32_t m[MAXN];
    for (int v = 0; v < g.n; v++) { m[v] = 0; for (int i = g.off[v]; i < g.off[v + 1]; i++) m[v] |= 1u << g.nbr[i]; }
    return kappa3_adj(g.n, m);
}

HD inline int popc32(uint32_t x) { int c = 0; while (x) { x &= x - 1; c++; } return c; }

// vertex-3-connectivity of an EMBEDDED planar map from its faces: n >= 4, min degree >= 3, the map connected with
// Euler's V - E + F = 2, every face a cycle (no repeated vertex: 2-connected), and any two faces meeting in nothing,
// one vertex, or exactly the two ends of an edge both of them contain (the polyhedral characterisation).
// Returns 1 / 0, or -1 when the rotation is not a connected planar map (callers then use kappa3()).
// Cross-checked against kappa3_bitset (G-0's predicate) in the selftests.
HD inline int kappa3_map(const FG &g)
{
    const int n = g.n;
    if (n < 4) return 0;
    for (int v = 0; v < n; v++) if (g.deg[v] < 3) return 0;
    uint8_t fid[MAXE];
    uint32_t fm[MAXE];
    for (int d = 0; d < g.ne; d++) fid[d] = 255;
    int nf = 0;
    for (int d = 0; d < g.ne; d++) {
        if (fid[d] != 255) continue;
        uint32_t m = 0;
        int e = d, guard = 0;
        do {
            fid[e] = nf;
            int t = g.nbr[g.inv[e]];                 // the tail of e
            if (m & (1u << t)) return 0;             // a vertex repeated on a face: not 2-connected
            m |= 1u << t;
            e = face_next(g, e);
            if (++guard > MAXE) return -1;
        } while (e != d);
        fm[nf++] = m;
    }
    if (n - g.ne / 2 + nf != 2) return -1;
    for (int i = 0; i < nf; i++)
        for (int j = i + 1; j < nf; j++) {
            uint32_t x = fm[i] & fm[j];
            int c = popc32(x);
            if (c <= 1) continue;
            if (c >= 3) return 0;
            int u = 0; while (!((x >> u) & 1u)) u++;
            int v = u + 1; while (!((x >> v) & 1u)) v++;
            int ok = 0;
            for (int d = g.off[u]; d < g.off[u + 1]; d++)
                if (g.nbr[d] == v) { int a = fid[d], b = fid[g.inv[d]]; ok = (a == i && b == j) || (a == j && b == i); }
            if (!ok) return 0;
        }
    return 1;
}

HD inline int kappa3(const FG &g);
// the predicate the round uses: the map test, the lowpoint scan where the rotation is not a connected planar map
HD inline int kappa3_any(const FG &g) { int r = kappa3_map(g); return r < 0 ? kappa3(g) : r; }

// vertex-3-connectivity as production decides it (embedding_cusp.image_is_3_connected): n >= 4, every degree >= 3,
// and G - v connected without an articulation point for every v (an iterative Hopcroft-Tarjan lowpoint scan).
// O(n (n + m)); cross-checked against kappa3_bitset (G-0's predicate) in the selftests.
HD inline int kappa3(const FG &g)
{
    const int n = g.n;
    if (n < 4) return 0;
    for (int v = 0; v < n; v++) if (g.deg[v] < 3) return 0;
    uint8_t disc[MAXN], low[MAXN], par[MAXN], it[MAXN], stk[MAXN];
    for (int skip = 0; skip < n; skip++) {
        int root = skip == 0 ? 1 : 0;
        for (int v = 0; v < n; v++) disc[v] = 0;
        int timer = 1, seen = 1, rootch = 0, sp = 0;
        disc[root] = low[root] = timer++; par[root] = 255; it[root] = g.off[root]; stk[sp++] = root;
        while (sp) {
            int u = stk[sp - 1];
            if (it[u] < g.off[u + 1]) {
                int w = g.nbr[it[u]++];
                if (w == skip) continue;
                if (!disc[w]) {
                    par[w] = u; disc[w] = low[w] = timer++; seen++; it[w] = g.off[w]; stk[sp++] = w;
                    if (u == root) rootch++;
                } else if (w != par[u] && disc[w] < low[u]) low[u] = disc[w];
            } else {
                sp--;
                if (sp) {
                    int p = stk[sp - 1];
                    if (low[u] < low[p]) low[p] = low[u];
                    if (p != root && low[u] >= disc[p]) return 0;      // p is a cut vertex of G - skip
                }
            }
        }
        if (seen != n - 1 || rootch > 1) return 0;
    }
    return 1;
}

// ---------------------------------------------------------------- faces around the apex
// The chain of faces from wing `start` round the apex v to wing `end` (embedding_cusp.walk / bigface): each face
// [v, x, ..., y] is followed by the face starting at y. Fills the boundary path P = start, ..., end (the bigface minus
// v) and, for each vertex after the first, its predecessor along its face (the corner a fan edge enters) and whether
// it is a junction (a neighbour of v). Returns |P|, or -1 if the walk does not close, repeats a vertex, or meets an
// interior vertex adjacent to v (impossible on a 3-connected host).
HD inline int sweep(const FG &g, int v, int start, int end, uint8_t *P, uint8_t *prev, uint8_t *junction)
{
    int np = 0, cur = start, guard = 0;
    P[np] = start; prev[np] = 255; junction[np] = 1; np++;
    while (cur != end) {
        int d0 = -1;
        for (int i = g.off[v]; i < g.off[v + 1]; i++) if (g.nbr[i] == cur) d0 = i;
        if (d0 < 0) return -1;
        int d = d0, x = cur, steps = 0;
        for (;;) {
            d = face_next(g, d);                 // the dart leaving x along this face
            int nx = g.nbr[d];
            if (nx == v) break;                   // x -> v closes the face: x is its last vertex
            if (np >= MAXN) return -1;
            P[np] = nx; prev[np] = x; junction[np] = 0; np++;
            x = nx;
            if (++steps > MAXE) return -1;
        }
        if (x == cur) return -1;
        junction[np - 1] = 1;
        cur = x;
        if (++guard > MAXN) return -1;
    }
    for (int a = 0; a < np; a++) {
        for (int b = a + 1; b < np; b++) if (P[a] == P[b]) return -1;
        if (!junction[a]) for (int i = g.off[v]; i < g.off[v + 1]; i++) if (g.nbr[i] == P[a]) return -1;
    }
    return np;
}

HD inline int is_solid(const FG &g, int a, int b)
{
    for (int i = g.off[a]; i < g.off[a + 1]; i++) if (g.nbr[i] == b) return 1;
    return 0;
}

HD inline int dashed_mult(const FG &g, int a, int b)
{
    int x = a < b ? a : b, y = a < b ? b : a, m = 0;
    for (int k = 0; k < g.nd; k++) m += g.du[k] == x && g.dv[k] == y;
    return m;
}

// face-contained (embedding_cusp.is_face_contained): a wing side of the apex is a single triangular face
HD inline int face_contained(const FG &g, int v, int w1, int w2)
{
    uint8_t P[MAXN], pr[MAXN], j[MAXN];
    int a = sweep(g, v, w1, w2, P, pr, j), b = sweep(g, v, w2, w1, P, pr, j);
    if (a < 0 || b < 0) return -1;
    return (1 + a < 4) || (1 + b < 4);
}

// H0 = host minus the solid edge (a, b), its rotation inherited (sideways_embed.chord_reduced; the embedding of a
// 3-connected H0 is unique up to mirror, and both flips are unioned, so the inherited one is as good as a computed one)
HD inline void remove_edge(const FG &g, int a, int b, FG &h)
{
    h.n = g.n; h.nd = g.nd;
    for (int k = 0; k < g.nd; k++) { h.du[k] = g.du[k]; h.dv[k] = g.dv[k]; }
    int o = 0;
    for (int x = 0; x < g.n; x++) {
        h.off[x] = o;
        for (int i = g.off[x]; i < g.off[x + 1]; i++) {
            int y = g.nbr[i];
            if ((x == a && y == b) || (x == b && y == a)) continue;
            h.nbr[o++] = y;
        }
        h.deg[x] = o - h.off[x];
    }
    h.off[g.n] = o; h.ne = o;
    for (int x = 0; x < h.n; x++)
        for (int i = h.off[x]; i < h.off[x + 1]; i++) {
            int w = h.nbr[i], j = h.off[w];
            while (h.nbr[j] != x) j++;
            h.inv[i] = j;
        }
}

// ---------------------------------------------------------------- the embedding vertex split
// One (host, apex, wings, flip) set-up: the two sweeps and the freed numerator points, grouped by vertex.
struct Split {
    int v, v1, v2, nw, n, k, ok, chord_adj;
    uint8_t Pu[MAXN], pru[MAXN], ju[MAXN]; int npu;
    uint8_t Pl[MAXN], prl[MAXN], jl[MAXN]; int npl;
    uint8_t gv[2 * MAXN], gm[2 * MAXN]; int ng;    // freed points: distinct vertex, multiplicity
};

HD inline int split_setup(const FG &g, int v, int w1, int w2, int flip, int chord_adj, Split &s)
{
    int a = w1 < w2 ? w1 : w2, b = w1 < w2 ? w2 : w1;
    if (flip) { int t = a; a = b; b = t; }
    s.v = v; s.v1 = a; s.v2 = b; s.n = g.n; s.nw = g.n; s.chord_adj = chord_adj; s.ok = 0;
    s.npu = sweep(g, v, a, b, s.Pu, s.pru, s.ju);
    s.npl = sweep(g, v, b, a, s.Pl, s.prl, s.jl);
    if (s.npu < 0 || s.npl < 0) return -1;
    if (1 + s.npu < 4 || 1 + s.npl < 4) return 0;            // face-contained side
    s.ng = 0;
    int N = 0;
    for (int t = 0; t < s.npu; t++) if (!s.ju[t]) { s.gv[s.ng] = s.Pu[t]; s.gm[s.ng] = 1; s.ng++; N++; }
    for (int t = 0; t < s.npl; t++) if (!s.jl[t]) {
        int x = s.Pl[t], f = -1;
        for (int q = 0; q < s.ng; q++) if (s.gv[q] == x) f = q;
        if (f >= 0) s.gm[f]++; else { s.gv[s.ng] = x; s.gm[s.ng] = 1; s.ng++; }
        N++;
    }
    for (int k = 0; k < g.nd; k++) {
        int x = g.du[k] == v ? g.dv[k] : (g.dv[k] == v ? g.du[k] : -1);
        if (x < 0) continue;
        int f = -1;
        for (int q = 0; q < s.ng; q++) if (s.gv[q] == x) f = q;
        if (f >= 0) s.gm[f]++; else { s.gv[s.ng] = x; s.gm[s.ng] = 1; s.ng++; }
        N++;
    }
    s.k = (1 + s.npu) - 4;
    // the weight check does not depend on which points go to v: it is one check per set-up
    int w[MAXN + 1];
    for (int x = 0; x <= g.n; x++) w[x] = 0;
    for (int x = 0; x < g.n; x++) if (x != v)
        for (int i = g.off[x]; i < g.off[x + 1]; i++) if (g.nbr[i] != v) w[x]++;
    for (int t = 0; t < s.npu; t++) { w[v]++; w[s.Pu[t]]++; }
    for (int t = 0; t < s.npl; t++) { w[s.nw]++; w[s.Pl[t]]++; }
    w[v]++; w[s.nw]++;
    for (int k = 0; k < g.nd; k++) if (g.du[k] != v && g.dv[k] != v) { w[g.du[k]]--; w[g.dv[k]]--; }
    if (chord_adj) { w[a]--; w[b]--; }
    for (int q = 0; q < s.ng; q++) w[s.gv[q]] -= s.gm[q];
    w[v] -= s.k; w[s.nw] -= N - s.k;
    if (s.k < 0 || s.k > N) return 0;
    for (int x = 0; x <= g.n; x++) if (w[x] != 4) return 0;
    s.ok = 1;
    return 1;
}

// iterate the distinct sub-multisets of the freed points of size k: c[q] in [0, gm[q]], sum = k
HD inline int split_first(const Split &s, uint8_t *c)
{
    int rem = s.k;
    for (int q = 0; q < s.ng; q++) { int t = rem < s.gm[q] ? rem : s.gm[q]; c[q] = t; rem -= t; }
    return rem == 0;
}

HD inline int split_next(const Split &s, uint8_t *c)
{
    // the next composition in lexicographically decreasing order: the rightmost position that can give one unit to
    // its suffix gives it, and the suffix is refilled greedily from the left
    int ssum = 0, scap = 0;
    for (int q = s.ng - 1; q >= 0; q--) {
        if (c[q] > 0 && scap - ssum >= 1) {
            c[q]--;
            int rem = ssum + 1;
            for (int r = q + 1; r < s.ng; r++) { int t = rem < s.gm[r] ? rem : s.gm[r]; c[r] = t; rem -= t; }
            return 1;
        }
        ssum += c[q]; scap += s.gm[q];
    }
    return 0;
}

HD inline int split_count(const Split &s)
{
    if (!s.ok) return 0;
    uint8_t c[2 * MAXN];
    int n = 0;
    if (!split_first(s, c)) return 0;
    do n++; while (split_next(s, c));
    return n;
}

// Build one candidate F (n + 1 vertices, the new vertex = n) for the composition c: its net multiplicities as
// _split_candidates computes them, and its rotation system from the host's. dt = (v, new, w_lo, w_hi).
// Returns 0, or an error code (1 a double pole, 2 a rotation inconsistency or a dart/dashed bound, 3 n + 1 > MAXN).
HD inline int split_build(const FG &g, const Split &s, const uint8_t *c, FG &F, uint8_t *dt)
{
    const int n = g.n, v = s.v, nw = n, NV = n + 1;
    if (NV > MAXN) return 3;                                   // F2: the candidate would not fit
    int8_t net[MAXN][MAXN];
    for (int x = 0; x < NV; x++) for (int y = 0; y < NV; y++) net[x][y] = 0;
    for (int x = 0; x < n; x++) if (x != v)
        for (int i = g.off[x]; i < g.off[x + 1]; i++) { int y = g.nbr[i]; if (y != v && x < y) { net[x][y]++; net[y][x]++; } }
    for (int t = 0; t < s.npu; t++) { int y = s.Pu[t]; net[v][y]++; net[y][v]++; }
    for (int t = 0; t < s.npl; t++) { int y = s.Pl[t]; net[nw][y]++; net[y][nw]++; }
    net[v][nw]++; net[nw][v]++;
    for (int k = 0; k < g.nd; k++) if (g.du[k] != v && g.dv[k] != v) { net[g.du[k]][g.dv[k]]--; net[g.dv[k]][g.du[k]]--; }
    if (s.chord_adj) { net[s.v1][s.v2]--; net[s.v2][s.v1]--; }
    for (int q = 0; q < s.ng; q++) {
        int x = s.gv[q], a = c[q], b = s.gm[q] - c[q];
        net[v][x] -= a; net[x][v] -= a; net[nw][x] -= b; net[x][nw] -= b;
    }
    for (int x = 0; x < NV; x++) for (int y = 0; y < NV; y++) if (net[x][y] >= 2) return 1;
    // rotation lists
    uint8_t L[MAXN][MAXN]; int nl[MAXN];
    for (int x = 0; x < NV; x++) nl[x] = 0;
    for (int t = s.npu - 1; t >= 0; t--) L[v][nl[v]++] = s.Pu[t];
    L[v][nl[v]++] = nw;
    for (int t = s.npl - 1; t >= 0; t--) L[nw][nl[nw]++] = s.Pl[t];
    L[nw][nl[nw]++] = v;
    for (int x = 0; x < n; x++) {
        if (x == v) continue;
        int ju = 0, jl = 0, iu = -1, il = -1;
        for (int t = 0; t < s.npu; t++) if (s.Pu[t] == x) { if (s.ju[t]) ju = 1; else iu = s.pru[t]; }
        for (int t = 0; t < s.npl; t++) if (s.Pl[t] == x) { if (s.jl[t]) jl = 1; else il = s.prl[t]; }
        for (int i = g.off[x]; i < g.off[x + 1]; i++) {
            int y = g.nbr[i];
            if (y == v) {
                if (x == s.v1) { L[x][nl[x]++] = nw; L[x][nl[x]++] = v; }
                else if (x == s.v2) { L[x][nl[x]++] = v; L[x][nl[x]++] = nw; }
                else if (ju) L[x][nl[x]++] = v;
                else if (jl) L[x][nl[x]++] = nw;
                else return 2;
            } else L[x][nl[x]++] = y;
            if (y == iu) L[x][nl[x]++] = v;      // the fan edge into x's corner of its upper face
            if (y == il) L[x][nl[x]++] = nw;     // ... of its lower face
        }
    }
    F.n = NV;
    int o = 0;
    for (int x = 0; x < NV; x++) {
        F.off[x] = o;
        for (int t = 0; t < nl[x]; t++) { int y = L[x][t]; if (net[x][y] == 1) { if (o >= MAXE) return 2; F.nbr[o++] = y; } }
        F.deg[x] = o - F.off[x];
    }
    F.off[NV] = o; F.ne = o;
    F.nd = 0;
    for (int x = 0; x < NV; x++) for (int y = x + 1; y < NV; y++)
        for (int m = net[x][y]; m < 0; m++) { if (F.nd >= MAXD) return 2; F.du[F.nd] = x; F.dv[F.nd] = y; F.nd++; }
    // every solid pair must appear at both ends (the construction is symmetric by design: checked, not assumed)
    for (int x = 0; x < NV; x++) {
        int cnt = 0;
        for (int y = 0; y < NV; y++) cnt += net[x][y] == 1;
        if (cnt != F.deg[x]) return 2;
        for (int i = F.off[x]; i < F.off[x + 1]; i++) {
            int y = F.nbr[i], j = F.off[y];
            while (j < F.off[y + 1] && F.nbr[j] != x) j++;
            if (j == F.off[y + 1]) return 2;
            F.inv[i] = j;
        }
    }
    int w1 = s.v1 < s.v2 ? s.v1 : s.v2, w2 = s.v1 < s.v2 ? s.v2 : s.v1;
    dt[0] = v; dt[1] = nw; dt[2] = w1; dt[3] = w2;
    return 0;
}

// Euler's formula on a rotation system: V - E + F = 2 (a planarity check of the constructed embedding)
HD inline int euler_ok(const FG &g)
{
    uint8_t seen[MAXE];
    for (int d = 0; d < g.ne; d++) seen[d] = 0;
    int faces = 0;
    for (int d = 0; d < g.ne; d++) {
        if (seen[d]) continue;
        faces++;
        int e = d, guard = 0;
        while (!seen[e]) { seen[e] = 1; e = face_next(g, e); if (++guard > MAXE) return 0; }
    }
    return g.n - g.ne / 2 + faces == 2;
}

// the DT highlight's canonical form under Aut(F) and its stabiliser |Aut(F, DT)|
HD inline int dt_key(const FG &F, const Canon &c, const uint8_t *dt, uint8_t *out10)
{
    uint8_t hu[5], hv[5];
    int v = dt[0], nw = dt[1], a = dt[2], b = dt[3];
    hu[0] = v; hv[0] = nw; hu[1] = v; hv[1] = a; hu[2] = v; hv[2] = b; hu[3] = nw; hv[3] = a; hu[4] = nw; hv[4] = b;
    return tagged_min(F, c, hu, hv, 5, out10);
}

// cusp orbits of G: raw cusps (u, w1 < w2) over the solid neighbours of every u; key = the canonical cusp edge
// set; an orbit's representative is its first raw cusp, sym = the stabiliser = |Aut(G, cusp)|.
// mode 0 counts; mode 1 writes up to `cap` orbits. Returns the orbit count, or -1 beyond the local bound.
#define MAXRAW 400
HD inline int cusp_orbits(const FG &g, const Canon &c, int mode, uint8_t *ou, uint8_t *ow1, uint8_t *ow2,
                          uint16_t *osym, int cap)
{
    uint32_t key[MAXRAW];
    uint8_t ru[MAXRAW], ra[MAXRAW], rb[MAXRAW];
    uint16_t st[MAXRAW];
    int R = 0;
    for (int u = 0; u < g.n; u++)
        for (int i = g.off[u]; i < g.off[u + 1]; i++)
            for (int j = g.off[u]; j < g.off[u + 1]; j++) {
                int a = g.nbr[i], b = g.nbr[j];
                if (a >= b) continue;
                if (R >= MAXRAW) return -1;
                uint8_t hu[2] = {(uint8_t)u, (uint8_t)u}, hv[2] = {(uint8_t)a, (uint8_t)b}, o4[4];
                st[R] = tagged_min(g, c, hu, hv, 2, o4);
                key[R] = (uint32_t)o4[0] << 24 | (uint32_t)o4[1] << 16 | (uint32_t)o4[2] << 8 | o4[3];
                ru[R] = u; ra[R] = a; rb[R] = b; R++;
            }
    int no = 0;
    for (int r = 0; r < R; r++) {
        int rep = 1;
        for (int q = 0; q < r && rep; q++) if (key[q] == key[r]) rep = 0;
        if (!rep) continue;
        if (mode == 1 && no < cap) { ou[no] = ru[r]; ow1[no] = ra[r]; ow2[no] = rb[r]; osym[no] = st[r]; }
        no++;
    }
    return no;
}

// ---------------------------------------------------------------- the ORACLE (pipeline_prototype._oracle)
struct Lookup {
    const uint64_t *h1, *h2;
    const uint8_t *codes;
    const int32_t *val;
    long n;
};

HD inline int lookup(const Lookup &T, const uint8_t *code, int hmode, int32_t *val)
{
    uint64_t a, b;
    key128(code, hmode, a, b);
    long lo = 0, hi = T.n;
    while (lo < hi) {
        long mid = (lo + hi) / 2;
        if (T.h1[mid] < a || (T.h1[mid] == a && T.h2[mid] < b)) lo = mid + 1; else hi = mid;
    }
    for (long i = lo; i < T.n && T.h1[i] == a && T.h2[i] == b; i++) {
        int eq = 1;
        for (int k = 0; k < CODE && eq; k++) eq = T.codes[i * CODE + k] == code[k];
        if (eq) { *val = T.val[i]; return 1; }
    }
    return 0;
}

// the image of the square (z; u1 u2 u3 u4) with the diagonals that are NEW solid edges drawn through z's slot
// (`through` = 1 for d1 only, 3 for both). Vertices above z shift down by one. dashed factors on a diagonal pair
// lose one (the cancellation).
HD inline void square_image(const FG &F, int z, const uint8_t *u, int new1, int new2, int through, FG &I)
{
    int n = F.n, o = 0;
    int dmark1 = !new1, dmark2 = !new2;
    I.n = n - 1;
    for (int x = 0; x < n; x++) {
        if (x == z) continue;
        int xi = x - (x > z);
        I.off[xi] = o;
        for (int i = F.off[x]; i < F.off[x + 1]; i++) {
            int y = F.nbr[i];
            if (y == z) {
                int other = -1;
                if ((through & 1) && new1 && (x == u[0] || x == u[2])) other = x == u[0] ? u[2] : u[0];
                if ((through & 2) && new2 && (x == u[1] || x == u[3])) other = x == u[1] ? u[3] : u[1];
                if (other >= 0) I.nbr[o++] = other - (other > z);
                continue;
            }
            I.nbr[o++] = y - (y > z);
        }
        I.deg[xi] = o - I.off[xi];
    }
    I.off[n - 1] = o; I.ne = o;
    I.nd = 0;
    int a1 = u[0] < u[2] ? u[0] : u[2], b1 = u[0] < u[2] ? u[2] : u[0];
    int a2 = u[1] < u[3] ? u[1] : u[3], b2 = u[1] < u[3] ? u[3] : u[1];
    for (int k = 0; k < F.nd; k++) {
        int a = F.du[k], b = F.dv[k];
        if (dmark1 && a == a1 && b == b1) { dmark1 = 0; continue; }
        if (dmark2 && a == a2 && b == b2) { dmark2 = 0; continue; }
        I.du[I.nd] = a - (a > z); I.dv[I.nd] = b - (b > z); I.nd++;
    }
    for (int x = 0; x < I.n; x++)
        for (int i = I.off[x]; i < I.off[x + 1]; i++) {
            int w = I.nbr[i], j = I.off[w];
            while (j < I.off[w + 1] && I.nbr[j] != x) j++;
            I.inv[i] = j;
        }
}

// insert the edge (a, b) into a face of g that contains both (a 3-connected g: at most one such face for
// non-adjacent a, b). Returns 1 and the new graph, 0 if no face contains both, -1 if the result exceeds MAXE (F2).
HD inline int insert_cofacial(const FG &g, int a, int b, FG &h)
{
    if (g.ne + 2 > MAXE) return -1;
#ifdef PL_MUTANT_COFACIAL_FALSE
    return 0;
#endif
    uint8_t fid[MAXE];
    for (int d = 0; d < g.ne; d++) fid[d] = 255;
    int nf = 0, fa = -1, pa = -1, pb = -1;
    for (int d = 0; d < g.ne && fa < 0; d++) {
        if (fid[d] != 255) continue;
        int e = d, hasa = -1, hasb = -1;
        do {
            fid[e] = nf;
            int nx = face_next(g, e);
            int x = g.nbr[e];             // e = t -> x; the corner of this face at x lies after t
            int t = dart_tail(g, e);
            if (x == a) hasa = t;
            if (x == b) hasb = t;
            e = nx;
        } while (e != d);
        if (hasa >= 0 && hasb >= 0) { fa = nf; pa = hasa; pb = hasb; }
        nf++;
    }
    if (fa < 0) return 0;
    int o = 0;
    h.n = g.n; h.nd = g.nd;
    for (int k = 0; k < g.nd; k++) { h.du[k] = g.du[k]; h.dv[k] = g.dv[k]; }
    for (int x = 0; x < g.n; x++) {
        h.off[x] = o;
        for (int i = g.off[x]; i < g.off[x + 1]; i++) {
            h.nbr[o++] = g.nbr[i];
            if (x == a && g.nbr[i] == pa) h.nbr[o++] = b;
            if (x == b && g.nbr[i] == pb) h.nbr[o++] = a;
        }
        h.deg[x] = o - h.off[x];
    }
    h.off[g.n] = o; h.ne = o;
    for (int x = 0; x < h.n; x++)
        for (int i = h.off[x]; i < h.off[x + 1]; i++) {
            int w = h.nbr[i], j = h.off[w];
            while (j < h.off[w + 1] && h.nbr[j] != x) j++;
            h.inv[i] = j;
        }
    return 1;
}

// G-2's face rule for one square (z; u1 u2 u3 u4, the cycle u1-u2-u3-u4, diagonals (u1,u3), (u2,u4)): the image's
// planarity decided without a planarity test. Returns 1 planar (I = the image, embedded), 0 non-planar, -1 undecided
// (the face-rule fallback: never at L <= 11, G-2), -2 a bound (F2), -3 a double pole (production skips the square).
HD inline int square_rule(const FG &F, int z, const uint8_t *u, FG &I)
{
    if (is_solid(F, u[0], u[2]) || is_solid(F, u[1], u[3])) return -3;
    int new1 = dashed_mult(F, u[0], u[2]) == 0, new2 = dashed_mult(F, u[1], u[3]) == 0, k = new1 + new2;
    int pz[4] = {0, 0, 0, 0};
    for (int t = 0; t < 4; t++) for (int i = 0; i < 4; i++) if (F.nbr[F.off[z] + i] == u[t]) pz[t] = i;
    int d = pz[0] - pz[2]; if (d < 0) d = -d;
    int inter = d == 2;
    if (k == 2 && !inter) return -1;                   // impossible: z and its 4-cycle form a wheel W4
    if (k <= 1) { square_image(F, z, u, new1, new2, 3, I); return 1; }
    FG H;
    square_image(F, z, u, new1, 0, 1, H);              // H = F - z + d1 (d2 not yet added)
    if (!kappa3_any(H)) return -1;
    int a = u[1] - (u[1] > z), b = u[3] - (u[3] > z);
    int p = insert_cofacial(H, a, b, I);               // the dashed factor of d2 was new: I's dashed list is H's
    return p < 0 ? -2 : p;
}

// status: 0 unknown, 1 zero, 2 inherit 0, 3 inherit != 0 (value in *val, dyadic V = 2^16 c).
// flags: 1 descent conflict, 2 inherit/zero conflict, 4 face-rule fallback needed, 8 overflow of Aut storage,
// 16 a bound exceeded (F2). hmode selects the key hash of the lookup (hash.h).
HD inline int oracle(const FG &F, const Lookup &T, int hmode, int32_t *val, int *flags, int *nimg)
{
    int known_set = 0, zero = 0;
    int32_t known = 0;
    *flags = 0; *nimg = 0;
    FG I;
    Canon cc;
    for (int z = 0; z < F.n; z++) {
        if (F.deg[z] != 4) continue;
        uint8_t nb[4];
        for (int t = 0; t < 4; t++) nb[t] = F.nbr[F.off[z] + t];
        for (int p = 1; p < 4; p++) { uint8_t x = nb[p]; int q = p; while (q > 0 && nb[q - 1] > x) { nb[q] = nb[q - 1]; q--; } nb[q] = x; }
        const int pr[3][4] = {{0, 2, 1, 3}, {0, 1, 2, 3}, {0, 3, 1, 2}};   // ((a,c),(b,d)), ((a,b),(c,d)), ((a,d),(b,c))
        for (int pp = 0; pp < 3; pp++) {
            int P_ = nb[pr[pp][0]], Q_ = nb[pr[pp][1]], R_ = nb[pr[pp][2]], S_ = nb[pr[pp][3]];
            if (!(is_solid(F, P_, R_) && is_solid(F, R_, Q_) && is_solid(F, Q_, S_) && is_solid(F, S_, P_))) continue;
            uint8_t u[4] = {(uint8_t)P_, (uint8_t)R_, (uint8_t)Q_, (uint8_t)S_};    // cycle p-r-q-s, diagonals (p,q), (r,s)
            (*nimg)++;
            int r = square_rule(F, z, u, I);
            if (r == -3) continue;                                                  // double pole: skipped
            if (r == -1) { *flags |= 4; continue; }
            if (r == -2) { *flags |= 16; continue; }
            if (!r) { zero = 1; continue; }
            int32_t v = 0;
            if (kappa3_any(I)) {
                canon(I, cc);
                if (cc.overflow) *flags |= 8;
                if (!lookup(T, cc.code, hmode, &v)) v = 0;       // a planar 3-connected image absent = coefficient 0
            }
            if (known_set && known != v) *flags |= 1;
            known = v; known_set = 1;
        }
    }
    if (known_set) {
        if (zero && known != 0) *flags |= 2;
        *val = known;
        return known == 0 ? 2 : 3;
    }
    *val = 0;
    return zero ? 1 : 0;
}
