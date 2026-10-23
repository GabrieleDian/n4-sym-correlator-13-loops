// gpu_rewrite GR-3b: the CPU residue pass natively -- harness/residue.py's five modes on the same binary protocol,
// production's functions reproduced one by one (GR3b_PREREG.md):
//   rec_to_fg / fg_to_rec / nonmap_rec / nonmap_fg            (residue.py)
//   pinch_double_triangle                                     (pinch.py)
//   fclass, chord_reduced                                     (g2_residue.py, sideways_embed.py)
//   square_faces, apply_square, _oracle (oracle_of)           (rules/square.py, residue.py)
//   highlight_orbits(., "double_triangle")                    (highlights.py)
//   sideways_fiber_classes (nfirst, prune) + the member materialisation of walk_payload (emitted_splits order)
// Host code; throws ResError where production raises.
#pragma once
#include "nkey.h"
#include "planar.h"
#include <cstdio>
#include <functional>

namespace res {

constexpr int REC = 192;

struct Ctx {
    std::string nzprev_path, packed_dir = "data/packed_loops_c1";
    int nz_loop = -1;                                           // the loop the nonzero table was loaded for
    std::vector<Digest> nz_dig; std::vector<int32_t> nz_val;   // sorted by digest
    int idx_loop = -1; std::vector<uint8_t> idx;               // loop_<L>.idx, whole
    long idx_n = 0;
};

inline std::vector<uint8_t> slurp_file(const std::string &p)
{
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) throw ResError("cannot open " + p);
    std::vector<uint8_t> b;
    uint8_t buf[1 << 16];
    size_t k;
    while ((k = fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + k);
    fclose(f);
    return b;
}

// the nonzero loop-(L-1) coefficients (production's prev_coeffs): NZPREV01 | u64 loop | u64 count | count x (digest
// 16 B, V = 2^16 c int32), strictly increasing digests (harness/gr3b_prep.py)
inline void load_nzprev(Ctx &c, int L)
{
    if (c.nz_loop == L - 1) return;
    if (c.nzprev_path.empty()) throw ResError("no nonzero loop-(L-1) table (PL_NZPREV)");
    std::vector<uint8_t> b = slurp_file(c.nzprev_path);
    if (b.size() < 24 || memcmp(b.data(), "NZPREV01", 8)) throw ResError("not an NZPREV01 file: " + c.nzprev_path);
    uint64_t loop, n;
    memcpy(&loop, &b[8], 8); memcpy(&n, &b[16], 8);
    if ((int)loop != L - 1) throw ResError("the nonzero table is for loop " + std::to_string(loop) + ", not L - 1");
    if (b.size() != 24 + n * 20) throw ResError("the nonzero table has the wrong size");
    c.nz_dig.resize(n); c.nz_val.resize(n);
    for (uint64_t i = 0; i < n; i++) {
        memcpy(c.nz_dig[i].b, &b[24 + 20 * i], 16);
        memcpy(&c.nz_val[i], &b[24 + 20 * i + 16], 4);
        if (i && !(c.nz_dig[i - 1] < c.nz_dig[i])) throw ResError("the nonzero table is not strictly sorted");
        if (c.nz_val[i] == 0) throw ResError("the nonzero table holds a zero");
    }
    c.nz_loop = L - 1;
}

inline int32_t prev_value(const Ctx &c, const Digest &d)
{
    auto it = std::lower_bound(c.nz_dig.begin(), c.nz_dig.end(), d);
    return it != c.nz_dig.end() && *it == d ? c.nz_val[it - c.nz_dig.begin()] : 0;
}

// ---------------------------------------------------------------- records
inline MG rec_to_fg(const uint8_t *r)
{
    int n = r[0], nd = r[1];
    if (n > 20 || nd > 30) throw ResError("a malformed map record");
    MG g(n);
    int o = 24;
    for (int x = 0; x < n; x++)
        for (int k = 0; k < r[4 + x]; k++) {
            if (o >= 132) throw ResError("a map record's rotation overflows");
            int y = r[o++];
            if (y >= n) throw ResError("a map record's neighbour out of range");
            if (x < y) g.add(x + 1, y + 1, 1);
        }
    for (int k = 0; k < nd; k++) {
        int a = r[132 + 2 * k], b = r[133 + 2 * k];
        if (a >= n || b >= n || a == b) throw ResError("a map record's dashed pair out of range");
        g.add(std::min(a, b) + 1, std::max(a, b) + 1, -1);
    }
    return g;
}

inline MG nonmap_fg(const uint8_t *r)
{
    int n = r[23], m = r[24];
    if (n > 20 || m > 55) throw ResError("a malformed non-map record");
    MG g(n);
    for (int k = 0; k < m; k++) {
        int a = r[25 + 3 * k], b = r[26 + 3 * k], mult = (int8_t)r[27 + 3 * k];
        if (a < 1 || b < 1 || a > n || b > n || a == b) throw ResError("a non-map record's pair out of range");
        g.set(a, b, mult);
    }
    return g;
}

inline bool is_nonmap_rec(const uint8_t *r) { return r[0] == 0 && r[1] == 0xFE; }

inline bool is_map(const MG &g) { return solid_planar(g) && three_connected(g); }

// fg_to_rec: the record of a planar 3-connected f-graph with a computed rotation, else 192 zero bytes
inline std::vector<uint8_t> fg_to_rec(const MG &g)
{
    std::vector<uint8_t> out(REC, 0);
    if (!solid_planar(g) || !three_connected(g)) return out;
    std::vector<std::pair<int, int>> se = g.solid_edges();
    std::vector<std::vector<int>> rot;
    if (!planar_edges(g.n, se, &rot)) return out;
    for (auto &r : rot) if (r.empty()) return out;
    if (count_faces(g.n, rot) != (int)se.size() - g.n + 2) throw ResError("an embedding that fails Euler's formula");
    std::vector<std::pair<int, int>> dashed;
    for (auto &e : g.entries())
        for (int k = 0; k < -e.second; k++) dashed.push_back(e.first);
    if (2 * se.size() > 108 || dashed.size() > 30) throw ResError("a graph that does not fit its record");
    out[0] = (uint8_t)g.n; out[1] = (uint8_t)dashed.size();
    int o = 24;
    for (int v = 0; v < g.n; v++) {
        out[4 + v] = (uint8_t)rot[v].size();
        for (int w : rot[v]) out[o++] = (uint8_t)(w - 1);
    }
    for (size_t k = 0; k < dashed.size(); k++) { out[132 + 2 * k] = (uint8_t)(dashed[k].first - 1); out[133 + 2 * k] = (uint8_t)(dashed[k].second - 1); }
    return out;
}

// ---------------------------------------------------------------- the square rule and the ORACLE
struct Square { int z; int cyc[4]; };

inline std::vector<Square> square_faces(const MG &g)
{
    std::vector<Square> out;
    for (int z = 1; z <= g.n; z++) {
        std::vector<int> nb = g.solid_neighbors(z);
        if (nb.size() != 4) continue;
        bool clean = true;
        for (int w : nb) if (g.get(z, w) != 1) clean = false;
        if (!clean) continue;
        int a = nb[0], b = nb[1], c = nb[2], d = nb[3];
        auto solid = [&](int x, int y) { return g.get(x, y) == 1; };
        const int pr[3][4] = {{a, c, b, d}, {a, b, c, d}, {a, d, b, c}};
        for (auto &t : pr) {
            int p = t[0], q = t[1], r = t[2], s = t[3];
            if (solid(p, r) && solid(r, q) && solid(q, s) && solid(s, p)) out.push_back({z, {p, r, q, s}});
        }
    }
    return out;
}

inline MG relabel_without(const MG &g, int removed, int *map_out = nullptr)
{
    MG h(g.n - 1);
    int rl[MAXV + 1] = {0};
    for (int v = 1, k = 1; v <= g.n; v++) if (v != removed) rl[v] = k++;
    for (int i = 1; i <= g.n; i++)
        for (int j = i + 1; j <= g.n; j++)
            if (g.a[i][j] && i != removed && j != removed) h.set(rl[i], rl[j], g.a[i][j]);
    if (map_out) for (int v = 0; v <= g.n; v++) map_out[v] = rl[v];
    return h;
}

inline MG apply_square(const MG &g, const Square &s)
{
    int dropped = 0;
    for (int w = 1; w <= g.n; w++) if (w != s.z && g.a[s.z][w]) dropped++;
    if (dropped != 4) throw ResError("a square centre that is not degree-4-clean");
    MG h = g;
    for (int w = 1; w <= g.n; w++) if (w != s.z) h.set(s.z, w, 0);
    h.add(s.cyc[0], s.cyc[2], 1);
    h.add(s.cyc[1], s.cyc[3], 1);
    MG img = relabel_without(h, s.z);
    check_weights(img);
    return img;
}

// production's _oracle: (status, V = 2^16 c); status 0 unknown, 1 zero, 2 inherit 0, 3 inherit != 0, 255 conflict
inline std::pair<int, int32_t> oracle_of(const MG &fg, int L, Ctx &c)
{
    load_nzprev(c, L);
    bool have = false, zero = false, bad = false;
    int32_t known = 0;
    for (auto &s : square_faces(fg)) {
        MG img = apply_square(fg, s);
        if (img.has_double_pole()) continue;
        if (!solid_planar(img)) { zero = true; continue; }
        int32_t v = prev_value(c, plain_digest(img));
        if (have && known != v) bad = true;
        known = v; have = true;
    }
    if (have && zero && known != 0) bad = true;
    if (bad) return {255, 0};
    if (have) return {known != 0 ? 3 : 2, known};
    return {zero ? 1 : 0, 0};
}

inline std::vector<uint8_t> nonmap_rec(const MG &fg, int L, Ctx &c)
{
    auto o = oracle_of(fg, L, c);
    auto adj = fg.entries();
    if (adj.size() > 55) throw ResError("a non-map graph with " + std::to_string(adj.size()) + " adjacency entries does not fit its record");
    std::vector<uint8_t> out(REC, 0);
    out[0] = 0; out[1] = 0xFE;
    Digest d = plain_digest(fg);
    memcpy(&out[2], d.b, 16);
    out[18] = (uint8_t)o.first;
    int32_t V = o.first == 255 ? 0 : o.second;
    memcpy(&out[19], &V, 4);
    out[23] = (uint8_t)fg.n; out[24] = (uint8_t)adj.size();
    for (size_t k = 0; k < adj.size(); k++) {
        out[25 + 3 * k] = (uint8_t)adj[k].first.first; out[26 + 3 * k] = (uint8_t)adj[k].first.second;
        out[27 + 3 * k] = (uint8_t)(int8_t)adj[k].second;
    }
    return out;
}

// ---------------------------------------------------------------- the pinch and the image classes
struct Pinch { MG fg; int apex, w1, w2; };

inline Pinch pinch_double_triangle(const MG &F, int uu, int vv, int ww1, int ww2)
{
    int u = std::min(uu, vv), v = std::max(uu, vv), w1 = std::min(ww1, ww2), w2 = std::max(ww1, ww2);
    const int chk[5][2] = {{u, v}, {u, w1}, {u, w2}, {v, w1}, {v, w2}};
    for (auto &e : chk)
        if (F.get(e[0], e[1]) != 1) throw ResError("not a valid double-triangle highlight");
    MG h = F;
    h.set(u, v, 0); h.set(v, w1, 0); h.set(v, w2, 0);
    for (int w = 1; w <= F.n; w++) {
        if (w == v || !h.a[v][w]) continue;
        int m = h.a[v][w];
        h.set(v, w, 0);
        h.add(u, w, m);
    }
    h.add(w1, w2, 1);
    int rl[MAXV + 1];
    MG img = relabel_without(h, v, rl);
    check_weights(img);
    return {img, rl[u], rl[w1], rl[w2]};
}

inline MG chord_reduced(const MG &img, int a, int b)
{
    int w1 = std::min(a, b), w2 = std::max(a, b);
    if (img.get(w1, w2) != 1) throw ResError("P1 violation: sideways image with chord net != 1");
    MG h = img;
    h.set(w1, w2, 0);
    return h;
}

inline int fclass(const MG &fg, int apex, int wa, int wb)
{
    (void)apex;
    if (fg.has_double_pole()) return 2;
    if (!solid_connected(fg)) return 3;
    if (solid_planar(fg)) return three_connected(fg) ? 0 : 4;
    int w1 = std::min(wa, wb), w2 = std::max(wa, wb);
    if (fg.get(w1, w2) != 1) return 5;
    MG h0 = chord_reduced(fg, w1, w2);
    if (!solid_planar(h0)) return 6;
    return three_connected(h0) ? 1 : 7;
}

// ---------------------------------------------------------------- the fibre of (F; u, v | w1, w2)
// sideways_fiber_classes' enumeration: ports in `nfirst` order (or data order: emitted_splits), the window, the
// monotone planarity prune, a connectivity test per class and the splits of each emitting class; emit(cand) per split
inline std::pair<int, int> E_(int a, int b) { return a < b ? std::make_pair(a, b) : std::make_pair(b, a); }

// emit(cand, mv, side): the split's graph, mv[x] and the side ('v', 'u', 'b', 'n') of every port x
using SplitFn = std::function<void(const MG &, const int *, const char *)>;

inline void fibre_splits(const MG &fg, int u, int v, int wa, int wb, bool nfirst, const SplitFn &emit)
{
    int w1 = std::min(wa, wb), w2 = std::max(wa, wb);
    std::vector<std::pair<int, int>> dt = {E_(u, w1), E_(u, w2), E_(v, w1), E_(v, w2), E_(u, v)};
    for (auto &e : dt) if (fg.get(e.first, e.second) != 1) throw ResError("not a valid double triangle");
    const int n = fg.n;
    std::vector<int> others;
    for (int x = 1; x <= n; x++) if (x != u && x != v && x != w1 && x != w2) others.push_back(x);
    MG fixed(n);
    for (int i = 1; i <= n; i++)
        for (int j = i + 1; j <= n; j++)
            if (i != u && i != v && j != u && j != v && fg.a[i][j]) fixed.set(i, j, fg.a[i][j]);
    for (auto &e : dt) fixed.set(e.first, e.second, 1);
    std::vector<std::pair<int, int>> fixed_solid = fixed.solid_edges();
    int N[MAXV + 1] = {0};
    for (int x : others) N[x] = fg.get(u, x) + fg.get(v, x);
    bool order_nfirst = nfirst;
#ifdef PL_MUTANT_WALK_DATAORDER
    order_nfirst = false;
#endif
    if (order_nfirst) {
        int deg[MAXV + 1] = {0};
        for (auto &e : fixed_solid) { deg[e.first]++; deg[e.second]++; }
        std::sort(others.begin(), others.end(), [&](int x, int y) {
            if (N[x] != N[y]) return N[x] > N[y];
            if (deg[x] != deg[y]) return deg[x] > deg[y];
            return x < y; });
    }
    struct Opt { char s; int dp, df; };
    const int k = (int)others.size();
    std::vector<std::vector<Opt>> opts(k);
    for (int i = 0; i < k; i++) {
        int Nx = N[others[i]];
        if (Nx >= 2) opts[i] = {{'b', 1, 0}};
        else if (Nx == 1) opts[i] = {{'v', 1, 0}, {'u', 0, 0}};
        else opts[i] = {{'v', 1, 0}, {'u', Nx - 1, 0}, {'n', 0, Nx}};
    }
    std::vector<int> max_p(k + 1, 0), min_pf(k + 1, 0);
    for (int i = k - 1; i >= 0; i--) {
        int mx = -1000000, mn = 1000000;
        for (auto &o : opts[i]) { mx = std::max(mx, o.dp); mn = std::min(mn, o.dp + o.df); }
        max_p[i] = max_p[i + 1] + mx; min_pf[i] = min_pf[i + 1] + mn;
    }
    std::vector<char> sides(k, 0);
    char side_of[MAXV + 1] = {0};
    auto build = [&](const int *mv) {
        MG cand = fixed;
        for (int i = 0; i < k; i++) {
            int x = others[i], mvx = mv[x], mux = N[x] - mvx;
            if (mux) cand.set(u, x, mux);
            if (mvx) cand.set(v, x, mvx);
            side_of[x] = sides[i];
        }
        emit(cand, mv, side_of);
    };
    auto emit_class = [&](int p) {
        MG sk(n);
        for (auto &e : fixed_solid) sk.set(e.first, e.second, 1);
        int mv[MAXV + 1] = {0};
        std::vector<int> fr;
        for (int i = 0; i < k; i++) {
            int x = others[i];
            char s = sides[i];
            if (s == 'v') { sk.set(v, x, 1); mv[x] = 1; }
            else if (s == 'u') { sk.set(u, x, 1); mv[x] = N[x] - 1; }
            else if (s == 'b') { sk.set(u, x, 1); sk.set(v, x, 1); mv[x] = 1; }
            else fr.push_back(x);
        }
        if (!solid_connected(sk)) return;                 // planarity certified along the DFS
        int target = 1 - p;
        if (fr.empty()) { build(mv); return; }
        std::vector<int> lo_suf(fr.size() + 1, 0);
        for (int i = (int)fr.size() - 1; i >= 0; i--) lo_suf[i] = lo_suf[i + 1] + N[fr[i]];
        std::function<void(size_t, int)> rec = [&](size_t i, int rem) {
            if (i == fr.size()) { build(mv); return; }
            int x = fr[i];
            int lo = std::max(N[x], rem), hi = std::min(0, rem - lo_suf[i + 1]);
            for (int m = lo; m <= hi; m++) { mv[x] = m; rec(i + 1, rem - m); }
            mv[x] = 0;
        };
        rec(0, target);
    };
    std::function<void(int, int, int, std::vector<std::pair<int, int>> &)> dfs =
        [&](int i, int p, int freeN, std::vector<std::pair<int, int>> &solid) {
        if (i == k) {
            if (p >= 1 && p + freeN <= 1) emit_class(p);
            return;
        }
        if (p + max_p[i] < 1) return;
        if (p + freeN + min_pf[i] > 1) return;
        int x = others[i];
        for (auto &o : opts[i]) {
            sides[i] = o.s;
            size_t keep = solid.size();
            if (o.s == 'b') { solid.push_back(E_(u, x)); solid.push_back(E_(v, x)); }
            else if (o.s == 'v') solid.push_back(E_(v, x));
            else if (o.s == 'u') solid.push_back(E_(u, x));
            if (solid.size() != keep && !planar_edges(n, solid)) { solid.resize(keep); continue; }
            dfs(i + 1, p + o.dp, freeN + o.df, solid);
            solid.resize(keep);
        }
        sides[i] = 0;
    };
    if (!planar_edges(n, fixed_solid)) return;
    std::vector<std::pair<int, int>> solid = fixed_solid;
    dfs(0, 0, 0, solid);
}

// walk_payload: the class walk's slots (u32 count, then per slot the member's record, map or non-map, and
// a = |Aut(F', DT)| u16), the members represented as production materialises them: graphs.setdefault(plain cert,
// split) over emitted_splits' order -- the DFS over the ports in data order (options v, u, n; b), then the free ports'
// mv ascending in data order -- so the representative is the split with the smallest such key
inline std::vector<uint8_t> walk_payload(const MG &F, int u, int v, int w1, int w2, int L, Ctx &c)
{
    int a = std::min(w1, w2), b = std::max(w1, w2);
    std::vector<std::pair<int, int>> dt = {E_(u, a), E_(u, b), E_(v, a), E_(v, b), E_(u, v)};
    std::vector<int> data_order;
    for (int x = 1; x <= F.n; x++) if (x != u && x != v && x != a && x != b) data_order.push_back(x);
    auto opt_index = [&](int x, char s) {
        int Nx = F.get(u, x) + F.get(v, x);
        if (Nx >= 2) return 0;
        return s == 'v' ? 0 : s == 'u' ? 1 : 2; };
    std::map<std::vector<uint8_t>, size_t> seen;                      // highlighted certificate -> slot
    std::vector<std::pair<std::vector<uint8_t>, long>> slots;         // (plain certificate, aut), first emission
    std::map<std::vector<uint8_t>, std::pair<std::vector<int>, MG>> rep;   // plain certificate -> (key, split)
    fibre_splits(F, u, v, w1, w2, true, [&](const MG &cand, const int *mv, const char *side) {
        KeyAuts k = graph_key_auts(cand);
        auto hk = highlighted_key(cand, dt, &k);
        std::vector<uint8_t> plain = pickle_cert(k.cert);
        if (seen.emplace(hk.first, slots.size()).second) slots.push_back({plain, hk.second});
        std::vector<int> key;
        for (int x : data_order) key.push_back(opt_index(x, side[x]));
        for (int x : data_order) if (side[x] == 'n') key.push_back(mv[x]);
        auto it = rep.find(plain);
        if (it == rep.end()) rep.emplace(plain, std::make_pair(key, cand));
        else if (key < it->second.first) it->second = {key, cand};
    });
    std::vector<uint8_t> out(4);
    uint32_t ns = (uint32_t)slots.size();
    memcpy(out.data(), &ns, 4);
    for (auto &s : slots) {
        auto it = rep.find(s.first);
        if (it == rep.end()) throw ResError("a class-walk member without a split");
        const MG &pg = it->second.second;
        std::vector<uint8_t> r = is_map(pg) ? fg_to_rec(pg) : nonmap_rec(pg, L, c);
        if (s.second > 65535) throw ResError("|Aut(F, DT)| beyond u16");
        uint16_t au = (uint16_t)s.second;
        out.insert(out.end(), r.begin(), r.end());
        out.push_back((uint8_t)au); out.push_back((uint8_t)(au >> 8));
    }
    return out;
}

// resolve: one (graph, DT) pair -> kind u8, fclass u8, the image's digest (16 B), img.aut u16, then the payload
inline std::vector<uint8_t> resolve(const MG &F, int u, int v, int w1, int w2, int L, Ctx &c, int *kind_out = nullptr)
{
    Pinch P = pinch_double_triangle(F, u, v, w1, w2);
    int cls = fclass(P.fg, P.apex, P.w1, P.w2);
    auto hk = highlighted_key(P.fg, {E_(P.apex, P.w1), E_(P.apex, P.w2)});
    Digest d = digest_of(hk.first);
    if (hk.second > 65535) throw ResError("|Aut(image, cusp)| beyond u16");
    int a = std::min(P.w1, P.w2), b = std::max(P.w1, P.w2);
    int kind = cls == 0 ? 0 : cls == 1 ? 1 : 5;
    std::vector<uint8_t> out = {(uint8_t)kind, (uint8_t)cls};
    out.insert(out.end(), d.b, d.b + 16);
    uint16_t au = (uint16_t)hk.second;
    out.push_back((uint8_t)au); out.push_back((uint8_t)(au >> 8));
    std::vector<uint8_t> pay;
    if (kind == 0 || kind == 1) {
        pay = fg_to_rec(kind == 0 ? P.fg : chord_reduced(P.fg, a, b));
        pay.push_back((uint8_t)(P.apex - 1)); pay.push_back((uint8_t)(a - 1)); pay.push_back((uint8_t)(b - 1));
    } else pay = walk_payload(F, u, v, w1, w2, L, c);
    out.insert(out.end(), pay.begin(), pay.end());
    if (kind_out) *kind_out = kind;
    return out;
}

// highlight_orbits(F, "double_triangle"): (rep u, v, w1, w2 sorted, sym) per orbit, in first-occurrence order
struct Orbit { int u, v, w1, w2; long sym; };

inline std::vector<Orbit> dt_orbits(const MG &F)
{
    KeyAuts base = graph_key_auts(F);
    std::vector<std::vector<std::pair<int, int>>> keys;
    std::vector<Orbit> reps;
    std::vector<long> members, osize;
    std::map<std::vector<std::pair<int, int>>, size_t> at;
    for (auto &e : F.entries()) {
        if (e.second <= 0) continue;
        int u = e.first.first, v = e.first.second;
        std::vector<int> nu = F.solid_neighbors(u), nv = F.solid_neighbors(v), com;
        std::set_intersection(nu.begin(), nu.end(), nv.begin(), nv.end(), std::back_inserter(com));
        for (size_t i = 0; i < com.size(); i++)
            for (size_t j = i + 1; j < com.size(); j++) {
                int w1 = com[i], w2 = com[j];
                std::vector<std::pair<int, int>> hs = {E_(u, v), E_(u, w1), E_(u, w2), E_(v, w1), E_(v, w2)};
                auto t = tagged_set_key(base, hs);
                auto it = at.find(t.first);
                if (it == at.end()) {
                    at.emplace(t.first, reps.size());
                    reps.push_back({u, v, w1, w2, 0});
                    members.push_back(1); osize.push_back(t.second);
                } else members[it->second]++;
            }
    }
    for (size_t o = 0; o < reps.size(); o++) {
        if (members[o] != osize[o]) throw ResError("orbit enumeration violation");
        if (base.aut % members[o]) throw ResError("orbit-stabilizer violation");
        reps[o].sym = base.aut / members[o];
    }
    return reps;
}

}  // namespace res
