// gpu_rewrite GR-9 (GR9_PREREG.md): production's triangle rule on the host, as scripts/triangle_closure.py's passes A / B
// compute it (src/bootstrap_rules/pinch.py, highlights.py, unshrink.py):
//   triangle_orbits(F)   highlight_orbits(F, "triangle"): raw triangles on solid pairs (u < v < w, each once), grouped
//                        under Aut(F) by tagged_set_key; sym = |Aut F| / orbit size
//   edge_orbits(G)       highlight_orbits(G, "edge"): the solid pairs, grouped the same way
//   shrink_triangle      delete the three solid edges, merge c then b into a (signed multiplicities added, zeros dropped),
//                        relabel without b, c (order kept), weight 6 at a and 4 elsewhere
//   collapse_edge        delete the solid edge, merge b into a, relabel without b, the same weights
//   image key            production's PLAIN graph_key: the digest (cert_digest) and |Aut| of the image
//   F1                   not v_free_double_triangle: no raw double triangle (solid spine, two common solid neighbours)
//                        avoiding the weight-6 vertex
// Every contribution is (image digest, aut / sym) on the loop-L side and (image digest, 2 aut / sym) on the loop-(L-1)
// side, as the closure's equation sum_{(F, tri) -> M} |Aut M| / |F^tri| c_F = 2 sum_{(G, e) -> M} |Aut M| / |G^e| c_G.
#pragma once
#include "res/residue.h"
#include <algorithm>
#include <array>
#include <map>
#include <vector>

namespace tri {
using res::MG;
using res::ResError;

struct Image {
    MG g;
    int merged = 0;
};

// merge `gone` into `keep` on an adjacency matrix copy (production's _merge_into)
inline void merge_into(int (&M)[res::MAXV + 1][res::MAXV + 1], int n, int keep, int gone)
{
    for (int w = 1; w <= n; w++) {
        if (w == gone || !M[gone][w]) continue;
        if (w == keep) throw ResError("unexpected edge between merged vertices");
        M[keep][w] += M[gone][w];
        M[w][keep] = M[keep][w];
        M[gone][w] = M[w][gone] = 0;
    }
}

// relabel without `removed` (sorted, 1-based), order kept; weight 6 at keep's new label, 4 elsewhere
inline Image relabel_check(const int (&M)[res::MAXV + 1][res::MAXV + 1], int n, int keep, const std::vector<int> &removed)
{
    std::vector<int> nw(n + 1, 0);
    int k = 0;
    for (int v = 1; v <= n; v++)
        if (std::find(removed.begin(), removed.end(), v) == removed.end()) nw[v] = ++k;
    Image im;
    im.g = MG(k);
    for (int i = 1; i <= n; i++)
        for (int j = i + 1; j <= n; j++)
            if (M[i][j] && nw[i] && nw[j]) im.g.set(nw[i], nw[j], M[i][j]);
            else if (M[i][j]) throw ResError("an edge left at a removed vertex");
    im.merged = nw[keep];
    std::vector<int> w = im.g.weights();
    for (int v = 1; v <= k; v++)
        if (w[v - 1] != (v == im.merged ? 6 : 4))
            throw ResError("conformal-weight violation at vertex " + std::to_string(v) + " of a triangle image");
    return im;
}

inline Image shrink_triangle(const MG &F, int a, int b, int c)
{
    int t[3] = {a, b, c};
    std::sort(t, t + 3);
    a = t[0]; b = t[1]; c = t[2];
    if (F.get(a, b) != 1 || F.get(a, c) != 1 || F.get(b, c) != 1) throw ResError("not a solid triangle");
    int M[res::MAXV + 1][res::MAXV + 1];
    for (int i = 0; i <= res::MAXV; i++)
        for (int j = 0; j <= res::MAXV; j++) M[i][j] = (i <= F.n && j <= F.n) ? F.get(i, j) : 0;
    M[a][b] = M[b][a] = M[a][c] = M[c][a] = M[b][c] = M[c][b] = 0;
    merge_into(M, F.n, a, c);
    merge_into(M, F.n, a, b);
    return relabel_check(M, F.n, a, {b, c});
}

inline Image collapse_edge(const MG &G, int a, int b)
{
    if (a > b) std::swap(a, b);
    if (G.get(a, b) != 1) throw ResError("not a simple solid edge");
    int M[res::MAXV + 1][res::MAXV + 1];
    for (int i = 0; i <= res::MAXV; i++)
        for (int j = 0; j <= res::MAXV; j++) M[i][j] = (i <= G.n && j <= G.n) ? G.get(i, j) : 0;
    M[a][b] = M[b][a] = 0;
    merge_into(M, G.n, a, b);
    return relabel_check(M, G.n, a, {b});
}

// v_free_double_triangle: a raw double triangle (solid spine (u, x), two common solid neighbours) avoiding v
inline bool v_free_double_triangle(const MG &g, int v)
{
    for (int u = 1; u <= g.n; u++)
        for (int x = u + 1; x <= g.n; x++) {
            if (g.get(u, x) <= 0 || u == v || x == v) continue;
            uint32_t com = g.solid_mask(u) & g.solid_mask(x) & ~(1u << (v - 1));
            if (__builtin_popcount(com) >= 2) return true;
        }
    return false;
}

struct TriOrbit { int u, v, w; long sym; };
struct EdgeOrbit { int a, b; long sym; };

inline std::pair<int, int> E_(int a, int b) { return a < b ? std::make_pair(a, b) : std::make_pair(b, a); }

// the orbits of `kind` 0 (triangle) or 1 (edge), in first-occurrence order (production's dict order; the
// representative does not change an image's digest or |Aut|)
template <class Raw, class Edges, class Make>
inline auto group_orbits(const res::KeyAuts &base, const std::vector<Raw> &raws, Edges edges_of, Make make)
{
    std::map<std::vector<std::pair<int, int>>, size_t> at;
    std::vector<Raw> reps;
    std::vector<long> members, osize;
    for (auto &r : raws) {
        auto t = res::tagged_set_key(base, edges_of(r));
        auto it = at.find(t.first);
        if (it == at.end()) { at.emplace(t.first, reps.size()); reps.push_back(r); members.push_back(1); osize.push_back(t.second); }
        else members[it->second]++;
    }
    std::vector<decltype(make(reps[0], 0L))> out;
    for (size_t o = 0; o < reps.size(); o++) {
        if (members[o] != osize[o]) throw ResError("orbit enumeration violation");
        if (base.aut % members[o]) throw ResError("orbit-stabilizer violation");
        out.push_back(make(reps[o], base.aut / members[o]));
    }
    return out;
}

inline std::vector<TriOrbit> triangle_orbits(const MG &F, const res::KeyAuts &base)
{
    std::vector<std::array<int, 3>> raws;
    for (auto &e : F.entries()) {
        if (e.second <= 0) continue;
        int u = e.first.first, v = e.first.second;
        uint32_t com = F.solid_mask(u) & F.solid_mask(v);
        for (uint32_t m = com; m; m &= m - 1) {
            int w = __builtin_ctz(m) + 1;
            if (w > v) raws.push_back({u, v, w});
        }
    }
    if (raws.empty()) return {};
    return group_orbits(base, raws,
                        [](const std::array<int, 3> &r) {
                            return std::vector<std::pair<int, int>>{E_(r[0], r[1]), E_(r[0], r[2]), E_(r[1], r[2])}; },
                        [](const std::array<int, 3> &r, long s) { return TriOrbit{r[0], r[1], r[2], s}; });
}

inline std::vector<EdgeOrbit> edge_orbits(const MG &G, const res::KeyAuts &base)
{
    std::vector<std::array<int, 2>> raws;
    for (auto &e : G.entries())
        if (e.second > 0) raws.push_back({e.first.first, e.first.second});
    if (raws.empty()) return {};
    return group_orbits(base, raws,
                        [](const std::array<int, 2> &r) { return std::vector<std::pair<int, int>>{E_(r[0], r[1])}; },
                        [](const std::array<int, 2> &r, long s) { return EdgeOrbit{r[0], r[1], s}; });
}

// an image's identity: production's plain digest and |Aut|
struct ImageKey { res::Digest d; long aut; bool f1; };

inline ImageKey image_key(const Image &im)
{
    res::KeyAuts k = res::graph_key_auts(im.g);
    return {res::digest_of(res::pickle_cert(k.cert)), k.aut, !v_free_double_triangle(im.g, im.merged)};
}

// a record (192-byte map record, or a non-map one) as production's FGraph
inline MG rec_graph(const uint8_t *r) { return res::is_nonmap_rec(r) ? res::nonmap_fg(r) : res::rec_to_fg(r); }

}  // namespace tri
