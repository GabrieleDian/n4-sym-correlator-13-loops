// gpu_rewrite GR-3b: production's FGraph on the host -- n vertices 1..n, a signed net multiplicity per pair
// (+m solid, -m dashed), iterated in sorted pair order (which is the insertion order of every graph the residue
// pass reads: residue.py's rec_to_fg and nonmap_fg build their dicts sorted). Plus the predicates production asks of
// it: weights, double pole, solid connectivity, kappa >= 3 (embedding_cusp.image_is_3_connected).
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace res {

constexpr int MAXV = 24;

struct ResError : std::runtime_error {          // where production raises: the native pass refuses
    explicit ResError(const std::string &s) : std::runtime_error(s) {}
};

struct MG {
    int n = 0;
    int8_t a[MAXV + 1][MAXV + 1];
    MG() { memset(a, 0, sizeof a); }
    explicit MG(int nv) : n(nv)
    {
        if (nv < 0 || nv > MAXV) throw ResError("a graph with " + std::to_string(nv) + " vertices exceeds MAXV");
        memset(a, 0, sizeof a);
    }
    int get(int i, int j) const { return a[i][j]; }
    void set(int i, int j, int m)
    {
        if (m > 127 || m < -128) throw ResError("a multiplicity out of int8 range");
        a[i][j] = a[j][i] = (int8_t)m;
    }
    void add(int i, int j, int m) { set(i, j, a[i][j] + m); }
    // sorted (i < j, m != 0) entries -- Python's sorted(fg.adj.items())
    std::vector<std::pair<std::pair<int, int>, int>> entries() const
    {
        std::vector<std::pair<std::pair<int, int>, int>> e;
        for (int i = 1; i <= n; i++)
            for (int j = i + 1; j <= n; j++)
                if (a[i][j]) e.push_back({{i, j}, a[i][j]});
        return e;
    }
    std::vector<int> weights() const          // 0-based: w[v - 1]
    {
        std::vector<int> w(n, 0);
        for (int i = 1; i <= n; i++)
            for (int j = 1; j <= n; j++)
                if (i != j) w[i - 1] += a[i][j];
        return w;
    }
    bool has_double_pole() const
    {
        for (int i = 1; i <= n; i++)
            for (int j = i + 1; j <= n; j++)
                if (a[i][j] >= 2) return true;
        return false;
    }
    uint32_t solid_mask(int v) const          // bit j-1 set iff (v, j) solid
    {
        uint32_t m = 0;
        for (int j = 1; j <= n; j++)
            if (j != v && a[v][j] > 0) m |= 1u << (j - 1);
        return m;
    }
    std::vector<int> solid_neighbors(int v) const
    {
        std::vector<int> r;
        for (int j = 1; j <= n; j++)
            if (j != v && a[v][j] > 0) r.push_back(j);
        return r;
    }
    std::vector<std::pair<int, int>> solid_edges() const
    {
        std::vector<std::pair<int, int>> e;
        for (int i = 1; i <= n; i++)
            for (int j = i + 1; j <= n; j++)
                if (a[i][j] > 0) e.push_back({i, j});
        return e;
    }
    bool operator==(const MG &o) const
    {
        if (n != o.n) return false;
        for (int i = 1; i <= n; i++)
            for (int j = 1; j <= n; j++)
                if (a[i][j] != o.a[i][j]) return false;
        return true;
    }
};

// check_weights: every vertex of weight 4 (pinch and square images; production raises otherwise)
inline void check_weights(const MG &g)
{
    std::vector<int> w = g.weights();
    for (int v = 0; v < g.n; v++)
        if (w[v] != 4) throw ResError("conformal-weight violation at vertex " + std::to_string(v + 1));
}

// connectivity of the vertex set `alive` (bitmask, 0-based bits) under solid adjacency masks
inline bool mask_connected(const uint32_t *adj, uint32_t alive)
{
    if (!alive) return true;
    uint32_t seen = alive & (~alive + 1), frontier = seen;
    while (frontier) {
        uint32_t nx = 0;
        for (uint32_t f = frontier; f; f &= f - 1) nx |= adj[__builtin_ctz(f)];
        nx &= alive & ~seen;
        seen |= nx;
        frontier = nx;
    }
    return seen == alive;
}

// FGraph.is_solid_connected: every vertex reached from vertex 1 over solid edges
inline bool solid_connected(const MG &g)
{
    if (g.n == 0) return false;
    uint32_t adj[MAXV];
    for (int v = 1; v <= g.n; v++) adj[v - 1] = g.solid_mask(v);
    uint32_t all = g.n == 32 ? 0xFFFFFFFFu : ((1u << g.n) - 1);
    return mask_connected(adj, all);
}

// image_is_3_connected: n >= 4, every solid degree >= 3, and G - {a, b} connected for every pair (with the degree
// condition this is exactly "G - v is 2-connected for every v", the predicate production decides)
inline bool three_connected(const MG &g)
{
    int n = g.n;
    if (n < 4) return false;
    uint32_t adj[MAXV];
    for (int v = 1; v <= n; v++) {
        adj[v - 1] = g.solid_mask(v);
        if (__builtin_popcount(adj[v - 1]) < 3) return false;
    }
    uint32_t all = (1u << n) - 1;
    if (!mask_connected(adj, all)) return false;
    for (int x = 0; x < n; x++)
        for (int y = x + 1; y < n; y++)
            if (!mask_connected(adj, all & ~(1u << x) & ~(1u << y))) return false;
    return true;
}

}  // namespace res
