// gpu_rewrite GR-3b: planarity of a simple graph (production: the `planarity` package's Boyer-Myrvold test, Euler bound
// first) -- Boyer's own C library -- and a planar embedding (production: networkx's check_planarity in
// computed_rotation) -- Boost's Boyer-Myrvold implementation. A verdict is a fact about the graph, so any correct test
// agrees; an embedding of a 3-connected graph is unique up to reflection, and every embedding returned here is checked by tracing its faces
// (Euler's formula) before it is used. Host code.
#pragma once
#include "mg.h"
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/boyer_myrvold_planar_test.hpp>
#include <boost/graph/graph_traits.hpp>
#include <boost/property_map/property_map.hpp>

namespace res {

// the verdict alone: Boyer's edge-addition planarity suite (the library production's `planarity` package wraps),
// through planarity_shim.c
extern "C" int pl_boyer_planar(int n, const int *e, int m);
inline bool planar_boyer(int n, const std::vector<std::pair<int, int>> &e)
{
    int r = pl_boyer_planar(n, e.empty() ? nullptr : &e[0].first, (int)e.size());
    if (r < 0) throw ResError("planarity: the edge-addition test failed");
    return r == 1;
}

using BG = boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS, boost::property<boost::vertex_index_t, int>,
                                 boost::property<boost::edge_index_t, int>>;

// planarity of the simple graph on vertices 1..n with edges `e` (pairs of 1-based vertices, no repeats); with `rot`,
// the rotation system of a planar embedding: rot[v - 1] = v's neighbours in cyclic order
inline bool planar_edges(int n, const std::vector<std::pair<int, int>> &e, std::vector<std::vector<int>> *rot = nullptr)
{
#ifdef PL_MUTANT_EULER_PLANAR
    if (!rot) return !(n >= 3 && (int)e.size() > 3 * n - 6);
#endif
    if (!rot) {
        if (e.size() < 9) return true;                                  // K3,3 has 9 edges
        if (n >= 3 && (int)e.size() > 3 * n - 6) return false;
    }
    if (!rot) return planar_boyer(n, e);
    BG g(n);
    for (auto &p : e) boost::add_edge(p.first - 1, p.second - 1, g);
    int k = 0;
    boost::graph_traits<BG>::edge_iterator ei, ee;
    for (boost::tie(ei, ee) = boost::edges(g); ei != ee; ++ei) boost::put(boost::edge_index, g, *ei, k++);
    using Edge = boost::graph_traits<BG>::edge_descriptor;
    std::vector<std::vector<Edge>> emb(n);
    bool ok = boost::boyer_myrvold_planarity_test(
        boost::boyer_myrvold_params::graph = g,
        boost::boyer_myrvold_params::embedding = boost::make_iterator_property_map(emb.begin(), boost::get(boost::vertex_index, g)));
    if (!ok) return false;
    rot->assign(n, {});
    for (int v = 0; v < n; v++)
        for (auto &ed : emb[v]) {
            int s = (int)boost::source(ed, g), t = (int)boost::target(ed, g);
            (*rot)[v].push_back((s == v ? t : s) + 1);
        }
    return true;
}

inline bool solid_planar(const MG &g) { return planar_edges(g.n, g.solid_edges()); }

// the faces of a rotation system (1-based vertices), traced with the successor of the reverse dart; -1 if malformed
inline int count_faces(int n, const std::vector<std::vector<int>> &rot)
{
    std::vector<std::vector<char>> used(n);
    int darts = 0;
    for (int v = 0; v < n; v++) { used[v].assign(rot[v].size(), 0); darts += (int)rot[v].size(); }
    auto index_of = [&](int v, int w) {                       // position of w in rot[v]
        for (size_t i = 0; i < rot[v].size(); i++) if (rot[v][i] == w + 1) return (int)i;
        return -1; };
    int faces = 0, seen = 0;
    for (int v = 0; v < n; v++)
        for (size_t i = 0; i < rot[v].size(); i++) {
            if (used[v][i]) continue;
            faces++;
            int a = v, ia = (int)i;
            while (!used[a][ia]) {
                used[a][ia] = 1; seen++;
                int b = rot[a][ia] - 1;
                int ib = index_of(b, a);
                if (ib < 0) return -1;
                ia = (ib + 1) % (int)rot[b].size();
                a = b;
            }
        }
    return seen == darts ? faces : -1;
}

}  // namespace res
