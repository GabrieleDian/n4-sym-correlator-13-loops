// gpu_rewrite GR-3b: production's identity of an f-graph, byte for byte (src/bootstrap_rules/engine_nauty.py,
// symmetry.py, canonical.cert_digest):
//   graph_key_auts(fg) = nauty on the midpoint gadget (a real vertex coloured ('v', weight), a midpoint for every pair
//   of net multiplicity m != 1 coloured ('e', m), colour classes in sorted order), the certificate
//   (n_tot, sorted canonical edges, canonical colour sequence), |Aut| and the group itself on the real vertices;
//   highlighted_key_fast = (that certificate, the minimal tagged edge set) and |Aut| / orbit size;
//   cert_digest = BLAKE2b-128 of pickle.dumps(cert, 5).
// nauty 2.8.8 (pynauty 2.8.8.1's version), one nauty() call with pynauty's options. Host code, single-threaded (the
// generator callback writes a thread_local).
#pragma once
#include "blake2b.h"
#include "mg.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <nauty.h>

namespace res {

struct Cert {                                   // (n_tot, cedges, color_seq)
    int ntot = 0;
    std::vector<std::pair<int, int>> cedges;
    std::vector<std::pair<char, int>> colors;   // ('e' | 'v', value), in canonical order
};

struct KeyAuts {
    Cert cert;
    long aut = 0;
    std::vector<int> pos;                       // canonical position of real vertex v (0-based)
    std::vector<std::vector<int>> auts;         // the group on the real vertices, sorted (production: sorted(auts))
};

// ---------------------------------------------------------------- pickle protocol 5 of a certificate
struct Pickler {
    std::vector<uint8_t> out;
    int memo = 0, mv = -1, me = -1;             // memo size; memo slots of the strings 'v' and 'e'
    void op(uint8_t c) { out.push_back(c); }
    void save_int(long x)
    {
        if (x >= 0 && x <= 0xFF) { op('K'); op((uint8_t)x); }
        else if (x >= 0 && x <= 0xFFFF) { op('M'); op((uint8_t)x); op((uint8_t)(x >> 8)); }
        else if (x >= -(1L << 31) && x < (1L << 31)) { op('J'); uint32_t u = (uint32_t)(int32_t)x; for (int k = 0; k < 4; k++) op((uint8_t)(u >> (8 * k))); }
        else throw ResError("a certificate integer beyond int32");
    }
    void memoize() { op(0x94); memo++; }
    void get(int idx)
    {
        if (idx < 256) { op('h'); op((uint8_t)idx); }
        else { op('j'); for (int k = 0; k < 4; k++) op((uint8_t)((uint32_t)idx >> (8 * k))); }
    }
    void save_str(char c)
    {
        int &slot = c == 'v' ? mv : me;
#ifndef PL_MUTANT_NOMEMO
        if (slot >= 0) { get(slot); return; }
#endif
        op(0x8c); op(1); op((uint8_t)c);
        slot = memo;
        memoize();
    }
    // a tuple of `k` already-saved elements: TUPLE1/2/3, or MARK ... TUPLE (the MARK is written by the caller)
    void close_tuple(size_t k)
    {
        if (k == 1) op(0x85); else if (k == 2) op(0x86); else if (k == 3) op(0x87); else op('t');
        memoize();
    }
    void mark_if(size_t k) { if (k == 0 || k > 3) op('('); }
    void save_pairs(const std::vector<std::pair<int, int>> &v)
    {
        if (v.empty()) throw ResError("an empty edge tuple in a certificate");
        mark_if(v.size());
        for (auto &p : v) { save_int(p.first); save_int(p.second); close_tuple(2); }
        close_tuple(v.size());
    }
    void save_cert(const Cert &c)
    {
        save_int(c.ntot);
        save_pairs(c.cedges);
        mark_if(c.colors.size());
        for (auto &col : c.colors) { save_str(col.first); save_int(col.second); close_tuple(2); }
        close_tuple(c.colors.size());
        close_tuple(3);
    }
    // PROTO 5, one FRAME around the body and STOP
    std::vector<uint8_t> finish() const
    {
        std::vector<uint8_t> r = {0x80, 5, 0x95};
        uint64_t len = out.size() + 1;
        if (len >= 65536) throw ResError("a certificate pickle beyond one frame");
        for (int k = 0; k < 8; k++) r.push_back((uint8_t)(len >> (8 * k)));
        r.insert(r.end(), out.begin(), out.end());
        r.push_back('.');
        return r;
    }
};

inline std::vector<uint8_t> pickle_cert(const Cert &c)
{
    Pickler p;
    p.save_cert(c);
    return p.finish();
}

inline std::vector<uint8_t> pickle_hcert(const Cert &c, const std::vector<std::pair<int, int>> &tagged)
{
    Pickler p;
    p.save_cert(c);
    p.save_pairs(tagged);
    p.close_tuple(2);
    return p.finish();
}

struct Digest { uint8_t b[16]; bool operator<(const Digest &o) const { return memcmp(b, o.b, 16) < 0; }
                bool operator==(const Digest &o) const { return !memcmp(b, o.b, 16); } };

inline Digest digest_of(const std::vector<uint8_t> &pk)
{
    Digest d;
    blake2b(pk.data(), pk.size(), d.b, 16);
    return d;
}

// ---------------------------------------------------------------- nauty on the gadget
inline thread_local std::vector<std::vector<int>> *g_gens = nullptr;
inline void store_generator(int, int *perm, int *, int, int, int n)
{
    if (g_gens) g_gens->emplace_back(perm, perm + n);
}

inline KeyAuts graph_key_auts(const MG &fg)
{
    const int n = fg.n;
    std::vector<int> w = fg.weights();
    std::vector<std::pair<char, int>> colors;
    for (int v = 0; v < n; v++) colors.push_back({'v', w[v]});
    std::vector<std::pair<int, int>> gedges;           // the gadget's edges, each once (production's adjacency dict)
    int nxt = n;
    for (auto &e : fg.entries()) {
        int i = e.first.first - 1, j = e.first.second - 1, m = e.second;
        if (m == 1) gedges.push_back({i, j});
        else { gedges.push_back({i, nxt}); gedges.push_back({j, nxt}); colors.push_back({'e', m}); nxt++; }
    }
    const int ntot = nxt;
    if (ntot > 255) throw ResError("a gadget beyond 255 vertices");
    // colour classes in sorted colour order ('e' < 'v', then by value), each class in vertex order
    std::map<std::pair<char, int>, std::vector<int>> cls;
    for (int v = 0; v < ntot; v++) cls[colors[v]].push_back(v);
    const int m = SETWORDSNEEDED(ntot);
    std::vector<setword> g((size_t)ntot * m, 0), cg((size_t)ntot * m, 0);
    for (auto &e : gedges) {
        ADDELEMENT(GRAPHROW(g.data(), e.first, m), e.second);
        ADDELEMENT(GRAPHROW(g.data(), e.second, m), e.first);
    }
    std::vector<int> lab(ntot), ptn(ntot), orbits(ntot);
    int k = 0;
    for (auto &c : cls) {
        for (int v : c.second) { lab[k] = v; ptn[k] = 1; k++; }
        ptn[k - 1] = 0;
    }
    DEFAULTOPTIONS_GRAPH(options);
    options.getcanon = TRUE;
    options.digraph = FALSE;
    options.defaultptn = cls.size() > 1 ? FALSE : TRUE;
    options.userautomproc = store_generator;
    statsblk stats;
    std::vector<setword> work((size_t)66 * m + 1000);
    std::vector<std::vector<int>> gens;
    g_gens = &gens;
    nauty(g.data(), lab.data(), ptn.data(), NULL, orbits.data(), &options, &stats, work.data(), (int)work.size(), m,
          ntot, cg.data());
    g_gens = nullptr;
    if (stats.errstatus) throw ResError("nauty error status " + std::to_string(stats.errstatus));
    KeyAuts r;
    std::vector<int> pos(ntot);
    for (int i = 0; i < ntot; i++) pos[lab[i]] = i;
    r.cert.ntot = ntot;
    for (auto &e : gedges) {
        int a = pos[e.first], b = pos[e.second];
        r.cert.cedges.push_back(a < b ? std::make_pair(a, b) : std::make_pair(b, a));
    }
    std::sort(r.cert.cedges.begin(), r.cert.cedges.end());
    for (int i = 0; i < ntot; i++) r.cert.colors.push_back(colors[lab[i]]);
    r.pos.assign(pos.begin(), pos.begin() + n);
    // the group on the real vertices, closed from the generators (production's _close_group)
    std::set<std::vector<int>> group;
    std::vector<int> id(n);
    for (int v = 0; v < n; v++) id[v] = v;
    group.insert(id);
    std::vector<std::vector<int>> frontier = {id}, gr;
    for (auto &gg : gens) gr.emplace_back(gg.begin(), gg.begin() + n);
    while (!frontier.empty()) {
        std::vector<std::vector<int>> nx;
        for (auto &p : frontier)
            for (auto &gg : gr) {
                std::vector<int> q(n);
                for (int v = 0; v < n; v++) q[v] = p[gg[v]];
                if (group.insert(q).second) nx.push_back(q);
            }
        frontier.swap(nx);
    }
    r.aut = (long)group.size();
    double expect = stats.grpsize1;
    for (int t = 0; t < stats.grpsize2; t++) expect *= 10;
    if (std::abs((double)r.aut - expect) > 1e-6 * expect) throw ResError("nauty |Aut| mismatch against the closure");
    r.auts.assign(group.begin(), group.end());
    return r;
}

// tagged_set_key: the minimal image of a (1-based) edge set under Aut, through the canonical relabelling; orbit size
inline std::pair<std::vector<std::pair<int, int>>, long> tagged_set_key(const KeyAuts &k, const std::vector<std::pair<int, int>> &edges)
{
    std::set<std::vector<std::pair<int, int>>> images;
    for (auto &s : k.auts) {
        std::vector<std::pair<int, int>> img;
        for (auto &e : edges) {
            int a = k.pos[s[e.first - 1]], b = k.pos[s[e.second - 1]];
            img.push_back(a < b ? std::make_pair(a, b) : std::make_pair(b, a));
        }
        std::sort(img.begin(), img.end());
        images.insert(img);
    }
    return {*images.begin(), (long)images.size()};
}

inline Digest plain_digest(const MG &fg) { return digest_of(pickle_cert(graph_key_auts(fg).cert)); }

// highlighted_key_fast: (pickle bytes of (cert, min_tagged), |Aut| / orbit size)
inline std::pair<std::vector<uint8_t>, long> highlighted_key(const MG &fg, const std::vector<std::pair<int, int>> &edges,
                                                             const KeyAuts *base = nullptr)
{
    KeyAuts own;
    if (!base) { own = graph_key_auts(fg); base = &own; }
    auto t = tagged_set_key(*base, edges);
    if (base->aut % t.second) throw ResError("orbit-stabilizer violation");
    return {pickle_hcert(base->cert, t.first), base->aut / t.second};
}

}  // namespace res
