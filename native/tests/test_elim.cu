// gpu_rewrite GR-8i (GR8I_PREREG.md G8i-b): the elimination by components (eliminate_comp) against today's code
// (eliminate_ref) on seeded synthetic systems.
//   test_elim <systems> <seed>
// Every system's five counters, published (graph id, V) list and refusal kind must be equal. With >= 20,000 systems,
// each route ((c), (c'), (d)) must be taken by >= 2,000 systems and >= 1,000 systems must use two routes. A mutant build
// (PL_MUTANT_ELIM_*) must differ on some system: the test then exits non-zero (ctest: WILL_FAIL).
// The shapes, mixed within a system (one to three blocks of unknowns, each its own component unless linked):
//   determined   a pair forest plus cycles and rows of 3-6 unknowns: usually full rank (route c)
//   balanced     every unknown with one fixed a; pair rows across two sides, longer rows balanced between the sides:
//                the kernel n_g = side_g * a_g survives, nothing is determined (route c')
//   mixed        a determined block and a balanced block joined by rows balanced on the balanced side (route d)
//   random       random rows over the block
// Variants: a in {1, 2, 4} or 1..12; dyadic or non-dyadic truth; a perturbed right-hand side (inconsistent); known
// members with their values in some rows.
#include "plsteps.h"
#include <random>

struct Gen {
    std::mt19937_64 r;
    explicit Gen(uint64_t s) : r(s) {}
    long u(long n) { return (long)(r() % (uint64_t)n); }
    bool p(double x) { return (double)(r() % 1000000) < x * 1e6; }
};

struct Sys {
    Active A;
    std::vector<char> known;
    std::vector<int32_t> val;
    std::vector<uint64_t> h1, h2;
    std::vector<Rat> truth;
    long ng = 0;
    long add_graph(bool kn, Rat x, Gen &g)
    {
        known.push_back(kn);
        int32_t v = 0;
        if (kn && !rat_to_dyadic(x, v)) v = 0;
        val.push_back(v);
        h1.push_back(g.r()); h2.push_back(g.r());
        truth.push_back(kn ? Rat(v, 65536) : x);
        return ng++;
    }
    // a record over `mem` (graph ids) with weights `a`; the right-hand side from the truth (+ `bump` / 65536)
    bool add_row(const std::vector<long> &mem, const std::vector<int> &a, Gen &g, long bump = 0)
    {
        Rat s;
        for (size_t t = 0; t < mem.size(); t++) s = s + truth[mem[t]] * Rat(1, a[t]);
        s = s + Rat(bump, 65536);
        i128 q = s.q, g2 = i128_gcd(q, (i128)65536), rden = q / g2;
        if (rden > 2000000000) return false;
        i128 rhsV = s.p * 65536 * rden / q;
        std::vector<long> gg(mem.begin(), mem.end());
        std::vector<int> aa(a.begin(), a.end());
        A.push(0, (int64_t)rhsV, (int)rden, g.r(), g.r(), gg.data(), aa.data(), (int)mem.size());
        return true;
    }
};

static Rat rnd_value(Gen &g, bool dyadic)
{
    if (g.p(0.25)) return Rat(0);
    if (dyadic) return Rat(16384 * (g.u(17) - 8), 65536);
    long d = 3 + g.u(5);
    return Rat(g.u(21) - 10, d);
}

// one block of unknowns of a shape: its unknown graph ids, and (balanced) each one's fixed a and side
struct Block { std::vector<long> v; std::vector<int> fixa, side; int shape; };
static Block block(Sys &S, Gen &g, int shape, const std::vector<long> &kpool, bool amode, bool dyadic)
{
    long n = 2 + g.u(shape == 0 ? 40 : 30);
    std::vector<long> v(n);
    std::vector<int> fixa(n), side(n);
    for (long i = 0; i < n; i++) {
        v[i] = S.add_graph(false, rnd_value(g, dyadic), g);
        fixa[i] = amode ? (int)(1 + g.u(12)) : (int)(1L << g.u(3));
        side[i] = (int)g.u(2);
    }
    auto aof = [&](long i) { return shape == 1 ? fixa[i] : (amode ? (int)(1 + g.u(12)) : (int)(1L << g.u(3))); };
    auto known_terms = [&](std::vector<long> &m, std::vector<int> &a) {
        long nk = kpool.empty() ? 0 : g.u(4);
        for (long j = 0; j < nk; j++) { m.push_back(kpool[g.u(kpool.size())]); a.push_back(amode ? (int)(1 + g.u(12)) : (int)(1L << g.u(3))); }
    };
    if (shape == 1) {
        // balanced: pair rows across the sides (a spanning tree first, when both sides exist), longer rows balanced
        std::vector<long> s0, s1;
        for (long i = 0; i < n; i++) (side[i] ? s1 : s0).push_back(i);
        if (s0.empty() || s1.empty()) { side[0] ^= 1; s0.clear(); s1.clear(); for (long i = 0; i < n; i++) (side[i] ? s1 : s0).push_back(i); }
        std::vector<long> order(n);
        for (long i = 0; i < n; i++) order[i] = i;
        std::shuffle(order.begin(), order.end(), g.r);
        std::vector<long> in;
        in.push_back(order[0]);
        for (long t = 1; t < n; t++) {
            long x = order[t], y = -1;
            for (int tries = 0; tries < 64 && y < 0; tries++) { long c = in[g.u(in.size())]; if (side[c] != side[x]) y = c; }
            if (y < 0) { for (long c : in) if (side[c] != side[x]) { y = c; break; } }
            if (y < 0) { in.push_back(x); continue; }   // (a second tree: a component of its own or a free parameter)
            std::vector<long> m = {v[x], v[y]}; std::vector<int> a = {fixa[x], fixa[y]};
            known_terms(m, a);
            S.add_row(m, a, g);
            in.push_back(x);
        }
        long extra = g.u(2 * n + 1);
        for (long e = 0; e < extra; e++) {
            long h = 1 + g.u(3);
            std::vector<long> m; std::vector<int> a;
            for (long j = 0; j < h && !s0.empty() && !s1.empty(); j++) {
                long x = s0[g.u(s0.size())], y = s1[g.u(s1.size())];
                m.push_back(v[x]); a.push_back(fixa[x]); m.push_back(v[y]); a.push_back(fixa[y]);
            }
            std::vector<long> mm; std::vector<int> aa;      // (distinct members: a repeated graph would double its weight)
            for (size_t t = 0; t < m.size(); t++) {
                bool dup = false;
                for (long z : mm) dup |= z == m[t];
                if (!dup) { mm.push_back(m[t]); aa.push_back(a[t]); }
            }
            if (mm.size() < 2 || mm.size() != m.size()) continue;
            known_terms(mm, aa);
            S.add_row(mm, aa, g);
        }
        return {v, fixa, side, shape};
    }
    // determined / random: a pair forest (1-3 trees), then cycles and longer rows
    long trees = 1 + g.u(3);
    for (long i = 1; i < n; i++) {
        if (i < trees) continue;
        long j = g.u(i);
        std::vector<long> m = {v[i], v[j]}; std::vector<int> a = {aof(i), aof(j)};
        known_terms(m, a);
        S.add_row(m, a, g);
    }
    long extra = shape == 0 ? n / 2 + g.u(2 * n) : g.u(n + 1);
    for (long e = 0; e < extra; e++) {
        long h = g.p(0.5) ? 2 : 3 + g.u(4);
        std::vector<long> idx;
        for (long j = 0; j < h; j++) { long x = g.u(n); bool dup = false; for (long z : idx) dup |= z == x; if (!dup) idx.push_back(x); }
        if (idx.size() < 2) continue;
        std::vector<long> m; std::vector<int> a;
        for (long x : idx) { m.push_back(v[x]); a.push_back(aof(x)); }
        known_terms(m, a);
        S.add_row(m, a, g);
    }
    return {v, fixa, side, shape};
}

static Sys make(uint64_t seed, int *shapes)
{
    Gen g(seed);
    Sys S;
    bool amode = g.p(0.3), dyadic = !g.p(0.08);
    std::vector<long> kpool;
    long nk = g.u(12);
    for (long i = 0; i < nk; i++) kpool.push_back(S.add_graph(true, Rat(16384 * (g.u(17) - 8), 65536), g));
    long nb = 1 + g.u(3);
    std::vector<Block> blocks;
    for (long b = 0; b < nb; b++) {
        int shape = (int)g.u(3);                // 0 determined, 1 balanced, 2 random
        shapes[shape]++;
        blocks.push_back(block(S, g, shape, kpool, amode, dyadic));
    }
    // links: block b joined to block b + 1 by one row; on a balanced block the row takes one member of each side with
    // its fixed a (zero net weight on the kernel: the balanced part stays free beside a determined one -- mixed)
    for (long b = 0; b + 1 < nb; b++) {
        if (!g.p(0.6)) continue;
        const Block &B1 = blocks[b], &B2 = blocks[b + 1];
        std::vector<long> m; std::vector<int> a;
        m.push_back(B1.v[g.u(B1.v.size())]); a.push_back(amode ? (int)(1 + g.u(12)) : (int)(1L << g.u(3)));
        if (B2.shape == 1) {
            std::vector<long> s0, s1;
            for (size_t i = 0; i < B2.v.size(); i++) (B2.side[i] ? s1 : s0).push_back(i);
            if (s0.empty() || s1.empty()) continue;
            long x = s0[g.u(s0.size())], y = s1[g.u(s1.size())];
            m.push_back(B2.v[x]); a.push_back(B2.fixa[x]); m.push_back(B2.v[y]); a.push_back(B2.fixa[y]);
        } else {
            m.push_back(B2.v[g.u(B2.v.size())]); a.push_back(amode ? (int)(1 + g.u(12)) : (int)(1L << g.u(3)));
        }
        S.add_row(m, a, g);
        shapes[3]++;
    }
    // inconsistent: one right-hand side moved
    if (g.p(0.08) && S.A.n()) S.A.rhsV[g.u(S.A.n())] += 1;
    return S;
}

static bool same(const ElimOut &x, const ElimOut &y) { return elim_same(x, y); }

// test_elim scale <U> <seed>: one balanced block of U unknowns (about 14 pair rows and 0.7 longer rows per unknown,
// about 12 trees: route c') beside a determined block of U / 16 (route c); no reference (it could not end); the wall
static int scale(long U, uint64_t seed)
{
    Gen g(seed);
    Sys S;
    std::vector<long> v(U);
    std::vector<int> fa(U), sd(U);
    for (long i = 0; i < U; i++) { v[i] = S.add_graph(false, rnd_value(g, true), g); fa[i] = (int)(1L << g.u(3)); sd[i] = (int)g.u(2); }
    std::vector<long> s0, s1, c0[12], c1[12];
    for (long i = 0; i < U; i++) { (sd[i] ? s1 : s0).push_back(i); (sd[i] ? c1 : c0)[i % 12].push_back(i); }
    long rows = 0;
    for (long e = 0; e < 14 * U; e++) {             // (12 classes: 12 trees, joined by the longer rows below)
        long c = g.u(12), x = c0[c][g.u(c0[c].size())], y = c1[c][g.u(c1[c].size())];
        rows += S.add_row({v[x], v[y]}, {fa[x], fa[y]}, g);
    }
    for (long e = 0; e < (long)(0.7 * U); e++) {
        long x = s0[g.u(s0.size())], y = s1[g.u(s1.size())], z = s0[g.u(s0.size())], w = s1[g.u(s1.size())];
        if (x == z || y == w) continue;
        rows += S.add_row({v[x], v[y], v[z], v[w]}, {fa[x], fa[y], fa[z], fa[w]}, g);
    }
    long D = U / 16;
    std::vector<long> d(D);
    for (long i = 0; i < D; i++) d[i] = S.add_graph(false, rnd_value(g, true), g);
    for (long i = 1; i < D; i++) rows += S.add_row({d[i], d[g.u(i)]}, {(int)(1L << g.u(3)), (int)(1L << g.u(3))}, g);
    for (long e = 0; e < 8 * D; e++) { long x = g.u(D), y = g.u(D); if (x != y) rows += S.add_row({d[x], d[y]}, {1, 2}, g); }
    double t0 = pl_now();
    ElimOut n = eliminate_comp(S.A, [&](long x) { return S.known[x] != 0; }, [&](long x) { return S.val[x]; },
                               [&](long x, long y) { return S.h1[x] < S.h1[y]; });
    long truth_bad = 0;
    for (auto &x : n.pub) truth_bad += Rat(x.second, 65536) != S.truth[x.first];
    printf("scale: %ld rows, %ld unknowns in %ld components, %ld parameters; rows %ld pivots %ld published %ld empty %ld "
           "inconsistent %ld; routes c %ld (%ld), c' %ld (%ld), d %ld (%ld)%s%s; published values against the truth: %ld "
           "differ | %.1f s\n", rows, n.unknowns, n.comps, n.params, n.st.rows, n.st.pivots, n.st.published, n.st.empty,
           n.st.inconsistent, n.route[0], n.route_unk[0], n.route[1], n.route_unk[1], n.route[2], n.route_unk[2],
           n.refusal.empty() ? "" : "; REFUSAL ", n.refusal.c_str(), truth_bad, pl_now() - t0);
    return n.refusal.empty() && truth_bad == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc > 1 && std::string(argv[1]) == "scale") return scale(atol(argv[2]), argc > 3 ? strtoull(argv[3], nullptr, 10) : 1);
    long N = argc > 1 ? atol(argv[1]) : 20000;
    uint64_t seed = argc > 2 ? strtoull(argv[2], nullptr, 10) : 1;
    long bad = 0, routes[3] = {0, 0, 0}, two = 0, refusals = 0, ref_overflow = 0, inconsistent = 0, nondyadic = 0;
    int shapes[4] = {0, 0, 0, 0};
    // the fixed cases first
    {   // L = 12's free pair: one row, two unknowns -> rows 1, pivots 1, published 0 (route c')
        Gen g(7);
        Sys S;
        long a = S.add_graph(false, Rat(17, 4), g), b = S.add_graph(false, Rat(0), g);
        S.add_row({a, b}, {1, 1}, g);
        auto K = [&](long x) { return S.known[x] != 0; };
        auto V = [&](long x) { return S.val[x]; };
        auto I = [&](long x, long y) { return S.h1[x] < S.h1[y]; };
        ElimOut n = eliminate_comp(S.A, K, V, I), r = eliminate_ref(S.A, K, V, I);
        bool ok = same(n, r) && n.st.rows == 1 && n.st.pivots == 1 && n.st.published == 0 && n.st.empty == 0 && n.route[1] == 1;
        printf("%s L = 12's free pair: rows %ld, pivots %ld, published %ld, route c' %ld\n", ok ? "ok  " : "FAIL", n.st.rows,
               n.st.pivots, n.st.published, n.route[1]);
        bad += !ok;
    }
    {   // a zero net coefficient (a graph twice, weights 1 and -1): refused
        Gen g(8);
        Sys S;
        long a = S.add_graph(false, Rat(1), g), b = S.add_graph(false, Rat(2), g);
        S.add_row({a, a, b}, {1, -1, 1}, g);
        S.add_row({a, b}, {1, 1}, g);
        ElimOut n = eliminate_comp(S.A, [&](long x) { return S.known[x] != 0; }, [&](long x) { return S.val[x]; },
                                   [&](long x, long y) { return S.h1[x] < S.h1[y]; });
        bool ok = n.kind == "zerocoef";
        printf("%s a zero net coefficient refused (%s)\n", ok ? "ok  " : "FAIL", n.kind.c_str());
        bad += !ok;
    }
    {   // no blocked row
        Gen g(9);
        Sys S;
        long a = S.add_graph(false, Rat(1), g), b = S.add_graph(true, Rat(2), g);
        S.add_row({a, b}, {1, 1}, g);
        ElimOut n = eliminate_comp(S.A, [&](long x) { return S.known[x] != 0; }, [&](long x) { return S.val[x]; },
                                   [&](long x, long y) { return S.h1[x] < S.h1[y]; });
        bool ok = n.st.rows == 0 && n.pub.empty() && n.refusal.empty();
        printf("%s no blocked row\n", ok ? "ok  " : "FAIL");
        bad += !ok;
    }
    {   // the in-run path (the review, finding 1): plrun's eliminate(A, G, barrier) on an HGraphs -- its counters and
        // published list equal to the reference's, every published graph known at its value and valued at the barrier,
        // every other graph untouched; 300 systems
        long nsys = 0, npub = 0, inrun_bad = 0;
        for (long s = 0; s < 300; s++) {
            int sh[4] = {0, 0, 0, 0};
            Sys S = make(seed * 7919ULL + s + 1, sh);
            auto K = [&](long x) { return S.known[x] != 0; };
            auto V = [&](long x) { return S.val[x]; };
            auto I = [&](long x, long y) { return S.h1[x] != S.h1[y] ? S.h1[x] < S.h1[y] : (S.h2[x] != S.h2[y] ? S.h2[x] < S.h2[y] : x < y); };
            ElimOut r = eliminate_ref(S.A, K, V, I);
            if (!r.refusal.empty()) continue;
            HGraphs G;
            G.resize(S.ng);
            for (long g = 0; g < S.ng; g++) {
                G.h1[g] = S.h1[g]; G.h2[g] = S.h2[g]; G.stat[g] = 0; G.dropped[g] = 0; G.dispatched[g] = 0; G.born[g] = 0;
                G.known[g] = S.known[g]; G.val[g] = S.val[g]; G.valued[g] = -1; G.ridx[g] = HGraphs::NOREC;
            }
            ElimOut n = eliminate(S.A, G, 7);
            bool ok = elim_same(n, r);
            std::vector<char> pubd(S.ng, 0);
            for (auto &x : n.pub) { pubd[x.first] = 1; ok &= G.known[x.first] == 1 && G.val[x.first] == x.second && G.valued[x.first] == 7; }
            for (long g = 0; g < S.ng; g++) if (!pubd[g]) ok &= G.known[g] == S.known[g] && G.val[g] == S.val[g] && G.valued[g] == -1;
            nsys++; npub += n.pub.size(); inrun_bad += !ok;
        }
        bool ok = inrun_bad == 0 && nsys >= 250 && npub > 0;
        printf("%s the in-run path: %ld systems, %ld values published into the graphs, %ld differ\n", ok ? "ok  " : "FAIL",
               nsys, npub, inrun_bad);
        bad += !ok;
    }
    long fixed_bad = bad;
    double t0 = pl_now();
    for (long s = 0; s < N; s++) {
        // a system on which today's code overflows __int128 (it would abort) has no reference result: it is replaced by
        // the next seed of the same system, deterministically, and counted
        Sys S;
        ElimOut n, r;
        for (uint64_t at = 0;; at++) {
            int sh[4] = {0, 0, 0, 0};
            S = make((seed * 1000003ULL + s) * 64 + at, sh);
            auto K = [&](long x) { return S.known[x] != 0; };
            auto V = [&](long x) { return S.val[x]; };
            auto I = [&](long x, long y) { return S.h1[x] != S.h1[y] ? S.h1[x] < S.h1[y] : (S.h2[x] != S.h2[y] ? S.h2[x] < S.h2[y] : x < y); };
            r = eliminate_ref(S.A, K, V, I);
            if (r.kind == "overflow") { ref_overflow++; continue; }
            n = eliminate_comp(S.A, K, V, I);
            for (int k = 0; k < 4; k++) shapes[k] += sh[k];
            break;
        }
        bool eq = same(n, r);
        if (!eq) {
            if (bad - fixed_bad < 5)
                printf("MISMATCH system %ld: new rows %ld pivots %ld published %ld empty %ld inconsistent %ld kind '%s' | ref %ld %ld %ld %ld %ld '%s'\n",
                       s, n.st.rows, n.st.pivots, n.st.published, n.st.empty, n.st.inconsistent, n.kind.c_str(), r.st.rows,
                       r.st.pivots, r.st.published, r.st.empty, r.st.inconsistent, r.kind.c_str());
            bad++;
        }
        int used = 0;
        for (int k = 0; k < 3; k++) if (n.route[k]) { routes[k]++; used++; }
        two += used >= 2;
        refusals += !n.refusal.empty();
        inconsistent += n.st.inconsistent > 0;
        nondyadic += n.kind == "nondyadic";
    }
    double wall = pl_now() - t0;
    printf("systems %ld (seed %lu): mismatches %ld; routes c %ld, c' %ld, d %ld; two routes %ld; refusals %ld (non-dyadic %ld); "
           "with an inconsistent row %ld; systems replaced (today's code overflows) %ld; block shapes %d / %d / %d, links %d | %.1f s\n",
           N, (unsigned long)seed, bad, routes[0], routes[1], routes[2], two, refusals, nondyadic, inconsistent, ref_overflow,
           shapes[0], shapes[1], shapes[2], shapes[3], wall);
    bool cover = N < 20000 || (routes[0] >= 2000 && routes[1] >= 2000 && routes[2] >= 2000 && two >= 1000);
    if (!cover) printf("FAIL the coverage: each route >= 2,000 systems, two routes >= 1,000\n");
    printf("%s\n", bad == 0 && cover ? "PASS" : "FAIL");
    return bad == 0 && cover ? 0 : 1;
}
