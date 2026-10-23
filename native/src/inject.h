// gpu_rewrite GR-4 (GR4_PREREG.md §3): the injection barrier -- its file, the identities of its entries, production's
// per-entry rules (owner_resident.check_injection) and the dry run over the parked records, then the publication.
// Two positions use it: --inject-values at Phase S's entry (in the run identity) and --late-inject at Phase P's entry
// (on a resume; l13_memory LI). The barrier itself (publish + the drain) is Run::inject in plrun.cu.
//
// The file (written by scientific_log/gpu_rewrite/harness/gr4_adapt.py): "PLINJ001", int64 count, then per entry the
// graph's 192-byte record (a map record, or a non-map record: [0] = 0, [1] = 0xFE, [2:18] = production's digest) and
// V = 2^16 c (int32). plrun computes every entry's identity itself, from the record, with its own canonical code.
#pragma once
#include "ckpt.h"

#define INJ_MAGIC "PLINJ001"
#define INJ_ENTRY (REC + 4)

struct InjFile {
    bool on = false;
    std::string path;
    long n = 0;
    std::vector<uint8_t> rec;                    // n x REC
    std::vector<int32_t> V;
    uint8_t id[32] = {0};                        // BLAKE2b-256 of the whole file
};

inline InjFile inj_read(const std::string &path)
{
    InjFile f;
    f.on = true; f.path = path;
    std::vector<uint8_t> b = slurp(path);
    res::blake2b(b.data(), b.size(), f.id, 32);
    int64_t n = -1;
    if (b.size() >= 16 && !memcmp(b.data(), INJ_MAGIC, 8)) memcpy(&n, &b[8], 8);
    if (n < 0 || b.size() != 16 + (size_t)n * INJ_ENTRY) {
        fprintf(stderr, "refusal: %s is not a PLINJ001 file (%zu bytes)\n", path.c_str(), b.size()); exit(3);
    }
    f.n = n;
    f.rec.resize((size_t)n * REC); f.V.resize(n);
    for (long i = 0; i < n; i++) {
        memcpy(&f.rec[(size_t)i * REC], &b[16 + (size_t)i * INJ_ENTRY], REC);
        memcpy(&f.V[i], &b[16 + (size_t)i * INJ_ENTRY + REC], 4);
    }
    return f;
}

inline std::string hex_key(uint64_t a, uint64_t b) { char s[40]; snprintf(s, sizeof s, "%016llx%016llx", (ull)a, (ull)b); return s; }
inline std::string v_str(int32_t V) { return rat_str(Rat(V, 65536)); }

// the identities of records: their canonical codes and hashes; a non-map record keeps production's digest under the
// marker (canon_cands' convention). bad[i] = 1 if the record does not decode, 2 if its automorphism count overflows.
inline void rec_keys(const uint8_t *hrec, long n, int hmode, std::vector<uint8_t> &code, std::vector<uint64_t> &h1,
                     std::vector<uint64_t> &h2, std::vector<int> &bad)
{
    code.assign((size_t)n * CODE, 0); h1.assign(n, 0); h2.assign(n, 0); bad.assign(n, 0);
    if (!n) return;
    device_vector<uint8_t> dr(hrec, hrec + (size_t)n * REC), dc((size_t)n * CODE, 0);
    device_vector<uint64_t> da(n), db(n);
    device_vector<int> dbad(n, 0);
    const uint8_t *r = RAW(dr); uint8_t *c = RAW(dc); uint64_t *a = RAW(da), *b = RAW(db); int *bd = RAW(dbad);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(n), [=] HD (long i) {
        const uint8_t *x = r + i * REC;
        if (x[0] == 0 && x[1] == 0xFE) {
            c[i * CODE] = 0xFE;
            for (int k = 0; k < 16; k++) c[i * CODE + 1 + k] = x[2 + k];
            key128(c + i * CODE, hmode, a[i], b[i]);
            return;
        }
        FG g;
        if (fg_from_rec(x, g)) { bd[i] = 1; return; }
        Canon k;
        canon(g, k);
        if (k.overflow) bd[i] = 2;
        for (int t = 0; t < CODE; t++) c[i * CODE + t] = k.code[t];
        key128(k.code, hmode, a[i], b[i]);
    });
    code = to_host(dc); h1 = to_host(da); h2 = to_host(db); bad = to_host(dbad);
}

// production's rules per entry and the dry run. g[i]: the run's graph id of entry i, or -1 (not in the run).
struct InjPlan {
    long pairs = 0, publish = 0, equal = 0, undiscovered = 0, parked = 0, closed = 0;
    std::vector<std::pair<long, int32_t>> pub;   // (graph id, V), in entry order
    std::string refusal;                         // empty = accepted
};

inline InjPlan inj_plan(const HGraphs &G, const Active &A, const std::vector<long> &g, const std::vector<int32_t> &V,
                        const char *what)
{
    InjPlan p;
    p.pairs = g.size();
    char m[512];
    std::map<long, int32_t> pub;
    for (size_t i = 0; i < g.size(); i++) {
        long x = g[i];
        if (x < 0) { p.undiscovered++; continue; }
        if (pub.count(x)) { snprintf(m, sizeof m, "%s: graph %s appears twice in the file", what, hex_key(G.h1[x], G.h2[x]).c_str()); p.refusal = m; return p; }
        if (G.dropped[x]) {
            if (V[i] == 0) { p.equal++; pub[x] = 0; continue; }   // (recorded only for the duplicate check)
            snprintf(m, sizeof m, "%s: graph %s is a dropped (zero) graph of the run, the file says %s", what,
                     hex_key(G.h1[x], G.h2[x]).c_str(), v_str(V[i]).c_str());
            p.refusal = m; return p;
        }
        if (G.known[x]) {
            if (G.val[x] == V[i]) { p.equal++; pub[x] = V[i]; continue; }
            snprintf(m, sizeof m, "%s: graph %s is valued %s by the run, the file says %s", what, hex_key(G.h1[x], G.h2[x]).c_str(),
                     v_str(G.val[x]).c_str(), v_str(V[i]).c_str());
            p.refusal = m; return p;
        }
        pub[x] = V[i];
        p.pub.push_back({x, V[i]});
        p.publish++;
    }
    // the dry run: every parked record whose members are all valued once the entries are published must balance
    std::map<long, int32_t> np(p.pub.begin(), p.pub.end());
    p.parked = A.n();
    for (long e = 0; e < A.n(); e++) {
        Rat r(A.rhsV[e], (i128)65536 * A.rden[e]);
        bool all = true;
        for (long t = A.off[e]; t < A.off[e + 1] && all; t++) {
            long x = A.gid[t];
            int32_t v;
            if (G.known[x]) v = G.val[x];
            else { auto it = np.find(x); if (it == np.end()) { all = false; break; } v = it->second; }
            r = r - Rat(v, 65536) * Rat(1, A.a[t]);
        }
        if (!all) continue;
        p.closed++;
        if (!r.zero()) {
            snprintf(m, sizeof m, "%s: the run's parked record %s would have every member valued with a residual of %s; the drain "
                                  "would refuse it", what, hex_key(A.k1[e], A.k2[e]).c_str(), rat_str(r).c_str());
            p.refusal = m; return p;
        }
    }
    return p;
}

inline void inj_publish(HGraphs &G, const InjPlan &p, int barrier)
{
    for (auto &q : p.pub) { G.known[q.first] = 1; G.val[q.first] = q.second; G.valued[q.first] = barrier; }
}

// the injection state a checkpoint carries (GR4_PREREG.md §3)
#define INJ_EARLY 1          // the run was started with --inject-values (its identity)
#define INJ_EARLY_DONE 2
#define INJ_LATE_DONE 4
