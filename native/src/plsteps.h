// gpu_rewrite GR-5 (GR5_PREREG.md): the steps of the --presat P(L) run (GR3_REFERENCE.md) on host tables, chunked:
// the round-0 table, the survey of a driver set with its contributions and the per-key test over the union of survey
// rows and round-0 items (global, optionally in P hash ranges), the open requests, the elimination
// (pipeline_prototype._eliminate, exact; GR-8i: by components).
#pragma once
#include "plstate.h"
#include <queue>
#include <stdexcept>


// ---------------------------------------------------------------- the ORACLE's table of the loop-(L-1) graphs
inline void build_lt(const Prev &P, int hmode, Table &LT, device_vector<ull> &cnt, device_vector<int> &collide)
{
    std::vector<uint8_t> code((size_t)P.n * CODE);
    std::vector<uint64_t> h1(P.n), h2(P.n);
    long per = REC + CODE + 16 + sizeof(Canon);
    clog().call("lt_canon");
    for (long a = 0; a < P.n;) {
        long b = std::min(P.n, a + chunk_items(per));
        device_vector<uint8_t> drec(P.rec.begin() + (size_t)a * REC, P.rec.begin() + (size_t)b * REC);
        Canonical pc;
        canon_records(drec, b - a, hmode, false, pc, cnt, E_PREV_REC, E_PREV_AUT);
        thrust::copy(pc.code.begin(), pc.code.end(), code.begin() + (size_t)a * CODE);
        thrust::copy(pc.h1.begin(), pc.h1.end(), h1.begin() + a);
        thrust::copy(pc.h2.begin(), pc.h2.end(), h2.begin() + a);
        clog().chunk("lt_canon", b - a);
        a = b;
    }
    Canonical c;
    c.n = P.n;
    c.code = device_vector<uint8_t>(code.begin(), code.end());
    c.h1 = device_vector<uint64_t>(h1.begin(), h1.end()); c.h2 = device_vector<uint64_t>(h2.begin(), h2.end());
    device_vector<int32_t> v(P.val.begin(), P.val.end());
    build_table(c, v, LT, cnt, collide);
}

// ---------------------------------------------------------------- the round-0 table, chunked over the loop-(L-1) graphs
inline void build_r0(const Prev &P, int hmode, HR0 &T, device_vector<ull> &cnt, device_vector<int> &collide, const std::string &side)
{
    std::vector<uint64_t> a1, a2;
    std::vector<int32_t> gi;
    std::vector<uint8_t> u, w1, w2;
    std::vector<uint16_t> sg;
    long per = REC + sizeof(Canon) + 300L * 450;
    clog().call("r0_table");
    for (long a = 0; a < P.n;) {
        long b = std::min(P.n, a + chunk_items(per));
        device_vector<uint8_t> drec(P.rec.begin() + (size_t)a * REC, P.rec.begin() + (size_t)b * REC);
        Canonical pc;
        canon_records(drec, b - a, hmode, true, pc, cnt, E_PREV_REC, E_PREV_AUT);
        Fibres F0;
        cusp_fibres(drec, pc, F0, cnt);
        refuse_on_fill(cnt, "the round-0 table");              // before any fibre's host is read
        device_vector<uint8_t> k; device_vector<uint64_t> h1, h2; device_vector<uint16_t> au;
        r0_keys(drec, pc, F0, hmode, k, h1, h2, au, cnt);
        KeySet K; long nd = 0;
        build_keyset(k, h1, h2, F0.n, K, collide, &nd);         // in-chunk F7, and distinctness
        if (nd != F0.n) { fprintf(stderr, "refusal: round-0 keys are not distinct (%ld of %ld)\n", nd, F0.n); exit(3); }
        dev_sample();
        size_t o = a1.size();
        long n = F0.n;
        a1.resize(o + n); a2.resize(o + n); gi.resize(o + n); u.resize(o + n); w1.resize(o + n); w2.resize(o + n); sg.resize(o + n);
        thrust::copy(h1.begin(), h1.end(), a1.begin() + o); thrust::copy(h2.begin(), h2.end(), a2.begin() + o);
        std::vector<int> ho = to_host(F0.host);
        for (long i = 0; i < n; i++) gi[o + i] = ho[i] + (int)a;
        thrust::copy(F0.u.begin(), F0.u.end(), u.begin() + o); thrust::copy(F0.w1.begin(), F0.w1.end(), w1.begin() + o);
        thrust::copy(F0.w2.begin(), F0.w2.end(), w2.begin() + o); thrust::copy(F0.sym.begin(), F0.sym.end(), sg.begin() + o);
        clog().chunk("r0_table", b - a);
        a = b;
    }
    refuse_on_fill(cnt, "the round-0 table");
    long N = a1.size();
    std::vector<long> idx(N);
    for (long i = 0; i < N; i++) idx[i] = i;
    psort(idx, [&](long x, long y) { return a1[x] != a1[y] ? a1[x] < a1[y] : (a2[x] != a2[y] ? a2[x] < a2[y] : x < y); });
    for (long i = 1; i < N; i++)
        if (a1[idx[i]] == a1[idx[i - 1]] && a2[idx[i]] == a2[idx[i - 1]]) {
            fprintf(stderr, "refusal: round-0 keys are not distinct (equal hashes across chunks)\n"); exit(3); }
    T.n = N;
    T.pval = P.val.data();
    T.obits.assign((N + 63) / 64, 0);
    // GR-8d2: column by column, each build column freed once placed; (u, w1, w2) to the side file, then mapped
    auto place = [&](auto &dst, auto &src) { dst.resize(N); hfor(N, [&](long e) { dst[e] = src[idx[e]]; }); std::decay_t<decltype(src)>().swap(src); };
    place(T.h1, a1); place(T.h2, a2); place(T.gi, gi); place(T.sigma, sg);
    {
        FILE *f = fopen(side.c_str(), "wb");
        if (!f) { perror(side.c_str()); exit(3); }
        const long BLK = 1 << 24;
        std::vector<uint8_t> buf((size_t)BLK * 3);
        for (long e0 = 0; e0 < N; e0 += BLK) {
            long m = std::min(BLK, N - e0);
            hfor(m, [&](long i) { long x = idx[e0 + i]; buf[3 * i] = u[x]; buf[3 * i + 1] = w1[x]; buf[3 * i + 2] = w2[x]; });
            if (fwrite(buf.data(), 3, m, f) != (size_t)m) { perror(side.c_str()); exit(3); }
        }
        if (fflush(f) || fclose(f)) { perror(side.c_str()); exit(3); }
    }
    T.side.map(side, (size_t)N * 3);
}

// ---------------------------------------------------------------- the survey of a chunk of drivers
struct SRows {                                  // host rows of one survey chunk, in the survey's pair order
    long n = 0;
    std::vector<long> gid;
    std::vector<uint8_t> dt, cls;               // dt: (u, v, w1, w2) per row
    std::vector<uint16_t> sym, imgaut;
    std::vector<uint64_t> h1, h2;
    std::map<long, Res> res;                    // local row -> the CPU pass's resolution
};

// in-chunk F7: keyable rows with equal key hashes compare their full keys
inline long key_collisions(const Survey &S)
{
    long n = S.np;
    if (n < 2) return 0;
    device_vector<long> perm(n);
    lexsort(perm, {&S.h1, &S.h2});
    device_vector<int> c(1, 0);
    const long *p = RAW(perm); const uint64_t *a = RAW(S.h1), *b = RAW(S.h2); const uint8_t *k = RAW(S.key), *cl = RAW(S.cls);
    int *cc = RAW(c);
    thrust::for_each(counting_iterator<long>(1), counting_iterator<long>(n), [=] HD (long i) {
        long x = p[i], y = p[i - 1];
        if (!pc_keyable(cl[x]) || !pc_keyable(cl[y]) || a[x] != a[y] || b[x] != b[y]) return;
        for (int t = 0; t < CODE; t++) if (k[x * CODE + t] != k[y * CODE + t]) { aadd32(cc, 1); return; } });
    return (long)c[0];
}

#define ROW_BYTES 300L                          // device bytes per survey row (Survey's arrays + the F7 sort)
#define DRIVER_BYTES (REC + (long)sizeof(Canon) + 64)

// the map drivers ids[0, nd) surveyed on the device; false (nothing kept) if their rows exceed the budget and nd > 1
inline bool survey_chunk(const HGraphs &G, const long *ids, long nd, int L, int hmode, SRows &R, device_vector<ull> &cnt,
                         long *collisions)
{
    std::vector<uint8_t> hr((size_t)nd * REC);
    hfor(nd, [&](long i) { memcpy(&hr[(size_t)i * REC], G.recp(ids[i]), REC); });
    device_vector<uint8_t> drec(hr.begin(), hr.end());
    Canonical dc;
    canon_records(drec, nd, hmode, true, dc, cnt, E_PREV_REC, E_PREV_AUT);
    long room = (long)(clog().budget / ROW_BYTES) - nd * DRIVER_BYTES / ROW_BYTES;
    long maxrows = nd > 1 ? std::max(1L, room) : -1;
    Survey S;
    survey(drec, dc, L, hmode, S, cnt, false, maxrows);
    if (maxrows >= 0 && S.np > maxrows) return false;
    dev_sample();
    *collisions += key_collisions(S);
    long n = S.np;
    R.n = n;
    std::vector<int> drv = to_host(S.drv);
    std::vector<uint8_t> pu = to_host(S.u), pv = to_host(S.v), pa = to_host(S.w1), pb = to_host(S.w2);
    R.cls = to_host(S.cls); R.sym = to_host(S.sym); R.imgaut = to_host(S.imgaut); R.h1 = to_host(S.h1); R.h2 = to_host(S.h2);
    R.gid.resize(n); R.dt.resize((size_t)n * 4);
    hfor(n, [&](long p) {
        R.gid[p] = drv[p] >= 0 && drv[p] < nd ? ids[drv[p]] : -1;
        R.dt[4 * p] = pu[p]; R.dt[4 * p + 1] = pv[p]; R.dt[4 * p + 2] = pa[p]; R.dt[4 * p + 3] = pb[p]; });
    for (long p = 0; p < n; p++) if (R.gid[p] < 0) { fprintf(stderr, "refusal: a survey row without a valid driver\n"); exit(3); }
    return true;
}

// one resolution block of the CPU pass at o[q]: fills r, the 192-byte key and |Aut(image, cusp)|; false on a malformed or
// inconsistent block (q advanced past it either way)
inline bool parse_resolution(const std::vector<uint8_t> &o, size_t &q, int hmode, Res &r, uint8_t *key, uint16_t &ia)
{
    int kind = o[q];
    uint8_t dig[16]; memcpy(dig, &o[q + 2], 16);
    uint16_t aut; memcpy(&aut, &o[q + 18], 2);
    q += 20;
    ia = aut;
    if (kind == 0 || kind == 1) {
        r.kind = kind == 0 ? PC_DIRECT : PC_H0;
        r.host.assign(&o[q], &o[q] + REC); r.apex = o[q + REC]; r.a = o[q + REC + 1]; r.b = o[q + REC + 2];
        q += REC + 3;
        FG I; Canon c;
        if (r.host[0] == 0 || fg_from_rec(r.host.data(), I)) return false;
        canon(I, c);
        int st = fibre_key(I, c, r.apex, r.a, r.b, kind == 0 ? 1 : 2, key);
        return st == aut;
    }
    r.kind = PC_EXT;
    uint32_t ns; memcpy(&ns, &o[q], 4); q += 4;
    bool ok = true;
    for (uint32_t s = 0; s < ns; s++) {
        r.mrec.emplace_back(&o[q], &o[q] + REC);
        if (o[q] == 0 && o[q + 1] != 0xFE) ok = false;       // a member with neither an embedding nor a non-map record
        uint16_t a; memcpy(&a, &o[q + REC], 2); r.ma.push_back(a);
        q += REC + 2;
    }
    for (int t = 0; t < CODE; t++) key[t] = t < 16 ? dig[t] : 0;
    key[KEY_KIND] = 3;
    return ok;
}

// The CPU residue pass on a chunk's non-keyable rows: a planar 3-connected image comes back embedded and gets the GPU's
// map-code key, any other one is keyed by production's digest with its fibre's slots. Anything left refuses.
inline void resolve_chunk(SRows &R, const HGraphs &G, int hmode, int L)
{
    std::vector<long> ps;
    for (long p = 0; p < R.n; p++) if (!pl_keyable(R.cls[p])) ps.push_back(p);
    if (ps.empty()) return;
    std::vector<uint8_t> in;
    for (long p : ps) {
        { const uint8_t *gr = G.recp(R.gid[p]); in.insert(in.end(), gr, gr + REC); }
        in.insert(in.end(), R.dt.begin() + 4 * p, R.dt.begin() + 4 * p + 4);
    }
    std::vector<uint8_t> o = residue_exec(nullptr, L, in);
    size_t q = 0;
    long nd = 0, ne = 0, bad = 0;
    for (long p : ps) {
        Res r; uint8_t key[CODE]; uint16_t aut = 0;
        if (!parse_resolution(o, q, hmode, r, key, aut) || r.kind == PC_H0) { bad++; continue; }
        R.imgaut[p] = aut;
        if (r.kind == PC_DIRECT) nd++; else ne++;
        key128(key, hmode, R.h1[p], R.h2[p]);
        R.cls[p] = (uint8_t)r.kind;
        R.res[p] = r;
    }
    if (q != o.size()) { fprintf(stderr, "refusal: the residue pass returned %zu bytes, %zu parsed\n", o.size(), q); exit(3); }
    long left = 0;
    for (long p = 0; p < R.n; p++) left += !pl_keyable(R.cls[p]);
    printf("  CPU residue pass: %ld pairs -> %ld planar 3-connected images (map-code keys), %ld external fibres; %ld bad\n",
           (long)ps.size(), nd, ne, bad);
    if (bad || left) {
        for (long p : ps) if (!pl_keyable(R.cls[p]))
            fprintf(stderr, "residue pair: graph %ld, DT (%d %d; %d %d), class %d\n", R.gid[p], R.dt[4 * p], R.dt[4 * p + 1],
                    R.dt[4 * p + 2], R.dt[4 * p + 3], R.cls[p]);
        fprintf(stderr, "refusal: the residue pass left %ld unresolved, %ld bad\n", left, bad); exit(3);
    }
}

// NON-MAP drivers (no rotation system): production's survey through the CPU pass; their rows with their resolutions
inline void survey_nonmap(const HGraphs &G, const std::vector<long> &ids, int L, int hmode, SRows &R)
{
    if (ids.empty()) return;
    std::vector<uint8_t> in;
    for (long g : ids) { const uint8_t *gr = G.recp(g); in.insert(in.end(), gr, gr + REC); }
    std::vector<uint8_t> o = residue_exec("survey", L, in);
    size_t q = 0;
    long bad = 0;
    for (long g : ids) {
        uint32_t no; memcpy(&no, &o[q], 4); q += 4;
        for (uint32_t t = 0; t < no; t++) {
            long p = R.n++;
            R.gid.push_back(g);
            for (int k = 0; k < 4; k++) R.dt.push_back(o[q + k]);
            uint16_t s; memcpy(&s, &o[q + 4], 2); R.sym.push_back(s);
            q += 6;
            Res r; uint8_t key[CODE]; uint16_t aut = 0;
            if (!parse_resolution(o, q, hmode, r, key, aut)) bad++;
            R.imgaut.push_back(aut); R.cls.push_back((uint8_t)r.kind);
            uint64_t x, y; key128(key, hmode, x, y); R.h1.push_back(x); R.h2.push_back(y);
            R.res[p] = r;
        }
    }
    if (bad) { fprintf(stderr, "refusal: the CPU survey of non-map graphs returned %ld bad resolutions\n", bad); exit(3); }
    if (q != o.size()) { fprintf(stderr, "refusal: the survey returned %zu bytes, %zu parsed\n", o.size(), q); exit(3); }
    printf("  CPU survey of %zu non-map graphs: %ld (graph, DT orbit) pairs\n", ids.size(), R.n);
}

// ---------------------------------------------------------------- the per-key test over the union of rows and items
// rows: survey pairs whose key is unopened, each contributing v_d / sym; items: unopened round-0 entries contributing
// -c(gi) / sigma (round 0 and the audit only). Per distinct key: the exact sum (in units of 2^-16 / the key's own lcm
// of denominators), whether it has an item, its smallest row. A failed key becomes an open request: rows first, then
// items, each in key order -- GR-3's requests.
struct TestOut {
    long rows = 0, items = 0, keys = 0, failed = 0, failed_item = 0, balanced = 0, guard = 0, collisions = 0;
    Requests req;
    size_t peak_bytes = 0;                      // the largest pass's host store
    int passes = 1;                             // GR-8a: the passes used (auto: chosen per call)
    double est_bytes = 0;                       // GR-8a: auto's estimate of the whole store
};

// GR-8a (GR8A_PREREG.md §6): the test's store per row and per item, with the sort's temporary and the live side
#define TEST_ROW_BYTES 100.0
#define TEST_ITEM_BYTES 64.0

struct TE { uint64_t h1, h2; long ref; int32_t V; uint16_t den; uint8_t item; };

struct LiveSide {                               // the live rows of one pass (ref = index), in global pair order
    std::vector<long> gid, r0e;
    std::vector<uint8_t> dt, cls;
    std::vector<uint16_t> imgaut;
    std::map<long, Res> res;
};

inline TestOut survey_test(const HGraphs &G, const std::vector<long> &drivers, const HKeys &O, const HR0 &T, bool with_items,
                           bool test_all, int L, int hmode, int passes, device_vector<ull> &cnt, const char *pass_name,
                           size_t test_budget = 0)
{
    TestOut out;
    clog().call(pass_name);
    std::vector<long> mapd, nonmap;
    for (long g : drivers) (G.recp(g)[0] == 0 && G.recp(g)[1] == 0xFE ? nonmap : mapd).push_back(g);
    if (passes <= 0) {   // GR-8a: auto -- a deterministic ~1 % sample of the map drivers gives the live rows per driver
        long nmd = mapd.size(), k = std::max(1L, nmd / std::max(1000L, nmd / 100));
        std::vector<long> smp;
        for (long i = 0; i < nmd; i += k) smp.push_back(mapd[i]);
        long live = 0;
        for (long a = 0; a < (long)smp.size();) {
            long b = std::min((long)smp.size(), a + chunk_items(DRIVER_BYTES + 40 * ROW_BYTES));
            SRows R; long coll = 0;
            while (!survey_chunk(G, &smp[a], b - a, L, hmode, R, cnt, &coll)) { b = a + std::max(1L, (b - a) / 2); R = SRows(); }
            for (long p = 0; p < R.n; p++) live += !(pl_keyable(R.cls[p]) && O.has(R.h1[p], R.h2[p]));
            a = b;
        }
        double rows = smp.empty() ? 0 : (double)live * nmd / smp.size() + 200.0 * nonmap.size();
        long items = 0;
        if (with_items) for (long e = 0; e < T.n; e++) items += !T.opened(e);
        out.est_bytes = rows * TEST_ROW_BYTES + items * TEST_ITEM_BYTES;
        size_t tb = test_budget ? test_budget : 4 * clog().budget;
        passes = (int)std::max(1.0, std::ceil(1.25 * out.est_bytes / (double)tb));
        printf("  test passes (auto): %ld drivers, sample %zu -> ~%.0f live rows, %ld items, ~%.2f GB -> %d pass%s\n", (long)drivers.size(),
               smp.size(), rows, items, out.est_bytes / 1e9, passes, passes > 1 ? "es" : "");
    }
    out.passes = passes;
    Requests rq, iq;                            // the failed rows' and items' requests, in key order
    for (int q = 0; q < passes; q++) {
        std::vector<TE> ent;
        LiveSide ls;
        auto group = [&]() {
            psort(ent, [](const TE &x, const TE &y) {
                if (x.h1 != y.h1) return x.h1 < y.h1;
                if (x.h2 != y.h2) return x.h2 < y.h2;
                if (x.item != y.item) return x.item > y.item;           // the item first, then rows in pair order
                return x.ref < y.ref; });
            for (size_t i = 0; i < ent.size();) {
                size_t j = i;
                long long D = 1;
                int hasitem = 0;
                while (j < ent.size() && ent[j].h1 == ent[i].h1 && ent[j].h2 == ent[i].h2) {
                    long long s = ent[j].den, x = D, g = s;
                    while (g) { long long t = x % g; x = g; g = t; }
                    D = D / x * s;
                    hasitem |= ent[j].item;
                    j++;
                }
                i128 s = 0;
                for (size_t k = i; k < j; k++) s += (i128)ent[k].V * (D / ent[k].den);
                if (s > ((i128)1 << 100) || s < -((i128)1 << 100)) out.guard++;
                out.keys++;
                if (s != 0 || test_all) {
                    out.failed++;
                    const TE &x = ent[i];
                    if (hasitem) {
                        out.failed_item++;
                        long e = x.ref;
                        iq.push(T.h1[e], T.h2[e], T.cV(e), T.sigma[e], 1, 0, -1, e, nullptr);
                    } else {
                        long l = x.ref, e = ls.r0e[l];
                        int64_t rv = 0;
                        if (e >= 0) {
                            if (ls.imgaut[l] != T.sigma[e]) {
                                fprintf(stderr, "a round-0 key reached by a row has |Aut(image,cusp)| %d != sigma %d\n", ls.imgaut[l], T.sigma[e]);
                                exit(3);
                            }
                            rv = T.cV(e);
                        }
                        auto it = ls.res.find(l);
                        if (it != ls.res.end()) rq.res[rq.n] = std::move(it->second);
                        rq.push(x.h1, x.h2, rv, ls.imgaut[l], 0, ls.cls[l], ls.gid[l], e, &ls.dt[4 * l]);
                    }
                }
                i = j;
            }
            out.peak_bytes = std::max(out.peak_bytes, ent.size() * sizeof(TE) + ls.gid.size() * 24);
            ent.clear();
        };
        auto take = [&](SRows &R) {
            std::vector<uint8_t> lv(R.n);
            std::vector<long> re(R.n);
            hfor(R.n, [&](long p) {
                lv[p] = 0; re[p] = -1;
                if (!pl_keyable(R.cls[p]) || O.has(R.h1[p], R.h2[p])) return;
                if (passes > 1 && hpass(R.h1[p], passes) != q) return;
                lv[p] = 1;
                re[p] = T.find(R.h1[p], R.h2[p]); });
            for (long p = 0; p < R.n; p++) {
                if (!lv[p]) continue;
                long l = ls.gid.size();
                out.rows++;
                ent.push_back({R.h1[p], R.h2[p], l, G.val[R.gid[p]], R.sym[p], 0});
                ls.gid.push_back(R.gid[p]); ls.r0e.push_back(re[p]); ls.cls.push_back(R.cls[p]); ls.imgaut.push_back(R.imgaut[p]);
                for (int t = 0; t < 4; t++) ls.dt.push_back(R.dt[4 * p + t]);
                auto it = R.res.find(p);
                if (it != R.res.end()) ls.res[l] = std::move(it->second);
            }
        };
#ifdef PL_MUTANT_TEST_PER_CHUNK
        bool items_done = false;
        auto items_in = [&]() {
            if (items_done || !with_items) return;
            items_done = true;
            for (long e = 0; e < T.n; e++) {
                if (T.opened(e) || (passes > 1 && hpass(T.h1[e], passes) != q)) continue;
                out.items++;
                ent.push_back({T.h1[e], T.h2[e], e, -T.cV(e), T.sigma[e], 1});
            }
        };
#endif
        for (long a = 0; a < (long)mapd.size();) {
            long b = std::min((long)mapd.size(), a + chunk_items(DRIVER_BYTES + 40 * ROW_BYTES));
            SRows R;
            while (!survey_chunk(G, &mapd[a], b - a, L, hmode, R, cnt, &out.collisions)) {
                clog().split(pass_name);
                b = a + std::max(1L, (b - a) / 2);
                R = SRows();
            }
            clog().chunk(pass_name, b - a);
            resolve_chunk(R, G, hmode, L);
            take(R);
#ifdef PL_MUTANT_TEST_PER_CHUNK
            items_in();
            group();
#endif
            a = b;
        }
        if (!nonmap.empty()) { SRows R; survey_nonmap(G, nonmap, L, hmode, R); take(R); }
#ifdef PL_MUTANT_TEST_PER_CHUNK
        items_in();
#else
        if (with_items)
            for (long e = 0; e < T.n; e++) {
                if (T.opened(e) || (passes > 1 && hpass(T.h1[e], passes) != q)) continue;
                out.items++;
                ent.push_back({T.h1[e], T.h2[e], e, -T.cV(e), T.sigma[e], 1});
            }
#endif
        group();
    }
    out.balanced = out.keys - out.failed;
    // the requests: rows first, then items
    Requests &R = out.req;
    R = std::move(rq);
    R.append(iq);                               // GR-8d: (either set may have spilled)
    return out;
}

// add the requests' keys to the opened set; mark the opened round-0 entries
inline void mark_opened(const Requests &Q, HKeys &O, HR0 &T)
{
    // GR-8d: a block of keys at a time (the set may have spilled; only the keys are read); each block sorted in place
    // and merged in place
    const long B = 1L << 25;
    long dup = 0;
    std::vector<H128> b;
    for (long a = 0; a < Q.n; a += B) {
        Q.load_keys(a, std::min(Q.n, a + B), b);
        hfor(b.size(), [&](long i) { long e = T.find(b[i].a, b[i].b); if (e >= 0) T.set_opened(e); });
        dup += O.add(b);
    }
    if (dup) { fprintf(stderr, "refusal: %ld opened keys opened again\n", dup); exit(3); }
}

// ---------------------------------------------------------------- the elimination (pipeline_prototype._eliminate)
// Every blocked record (>= 2 distinct unvalued members) in sorted key order, known values substituted; each row is
// reduced by the existing pivots in creation order; its pivot is the member with the minimum identity (h1, h2);
// back-substitution publishes a pivot only when every other variable of its row is valued. Exact (Rat).
// GR-8i (GR8I_PREREG.md §1): the same function by connected components, through three routes, each giving today's
// counters and published set: (c) a component of full rank (every unknown published), (c') a consistent component that
// determines no unknown (none published), (d) today's algorithm on the component's own rows, indexed. Today's code
// stays as eliminate_ref (the tests' reference), returning its result instead of applying it.
struct ElimStats { long rows = 0, pivots = 0, published = 0, empty = 0, inconsistent = 0; };
struct ElimOut {
    ElimStats st;
    std::vector<std::pair<long, int32_t>> pub;          // the published (graph id, V), by graph id
    std::string refusal, kind;                          // a refusal (plrun exits 3) and its kind
    long rgid = -1;                                     // a non-dyadic refusal's graph (the first by id)
    long comps = 0, unknowns = 0, params = 0;
    long route[3] = {0, 0, 0}, route_unk[3] = {0, 0, 0};   // components and their unknowns by route: c, c', d
    double wall = 0;
};

// today's code (GR-3 … GR-8h), unchanged but for its interface: known / value / identity order as functions, the
// result returned; an exception of the exact type (today: the process aborts) is returned as a refusal
template <class K, class V, class Lt>
inline ElimOut eliminate_ref(const Active &A, K known, V vof, Lt less_id)
{
    ElimOut o;
    ElimStats &st = o.st;
    try {
        std::vector<long> rows;
        for (long e = 0; e < A.n(); e++) {
            std::set<long> u;
            for (long t = A.off[e]; t < A.off[e + 1]; t++) if (!known(A.gid[t])) u.insert(A.gid[t]);
            if (u.size() >= 2) rows.push_back(e);
        }
        std::sort(rows.begin(), rows.end(), [&](long x, long y) { return A.k1[x] != A.k1[y] ? A.k1[x] < A.k1[y] : A.k2[x] < A.k2[y]; });
        st.rows = rows.size();
        struct Row { std::map<long, Rat> c; Rat rhs; long piv; };
        std::vector<Row> piv;
        for (long e : rows) {
            Row r;
            r.rhs = Rat(A.rhsV[e], (i128)65536 * A.rden[e]);
            for (long t = A.off[e]; t < A.off[e + 1]; t++) {
                long g = A.gid[t];
                Rat w(1, A.a[t]);
                if (known(g)) r.rhs = r.rhs - w * Rat(vof(g), 65536);
                else r.c[g] = r.c[g] + w;
            }
            for (auto &p : piv) {
                auto it = r.c.find(p.piv);
                if (it == r.c.end()) continue;
                Rat f = it->second / p.c.at(p.piv);
                for (auto &q : p.c) { r.c[q.first] = r.c[q.first] - f * q.second; }
                r.rhs = r.rhs - f * p.rhs;
                for (auto i2 = r.c.begin(); i2 != r.c.end();) { if (i2->second.zero()) i2 = r.c.erase(i2); else ++i2; }
            }
            if (r.c.empty()) { st.empty++; if (!r.rhs.zero()) st.inconsistent++; continue; }
            long pv = r.c.begin()->first;
            for (auto &q : r.c) if (less_id(q.first, pv)) pv = q.first;
            r.piv = pv;
            piv.push_back(r);
        }
        st.pivots = piv.size();
        std::map<long, Rat> val;
        for (bool changed = true; changed;) {
            changed = false;
            for (auto &p : piv) {
                if (val.count(p.piv) || known(p.piv)) continue;
                Rat s = p.rhs; bool all = true;
                for (auto &q : p.c) {
                    if (q.first == p.piv) continue;
                    if (known(q.first)) { s = s - q.second * Rat(vof(q.first), 65536); continue; }
                    auto it = val.find(q.first);
                    if (it == val.end()) { all = false; break; }
                    s = s - q.second * it->second;
                }
                if (!all) continue;
                val[p.piv] = s / p.c.at(p.piv);
                changed = true;
            }
        }
        for (auto &kv : val) {
            int32_t v;
            if (!rat_to_dyadic(kv.second, v)) { o.kind = "nondyadic"; o.rgid = kv.first; o.refusal = "elimination: a non-dyadic value " + rat_str(kv.second); return o; }
            o.pub.push_back({kv.first, v});
        }
        st.published = val.size();
    } catch (const ExactOverflow &) {
        o.kind = "overflow"; o.refusal = "elimination: exact rational overflow (fail-closed)";
    } catch (const std::exception &x) {
        o.kind = "error"; o.refusal = std::string("elimination: ") + x.what();
    }
    return o;
}

// GR-8i: two results agree -- a refusal ends today's elimination before its line is written (exit 3), so two refusals
// agree on their kind, text and graph; otherwise on the five counters and the published list
inline bool elim_same(const ElimOut &x, const ElimOut &y)
{
    if (!x.refusal.empty() || !y.refusal.empty()) return x.kind == y.kind && x.refusal == y.refusal && x.rgid == y.rgid;
    return x.st.rows == y.st.rows && x.st.pivots == y.st.pivots && x.st.published == y.st.published &&
           x.st.empty == y.st.empty && x.st.inconsistent == y.st.inconsistent && x.pub == y.pub;
}

// GR-8i: one component's result (local to eliminate_comp)
struct ElimComp {
    ElimStats st;
    std::vector<std::pair<long, Rat>> val;              // (graph id, value), published
    int route = -1;                                     // 0 (c), 1 (c'), 2 (d)
    long params = 0;
    std::string kind, refusal;
};

// GR-8i (GR8I_PREREG.md §1): the elimination by components. The rows (a) are today's; the components (b) a union-find
// over each row's unknowns; per component route (c), (c') or (d); the values checked dyadic in graph-id order (e).
template <class K, class V, class Lt>
inline ElimOut eliminate_comp(const Active &A, K known, V vof, Lt less_id, long pmax = 1024)
{
    ElimOut o;
    double t0 = pl_now();
    // (a) the blocked rows (>= 2 distinct unknown members), in today's order (the same std::sort on the same input)
    const long n = A.n();
    std::vector<int> nu(n);
    hfor(n, [&](long e) {
        thread_local std::vector<long> u;
        u.clear();
        for (long t = A.off[e]; t < A.off[e + 1]; t++) if (!known(A.gid[t])) u.push_back(A.gid[t]);
        std::sort(u.begin(), u.end());
        nu[e] = (int)(std::unique(u.begin(), u.end()) - u.begin());
    });
    std::vector<long> rows;
    for (long e = 0; e < n; e++) if (nu[e] >= 2) rows.push_back(e);
    std::sort(rows.begin(), rows.end(), [&](long x, long y) { return A.k1[x] != A.k1[y] ? A.k1[x] < A.k1[y] : A.k2[x] < A.k2[y]; });
    const long R = rows.size();
    o.st.rows = R;
    if (!R) { o.wall = pl_now() - t0; return o; }
    // the rows' unknowns (merged, by graph id) and right-hand sides, the known members substituted
    std::vector<long> ro(R + 1, 0);
    for (long i = 0; i < R; i++) ro[i + 1] = ro[i] + nu[rows[i]];
    std::vector<long> rg(ro[R]);
    std::vector<Rat> rc(ro[R]), rhs(R);
    std::vector<int> bad(R, 0);                         // 1 an overflow, 2 a zero net coefficient, 4 another error
    hfor(R, [&](long i) {
        try {
            long e = rows[i];
            thread_local std::vector<std::pair<long, Rat>> u;
            u.clear();
            Rat s(A.rhsV[e], (i128)65536 * A.rden[e]);
            for (long t = A.off[e]; t < A.off[e + 1]; t++) {
                long g = A.gid[t];
                Rat w(1, A.a[t]);
                if (known(g)) s = s - w * Rat(vof(g), 65536);
                else u.push_back({g, w});
            }
            std::stable_sort(u.begin(), u.end(), [](const std::pair<long, Rat> &x, const std::pair<long, Rat> &y) { return x.first < y.first; });
            long w = ro[i];
            for (size_t k = 0; k < u.size();) {
                size_t j = k;
                Rat c;
                for (; j < u.size() && u[j].first == u[k].first; j++) c = c + u[j].second;
                if (c.zero()) bad[i] |= 2;
                rg[w] = u[k].first; rc[w] = c; w++;
                k = j;
            }
            rhs[i] = s;
        } catch (const ExactOverflow &) { bad[i] |= 1; } catch (...) { bad[i] |= 4; }
    });
    for (long i = 0; i < R; i++) {
        if (!bad[i]) continue;
        if (bad[i] & 2) { o.kind = "zerocoef"; o.refusal = "elimination: an unknown with a zero net coefficient in a row (refused: today's code would divide by zero)"; }
        else if (bad[i] & 1) { o.kind = "overflow"; o.refusal = "elimination: exact rational overflow (fail-closed)"; }
        else { o.kind = "error"; o.refusal = "elimination: an error building the rows"; }
        o.wall = pl_now() - t0;
        return o;
    }
    // (b) the variables (sorted graph ids) and the components: a union-find, each root the smallest variable
    std::vector<long> vg(rg);
    std::sort(vg.begin(), vg.end());
    vg.erase(std::unique(vg.begin(), vg.end()), vg.end());
    const long U = vg.size();
    o.unknowns = U;
    std::vector<int> rv(ro[R]);
    hfor(ro[R], [&](long t) { rv[t] = (int)(std::lower_bound(vg.begin(), vg.end(), rg[t]) - vg.begin()); });
    std::vector<int> par(U);
    for (long v = 0; v < U; v++) par[v] = (int)v;
    auto find = [&](int x) { while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; } return x; };
    for (long i = 0; i < R; i++)
        for (long t = ro[i] + 1; t < ro[i + 1]; t++) {
            int a = find(rv[ro[i]]), b = find(rv[t]);
            if (a != b) { if (a < b) par[b] = a; else par[a] = b; }
        }
    std::vector<int> cid(U), cmap(U, -1);
    long nc = 0;
    for (long v = 0; v < U; v++) { int r = find((int)v); if (cmap[r] < 0) cmap[r] = (int)nc++; cid[v] = cmap[r]; }
    o.comps = nc;
    std::vector<long> crow_off(nc + 1, 0), cvar_off(nc + 1, 0), crows(R), cvars(U);
    std::vector<int> lv(U);
    for (long i = 0; i < R; i++) crow_off[cid[rv[ro[i]]] + 1]++;
    for (long v = 0; v < U; v++) cvar_off[cid[v] + 1]++;
    for (long c = 0; c < nc; c++) { crow_off[c + 1] += crow_off[c]; cvar_off[c + 1] += cvar_off[c]; }
    {
        std::vector<long> fr(crow_off.begin(), crow_off.end() - 1), fv(cvar_off.begin(), cvar_off.end() - 1);
        for (long i = 0; i < R; i++) crows[fr[cid[rv[ro[i]]]]++] = i;
        for (long v = 0; v < U; v++) { lv[v] = (int)(fv[cid[v]] - cvar_off[cid[v]]); cvars[fv[cid[v]]++] = v; }
    }
    // the components, independently (the largest first)
    std::vector<ElimComp> res(nc);
    std::vector<long> corder(nc);
    for (long c = 0; c < nc; c++) corder[c] = c;
    std::sort(corder.begin(), corder.end(), [&](long x, long y) {
        long sx = crow_off[x + 1] - crow_off[x], sy = crow_off[y + 1] - crow_off[y];
        return sx != sy ? sx > sy : x < y; });
#pragma omp parallel for schedule(dynamic, 1)
    for (long ci = 0; ci < nc; ci++) {
        long c = corder[ci];
        ElimComp &E = res[c];
        const long Rc = crow_off[c + 1] - crow_off[c], Uc = cvar_off[c + 1] - cvar_off[c];
        const long *CR = &crows[crow_off[c]], *CV = &cvars[cvar_off[c]];
        E.st.rows = Rc;
        bool route_d = false;
        try {
            // (c) the pair rows' BFS forest; every unknown alpha + beta t of its root; roots in increasing variable order
            std::vector<long> adj_off(Uc + 1, 0);
            for (long k = 0; k < Rc; k++) {
                long i = CR[k];
                if (ro[i + 1] - ro[i] == 2) { adj_off[lv[rv[ro[i]]] + 1]++; adj_off[lv[rv[ro[i] + 1]] + 1]++; }
            }
            for (long v = 0; v < Uc; v++) adj_off[v + 1] += adj_off[v];
            std::vector<std::pair<int, long>> adj(adj_off[Uc]);   // (the other local variable, the local row)
            {
                std::vector<long> fa(adj_off.begin(), adj_off.end() - 1);
                for (long k = 0; k < Rc; k++) {
                    long i = CR[k];
                    if (ro[i + 1] - ro[i] != 2) continue;
                    int x = lv[rv[ro[i]]], y = lv[rv[ro[i] + 1]];
                    adj[fa[x]++] = {y, k}; adj[fa[y]++] = {x, k};
                }
            }
            std::vector<int> root(Uc, -1), pid(Uc, -1);
            std::vector<char> tree(Rc, 0);
            std::vector<Rat> al(Uc), be(Uc);
            long P = 0;
            std::vector<int> q;
            for (long s = 0; s < Uc; s++) {
                if (root[s] >= 0) continue;
                root[s] = (int)s; pid[s] = (int)P++; al[s] = Rat(0); be[s] = Rat(1);
                q.assign(1, (int)s);
                for (size_t h = 0; h < q.size(); h++) {
                    int v = q[h];
                    for (long j = adj_off[v]; j < adj_off[v + 1]; j++) {
                        int w = adj[j].first;
                        if (root[w] >= 0) continue;
                        long k = adj[j].second, i = CR[k];
                        root[w] = (int)s; tree[k] = 1;
                        bool vf = lv[rv[ro[i]]] == v;
                        const Rat &cv = rc[ro[i] + (vf ? 0 : 1)], &cw = rc[ro[i] + (vf ? 1 : 0)];
                        al[w] = (rhs[i] - cv * al[v]) / cw;
                        be[w] = (-(cv * be[v])) / cw;
                        q.push_back(w);
                    }
                }
            }
            E.params = P;
            if (P > pmax) throw std::length_error("parameters");
            // the other rows over the P parameters, each reduced by the earlier basis rows (a basis row holds no earlier
            // basis row's pivot, so the smallest basis index first meets each one once)
            struct BRow { std::vector<std::pair<int, Rat>> k; Rat r; int piv; };
            std::vector<BRow> B;
            std::vector<int> bpos(P, -1);
            std::vector<std::pair<int, Rat>> kv, nk;
            auto coef = [](const std::vector<std::pair<int, Rat>> &x, int p) -> const Rat & {   // (the review: checked)
                auto it = std::lower_bound(x.begin(), x.end(), p, [](const std::pair<int, Rat> &y, int z) { return y.first < z; });
                if (it == x.end() || it->first != p) throw std::logic_error("coef: a pivot missing from its row");
                return it->second; };
            for (long k = 0; k < Rc; k++) {
                if (tree[k]) continue;
                long i = CR[k];
                Rat r = rhs[i];
                kv.clear();
                for (long t = ro[i]; t < ro[i + 1]; t++) {
                    int u = lv[rv[t]];
                    r = r - rc[t] * al[u];
                    kv.push_back({pid[root[u]], rc[t] * be[u]});
                }
                std::sort(kv.begin(), kv.end(), [](const std::pair<int, Rat> &x, const std::pair<int, Rat> &y) { return x.first < y.first; });
                nk.clear();
                for (auto &x : kv) { if (!nk.empty() && nk.back().first == x.first) nk.back().second = nk.back().second + x.second; else nk.push_back(x); }
                kv.clear();
                for (auto &x : nk) if (!x.second.zero()) kv.push_back(x);
                for (;;) {
                    int bmin = -1;
                    for (auto &x : kv) if (bpos[x.first] >= 0 && (bmin < 0 || bpos[x.first] < bmin)) bmin = bpos[x.first];
                    if (bmin < 0) break;
                    const BRow &b = B[bmin];
                    Rat f = coef(kv, b.piv) / coef(b.k, b.piv);
                    nk.clear();
                    size_t a1 = 0, a2 = 0;
                    while (a1 < kv.size() || a2 < b.k.size()) {
                        if (a2 == b.k.size() || (a1 < kv.size() && kv[a1].first < b.k[a2].first)) nk.push_back(kv[a1++]);
                        else if (a1 == kv.size() || b.k[a2].first < kv[a1].first) { nk.push_back({b.k[a2].first, -(f * b.k[a2].second)}); a2++; }
                        else { Rat z = kv[a1].second - f * b.k[a2].second; if (!z.zero()) nk.push_back({kv[a1].first, z}); a1++; a2++; }
                    }
                    kv.swap(nk);
                    r = r - f * b.r;
                }
                if (kv.empty()) {
                    if (!r.zero()) throw std::domain_error("inconsistent");     // today's route counts it
                    continue;
                }
                int pv = kv[0].first;
                bpos[pv] = (int)B.size();
                B.push_back({kv, r, pv});
            }
            const long rank = B.size();
#ifdef PL_MUTANT_ELIM_FAST_ALL
            const bool full = true;                     // (the mutant: route (c) without the rank test)
#else
            const bool full = rank == P;
#endif
            if (full) {
                std::vector<Rat> T(P);
                for (long b = rank - 1; b >= 0; b--) {
                    Rat s = B[b].r;
                    for (auto &x : B[b].k) if (x.first != B[b].piv) s = s - x.second * T[x.first];
                    T[B[b].piv] = s / coef(B[b].k, B[b].piv);
                }
                std::vector<Rat> X(Uc);
                for (long u = 0; u < Uc; u++) X[u] = al[u] + be[u] * T[pid[root[u]]];
                for (long k = 0; k < Rc; k++) {           // every row of the component, exactly
                    long i = CR[k];
                    Rat s;
                    for (long t = ro[i]; t < ro[i + 1]; t++) s = s + rc[t] * X[lv[rv[t]]];
                    if (s != rhs[i]) { E.kind = "defect"; E.refusal = "elimination: the full-rank route's row check failed (a defect)"; break; }
                }
                E.route = 0;
                E.st.pivots = Uc; E.st.published = Uc; E.st.empty = Rc - Uc;
                for (long u = 0; u < Uc; u++) E.val.push_back({vg[CV[u]], X[u]});
                continue;
            }
            // (c') is any parameter determined? The basis brought to reduced row echelon form, last row first (a basis
            // row holds no earlier row's pivot): a parameter is determined iff its row holds it alone
            std::vector<std::map<int, Rat>> M(rank);
            for (long b = 0; b < rank; b++) for (auto &x : B[b].k) M[b][x.first] = x.second;
            for (long b = rank - 1; b >= 0; b--) {
                int p = B[b].piv;
                for (long b2 = 0; b2 < b; b2++) {
                    auto it = M[b2].find(p);
                    if (it == M[b2].end()) continue;
                    Rat f = it->second / M[b].at(p);
                    for (auto &x : M[b]) { Rat z = M[b2][x.first] - f * x.second; if (z.zero()) M[b2].erase(x.first); else M[b2][x.first] = z; }
                }
            }
            long ndet = 0;
            for (long b = 0; b < rank; b++) ndet += M[b].size() == 1;
#ifdef PL_MUTANT_ELIM_NODET_ALL
            ndet = 0;                                   // (the mutant: route (c') without the determined test)
#endif
            if (ndet == 0) {
                E.route = 1;
                E.st.pivots = (Uc - P) + rank; E.st.published = 0; E.st.empty = Rc - E.st.pivots;
                continue;
            }
            route_d = true;
        } catch (const std::exception &) {
            route_d = true;                             // an overflow, an inconsistent row, P > pmax: today's route
        }
        if (!route_d) continue;
        long P0 = E.params;
        // (d) today's algorithm on the component's rows in today's order: the pivots indexed by their variable, a row
        // reduced through a heap of the pivots it holds in creation order (a pivot row holds no earlier pivot's
        // variable), the back-substitution's least fixpoint by a work list
        E = ElimComp();
        E.st.rows = Rc; E.route = 2; E.params = P0;
        try {
            struct PRow { std::vector<std::pair<int, Rat>> c; Rat rhs; int piv; };
            std::vector<PRow> pv;
            std::vector<int> pidx(Uc, -1);
            for (long k = 0; k < Rc; k++) {
                long i = CR[k];
                std::map<int, Rat> r;
                for (long t = ro[i]; t < ro[i + 1]; t++) r[lv[rv[t]]] = rc[t];
                Rat s = rhs[i];
#ifdef PL_MUTANT_ELIM_ORDER
                std::priority_queue<int> h;             // (the mutant: reverse creation order, each pivot once)
                std::set<int> done;
#else
                std::priority_queue<int, std::vector<int>, std::greater<int>> h;
#endif
                for (auto &x : r) if (pidx[x.first] >= 0) h.push(pidx[x.first]);
                int last = -1;
                while (!h.empty()) {
                    int b = h.top(); h.pop();
                    if (b == last) continue;
                    last = b;
#ifdef PL_MUTANT_ELIM_ORDER
                    if (!done.insert(b).second) continue;
#endif
                    auto it = r.find(pv[b].piv);
                    if (it == r.end()) continue;
                    Rat f = it->second / std::lower_bound(pv[b].c.begin(), pv[b].c.end(), pv[b].piv,
                                                          [](const std::pair<int, Rat> &y, int z) { return y.first < z; })->second;
                    for (auto &x : pv[b].c) {
                        auto jt = r.find(x.first);
                        if (jt == r.end()) {
                            Rat z = -(f * x.second);
                            if (!z.zero()) { r.emplace(x.first, z); if (pidx[x.first] >= 0) h.push(pidx[x.first]); }
                        } else {
                            jt->second = jt->second - f * x.second;
                            if (jt->second.zero()) r.erase(jt);
                        }
                    }
                    s = s - f * pv[b].rhs;
                }
                if (r.empty()) { E.st.empty++; if (!s.zero()) E.st.inconsistent++; continue; }
                int p = r.begin()->first;
                for (auto &x : r) if (less_id(vg[CV[x.first]], vg[CV[p]])) p = x.first;
                pidx[p] = (int)pv.size();
                pv.push_back({std::vector<std::pair<int, Rat>>(r.begin(), r.end()), s, p});
            }
            E.st.pivots = pv.size();
            const long np = pv.size();
            std::vector<long> need(np), uoff(Uc + 1, 0);
            for (long b = 0; b < np; b++) { need[b] = (long)pv[b].c.size() - 1; for (auto &x : pv[b].c) if (x.first != pv[b].piv) uoff[x.first + 1]++; }
            for (long u = 0; u < Uc; u++) uoff[u + 1] += uoff[u];
            std::vector<long> users(uoff[Uc]);
            { std::vector<long> fu(uoff.begin(), uoff.end() - 1);
              for (long b = 0; b < np; b++) for (auto &x : pv[b].c) if (x.first != pv[b].piv) users[fu[x.first]++] = b; }
            std::vector<Rat> X(Uc);
            std::vector<long> wl;
            for (long b = 0; b < np; b++) if (need[b] == 0) wl.push_back(b);
            for (size_t h = 0; h < wl.size(); h++) {
                const PRow &P0 = pv[wl[h]];
                Rat s = P0.rhs, cp;
                for (auto &x : P0.c) { if (x.first == P0.piv) cp = x.second; else s = s - x.second * X[x.first]; }
                X[P0.piv] = s / cp;
                E.val.push_back({vg[CV[P0.piv]], X[P0.piv]});
                for (long j = uoff[P0.piv]; j < uoff[P0.piv + 1]; j++) if (--need[users[j]] == 0) wl.push_back(users[j]);
            }
            E.st.published = E.val.size();
        } catch (const ExactOverflow &) {
            E.kind = "overflow"; E.refusal = "elimination: exact rational overflow (fail-closed)";
        } catch (const std::exception &x) {
            E.kind = "error"; E.refusal = std::string("elimination: ") + x.what();
        }
    }
    // (e) the counters summed; a refusal; the values checked dyadic in increasing graph id, as today
    std::vector<std::pair<long, Rat>> all;
    for (long c = 0; c < nc; c++) {
        ElimComp &E = res[c];
        if (!E.refusal.empty() && o.refusal.empty()) { o.refusal = E.refusal; o.kind = E.kind; }
        o.st.pivots += E.st.pivots; o.st.published += E.st.published; o.st.empty += E.st.empty;
        o.st.inconsistent += E.st.inconsistent;
        o.params += E.params;
        o.route[E.route]++; o.route_unk[E.route] += cvar_off[c + 1] - cvar_off[c];
        for (auto &x : E.val) all.push_back(x);
    }
    if (o.refusal.empty()) {
        std::sort(all.begin(), all.end(), [](const std::pair<long, Rat> &x, const std::pair<long, Rat> &y) { return x.first < y.first; });
        for (auto &x : all) {
            int32_t v;
            bool ok;
            try { ok = rat_to_dyadic(x.second, v); }
            catch (const ExactOverflow &) {             // (the review: today's kind for the same value)
                o.kind = "overflow"; o.refusal = "elimination: exact rational overflow (fail-closed)"; o.pub.clear(); break;
            }
            if (!ok) { o.kind = "nondyadic"; o.rgid = x.first; o.refusal = "elimination: a non-dyadic value " + rat_str(x.second); o.pub.clear(); break; }
            o.pub.push_back({x.first, v});
        }
    }
    o.wall = pl_now() - t0;
    return o;
}

// plrun's call: the elimination by components on the run's graphs, its values applied (valued at `barrier`)
inline ElimOut eliminate(const Active &A, HGraphs &G, int barrier)
{
    ElimOut o = eliminate_comp(A, [&](long g) { return G.known[g] != 0; }, [&](long g) { return G.val[g]; },
                               [&](long x, long y) { return G.h1[x] != G.h1[y] ? G.h1[x] < G.h1[y] : (G.h2[x] != G.h2[y] ? G.h2[x] < G.h2[y] : x < y); });
    if (!o.refusal.empty()) return o;
    for (auto &pv : o.pub) { G.known[pv.first] = 1; G.val[pv.first] = pv.second; G.valued[pv.first] = barrier; }
    return o;
}
