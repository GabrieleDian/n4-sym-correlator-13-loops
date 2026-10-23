// gpu_rewrite (native/): the bulk data path as reusable stages (PLAN.md §3.1, §3.3). One source, two builds: nvcc ->
// Thrust on CUDA (the GPU build); g++ -x c++ -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_OMP -> Thrust on OpenMP (the
// CPU build). The graph kernels are pl/core.h's host/device functions; the data path is Thrust primitives over flat
// arrays. Ported from gpu_feasibility/probes/g3/round0.cu (505597c) with GR0_PREREG.md's fixes:
//   F1  a guarded equation -> the exact host hand-off (fixpoint(): the host finishes the system in Rat);
//   F3  M = lcm, the term coefficients and the scaled RHS formed in __int128 and checked (overflow -> F1);
//   F4  a candidate whose builder failed is invalid: excluded from slots, members and equations, and counted;
//   F5  a fibre whose host is not usable (kappa(H0) < 3, an error) is RESIDUE: no equation, counted;
//   F7  every equal-hash meeting with both codes in memory compares the codes (the table, the dedup, the members).
#pragma once
#include "pl/core.h"
#include "pl/exact.h"
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/for_each.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/gather.h>
#include <thrust/reduce.h>
#include <thrust/count.h>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include <sys/stat.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BACKEND "gpu"
inline void pl_sync() { cudaDeviceSynchronize(); }
#else
#define BACKEND "cpu"
inline void pl_sync() {}
#endif

using thrust::device_vector;
using thrust::counting_iterator;
#define RAW(x) thrust::raw_pointer_cast((x).data())
typedef unsigned long long ull;

// PL_TRACE=1: synchronise and name each stage on stderr (localises a device fault; off by default)
inline void pl_trace(const char *what)
{
    static int on = getenv("PL_TRACE") != nullptr;
    if (!on) return;
    pl_sync();
    fprintf(stderr, "trace %s\n", what);
}

// PL_STACK=<bytes>: the device's per-thread stack limit (development; the default is the runtime's)
inline void pl_device_init()
{
#ifdef __CUDACC__
    if (const char *s = getenv("PL_STACK")) {
        size_t v = strtoull(s, nullptr, 10), got = 0;
        cudaDeviceSetLimit(cudaLimitStackSize, v);
        cudaDeviceGetLimit(&got, cudaLimitStackSize);
        fprintf(stderr, "device stack limit %zu bytes\n", got);
    }
#endif
}

inline double pl_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------- counters
// Every internal error / bound / anomaly has a slot; the harness (C0) requires all of them 0.
enum {
    E_PREV_REC = 0,      // a loop-(L-1) record refused by fg_from_rec (asymmetric rotation, a bound)
    E_PREV_AUT,          // Aut storage overflow while canonicalising a host graph
    E_CUSP_RAW,          // cusp_orbits beyond MAXRAW
    E_SWEEP,             // the face sweep round the apex did not close
    E_FC_CHORD,          // face-contained cusp whose wings are not solid-adjacent
    E_SETUP,             // split_setup error
    E_BUILD_DP,          // split_build: a double pole
    E_EULER,             // a candidate rotation fails Euler
    E_CAND_AUT,          // Aut storage overflow on a candidate
    E_CAND_K3,           // a candidate that is not 3-connected
    E_VAL_REC,           // validation: a loop-L record refused
    E_BUILD_ROT,         // split_build: a rotation inconsistency or a dart/dashed bound
    E_BUILD_BOUND,       // split_build: n + 1 > MAXN
    E_TABLE_DUP,         // the lookup table holds one code twice
    E_HOST_REC,          // a fibre host record refused
    E_SURVEY_FILL,       // a fill pass disagrees with its count pass (survey, cusp orbits, rung parents, square
                         // instances, the split), or a pair without a valid driver
    NERR = 32
};

inline void aadd64(ull *p, ull v)
{
#ifdef __CUDA_ARCH__
    atomicAdd(p, v);
#else
    __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}
HD inline void aadd32(int *p, int v)
{
#ifdef __CUDA_ARCH__
    atomicAdd(p, v);
#else
    __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}
HD inline void bump(ull *c, int slot)
{
#ifdef __CUDA_ARCH__
    atomicAdd(c + slot, 1ull);
#else
    __atomic_fetch_add(c + slot, 1ull, __ATOMIC_RELAXED);
#endif
}
HD inline void amin32(int32_t *p, int32_t v)
{
#ifdef __CUDA_ARCH__
    atomicMin(p, v);
#else
    int32_t cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v < cur && !__atomic_compare_exchange_n(p, &cur, v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#endif
}
HD inline void amax32(int32_t *p, int32_t v)
{
#ifdef __CUDA_ARCH__
    atomicMax(p, v);
#else
    int32_t cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v > cur && !__atomic_compare_exchange_n(p, &cur, v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#endif
}

// lexicographic sort of an index permutation by several uint64 key arrays, most significant first
inline void lexsort(device_vector<long> &perm, const std::vector<const device_vector<uint64_t> *> &keys)
{
    long n = perm.size();
    thrust::sequence(perm.begin(), perm.end());
    device_vector<uint64_t> k(n);
    for (int t = (int)keys.size() - 1; t >= 0; t--) {
        thrust::gather(perm.begin(), perm.end(), keys[t]->begin(), k.begin());
        thrust::stable_sort_by_key(k.begin(), k.end(), perm.begin());
    }
}

// ---------------------------------------------------------------- S1: canonicalise a record array
struct Canonical {
    long n = 0;
    device_vector<uint8_t> code;
    device_vector<uint64_t> h1, h2;
    device_vector<Canon> can;          // kept for host graphs (cusp orbits need the automorphisms)
};

inline void canon_records(const device_vector<uint8_t> &rec, long n, int hmode, bool keep_can, Canonical &out,
                          device_vector<ull> &cnt, int err_rec, int err_aut)
{
    out.n = n;
    out.code.resize((size_t)n * CODE);
    out.h1.resize(n); out.h2.resize(n);
    if (keep_can) out.can.resize(n);
    const uint8_t *r = RAW(rec); uint8_t *cd = RAW(out.code); uint64_t *a = RAW(out.h1), *b = RAW(out.h2);
    Canon *cn = keep_can ? RAW(out.can) : nullptr; ull *c = RAW(cnt);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(n), [=] HD (long i) {
        FG g;
        Canon local;
        Canon &k = cn ? cn[i] : local;
        if (fg_from_rec(r + i * REC, g)) { bump(c, err_rec); for (int t = 0; t < CODE; t++) cd[i * CODE + t] = 0; a[i] = b[i] = 0; k.nroot = 0; k.naut = 0; return; }
        canon(g, k);
        if (k.overflow) bump(c, err_aut);
        for (int t = 0; t < CODE; t++) cd[i * CODE + t] = k.code[t];
        key128(k.code, hmode, a[i], b[i]);
    });
}

// ---------------------------------------------------------------- the lookup table (sorted by hash), F7-checked
struct Table {
    long n = 0;
    device_vector<uint64_t> h1, h2;
    device_vector<uint8_t> code;
    device_vector<int32_t> val;
    Lookup view() const { return Lookup{RAW(h1), RAW(h2), RAW(code), RAW(val), n}; }
};

inline void build_table(const Canonical &c, const device_vector<int32_t> &val, Table &T, device_vector<ull> &cnt,
                        device_vector<int> &collide)
{
    long n = c.n;
    T.n = n;
    device_vector<long> perm(n);
    lexsort(perm, {&c.h1, &c.h2});
    T.h1.resize(n); T.h2.resize(n); T.val.resize(n); T.code.resize((size_t)n * CODE);
    thrust::gather(perm.begin(), perm.end(), c.h1.begin(), T.h1.begin());
    thrust::gather(perm.begin(), perm.end(), c.h2.begin(), T.h2.begin());
    thrust::gather(perm.begin(), perm.end(), val.begin(), T.val.begin());
    const uint8_t *src = RAW(c.code); uint8_t *dst = RAW(T.code); const long *pm = RAW(perm);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(n), [=] HD (long i) {
        for (int k = 0; k < CODE; k++) dst[i * CODE + k] = src[pm[i] * CODE + k]; });
    // F7: adjacent equal hashes -> compare codes: equal = a duplicate (error), different = a collision
    const uint64_t *a = RAW(T.h1), *b = RAW(T.h2); const uint8_t *cd = RAW(T.code); ull *cn = RAW(cnt); int *col = RAW(collide);
    thrust::for_each(counting_iterator<long>(1), counting_iterator<long>(n), [=] HD (long i) {
        if (a[i] != a[i - 1] || b[i] != b[i - 1]) return;
        int same = 1;
        for (int k = 0; k < CODE && same; k++) same = cd[i * CODE + k] == cd[(i - 1) * CODE + k];
        if (same) bump(cn, E_TABLE_DUP); else aadd32(col, 1);
    });
}

// ---------------------------------------------------------------- fibres
// A fibre: its host graph (an index into a host record array), apex u, wings w1 < w2, sym = |Aut(image, cusp)|,
// mode 0 = the host is the (planar) image itself: an embedding split, or the chord split of H0 at a face-contained
// cusp; mode 1 = the host is already H0 (a sideways image minus its chord): the H0 split. kind (filled by open):
// 0 embed, 1 fcchord, 2 kappa(H0) < 3 (RESIDUE, F5), 3 h0 (mode 1), 9 error (RESIDUE).
struct Fibres {
    long n = 0;
    device_vector<int> host;
    device_vector<uint8_t> u, w1, w2, mode, kind;
    device_vector<uint16_t> sym;
};

// the cusp orbits of every host graph = the round-0 fibres (mode 0)
inline void cusp_fibres(const device_vector<uint8_t> &rec, const Canonical &c, Fibres &F, device_vector<ull> &cnt)
{
    long NP = c.n;
    device_vector<int> ccnt(NP);
    const uint8_t *r = RAW(rec); const Canon *cn = RAW(c.can); int *cc = RAW(ccnt); ull *ec = RAW(cnt);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NP), [=] HD (long i) {
        FG g;
        if (fg_from_rec(r + i * REC, g)) { cc[i] = 0; return; }        // already counted by canon_records
        int k = cusp_orbits(g, cn[i], 0, 0, 0, 0, 0, 0);
        if (k < 0) { bump(ec, E_CUSP_RAW); k = 0; }
        cc[i] = k;
    });
    device_vector<long> off(NP + 1, 0);
    thrust::inclusive_scan(ccnt.begin(), ccnt.end(), off.begin() + 1);
    long NF = off[NP];
    F.n = NF;
    F.host.resize(NF); F.u.resize(NF); F.w1.resize(NF); F.w2.resize(NF); F.sym.resize(NF);
    F.mode.assign(NF, 0); F.kind.assign(NF, 0);
    const long *o = RAW(off); int *ho = RAW(F.host); uint8_t *fu = RAW(F.u), *a = RAW(F.w1), *b = RAW(F.w2);
    uint16_t *sy = RAW(F.sym);
    thrust::fill(F.host.begin(), F.host.end(), -1);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NP), [=] HD (long i) {
        if (cc[i] == 0) return;
        FG g; fg_from_rec(r + i * REC, g);
        long s = o[i], cap = o[i + 1] - s;
        int k = cusp_orbits(g, cn[i], 1, fu + s, a + s, b + s, sy + s, (int)cap);
#ifdef PL_MUTANT_FILL_CUSP
        k = k > 0 ? k - 1 : k;
#endif
        if (k != cap) bump(ec, E_SURVEY_FILL);           // the fill must reproduce the count (GR-5, GR-3 review 1)
        for (int t = 0; t < k && t < cap; t++) ho[s + t] = (int)i;
    });
}

// ---------------------------------------------------------------- open: the split candidates of every fibre
struct Cands {
    long n = 0;
    device_vector<uint8_t> rec, dt, valid;
    device_vector<int> fib;
};

// per fibre: the host to split (the image, or H0), chord flag; returns 0 ok / -1 residue (kind set)
HD inline int fibre_host(const uint8_t *hrec, int mode, int v, int a, int b, FG &g, FG &h, const FG *&host, int &chord,
                         uint8_t &kind, ull *ec)
{
    if (mode == 2) { kind = 8; return -1; }         // external: the members come from the CPU residue pass (GR-3)
    if (fg_from_rec(hrec, g)) { bump(ec, E_HOST_REC); kind = 9; return -1; }
    if (mode == 1) { host = &g; chord = 0; kind = 3; return 0; }
    int fc = face_contained(g, v, a, b);
    if (fc < 0) { bump(ec, E_SWEEP); kind = 9; return -1; }
    host = &g; chord = 1; kind = 0;
    if (fc) {
        if (!is_solid(g, a, b)) { bump(ec, E_FC_CHORD); kind = 9; return -1; }
        remove_edge(g, a, b, h);
        if (!kappa3_any(h)) { kind = 2; return -1; }       // the class walk's sector: RESIDUE (F5), not an equation
        host = &h; chord = 0; kind = 1;
    }
    return 0;
}

inline void open_fibres(const device_vector<uint8_t> &hrec, Fibres &F, int L, Cands &C, device_vector<ull> &cnt)
{
    long NF = F.n;
    device_vector<int> fcnt(NF);
    const uint8_t *r = RAW(hrec); const int *ho = RAW(F.host); const uint8_t *fu = RAW(F.u), *a = RAW(F.w1), *b = RAW(F.w2);
    const uint8_t *md = RAW(F.mode); uint8_t *kd = RAW(F.kind); int *fc = RAW(fcnt); ull *ec = RAW(cnt);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NF), [=] HD (long f) {
        FG g, h; const FG *host; int chord; uint8_t kind;
        if (fibre_host(r + (long)ho[f] * REC, md[f], fu[f], a[f], b[f], g, h, host, chord, kind, ec)) {
            kd[f] = kind; fc[f] = 0; return; }
        kd[f] = kind;
        int c = 0, bad = 0;
        for (int flip = 0; flip < 2; flip++) {
            Split s;
            int rr = split_setup(*host, fu[f], a[f], b[f], flip, chord, s);
            if (rr < 0) { bump(ec, E_SETUP); bad = 1; continue; }
            c += split_count(s);
        }
        if (bad) { kd[f] = 9; c = 0; }                 // fail closed: RESIDUE, never a partial equation
        fc[f] = c;
    });
    device_vector<long> foff(NF + 1, 0);
    thrust::inclusive_scan(fcnt.begin(), fcnt.end(), foff.begin() + 1);
    long NC = foff[NF];
    C.n = NC;
    C.rec.resize((size_t)NC * REC); C.dt.resize((size_t)NC * 4); C.valid.resize(NC); C.fib.resize(NC);
    const long *fo = RAW(foff); uint8_t *crec = RAW(C.rec), *cdt = RAW(C.dt), *cv = RAW(C.valid); int *cf = RAW(C.fib);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NF), [=] HD (long f) {
        if (kd[f] == 2 || kd[f] == 8 || kd[f] == 9) return;
        FG g, h; const FG *host; int chord; uint8_t kind;
        fibre_host(r + (long)ho[f] * REC, md[f], fu[f], a[f], b[f], g, h, host, chord, kind, ec);
        long o = fo[f];
        for (int flip = 0; flip < 2; flip++) {
            Split s;
            if (split_setup(*host, fu[f], a[f], b[f], flip, chord, s) <= 0) continue;
            uint8_t c[2 * MAXN];
            if (!split_first(s, c)) continue;
            do {
                FG Fc;
                int e = split_build(*host, s, c, Fc, cdt + 4 * o);
                int ok = 1;
                if (e) { bump(ec, e == 1 ? E_BUILD_DP : (e == 3 ? E_BUILD_BOUND : E_BUILD_ROT)); ok = 0; }
                else if (!euler_ok(Fc)) { bump(ec, E_EULER); ok = 0; }
                if (ok) rec_from_fg(Fc, crec + o * REC, L);
                else for (int k = 0; k < REC; k++) crec[o * REC + k] = 0;
                cv[o] = (uint8_t)ok;                      // F4: an invalid candidate never reaches the dedup
                if (!ok) kd[f] = 9;                       // ... and its fibre is RESIDUE, never a partial equation
                cf[o] = (int)f;
                o++;
            } while (split_next(s, c));
        }
    });
}

// ---------------------------------------------------------------- canon of the candidates, the DT key, |Aut(F, DT)|
struct CandKeys {
    device_vector<uint8_t> code;
    device_vector<uint64_t> h1, h2, dtk;
    device_vector<int> dtaut, naut;   // |Aut(F, DT)|, |Aut(F)|
};

inline void canon_cands(const Cands &C, int hmode, CandKeys &K, device_vector<ull> &cnt)
{
    long NC = C.n;
    K.code.resize((size_t)NC * CODE); K.h1.resize(NC); K.h2.resize(NC); K.dtk.resize(NC); K.dtaut.resize(NC); K.naut.resize(NC);
    const uint8_t *crec = RAW(C.rec), *cdt = RAW(C.dt), *cv = RAW(C.valid);
    uint8_t *code = RAW(K.code); uint64_t *h1 = RAW(K.h1), *h2 = RAW(K.h2), *dtk = RAW(K.dtk); int *dtaut = RAW(K.dtaut), *na = RAW(K.naut);
    ull *ec = RAW(cnt);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NC), [=] HD (long i) {
        if (!cv[i]) { for (int k = 0; k < CODE; k++) code[i * CODE + k] = 0; h1[i] = h2[i] = dtk[i] = 0; dtaut[i] = 1; na[i] = 0; return; }
        if (crec[i * REC] == 0 && crec[i * REC + 1] == 0xFE) {
            // a NON-MAP member (GR-3's CPU residue pass: no planar 3-connected embedding): its identity is production's
            // plain digest under a marker no map code carries (a map code starts with n <= MAXN)
            for (int k = 0; k < CODE; k++) code[i * CODE + k] = 0;
            code[i * CODE] = 0xFE;
            for (int k = 0; k < 16; k++) code[i * CODE + 1 + k] = crec[i * REC + 2 + k];
            key128(code + i * CODE, hmode, h1[i], h2[i]);
            dtk[i] = 0; dtaut[i] = 1; na[i] = 1;
            return;
        }
        FG F; fg_from_rec(crec + i * REC, F);
        Canon c;
        canon(F, c);
        na[i] = c.naut;
        if (c.overflow) bump(ec, E_CAND_AUT);
        if (!kappa3_any(F)) bump(ec, E_CAND_K3);
        for (int k = 0; k < CODE; k++) code[i * CODE + k] = c.code[k];
        key128(c.code, hmode, h1[i], h2[i]);
        uint8_t o10[10];
        dtaut[i] = dt_key(F, c, cdt + 4 * i, o10);
        uint64_t k = 0;
        for (int t = 0; t < 10; t++) k = (k << 5) | (o10[t] & 31);
        dtk[i] = k;
    });
}

// ---------------------------------------------------------------- per-fibre dedup and distinct members
struct Slots {
    long ns = 0, nm = 0;
    device_vector<long> slot_c;   // the candidate representing each slot, in (fibre, member hash, DT) order
    device_vector<int> slot_m;    // member id of each slot
    device_vector<long> mrep;     // a candidate representing each member (members in hash order)
};

inline void dedup(const Cands &C, const CandKeys &K, Slots &S, device_vector<int> &collide)
{
    long NC = C.n;
    device_vector<uint64_t> cfib64(NC);
    {
        const int *cf = RAW(C.fib); const uint8_t *cv = RAW(C.valid); uint64_t *o = RAW(cfib64);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NC), [=] HD (long i) {
            o[i] = cv[i] ? (uint64_t)cf[i] : ~0ull; });         // F4: invalid candidates sort last and are dropped
    }
    device_vector<long> sperm(NC);
    lexsort(sperm, {&cfib64, &K.h1, &K.h2, &K.dtk});
    device_vector<uint8_t> sfirst(NC);
    {
        const long *p = RAW(sperm); const uint64_t *a = RAW(cfib64), *b = RAW(K.h1), *c = RAW(K.h2), *d = RAW(K.dtk);
        const uint8_t *cd = RAW(K.code); uint8_t *sf = RAW(sfirst); int *col = RAW(collide);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NC), [=] HD (long i) {
            long x = p[i];
            if (a[x] == ~0ull) { sf[i] = 0; return; }
            if (i == 0) { sf[i] = 1; return; }
            long y = p[i - 1];
            int same = a[x] == a[y] && b[x] == b[y] && c[x] == c[y] && d[x] == d[y];
            if (same) for (int k = 0; k < CODE; k++) if (cd[x * CODE + k] != cd[y * CODE + k]) { aadd32(col, 1); same = 0; break; }
            sf[i] = !same;
        });
    }
    long NS = thrust::count(sfirst.begin(), sfirst.end(), (uint8_t)1);
    S.ns = NS;
    S.slot_c.resize(NS);
    thrust::copy_if(sperm.begin(), sperm.end(), sfirst.begin(), S.slot_c.begin(), [] HD (uint8_t f) { return f == 1; });
    // distinct members
    device_vector<uint64_t> sh1(NS), sh2(NS);
    thrust::gather(S.slot_c.begin(), S.slot_c.end(), K.h1.begin(), sh1.begin());
    thrust::gather(S.slot_c.begin(), S.slot_c.end(), K.h2.begin(), sh2.begin());
    device_vector<long> mperm(NS);
    lexsort(mperm, {&sh1, &sh2});
    device_vector<int> mnew(NS);
    {
        const long *p = RAW(mperm), *sc = RAW(S.slot_c); const uint64_t *a = RAW(sh1), *b = RAW(sh2);
        const uint8_t *cd = RAW(K.code); int *mn = RAW(mnew); int *col = RAW(collide);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NS), [=] HD (long i) {
            if (i == 0) { mn[i] = 1; return; }
            long x = p[i], y = p[i - 1];
            int same = a[x] == a[y] && b[x] == b[y];
            if (same) for (int k = 0; k < CODE; k++) if (cd[sc[x] * CODE + k] != cd[sc[y] * CODE + k]) { aadd32(col, 1); same = 0; break; }
            mn[i] = !same;
        });
    }
    device_vector<int> mid_sorted(NS);
    thrust::inclusive_scan(mnew.begin(), mnew.end(), mid_sorted.begin());
    long NM = NS ? (long)mid_sorted[NS - 1] : 0;
    S.nm = NM;
    S.slot_m.resize(NS); S.mrep.resize(NM);
    const long *p = RAW(mperm), *sc = RAW(S.slot_c); const int *ms = RAW(mid_sorted), *mn = RAW(mnew);
    int *sm = RAW(S.slot_m); long *rep = RAW(S.mrep);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NS), [=] HD (long i) {
        sm[p[i]] = ms[i] - 1;
        if (mn[i]) rep[ms[i] - 1] = sc[p[i]];
    });
}

// ---------------------------------------------------------------- the ORACLE of every distinct member
struct Members {
    long n = 0;
    device_vector<uint8_t> stat, known, detr;
    device_vector<int32_t> val;
    device_vector<int> flags, nimg;
};

inline void oracle_members(const Cands &C, const Slots &S, const Table &T, int hmode, Members &M)
{
    long NM = S.nm;
    M.n = NM;
    M.stat.resize(NM); M.val.resize(NM); M.flags.resize(NM); M.nimg.resize(NM);
    const uint8_t *crec = RAW(C.rec); const long *rep = RAW(S.mrep); Lookup LT = T.view();
    uint8_t *st = RAW(M.stat); int32_t *va = RAW(M.val); int *fl = RAW(M.flags), *ni = RAW(M.nimg);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NM), [=] HD (long m) {
        FG F; fg_from_rec(crec + rep[m] * REC, F);
        int f, n; int32_t v;
        st[m] = oracle(F, LT, hmode, &v, &f, &n);
        va[m] = v; fl[m] = f; ni[m] = n;
    });
}

// ---------------------------------------------------------------- the equations and the fixpoint
// One equation per non-residue fibre: sum_t x_{mem[t]} / den[t] = rhsV / (2^16 rden), i.e. production's
// sum_F c(F) / |Aut(F, DT)| = c(image) / |Aut(image, cusp)| (rhsV = 0 off the dataset).
struct EqSys {
    long ne = 0;
    device_vector<long> off;          // ne + 1
    device_vector<int> mem, den;      // per term
    device_vector<int64_t> rhsV;      // V = 2^16 c of the right-hand side
    device_vector<int> rden;          // |Aut(image, cusp)|
    device_vector<uint8_t> skip;      // residue fibres: no equation (F5)
};

// slots (sorted by fibre) -> equations, with every fibre present (empty + skip for residue fibres)
inline void build_equations(const Fibres &F, const Cands &C, const CandKeys &K, const Slots &S,
                            const device_vector<int32_t> &host_val, EqSys &E)
{
    long NF = F.n, NS = S.ns;
    E.ne = NF;
    E.off.assign(NF + 1, 0);
    E.mem = S.slot_m;
    E.den.resize(NS);
    thrust::gather(S.slot_c.begin(), S.slot_c.end(), K.dtaut.begin(), E.den.begin());
    device_vector<int> sfib(NS), scount(NF, 0);
    thrust::gather(S.slot_c.begin(), S.slot_c.end(), C.fib.begin(), sfib.begin());
    { const int *sf = RAW(sfib); int *scn = RAW(scount);
      thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NS), [=] HD (long i) { aadd32(scn + sf[i], 1); }); }
    thrust::inclusive_scan(scount.begin(), scount.end(), E.off.begin() + 1);
    E.rhsV.resize(NF); E.rden.resize(NF); E.skip.resize(NF);
    const int *ho = RAW(F.host); const int32_t *hv = RAW(host_val); const uint16_t *sy = RAW(F.sym); const uint8_t *kd = RAW(F.kind);
    int64_t *rv = RAW(E.rhsV); int *rd = RAW(E.rden); uint8_t *sk = RAW(E.skip);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NF), [=] HD (long f) {
        rv[f] = hv[ho[f]]; rd[f] = sy[f]; sk[f] = kd[f] == 2 || kd[f] == 9; });
}

HD inline i128 gcd128(i128 a, i128 b) { if (a < 0) a = -a; if (b < 0) b = -b; while (b) { i128 t = a % b; a = b; b = t; } return a; }

// one equation's substitution step (dyadic integers): exactly one DISTINCT unvalued member (equal members are
// adjacent, their coefficients add) -> its value. 1 = proposal, 0 = none, -1 / -2 = the guard (an inexact division /
// a value out of range): that equation goes to the exact host hand-off (F1).
HD inline int subst(long b, long e, const int *tmem, const int64_t *tcoef, int64_t rhs, const uint8_t *known,
                    const int32_t *mval, int *pm, int32_t *pv)
{
    i128 r = rhs, c = 0;
    int unk = -1, nunk = 0;
    for (long t = b; t < e; t++) {
        int m = tmem[t];
        if (known[m]) r -= (i128)tcoef[t] * mval[m];
        else if (m == unk) c += tcoef[t];
        else { nunk++; unk = m; c = tcoef[t]; }
    }
    if (nunk != 1) return 0;
    if (r % c != 0) return -1;
    i128 v = r / c;
    if (v > 2147483647 || v < -2147483647) return -2;
    *pm = unk; *pv = (int32_t)v;
    return 1;
}

struct FixStats {
    int passes = 0;
    long determined = 0, guard_equations = 0, overflow_equations = 0, unbalanced = 0, residue_equations = 0;
    long host_handoff_members = 0, exact_side_members = 0, host_unbalanced = 0;
    int proposal_conflict = 0, pass_limit = 0;              // pass_limit: stopped at max_passes with work left
    std::vector<std::pair<long, std::string>> exact_side;   // member, exact value (non-dyadic at 2^16)
};

// The exact host hand-off (F1): the whole system in Rat, from the device's known values, to its fixpoint; members it
// values are written back if dyadic at 2^16 (detr = 255), else go to the exact side table. Then every fully valued
// equation is checked in Rat.
inline void host_handoff(const EqSys &E, long NM, device_vector<uint8_t> &known, device_vector<int32_t> &mval,
                         device_vector<uint8_t> &detr, FixStats &st)
{
    thrust::host_vector<long> off = E.off; thrust::host_vector<int> mem = E.mem, den = E.den, rden = E.rden;
    thrust::host_vector<int64_t> rhsV = E.rhsV; thrust::host_vector<uint8_t> skip = E.skip;
    thrust::host_vector<uint8_t> kn = known, dr = detr; thrust::host_vector<int32_t> mv = mval;
    std::vector<Rat> val(NM); std::vector<uint8_t> has(NM, 0);
    for (long m = 0; m < NM; m++) if (kn[m]) { val[m] = Rat(mv[m], 65536); has[m] = 1; }
    std::vector<std::vector<long>> eqs_of(NM);
    for (long e = 0; e < E.ne; e++) if (!skip[e]) for (long t = off[e]; t < off[e + 1]; t++) eqs_of[mem[t]].push_back(e);
    std::vector<long> work;
    for (long e = 0; e < E.ne; e++) if (!skip[e]) work.push_back(e);
    std::vector<uint8_t> fresh(NM, 0);
    while (!work.empty()) {
        std::vector<long> nxt;
        for (long e : work) {
            std::map<int, Rat> coef;
            Rat r(rhsV[e], (i128)65536 * rden[e]);
            for (long t = off[e]; t < off[e + 1]; t++) {
                int m = mem[t];
                if (has[m]) r = r - val[m] * Rat(1, den[t]);
                else coef[m] = coef[m] + Rat(1, den[t]);
            }
            if (coef.size() != 1) continue;
            int m = coef.begin()->first;
            val[m] = r / coef.begin()->second; has[m] = 1; fresh[m] = 1;
            for (long x : eqs_of[m]) nxt.push_back(x);
        }
        work.swap(nxt);
    }
    for (long e = 0; e < E.ne; e++) {
        if (skip[e]) continue;
        Rat s(0); bool all = true;
        for (long t = off[e]; t < off[e + 1] && all; t++) { if (!has[mem[t]]) all = false; else s = s + val[mem[t]] * Rat(1, den[t]); }
        if (all && s != Rat(rhsV[e], (i128)65536 * rden[e])) st.host_unbalanced++;
    }
    for (long m = 0; m < NM; m++) {
        if (!fresh[m]) continue;
        st.host_handoff_members++;
        int32_t v;
        if (rat_to_dyadic(val[m], v)) { mv[m] = v; kn[m] = 1; dr[m] = 255; }
        else { st.exact_side_members++; st.exact_side.push_back({m, rat_str(val[m])}); }
    }
    known = kn; mval = mv; detr = dr;
}

// The substitution fixpoint (dyadic integers on the device, F3-guarded), then the host hand-off if any guard fired.
inline FixStats fixpoint(const EqSys &E, long NM, device_vector<uint8_t> &known, device_vector<int32_t> &mval,
                         device_vector<uint8_t> &detr, int max_passes = 250)
{
    FixStats st;
    long NE = E.ne, NT = E.mem.size();
    device_vector<int64_t> eM(NE), erhs(NE), tcoef(NT);
    device_vector<int> over(NE, 0);
    {
        const long *eo = RAW(E.off); const int *da = RAW(E.den), *rd = RAW(E.rden); const int64_t *rv = RAW(E.rhsV);
        const uint8_t *sk = RAW(E.skip); int64_t *M = RAW(eM), *rh = RAW(erhs); int *ov = RAW(over);
        const i128 LIM = (i128)1 << 62;
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NE), [=] HD (long f) {
            M[f] = 1; rh[f] = 0;
            if (sk[f]) return;
            i128 m = rd[f];
            for (long t = eo[f]; t < eo[f + 1]; t++) { i128 a = da[t]; m = m / gcd128(m, a) * a; if (m > LIM) { ov[f] = 1; return; } }
            i128 r = (m / rd[f]) * (i128)rv[f];
            if (r > LIM || r < -LIM) { ov[f] = 1; return; }
            M[f] = (int64_t)m; rh[f] = (int64_t)r;
        });
        // term coefficients M / den (term t belongs to the equation whose off range holds t)
        device_vector<long> tfib(NT, 0);
        long *tf = RAW(tfib);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NE), [=] HD (long f) {
            for (long t = eo[f]; t < eo[f + 1]; t++) tf[t] = f; });
        int64_t *tc = RAW(tcoef);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NT), [=] HD (long t) { tc[t] = M[tf[t]] / da[t]; });
    }
    device_vector<int> guard(NE, 0), conflict(1, 0);
    device_vector<int32_t> pmin(NM), pmax(NM);
    for (;;) {
        st.passes++;
        thrust::fill(pmin.begin(), pmin.end(), 2147483647);
        thrust::fill(pmax.begin(), pmax.end(), -2147483647 - 1);
        {
            const long *eo = RAW(E.off); const int *tm = RAW(E.mem); const int64_t *tc = RAW(tcoef), *rh = RAW(erhs);
            const uint8_t *kn = RAW(known), *sk = RAW(E.skip); const int32_t *mv = RAW(mval); const int *ov = RAW(over);
            int32_t *a = RAW(pmin), *b = RAW(pmax); int *gd = RAW(guard);
            thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NE), [=] HD (long e) {
                if (sk[e] || ov[e]) return;
                int m; int32_t v;
                int r = subst(eo[e], eo[e + 1], tm, tc, rh[e], kn, mv, &m, &v);
                if (r < 0) { gd[e] = -r; return; }
                if (r == 1) { amin32(a + m, v); amax32(b + m, v); }
            });
        }
        device_vector<int> newc(1, 0);
        const int32_t *a = RAW(pmin), *b = RAW(pmax); uint8_t *kn = RAW(known); int32_t *mv = RAW(mval);
        uint8_t *dr = RAW(detr); int *nc = RAW(newc); int *cf = RAW(conflict); int pass = st.passes;
        // write-once: all proposals for a member in a pass must agree (min == max); then it is valued
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NM), [=] HD (long m) {
            if (kn[m] || a[m] > b[m]) return;
            if (a[m] != b[m]) cf[0] = 1;
            mv[m] = a[m]; kn[m] = 1; dr[m] = pass; aadd32(nc, 1);
        });
        int added = newc[0];
        st.determined += added;
        if (!added) break;
        if (st.passes > max_passes) { st.pass_limit = 1; break; }
    }
    device_vector<int> bad(NE, 0);
    {
        const long *eo = RAW(E.off); const int *tm = RAW(E.mem); const int64_t *tc = RAW(tcoef), *rh = RAW(erhs);
        const uint8_t *kn = RAW(known), *sk = RAW(E.skip); const int32_t *mv = RAW(mval); const int *ov = RAW(over); int *bd = RAW(bad);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NE), [=] HD (long e) {
            if (sk[e] || ov[e]) return;
            i128 r = rh[e];
            for (long t = eo[e]; t < eo[e + 1]; t++) { int m = tm[t]; if (!kn[m]) return; r -= (i128)tc[t] * mv[m]; }
            if (r != 0) bd[e] = 1;
        });
    }
    st.guard_equations = thrust::count_if(guard.begin(), guard.end(), [] HD (int g) { return g != 0; });
    st.overflow_equations = thrust::reduce(over.begin(), over.end());
    st.unbalanced = thrust::reduce(bad.begin(), bad.end());
    st.residue_equations = thrust::count(E.skip.begin(), E.skip.end(), (uint8_t)1);
    st.proposal_conflict = conflict[0];
    if (st.guard_equations || st.overflow_equations) host_handoff(E, NM, known, mval, detr, st);
    return st;
}

// ---------------------------------------------------------------- I/O helpers
inline std::vector<uint8_t> slurp(const std::string &p)
{
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) { perror(p.c_str()); exit(1); }
    struct stat st; fstat(fileno(f), &st);
    std::vector<uint8_t> b(st.st_size);
    if (st.st_size && fread(b.data(), 1, st.st_size, f) != (size_t)st.st_size) { perror("read"); exit(1); }
    fclose(f);
    return b;
}

inline void mkdir_p(const std::string &d)
{
    for (size_t i = 1; i <= d.size(); i++)
        if (i == d.size() || d[i] == '/') mkdir(d.substr(0, i).c_str(), 0755);
    struct stat st;
    if (stat(d.c_str(), &st) || !S_ISDIR(st.st_mode)) { fprintf(stderr, "cannot create %s\n", d.c_str()); exit(1); }
}

inline FILE *open_or_die(const std::string &p, const char *mode)
{
    FILE *f = fopen(p.c_str(), mode);
    if (!f) { perror(p.c_str()); exit(1); }
    return f;
}

inline void write_file(const std::string &p, const void *d, size_t n)
{
    FILE *f = fopen(p.c_str(), "wb");
    if (!f) { perror(p.c_str()); exit(1); }
    if (n && fwrite(d, 1, n, f) != n) { perror("write"); exit(1); }
    fclose(f);
}
