// gpu_rewrite GR-5 (GR5_PREREG.md): the state of the --presat P(L) run on the HOST, keyed by 128-bit hashes (owner
// decision 3, PLAN.md §3.2), and the bulk operations a barrier is made of, each taking its input in chunks sized by
// the chunk budget (host.h). GR-3's semantics and outputs are unchanged (GR3_REFERENCE.md).
//   HGraphs   every discovered graph: hash, record, ORACLE status, dropped, born (immutable); known / value / valued /
//             dispatched (mutable); the id index sorted by hash
//   HKeys     the opened fibre keys, a sorted hash set
//   HR0       the round-0 table: every cusp orbit of the nonzero loop-(L-1) graphs, sorted by key hash
//   Requests  one open request per failed key (a survey row's pinch host, or a round-0 item)
//   Stream    the equation stream (records.seg); Active the records with an unvalued member
#pragma once
#include "survey.h"
#include "oracle_flat.h"
#include "res_api.h"
#include "host.h"
#include <unistd.h>
#include <signal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <algorithm>
#include <map>
#include <set>

// ---------------------------------------------------------------- test hooks (GR5_PREREG.md §5)
struct RunCtl {
    int barrier = 0;                       // the barrier being built
    int kill_barrier = -1;                 // --kill-at=<barrier>:<point>
    std::string kill_point;
    void (*stage)(const char *, const std::string &) = nullptr;   // GR-8d: a memory line per stage (plrun's chunk log)
    std::string spill_dir;                 // GR-8d: where a barrier's slots spill (open.spill); empty: never spill
    size_t spill_limit = (size_t)2 << 30;  // GR-8d: --open-spill=<size>: the slot rows kept in memory before spilling
    long solve_stream_terms = 1L << 28;    // GR-8d: --solve-stream=<terms>: a barrier with more terms solves streamed
    size_t solve_block_bytes = 0;          // GR-8d: --solve-block=<size>: the streamed solve's block, estimated bytes
                                           // (0: the chunk budget)
    long req_spill_rows = 1L << 26;        // GR-8d: --req-spill=<rows>: a request set's rows held before spilling
};
inline RunCtl &ctl() { static RunCtl c; return c; }
// GR-8d (GR8D_PREREG.md §1): the end of a stage of a barrier, with its store counts (a JSON object body)
inline void stage_hook(const char *name, const std::string &counts)
{
    if (ctl().stage) ctl().stage(name, counts);
}
inline void kill_hook(const char *point)
{
    RunCtl &c = ctl();
    if (c.kill_barrier == c.barrier && c.kill_point == point) {
        printf("KILL at barrier %d, point %s\n", c.barrier, point);
        fflush(stdout); fflush(stderr);
        raise(SIGKILL);
    }
}

// a fill pass that disagreed with its count pass refuses (GR-5, the GR-3 review's finding 1)
inline void refuse_on_fill(device_vector<ull> &cnt, const char *where)
{
    ull c = cnt[E_SURVEY_FILL];
    if (c) { fprintf(stderr, "refusal: %llu fill/count disagreements (%s)\n", c, where); exit(3); }
}

// ---------------------------------------------------------------- the host tables
struct H128 {
    uint64_t a, b;
    bool operator<(const H128 &o) const { return a != o.a ? a < o.a : b < o.b; }
    bool operator==(const H128 &o) const { return a == o.a && b == o.b; }
};

// GR-8d2 (GR8D2_PREREG.md §1-2): a read-only shared mapping of a file's prefix -- recs.seg's checkpointed records, the
// round-0 table's side columns (file-backed pages: the kernel may reclaim them under pressure and read them again)
struct RecMap {
    const uint8_t *p = nullptr;
    size_t len = 0;
    RecMap() = default;
    RecMap(const RecMap &) = delete;
    RecMap &operator=(const RecMap &) = delete;
    RecMap(RecMap &&o) noexcept : p(o.p), len(o.len) { o.p = nullptr; o.len = 0; }
    RecMap &operator=(RecMap &&o) noexcept { if (this != &o) { unmap(); p = o.p; len = o.len; o.p = nullptr; o.len = 0; } return *this; }
    ~RecMap() { unmap(); }
    void unmap() { if (p) munmap((void *)p, len); p = nullptr; len = 0; }
    void map(const std::string &path, size_t bytes)
    {
        unmap();
        if (!bytes) return;
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { perror(path.c_str()); exit(3); }
        void *q = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (q == MAP_FAILED) { perror(("mmap " + path).c_str()); exit(3); }
        p = (const uint8_t *)q; len = bytes;
    }
};

// GR-8a (GR8A_PREREG.md §1, §3): every discovered graph keeps its hash, status, flags, value and barriers (40 B with
// its place in the order); the 192-byte record only a graph that is not dropped, or a non-map graph (its record holds
// production's digest). A dropped map graph is its key (the owner, 2026-10-13; PLAN.md §3.2). The records are stored
// in arrival order and reached through ridx; every array grows by realloc (PodVec), never by copy.
struct HGraphs {
    static constexpr uint32_t NOREC = 0xFFFFFFFFu;
    long n = 0, nseg = 0;                  // nseg: the graphs already in graphs.seg
    long nrec = 0, nrseg = 0;              // the records stored; nrseg: those already in recs.seg
    PodVec<uint64_t> h1, h2;
    PodVec<uint8_t> stat, dropped, known, dispatched;
    PodVec<int32_t> val;
    PodVec<int16_t> born, valued;
    PodVec<uint32_t> ridx;                 // the graph's record, or NOREC
    PodVec<uint8_t> rec;                   // the records of slots [nmap, nrec), in arrival order (GR-8d2: the tail)
    RecMap rmap;                           // GR-8d2: slots [0, nmap), mapped from recs.seg
    long nmap = 0;
    PodVec<long> order;                    // ids sorted by (h1, h2)
    long find(uint64_t a, uint64_t b) const
    {
        long lo = 0, hi = order.size();
        while (lo < hi) { long mid = (lo + hi) / 2, g = order[mid]; if (h1[g] < a || (h1[g] == a && h2[g] < b)) lo = mid + 1; else hi = mid; }
        if (lo < (long)order.size()) { long g = order[lo]; if (h1[g] == a && h2[g] == b) return g; }
        return -1;
    }
    bool hasrec(long g) const { return ridx[g] != NOREC; }
    const uint8_t *recp(long g) const
    {
#ifdef PL_MUTANT_RECP_NOCHECK
        return slotp(ridx[g] == NOREC ? 0 : ridx[g]);
#else
        if (ridx[g] == NOREC) { fprintf(stderr, "refusal: the record of graph %ld was read, a dropped graph keeps its key only\n", g); exit(3); }
        return slotp(ridx[g]);
#endif
    }
    const uint8_t *slotp(long s) const { return s < nmap ? rmap.p + (size_t)s * REC : &rec[(size_t)(s - nmap) * REC]; }
    // GR-8d2: after a checkpoint has written every record to recs.seg, serve them from it; the tail is emptied
    void map_prefix(const std::string &path)
    {
        rmap.map(path, (size_t)nrec * REC);
        nmap = nrec;
        rec.release();
    }
    bool nonmap(long g) const { if (!hasrec(g)) return false; const uint8_t *r = recp(g); return r[0] == 0 && r[1] == 0xFE; }
    // append a record (its loop byte set as at registration); returns its slot
    uint32_t addrec(const uint8_t *r, int L)
    {
        if (nrec >= (long)NOREC) { fprintf(stderr, "refusal: more than 2^32 - 1 records\n"); exit(3); }
        rec.resize((size_t)(nrec - nmap + 1) * REC);
        uint8_t *d = &rec[(size_t)(nrec - nmap) * REC];
        memcpy(d, r, REC);
        if (d[0] != 0) d[2] = (uint8_t)L;
        return (uint32_t)nrec++;
    }
    void resize(long m)
    {
        h1.resize(m); h2.resize(m); stat.resize(m); dropped.resize(m); known.resize(m); dispatched.resize(m);
        val.resize(m); born.resize(m); valued.resize(m); ridx.resize(m);
        n = m;
    }
    size_t bytes() const { return (size_t)n * 40 + (size_t)(nrec - nmap) * REC; }   // (GR-8d2: the mapped records apart)
    size_t mapped_bytes() const { return (size_t)nmap * REC; }
};

struct HKeys {                             // the opened keys: sorted, distinct
    PodVec<H128> k;
    FILE *seg = nullptr;                   // GR-8d: opened.seg, appended as keys are added (a checkpoint fsyncs it)
    long n() const { return k.size(); }
    bool has(uint64_t a, uint64_t b) const { H128 x{a, b}; auto it = std::lower_bound(k.begin(), k.end(), x); return it != k.end() && *it == x; }
    // add a batch, sorted in place, merged in place from the back (GR-8a: no second copy of the set; GR-8d: no copy of
    // the batch, which goes straight to opened.seg, in sorted order); returns the number already present
    long add(std::vector<H128> &s)
    {
        psort(s, [](const H128 &x, const H128 &y) { return x < y; });
        long dup = 0;
        for (size_t i = 1; i < s.size(); i++) dup += s[i] == s[i - 1];
        long a = k.size(), b = s.size();
        k.resize(a + b);
        long i = a - 1, j = b - 1, w = a + b - 1;
        while (j >= 0) {
            if (i >= 0 && s[j] < k[i]) k[w--] = k[i--];
            else { if (i >= 0 && k[i] == s[j]) dup++; k[w--] = s[j--]; }
        }
        if (seg && b && fwrite(s.data(), sizeof(H128), b, seg) != (size_t)b) { perror("opened.seg"); exit(3); }
        return dup;
    }
    void sync() { if (seg) { fflush(seg); fsync(fileno(seg)); } }
    size_t bytes() const { return k.size() * 16; }
};

// GR-8d2 (GR8D2_PREREG.md §2): 22 B an entry in memory (the keys, the image, sigma) and the opened bitset; c(image) is
// read from prev's values, (u, w1, w2) from a side file written at the build and mapped
struct HR0 {
    long n = 0;
    std::vector<uint64_t> h1, h2;          // sorted, distinct
    std::vector<int32_t> gi;               // the image: an index into prev
    std::vector<uint16_t> sigma;
    std::vector<uint64_t> obits;           // opened: bit e & 63 of word e >> 6 (the checkpoint's byte layout, little-endian)
    const int32_t *pval = nullptr;         // prev's values: c(image) = pval[gi], V = 2^16 c
    RecMap side;                           // (u, w1, w2) of entry e at bytes 3e .. 3e + 2
    long find(uint64_t a, uint64_t b) const { return hfind(h1.data(), h2.data(), n, a, b); }
    int32_t cV(long e) const { return pval[gi[e]]; }
    uint8_t u(long e) const { return side.p[3 * e]; }
    uint8_t w1(long e) const { return side.p[3 * e + 1]; }
    uint8_t w2(long e) const { return side.p[3 * e + 2]; }
    bool opened(long e) const { return obits[e >> 6] >> (e & 63) & 1; }
    void set_opened(long e) { __atomic_fetch_or(&obits[e >> 6], 1ULL << (e & 63), __ATOMIC_RELAXED); }
    size_t bytes() const { return (size_t)n * 22 + obits.size() * 8; }
    size_t side_bytes() const { return (size_t)n * 3; }
};
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the opened bitset is written as the checkpoint's bytes");

struct Prev {                              // the nonzero loop-(L-1) graphs, on the host
    long n = 0;
    std::vector<uint8_t> rec;
    std::vector<int32_t> val;
};

// ---------------------------------------------------------------- the CPU residue pass (GR-3b), unchanged
inline std::string residue_cmd(const char *mode, int L, const std::string &in, const std::string &out)
{
    const char *py = getenv("PL_PYTHON"), *sc = getenv("PL_RESIDUE");
    return std::string(py ? py : "/data/dust/user/gdian/conda/envs/gpu-feasibility/bin/python") + " " +
           (sc ? sc : "scientific_log/gpu_rewrite/harness/residue.py") + (mode ? std::string(" ") + mode : "") + " " +
           std::to_string(L) + " " + in + " " + out;
}

struct ResidueTimes { long calls = 0; double seconds = 0; };
inline ResidueTimes &residue_times() { static ResidueTimes t; return t; }
inline std::vector<uint8_t> residue_exec(const char *mode, int L, const std::vector<uint8_t> &in)
{
    const char *py = getenv("PL_RESIDUE_PY");
    std::vector<uint8_t> out;
    double t0 = pl_now();
    if (py && *py && strcmp(py, "0")) {
        char tin[] = "/tmp/pl_residue_in_XXXXXX";
        int fd = mkstemp(tin);
        if (fd < 0) { fprintf(stderr, "refusal: no temporary file for the residue pass\n"); exit(3); }
        close(fd);
        std::string tout = std::string(tin) + ".out";
        { FILE *f = open_or_die(tin, "wb"); if (!in.empty()) fwrite(in.data(), 1, in.size(), f); fclose(f); }
        std::string cmd = residue_cmd(mode, L, tin, tout);
        if (system(cmd.c_str())) { fprintf(stderr, "refusal: the CPU residue pass failed: %s\n", cmd.c_str()); exit(3); }
        out = slurp(tout);
        if (getenv("PL_KEEP_RESIDUE")) printf("  (residue files kept: %s %s)\n", tin, tout.c_str());
        else { unlink(tin); unlink(tout.c_str()); }
    } else {
        std::string err;
        if (!res_native(mode, L, in, out, err)) {
            fprintf(stderr, "refusal: the native residue pass (%s) refused: %s\n", mode ? mode : "pairs", err.c_str());
            exit(3);
        }
    }
    residue_times().calls++;
    residue_times().seconds += pl_now() - t0;
    return out;
}

// ---------------------------------------------------------------- open requests
#define PC_EXT 5                                // keyed by production's digest; its fibre from the CPU residue pass
HD inline int pl_keyable(int c) { return c == PC_DIRECT || c == PC_H0 || c == PC_EXT; }

struct Res {                                    // a survey row resolved by the CPU pass (harness/residue.py)
    int kind = 0;                               // PC_DIRECT / PC_H0 (a host to split) or PC_EXT (its fibre's slots)
    std::vector<uint8_t> host; int apex = 0, a = 0, b = 0;
    std::vector<std::vector<uint8_t>> mrec; std::vector<int> ma;
};

// GR-8d (GR8D_PREREG.md §2): a request set past ctl().req_spill_rows rows spills its rows (48 bytes each) to a file
// under ctl().spill_dir; the in-memory vectors then hold the rows [nfile, n). load(a, b) gives rows [a, b) as a
// set of its own (indices from 0, its resolutions re-keyed); the resolutions (`res`, the CPU pass's few rows) stay.
#pragma pack(push, 1)
struct ReqRow { uint64_t k1, k2; int64_t rhsV; uint16_t sym; uint8_t item, cls; int64_t gid, ent; uint8_t dt[4]; };
#pragma pack(pop)
static_assert(sizeof(ReqRow) == 48, "a request row is 48 bytes");
struct Requests {                               // in request order: the failed rows, then the failed items
    long n = 0;
    std::vector<uint64_t> k1, k2;
    std::vector<int64_t> rhsV;
    std::vector<uint16_t> sym;
    std::vector<uint8_t> item, cls;             // item: 1 a round-0 item; cls: a row's class after the CPU pass
    std::vector<long> gid, ent;                 // a row's driver; an item's r0 entry
    std::vector<uint8_t> dt;                    // a row's DT (u, v, w1, w2)
    std::map<long, Res> res;                    // rows the CPU pass resolved, by request index
    FILE *f = nullptr; std::string path; long nfile = 0;   // GR-8d: the spilled rows [0, nfile)
    Requests() = default;
    Requests(const Requests &) = delete;
    Requests &operator=(const Requests &) = delete;
    Requests(Requests &&o) noexcept { *this = std::move(o); }
    Requests &operator=(Requests &&o) noexcept
    {
        if (this == &o) return *this;
        drop();
        n = o.n; k1 = std::move(o.k1); k2 = std::move(o.k2); rhsV = std::move(o.rhsV); sym = std::move(o.sym);
        item = std::move(o.item); cls = std::move(o.cls); gid = std::move(o.gid); ent = std::move(o.ent); dt = std::move(o.dt);
        res = std::move(o.res); f = o.f; path = std::move(o.path); nfile = o.nfile;
        o.f = nullptr; o.n = o.nfile = 0;
        return *this;
    }
    ~Requests() { drop(); }
    void drop() { if (f) { fclose(f); unlink(path.c_str()); f = nullptr; } }
    long held() const { return n - nfile; }
    void push(uint64_t a, uint64_t b, int64_t rv, uint16_t s, int it, int c, long g, long e, const uint8_t *d)
    {
        k1.push_back(a); k2.push_back(b); rhsV.push_back(rv); sym.push_back(s); item.push_back((uint8_t)it);
        cls.push_back((uint8_t)c); gid.push_back(g); ent.push_back(e);
        for (int t = 0; t < 4; t++) dt.push_back(d ? d[t] : 0);
        n++;
        if (!ctl().spill_dir.empty() && held() > ctl().req_spill_rows) spill();
    }
    void spill()
    {
        long m = held();
        if (!m) return;
        if (!f) {
            static long serial = 0;
            path = ctl().spill_dir + "/req." + std::to_string(getpid()) + "." + std::to_string(serial++) + ".spill";
            f = open_or_die(path, "w+b");
        }
        std::vector<ReqRow> w(m);
        for (long i = 0; i < m; i++) {
            ReqRow &r = w[i];
            r.k1 = k1[i]; r.k2 = k2[i]; r.rhsV = rhsV[i]; r.sym = sym[i]; r.item = item[i]; r.cls = cls[i]; r.gid = gid[i]; r.ent = ent[i];
            memcpy(r.dt, &dt[4 * i], 4);
        }
        if (fseek(f, 0, SEEK_END) || fwrite(w.data(), sizeof(ReqRow), m, f) != (size_t)m) { perror("request spill"); exit(3); }
        nfile += m;
        std::vector<uint64_t>().swap(k1); std::vector<uint64_t>().swap(k2); std::vector<int64_t>().swap(rhsV);
        std::vector<uint16_t>().swap(sym); std::vector<uint8_t>().swap(item); std::vector<uint8_t>().swap(cls);
        std::vector<long>().swap(gid); std::vector<long>().swap(ent); std::vector<uint8_t>().swap(dt);
    }
    // rows [a, b) as a request set of their own
    void load(long a, long b, Requests &o) const
    {
        o = Requests();
        long m = b - a;
        o.n = m;
        o.k1.resize(m); o.k2.resize(m); o.rhsV.resize(m); o.sym.resize(m); o.item.resize(m); o.cls.resize(m);
        o.gid.resize(m); o.ent.resize(m); o.dt.resize((size_t)m * 4);
        long fa = std::min(a, nfile), fb = std::min(b, nfile);
        if (fb > fa) {
            std::vector<ReqRow> w(fb - fa);
            if (fseek(f, fa * (long)sizeof(ReqRow), SEEK_SET) || fread(w.data(), sizeof(ReqRow), fb - fa, f) != (size_t)(fb - fa)) {
                fprintf(stderr, "refusal: the request spill is short\n"); exit(3);
            }
            for (long i = 0; i < fb - fa; i++) {
                const ReqRow &r = w[i]; long j = fa - a + i;
                o.k1[j] = r.k1; o.k2[j] = r.k2; o.rhsV[j] = r.rhsV; o.sym[j] = r.sym; o.item[j] = r.item; o.cls[j] = r.cls;
                o.gid[j] = r.gid; o.ent[j] = r.ent; memcpy(&o.dt[4 * j], r.dt, 4);
            }
        }
        for (long i = std::max(a, nfile); i < b; i++) {
            long j = i - a, q = i - nfile;
            o.k1[j] = k1[q]; o.k2[j] = k2[q]; o.rhsV[j] = rhsV[q]; o.sym[j] = sym[q]; o.item[j] = item[q]; o.cls[j] = cls[q];
            o.gid[j] = gid[q]; o.ent[j] = ent[q]; memcpy(&o.dt[4 * j], &dt[4 * q], 4);
        }
        for (auto it = res.lower_bound(a); it != res.end() && it->first < b; ++it) o.res[it->first - a] = it->second;
    }
    // the keys of rows [a, b) only (16 bytes a row)
    void load_keys(long a, long b, std::vector<H128> &o) const
    {
        o.resize(b - a);
        long fa = std::min(a, nfile), fb = std::min(b, nfile);
        const long R = 1L << 20;
        std::vector<ReqRow> w;
        for (long x = fa; x < fb; x += R) {
            long y = std::min(fb, x + R);
            w.resize(y - x);
            if (fseek(f, x * (long)sizeof(ReqRow), SEEK_SET) || fread(w.data(), sizeof(ReqRow), y - x, f) != (size_t)(y - x)) {
                fprintf(stderr, "refusal: the request spill is short\n"); exit(3);
            }
            for (long i = 0; i < y - x; i++) o[x - a + i] = {w[i].k1, w[i].k2};
        }
        for (long i = std::max(a, nfile); i < b; i++) o[i - a] = {k1[i - nfile], k2[i - nfile]};
    }
    // append another set's rows (their resolutions re-keyed)
    void append(const Requests &o)
    {
        const long B = 1L << 22;
        for (long a = 0; a < o.n; a += B) {
            Requests c;
            o.load(a, std::min(o.n, a + B), c);
            for (auto &kv : c.res) res[n + kv.first] = kv.second;
            for (long i = 0; i < c.n; i++) push(c.k1[i], c.k2[i], c.rhsV[i], c.sym[i], c.item[i], c.cls[i], c.gid[i], c.ent[i], &c.dt[4 * i]);
        }
    }
};

struct OpenStats { long records = 0, candidates = 0, slots = 0, new_graphs = 0, new_dropped = 0, new_inherit_nz = 0,
                   new_unknown = 0, residue = 0, oracle_fallback = 0, walked = 0;
                   long stream_p0 = -1, stream_records = 0; };   // GR-8d: this barrier's records left in the stream

// the per-fibre results of an open: each fibre's kind, and every slot in (fibre, member hash, DT key) order
struct OpenOut {
    std::vector<uint8_t> kind;
    std::vector<long> sf;
    std::vector<uint64_t> s1, s2;
    std::vector<int> sa;
};

// the new members of a barrier, pooled across open chunks (GR5_PREREG.md §2): hash, the global fibre of the member's
// first slot, code and record
struct PoolEnt { uint64_t h1, h2; long fib, idx; };
struct Pool {
    std::vector<PoolEnt> e;
    std::vector<uint8_t> code, rec;
    size_t bytes() const { return e.size() * (sizeof(PoolEnt) + CODE + REC); }
};

// a fibre's host (the image, or H0), apex and wings, per request: rows by the pinch on the driver's embedding (or the
// CPU pass's resolution), items from the loop-(L-1) graph. mode: 0 the image, 1 H0, 2 external (the CPU pass's slots)
struct ChunkReqs {
    long n = 0;
    device_vector<uint8_t> host, apex, w1, w2, mode;
    device_vector<uint16_t> sym;
    std::map<long, Res *> ext;                 // chunk-local index -> the resolution holding external slots
};

inline void chunk_requests(Requests &R, long a, long b, const HGraphs &G, const Prev &P, const HR0 &T, ChunkReqs &Q,
                           device_vector<ull> &cnt)
{
    long n = b - a;
    Q.n = n;
    std::vector<uint8_t> src((size_t)n * REC), it(n), dt((size_t)n * 4), ta(n), t1(n), t2(n), cl(n);
    std::vector<uint16_t> sy(n);
    hfor(n, [&](long i) {
        long r = a + i;
        it[i] = R.item[r]; cl[i] = R.cls[r]; sy[i] = R.sym[r];
        for (int t = 0; t < 4; t++) dt[4 * i + t] = R.dt[4 * r + t];
        if (R.item[r]) {
            long e = R.ent[r];
            memcpy(&src[(size_t)i * REC], &P.rec[(size_t)T.gi[e] * REC], REC);
            ta[i] = T.u(e); t1[i] = T.w1(e); t2[i] = T.w2(e);
        } else {
            memcpy(&src[(size_t)i * REC], G.recp(R.gid[r]), REC);
            ta[i] = t1[i] = t2[i] = 0;
        }
    });
    device_vector<uint8_t> dsrc(src.begin(), src.end()), dit(it.begin(), it.end()), ddt(dt.begin(), dt.end()),
        dta(ta.begin(), ta.end()), dt1(t1.begin(), t1.end()), dt2(t2.begin(), t2.end()), dcl(cl.begin(), cl.end());
    Q.host.resize((size_t)n * REC); Q.apex.resize(n); Q.w1.resize(n); Q.w2.resize(n); Q.mode.resize(n);
    Q.sym = device_vector<uint16_t>(sy.begin(), sy.end());
    const uint8_t *s = RAW(dsrc), *pit = RAW(dit), *pdt = RAW(ddt), *pta = RAW(dta), *pt1 = RAW(dt1), *pt2 = RAW(dt2), *pcl = RAW(dcl);
    uint8_t *hr = RAW(Q.host), *qa = RAW(Q.apex), *q1 = RAW(Q.w1), *q2 = RAW(Q.w2), *qm = RAW(Q.mode);
    ull *ec = RAW(cnt);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(n), [=] HD (long i) {
        if (pit[i]) {
            for (int t = 0; t < REC; t++) hr[i * REC + t] = s[i * REC + t];
            qa[i] = pta[i]; q1[i] = pt1[i]; q2[i] = pt2[i]; qm[i] = 0;
            return;
        }
        FG F; fg_from_rec(s + i * REC, F);
        FG H, I; int apex = 0, x = 0, y = 0;
        int c = pinch_embed(F, pdt[4 * i], pdt[4 * i + 1], pdt[4 * i + 2], pdt[4 * i + 3], H, I, apex, x, y);
        if (!pc_keyable(c)) { if (!pl_keyable(pcl[i])) bump(ec, E_HOST_REC); for (int t = 0; t < REC; t++) hr[i * REC + t] = 0; }
        else rec_from_fg(c == PC_DIRECT ? I : H, hr + i * REC, 0);
        qa[i] = apex; q1[i] = x < y ? x : y; q2[i] = x < y ? y : x; qm[i] = c == PC_H0 ? 1 : 0; });
    // the rows the CPU residue pass resolved: their host, or their external slots
    bool any = false;
    for (auto it2 = R.res.lower_bound(a); it2 != R.res.end() && it2->first < b; ++it2) { any = true; break; }
    if (any) {
        std::vector<uint8_t> hh = to_host(Q.host), ha = to_host(Q.apex), h1 = to_host(Q.w1), h2 = to_host(Q.w2), hm = to_host(Q.mode);
        for (auto it2 = R.res.lower_bound(a); it2 != R.res.end() && it2->first < b; ++it2) {
            long i = it2->first - a;
            Res &r = it2->second;
            if (r.kind == PC_DIRECT || r.kind == PC_H0) {
                std::copy(r.host.begin(), r.host.end(), hh.begin() + (size_t)i * REC);
                ha[i] = r.apex; h1[i] = std::min(r.a, r.b); h2[i] = std::max(r.a, r.b); hm[i] = r.kind == PC_H0 ? 1 : 0;
            } else { hm[i] = 2; Q.ext[i] = &r; }
        }
        Q.host = device_vector<uint8_t>(hh.begin(), hh.end()); Q.apex = device_vector<uint8_t>(ha.begin(), ha.end());
        Q.w1 = device_vector<uint8_t>(h1.begin(), h1.end()); Q.w2 = device_vector<uint8_t>(h2.begin(), h2.end());
        Q.mode = device_vector<uint8_t>(hm.begin(), hm.end());
    }
}

// open_fibres (bulk.h) in two halves, so that a chunk can be split before its candidates are allocated
inline long open_count(const device_vector<uint8_t> &hrec, Fibres &F, device_vector<int> &fcnt, device_vector<ull> &cnt)
{
    long NF = F.n;
    fcnt.resize(NF);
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
    return thrust::reduce(fcnt.begin(), fcnt.end(), 0L);
}

inline void open_fill(const device_vector<uint8_t> &hrec, Fibres &F, const device_vector<int> &fcnt, int L, Cands &C,
                      device_vector<ull> &cnt)
{
    long NF = F.n;
    device_vector<long> foff(NF + 1, 0);
    thrust::inclusive_scan(fcnt.begin(), fcnt.end(), foff.begin() + 1);
    long NC = foff[NF];
    C.n = NC;
    C.rec.resize((size_t)NC * REC); C.dt.resize((size_t)NC * 4); C.valid.resize(NC); C.fib.resize(NC);
    const uint8_t *r = RAW(hrec); const int *ho = RAW(F.host); const uint8_t *fu = RAW(F.u), *a = RAW(F.w1), *b = RAW(F.w2);
    const uint8_t *md = RAW(F.mode); uint8_t *kd = RAW(F.kind); ull *ec = RAW(cnt);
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
                if (o >= fo[f + 1]) { bump(ec, E_SURVEY_FILL); kd[f] = 9; return; }   // the fill must not pass its count
                FG Fc;
                int e = split_build(*host, s, c, Fc, cdt + 4 * o);
                int ok = 1;
                if (e) { bump(ec, e == 1 ? E_BUILD_DP : (e == 3 ? E_BUILD_BOUND : E_BUILD_ROT)); ok = 0; }
                else if (!euler_ok(Fc)) { bump(ec, E_EULER); ok = 0; }
                if (ok) rec_from_fg(Fc, crec + o * REC, L);
                else for (int k = 0; k < REC; k++) crec[o * REC + k] = 0;
                cv[o] = (uint8_t)ok;
                if (!ok) kd[f] = 9;
                cf[o] = (int)f;
                o++;
            } while (split_next(s, c));
        }
        if (o != fo[f + 1]) { bump(ec, E_SURVEY_FILL); kd[f] = 9; }
    });
}

// One chunk [a, b) of the requests: hosts, the split, the class walk for kind-2 fibres from a row, the external slots,
// canonicalisation, the per-fibre dedup. Appends the chunk's kinds and slots to `oo` and its members not in G to the
// pool. Returns false (nothing appended) if the chunk's candidates exceed the budget and b - a > 1.
inline bool open_chunk(Requests &R, long a, long b, int L, int hmode, const HGraphs &G, const Prev &P, const HR0 &T,
                       OpenOut &oo, Pool *pool, OpenStats &st, device_vector<ull> &cnt, device_vector<int> &collide,
                       std::vector<int> *drycnt = nullptr)
{
    long NF = b - a;
    ChunkReqs Q;
    chunk_requests(R, a, b, G, P, T, Q, cnt);
    Fibres F;
    F.n = NF;
    F.host.resize(NF); thrust::sequence(F.host.begin(), F.host.end());
    F.u = Q.apex; F.w1 = Q.w1; F.w2 = Q.w2; F.mode = Q.mode; F.sym = Q.sym; F.kind.assign(NF, 0);
    device_vector<int> fcnt;
    long NC = open_count(Q.host, F, fcnt, cnt);
    if (NF > 1 && (size_t)NC * 560 > clog().budget) return false;
    Cands C;
    open_fill(Q.host, F, fcnt, L, C, cnt);
    dev_sample();
    // kind 2 (a face-contained cusp over a kappa(H0) < 3) from a survey row: production's class walk (GR-3b)
    std::map<long, std::pair<std::vector<std::vector<uint8_t>>, std::vector<int>>> walked;
    if (!pool) {} else {
        std::vector<uint8_t> kd = to_host(F.kind);
        std::vector<long> wk;
        for (long f = 0; f < NF; f++) if (kd[f] == 2 && !R.item[a + f] && R.gid[a + f] >= 0) wk.push_back(f);
        if (!wk.empty()) {
            std::vector<uint8_t> in;
            for (long f : wk) {
                { const uint8_t *gr = G.recp(R.gid[a + f]); in.insert(in.end(), gr, gr + REC); }
                in.insert(in.end(), R.dt.begin() + 4 * (a + f), R.dt.begin() + 4 * (a + f) + 4);
            }
            std::vector<uint8_t> o = residue_exec("walk", L, in);
            size_t q = 0;
            for (long f : wk) {
                uint32_t ns; memcpy(&ns, &o[q], 4); q += 4;
                std::vector<std::vector<uint8_t>> mr; std::vector<int> ma;
                for (uint32_t s = 0; s < ns; s++) {
                    mr.emplace_back(&o[q], &o[q] + REC);
                    if (o[q] == 0 && o[q + 1] != 0xFE) { fprintf(stderr, "refusal: a class-walk member without a record\n"); exit(3); }
                    uint16_t w; memcpy(&w, &o[q + REC], 2); ma.push_back(w);
                    q += REC + 2;
                }
                walked[f] = {mr, ma};
                kd[f] = 8;
            }
            if (q != o.size()) { fprintf(stderr, "refusal: the class walk returned %zu bytes, %zu parsed\n", o.size(), q); exit(3); }
            F.kind = device_vector<uint8_t>(kd.begin(), kd.end());
            st.walked += wk.size();
            printf("  CPU class walk: %zu fibres (face-contained cusps over a kappa(H0) < 3)\n", wk.size());
        }
    }
    // external fibres (mode 2 from a resolution, or walked): their slots as candidates (a given, dtk = slot)
    std::vector<std::pair<long, std::pair<const std::vector<std::vector<uint8_t>> *, const std::vector<int> *>>> ext;
    for (auto &kv : Q.ext) ext.push_back({kv.first, {&kv.second->mrec, &kv.second->ma}});
    for (auto &kv : walked) ext.push_back({kv.first, {&kv.second.first, &kv.second.second}});
    std::sort(ext.begin(), ext.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
    long next = 0;
    for (auto &x : ext) next += x.second.first->size();
    long nbase = C.n;
    if (next) {
        long m = C.n + next;
        std::vector<uint8_t> hr = to_host(C.rec), hd = to_host(C.dt), hv = to_host(C.valid); std::vector<int> hf = to_host(C.fib);
        hr.resize((size_t)m * REC); hd.resize((size_t)m * 4); hv.resize(m); hf.resize(m);
        long o = C.n;
        for (auto &x : ext)
            for (size_t s = 0; s < x.second.first->size(); s++, o++) {
                const std::vector<uint8_t> &mr = (*x.second.first)[s];
                std::copy(mr.begin(), mr.end(), hr.begin() + (size_t)o * REC);
                if (hr[(size_t)o * REC] != 0) hr[(size_t)o * REC + 2] = (uint8_t)L;   // (a non-map record keeps its digest)
                for (int t = 0; t < 4; t++) hd[(size_t)o * 4 + t] = 0;
                hv[o] = 1; hf[o] = (int)x.first;
            }
        C.rec = device_vector<uint8_t>(hr.begin(), hr.end()); C.dt = device_vector<uint8_t>(hd.begin(), hd.end());
        C.valid = device_vector<uint8_t>(hv.begin(), hv.end()); C.fib = device_vector<int>(hf.begin(), hf.end()); C.n = m;
    }
    CandKeys K;
    canon_cands(C, hmode, K, cnt);
    if (next) {
        std::vector<int> da = to_host(K.dtaut); std::vector<uint64_t> dk = to_host(K.dtk);
        long o = nbase;
        for (auto &x : ext)
            for (size_t s = 0; s < x.second.second->size(); s++, o++) { da[o] = (*x.second.second)[s]; dk[o] = s; }
        K.dtaut = device_vector<int>(da.begin(), da.end()); K.dtk = device_vector<uint64_t>(dk.begin(), dk.end());
    }
    Slots S;
    dedup(C, K, S, collide);
    dev_sample();
    st.candidates += C.n; st.slots += S.ns;
    std::vector<uint8_t> kd = to_host(F.kind);
    for (long f = 0; f < NF; f++) if (kd[f] == 2 || kd[f] == 9) st.residue++;
    oo.kind.insert(oo.kind.end(), kd.begin(), kd.end());
    // slots: (fibre, member hash, |Aut(F, DT)|) in the dedup's order
    long NS = S.ns, NM = S.nm;
    {
        device_vector<int> sfib(NS), sda(NS);
        thrust::gather(S.slot_c.begin(), S.slot_c.end(), C.fib.begin(), sfib.begin());
        thrust::gather(S.slot_c.begin(), S.slot_c.end(), K.dtaut.begin(), sda.begin());
        device_vector<long> mc(NS);                    // the member's representative candidate per slot
        thrust::gather(S.slot_m.begin(), S.slot_m.end(), S.mrep.begin(), mc.begin());
        device_vector<uint64_t> m1(NS), m2(NS);
        thrust::gather(mc.begin(), mc.end(), K.h1.begin(), m1.begin());
        thrust::gather(mc.begin(), mc.end(), K.h2.begin(), m2.begin());
        std::vector<int> hf = to_host(sfib), ha = to_host(sda); std::vector<uint64_t> h1 = to_host(m1), h2 = to_host(m2);
        if (drycnt) {   // GR-8a: each fibre's distinct members, counted here; no slot is kept (d0's dry open)
            for (long t = 0; t < NS; t++)
                if (t == 0 || hf[t] != hf[t - 1] || h1[t] != h1[t - 1] || h2[t] != h2[t - 1]) (*drycnt)[a + hf[t]]++;
            return true;
        }
        size_t o = oo.sf.size();
        oo.sf.resize(o + NS); oo.s1.resize(o + NS); oo.s2.resize(o + NS); oo.sa.resize(o + NS);
        hfor(NS, [&](long t) { oo.sf[o + t] = a + hf[t]; oo.s1[o + t] = h1[t]; oo.s2[o + t] = h2[t]; oo.sa[o + t] = ha[t]; });
    }
    if (!pool) return true;
    // members not in G -> the pool (hash, the global fibre of the member's first slot, code, record)
    device_vector<uint64_t> r1(NM), r2(NM);
    thrust::gather(S.mrep.begin(), S.mrep.end(), K.h1.begin(), r1.begin());
    thrust::gather(S.mrep.begin(), S.mrep.end(), K.h2.begin(), r2.begin());
    device_vector<int> rf(NM);
    thrust::gather(S.mrep.begin(), S.mrep.end(), C.fib.begin(), rf.begin());
    std::vector<uint64_t> a1 = to_host(r1), a2 = to_host(r2); std::vector<int> af = to_host(rf);
    std::vector<uint8_t> isnew(NM);
    hfor(NM, [&](long m) { isnew[m] = G.find(a1[m], a2[m]) < 0; });
    std::vector<long> nw;
    for (long m = 0; m < NM; m++) if (isnew[m]) nw.push_back(m);
    long nn = nw.size();
    if (nn) {
        device_vector<long> dn(nw.begin(), nw.end()), crep(nn);
        thrust::gather(dn.begin(), dn.end(), S.mrep.begin(), crep.begin());
        device_vector<uint8_t> pc((size_t)nn * CODE), pr((size_t)nn * REC);
        const long *cp = RAW(crep); const uint8_t *kc = RAW(K.code), *cr = RAW(C.rec); uint8_t *oc = RAW(pc), *orr = RAW(pr);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(nn), [=] HD (long i) {
            for (int t = 0; t < CODE; t++) oc[i * CODE + t] = kc[cp[i] * CODE + t];
            for (int t = 0; t < REC; t++) orr[i * REC + t] = cr[cp[i] * REC + t]; });
        std::vector<uint8_t> hc = to_host(pc), hr = to_host(pr);
        long base = pool->e.size();
        pool->e.resize(base + nn);
        pool->code.resize((size_t)(base + nn) * CODE); pool->rec.resize((size_t)(base + nn) * REC);
        hfor(nn, [&](long i) {
            long m = nw[i];
            pool->e[base + i] = {a1[m], a2[m], a + af[m], base + i};
            memcpy(&pool->code[(size_t)(base + i) * CODE], &hc[(size_t)i * CODE], CODE);
            memcpy(&pool->rec[(size_t)(base + i) * REC], &hr[(size_t)i * REC], REC);
        });
    }
    return true;
}

// ---------------------------------------------------------------- the equation stream and the active set
struct Stream {
    FILE *f = nullptr;
    std::string path;
    long bytes = 0, nrec = 0;
    void open_new(const std::string &p) { path = p; f = open_or_die(p, "wb"); bytes = 0; nrec = 0; }
    // reopen for append after truncating to `len` bytes / `nr` records (resume)
    void open_at(const std::string &p, long len, long nr, bool cut)
    {
        path = p;
        if (cut && truncate(p.c_str(), len)) { perror(p.c_str()); exit(3); }
        f = open_or_die(p, "ab");
        bytes = len; nrec = nr;
    }
    long append(int32_t nt, int64_t rhsV, int32_t rden, uint64_t k1, uint64_t k2, int32_t bar, const long *gid, const int *a)
    {
        long at = bytes;
        uint8_t h[36];
        memcpy(h, &nt, 4); memcpy(h + 4, &rhsV, 8); memcpy(h + 12, &rden, 4); memcpy(h + 16, &k1, 8); memcpy(h + 24, &k2, 8);
        memcpy(h + 32, &bar, 4);
        if (fwrite(h, 1, 36, f) != 36) { perror("stream"); exit(3); }
        for (int t = 0; t < nt; t++) {
            uint8_t x[12]; int64_t g = gid[t]; int32_t w = a[t];
            memcpy(x, &g, 8); memcpy(x + 8, &w, 4);
            if (fwrite(x, 1, 12, f) != 12) { perror("stream"); exit(3); }
        }
        bytes += 36 + 12L * nt; nrec++;
        return at;
    }
    void sync() { fflush(f); fsync(fileno(f)); }
    void close() { if (f) { fclose(f); f = nullptr; } }    // GR-8g: --drop-stream
};

struct Active {                                 // the records with an unvalued member
    std::vector<long> off = {0}, gid, pos;      // pos: the record's offset in the stream
    std::vector<int> a, rden;
    std::vector<int64_t> rhsV;
    std::vector<uint64_t> k1, k2;
    long n() const { return rhsV.size(); }
    void push(long p, int64_t rv, int rd, uint64_t x, uint64_t y, const long *g, const int *w, int nt)
    {
        pos.push_back(p); rhsV.push_back(rv); rden.push_back(rd); k1.push_back(x); k2.push_back(y);
        for (int t = 0; t < nt; t++) { gid.push_back(g[t]); a.push_back(w[t]); }
        off.push_back(gid.size());
    }
    size_t bytes() const { return gid.size() * 12 + rhsV.size() * 44; }
    // GR-8d: room for `ne` more records and `nt` more terms (no doubling copy while a barrier's records are pushed)
    void reserve_more(long ne, long nt)
    {
        pos.reserve(pos.size() + ne); rhsV.reserve(rhsV.size() + ne); rden.reserve(rden.size() + ne);
        k1.reserve(k1.size() + ne); k2.reserve(k2.size() + ne); off.reserve(off.size() + ne);
        gid.reserve(gid.size() + nt); a.reserve(a.size() + nt);
    }
};

// read one record of the stream at `pos` into the active set (resume)
inline void active_load(Active &A, FILE *f, long pos)
{
    uint8_t h[36];
    if (fseek(f, pos, SEEK_SET) || fread(h, 1, 36, f) != 36) { fprintf(stderr, "refusal: a stream record unreadable at %ld\n", pos); exit(3); }
    int32_t nt, rden; int64_t rhsV; uint64_t k1, k2;
    memcpy(&nt, h, 4); memcpy(&rhsV, h + 4, 8); memcpy(&rden, h + 12, 4); memcpy(&k1, h + 16, 8); memcpy(&k2, h + 24, 8);
    std::vector<long> g(nt); std::vector<int> w(nt);
    for (int t = 0; t < nt; t++) {
        uint8_t x[12];
        if (fread(x, 1, 12, f) != 12) { fprintf(stderr, "refusal: a stream record truncated at %ld\n", pos); exit(3); }
        int64_t gg; int32_t ww; memcpy(&gg, x, 8); memcpy(&ww, x + 8, 4); g[t] = gg; w[t] = ww;
    }
    A.push(pos, rhsV, rden, k1, k2, g.data(), w.data(), nt);
}

// ---------------------------------------------------------------- the ORACLE of new members (GR-8a: per open chunk)
// The flat ORACLE in chunks; NON-MAP members (from the CPU residue pass) carry production's status and value in their
// record; the CPU fallback (a face-rule fallback or a bound) is production's _oracle. A conflict refuses.
inline void oracle_members(const std::vector<uint8_t> &recs, long nnew, int L, int hmode, const Table &LT,
                           std::vector<uint8_t> &ms, std::vector<int32_t> &mv, OpenStats &st, device_vector<ull> &cnt)
{
    ms.assign(nnew, 0); mv.assign(nnew, 0);
    std::vector<int> mf(nnew, 0);
    long perm = (long)REC + 8 * 600;
    clog().call("oracle");
    for (long a = 0; a < nnew;) {
        long b = std::min(nnew, a + chunk_items(perm));
        long m = b - a;
        device_vector<uint8_t> crec(recs.begin() + (size_t)a * REC, recs.begin() + (size_t)b * REC);
        device_vector<long> rep(m); thrust::sequence(rep.begin(), rep.end());
        Members M; FlatOracleTimes ft; long ninst = 0;
        oracle_flat(crec, rep, m, LT, hmode, M, ft, &ninst, 0, RAW(cnt));
        dev_sample();
        refuse_on_fill(cnt, "the ORACLE's square instances");
        std::vector<uint8_t> sv = to_host(M.stat); std::vector<int32_t> v = to_host(M.val); std::vector<int> f = to_host(M.flags);
        for (long i = 0; i < m; i++) { ms[a + i] = sv[i]; mv[a + i] = v[i]; mf[a + i] = f[i]; }
        clog().chunk("oracle", m);
        a = b;
    }
    for (long i = 0; i < nnew; i++) {
        const uint8_t *r = &recs[(size_t)i * REC];
        if (r[0] != 0 || r[1] != 0xFE) continue;
        int32_t v = (int32_t)((uint32_t)r[19] | (uint32_t)r[20] << 8 | (uint32_t)r[21] << 16 | (uint32_t)r[22] << 24);
        ms[i] = r[18]; mv[i] = r[18] == 3 ? v : 0; mf[i] = 0;
        if (ms[i] == 255) { fprintf(stderr, "refusal: a non-map member's ORACLE conflict\n"); exit(3); }
    }
    std::vector<long> fb;
    for (long i = 0; i < nnew; i++) {
        if (mf[i] & 3) { fprintf(stderr, "refusal: an ORACLE conflict (flags %d), as production refuses\n", mf[i]); exit(3); }
        if (mf[i] & (4 | 16)) fb.push_back(i);
    }
    if (!fb.empty()) {
        std::vector<uint8_t> in((size_t)fb.size() * REC);
        for (size_t q = 0; q < fb.size(); q++) memcpy(&in[q * REC], &recs[(size_t)fb[q] * REC], REC);
        std::vector<uint8_t> o = residue_exec("oracle", L, in);
        if (o.size() != fb.size() * 5) { fprintf(stderr, "refusal: the CPU ORACLE fallback returned %zu bytes\n", o.size()); exit(3); }
        for (size_t q = 0; q < fb.size(); q++) {
            if (o[q * 5] == 255) { fprintf(stderr, "refusal: an ORACLE conflict in production's semantics\n"); exit(3); }
            ms[fb[q]] = o[q * 5]; memcpy(&mv[fb[q]], &o[q * 5 + 1], 4); mf[fb[q]] = 0;
        }
        st.oracle_fallback += fb.size();
        printf("  CPU ORACLE fallback: %zu members (production's _oracle)\n", fb.size());
    }
    long flagged = 0;
    for (long i = 0; i < nnew; i++) flagged += mf[i] != 0;
    if (flagged) { std::vector<ull> hc = to_host(cnt); hc[E_CAND_AUT + 16] += flagged; cnt = device_vector<ull>(hc.begin(), hc.end()); }
}

// a 64-bit fingerprint of a member's code (FNV-1a): the cross-chunk collision check without keeping the code
inline uint64_t code_fp(const uint8_t *c)
{
    uint64_t h = 1469598103934665603ULL;
    for (int t = 0; t < CODE; t++) { h ^= c[t]; h *= 1099511628211ULL; }
    return h;
}

// GR-8a (GR8A_PREREG.md §4): a barrier's new members. First seen wins -- chunks come in increasing global fibre order,
// so the first is the smallest global fibre, GR-3's choice. Per member in arrival order: its fingerprint, status,
// value and record slot (the record is stored in G at once, unless the member is dropped and a map graph); the hashes
// sorted for the later chunks' lookups. The registration (ids in hash order) comes after the barrier's last chunk.
struct NewIdx { uint64_t h1, h2; long arr; };
struct NewMembers {
    PodVec<NewIdx> idx;                         // sorted by (h1, h2)
    PodVec<uint64_t> fp;
    PodVec<uint8_t> stat;
    PodVec<int32_t> val;
    PodVec<uint32_t> ridx;
    long n() const { return fp.size(); }
    long find(uint64_t a, uint64_t b) const
    {
        long lo = 0, hi = idx.size();
        while (lo < hi) { long mid = (lo + hi) / 2; if (idx[mid].h1 < a || (idx[mid].h1 == a && idx[mid].h2 < b)) lo = mid + 1; else hi = mid; }
        return lo < (long)idx.size() && idx[lo].h1 == a && idx[lo].h2 == b ? idx[lo].arr : -1;
    }
    size_t bytes() const { return idx.size() * sizeof(NewIdx) + fp.size() * 17; }
};

// absorb one chunk's new members (its pool) into the barrier's: the chunk's own dedup (equal hashes compare codes),
// the lookup in the earlier chunks' (fingerprints compared), the ORACLE of the fresh ones, their records stored
inline void absorb_chunk(Pool &cp, NewMembers &NM, HGraphs &G, int L, int hmode, const Table &LT, OpenStats &st,
                         device_vector<ull> &cnt, device_vector<int> &collide)
{
    if (cp.e.empty()) return;
    psort(cp.e, [](const PoolEnt &x, const PoolEnt &y) {
        if (x.h1 != y.h1) return x.h1 < y.h1;
        if (x.h2 != y.h2) return x.h2 < y.h2;
        return x.fib != y.fib ? x.fib < y.fib : x.idx < y.idx; });
    long coll = 0;
    std::vector<long> uq;                       // the chunk's distinct members, by hash
    for (size_t i = 0; i < cp.e.size(); i++) {
#ifndef PL_MUTANT_POOL_NODEDUP
        if (i && cp.e[i].h1 == cp.e[i - 1].h1 && cp.e[i].h2 == cp.e[i - 1].h2) {
            if (memcmp(&cp.code[(size_t)cp.e[i].idx * CODE], &cp.code[(size_t)cp.e[uq.back()].idx * CODE], CODE)) coll++;
            continue;
        }
#endif
        uq.push_back(i);
    }
    long nu = uq.size();
    std::vector<long> seen(nu);
    std::vector<uint64_t> fpu(nu);
    hfor(nu, [&](long j) { const PoolEnt &x = cp.e[uq[j]]; seen[j] = NM.find(x.h1, x.h2); fpu[j] = code_fp(&cp.code[(size_t)x.idx * CODE]); });
    std::vector<long> fr;                       // fresh: not seen in an earlier chunk of the barrier
    for (long j = 0; j < nu; j++) {
#ifndef PL_MUTANT_POOL_NODEDUP
        if (seen[j] >= 0) { if (NM.fp[seen[j]] != fpu[j]) coll++; continue; }
#endif
        fr.push_back(j);
    }
    if (coll) { std::vector<int> c = to_host(collide); c[0] += coll; collide = device_vector<int>(c.begin(), c.end()); }
    long nf = fr.size();
    if (!nf) return;
    std::vector<uint8_t> recs((size_t)nf * REC);
    hfor(nf, [&](long q) { memcpy(&recs[(size_t)q * REC], &cp.rec[(size_t)cp.e[uq[fr[q]]].idx * REC], REC); });
    std::vector<uint8_t> ms; std::vector<int32_t> mv;
    oracle_members(recs, nf, L, hmode, LT, ms, mv, st, cnt);
    long base = NM.n();
    NM.fp.resize(base + nf); NM.stat.resize(base + nf); NM.val.resize(base + nf); NM.ridx.resize(base + nf);
    for (long q = 0; q < nf; q++) {
        const uint8_t *r = &recs[(size_t)q * REC];
        bool nonmap = r[0] == 0 && r[1] == 0xFE, drop = ms[q] == 1 || ms[q] == 2;
        NM.fp[base + q] = fpu[fr[q]]; NM.stat[base + q] = ms[q]; NM.val[base + q] = ms[q] == 3 ? mv[q] : 0;
        NM.ridx[base + q] = (!drop || nonmap) ? G.addrec(r, L) : HGraphs::NOREC;
    }
    // the sorted index: the fresh ones (already in hash order) merged from the back
    long a = NM.idx.size();
    NM.idx.resize(a + nf);
    long i = a - 1, j = nf - 1, w = a + nf - 1;
    auto lt = [](const NewIdx &x, const NewIdx &y) { return x.h1 != y.h1 ? x.h1 < y.h1 : x.h2 < y.h2; };
    while (j >= 0) {
        const PoolEnt &x = cp.e[uq[fr[j]]];
        NewIdx y{x.h1, x.h2, base + j};
        if (i >= 0 && lt(y, NM.idx[i])) NM.idx[w--] = NM.idx[i--];
        else { NM.idx[w--] = y; j--; }
    }
}

// ---------------------------------------------------------------- GR-8d: a barrier's slots as compact rows
// (GR8D_PREREG.md §2) Per slot a 12-byte row: the member's id if it is in G when its chunk is opened, else its arrival
// index among the barrier's new members with the top bit set; |Aut(F, DT)|. One count per fibre. The rows stay in
// memory up to ctl().spill_limit bytes, then go to <ckpt>/open.spill; after the registration they are read back a block
// at a time and the new members' arrival indices mapped to their ids (the ids GR-3's G.find gave: hash order).
#pragma pack(push, 1)
struct SlotRow { uint64_t ref; int32_t a; };
#pragma pack(pop)
static_assert(sizeof(SlotRow) == 12, "a slot row is 12 bytes");
constexpr uint64_t SLOT_NEW = 1ULL << 63;
struct SlotStore {
    std::vector<uint8_t> kind;                  // per fibre
    std::vector<uint32_t> cnt;                  // per fibre: its slots
    PodVec<SlotRow> mem;                        // the rows not yet spilled
    FILE *f = nullptr; std::string path;
    long n = 0, nfile = 0, rpos = 0;            // rows in all; rows in the file; rows read back
    ~SlotStore() { if (f) { fclose(f); unlink(path.c_str()); } }
    void push(const SlotRow *r, long m)
    {
        size_t at = mem.size();
        mem.resize(at + m);
        memcpy(&mem[at], r, (size_t)m * sizeof(SlotRow));
        n += m;
        if (!ctl().spill_dir.empty() && mem.size() * sizeof(SlotRow) > ctl().spill_limit) spill();
    }
    void spill()
    {
        if (!f) { path = ctl().spill_dir + "/open.spill"; f = open_or_die(path, "w+b"); }
        if (mem.size() && fwrite(mem.data(), sizeof(SlotRow), mem.size(), f) != mem.size()) { perror("open.spill"); exit(3); }
        nfile += mem.size();
        mem.release();
    }
    // after the chunks: the rest to the file if there is one, then read from the start
    void seal() { if (f) { spill(); fflush(f); rewind(f); } }
    // the next m rows, in order
    void next(long m, std::vector<SlotRow> &out)
    {
        out.resize(m);
        if (!m) return;
        if (f) {
            if (fread(out.data(), sizeof(SlotRow), m, f) != (size_t)m) { fprintf(stderr, "refusal: open.spill is short\n"); exit(3); }
        } else
            memcpy(out.data(), &mem[rpos], (size_t)m * sizeof(SlotRow));
        rpos += m;
    }
    size_t bytes() const { return mem.size() * sizeof(SlotRow) + cnt.size() * 4 + kind.size(); }
};

// ---------------------------------------------------------------- open a set of requests (one barrier, chunked)
// Opens every request; registers the barrier's new members (ORACLE'd by the flat ORACLE, ids in hash order) in G;
// appends one record per non-residue fibre to the stream and the active set. With `dry`, registers nothing and
// returns each fibre's number of distinct members (d0's {parent}-only test).
inline OpenStats open_requests(Requests &R, int L, int hmode, const Table &LT, HGraphs &G, const Prev &P, const HR0 &T,
                               Stream *SR, Active *A, int barrier, device_vector<ull> &cnt, device_vector<int> &collide,
                               std::vector<int> *dry = nullptr, const char *pass = "open")
{
    OpenStats st;
    long NF = R.n;
    st.records = NF;
    if (dry) dry->assign(NF, 0);
    if (NF == 0) return st;
    clog().call(pass);
    SlotStore ss;
    NewMembers NM;
    if (!dry) { ss.kind.reserve(NF); ss.cnt.assign(NF, 0); }
    long per = (long)REC + 64 + 8 * 560;
    for (long a = 0; a < NF;) {
        long b = std::min(NF, a + chunk_items(per));
        Pool cp;
        OpenOut oo;                                       // GR-8d: this chunk's slots only
        Requests Rc;                                      // GR-8d: this chunk's requests (the set may have spilled)
        std::vector<int> dc;
        R.load(a, b, Rc);
        if (dry) dc.assign(b - a, 0);
        while (!open_chunk(Rc, 0, b - a, L, hmode, G, P, T, oo, dry ? nullptr : &cp, st, cnt, collide, dry ? &dc : nullptr)) {
            clog().split(pass);
            b = a + std::max(1L, (b - a) / 2);
            cp = Pool();
            oo = OpenOut();
            R.load(a, b, Rc);
            if (dry) dc.assign(b - a, 0);
        }
        if (dry) for (long i = 0; i < b - a; i++) (*dry)[a + i] = dc[i];
        for (auto &x : oo.sf) x += a;                     // (chunk-local fibres -> the barrier's)
        if (!dry) {
            absorb_chunk(cp, NM, G, L, hmode, LT, st, cnt, collide);
            // the chunk's slots -> rows: a member in G by its id, a new one by its arrival index
            long m = oo.sf.size();
            std::vector<SlotRow> rows(m);
            std::vector<uint8_t> miss(m, 0);
            hfor(m, [&](long t) {
                long g = G.find(oo.s1[t], oo.s2[t]);
                if (g >= 0) { rows[t].ref = (uint64_t)g; }
                else { long e = NM.find(oo.s1[t], oo.s2[t]); if (e < 0) miss[t] = 1; rows[t].ref = SLOT_NEW | (uint64_t)(e < 0 ? 0 : e); }
                rows[t].a = oo.sa[t]; });
            long lost = 0;
            for (long t = 0; t < m; t++) lost += miss[t];
            if (lost) { fprintf(stderr, "refusal: %ld slots whose member is neither registered nor new\n", lost); exit(3); }
            for (long t = 0; t < m; t++) ss.cnt[oo.sf[t]]++;
            ss.kind.insert(ss.kind.end(), oo.kind.begin(), oo.kind.end());
            ss.push(rows.data(), m);
        }
        clog().chunk(pass, b - a);
        a = b;
        if (!dry) kill_hook("open");
    }
    if (dry) return st;
    long NS = ss.n;
    long nnew = NM.n();
    ss.seal();
    {
        char c[256];
        snprintf(c, sizeof c, "\"requests\": %ld, \"slots\": %ld, \"new_members\": %ld, \"slot_bytes\": %zu, \"spilled\": %ld, "
                              "\"member_bytes\": %zu, \"req_spilled\": %ld, \"spill_bytes\": %ld", NF, NS, nnew, ss.bytes(), ss.nfile, NM.bytes(),
                 R.nfile, ss.nfile * 12 + R.nfile * 48);
        stage_hook("open", c);
    }
    if (nnew) {   // register, ids in hash order
        long base = G.n;
        if (barrier > 32000) { fprintf(stderr, "refusal: barrier %d past the int16 range of born / valued\n", barrier); exit(3); }
        G.resize(base + nnew);
        hfor(nnew, [&](long i) {
            const NewIdx &x = NM.idx[i];
            long g = base + i, e = x.arr;
            int s = NM.stat[e];
            G.h1[g] = x.h1; G.h2[g] = x.h2; G.ridx[g] = NM.ridx[e];
            G.stat[g] = (uint8_t)s; G.dropped[g] = s == 1 || s == 2; G.known[g] = s != 0; G.val[g] = s == 3 ? NM.val[e] : 0;
            G.dispatched[g] = 0; G.born[g] = (int16_t)barrier; G.valued[g] = (int16_t)(s != 0 ? barrier : -1);
        });
        // the order: the new ids (already in hash order) merged from the back
        auto lt = [&](long x, long y) { return G.h1[x] != G.h1[y] ? G.h1[x] < G.h1[y] : (G.h2[x] != G.h2[y] ? G.h2[x] < G.h2[y] : x < y); };
        long a = G.order.size();
        G.order.resize(a + nnew);
        long i = a - 1, j = nnew - 1, w = a + nnew - 1;
        while (j >= 0) {
            long y = base + j;
            if (i >= 0 && lt(y, G.order[i])) G.order[w--] = G.order[i--];
            else { G.order[w--] = y; j--; }
        }
        for (long q = 0; q < nnew; q++) { int s = NM.stat[q]; if (s == 1 || s == 2) st.new_dropped++; else if (s == 3) st.new_inherit_nz++; else st.new_unknown++; }
        st.new_graphs = nnew;
    }
    PodVec<int64_t> nm2id;                               // GR-8d: a new member's arrival index -> its id
    nm2id.resize(nnew);
    hfor(nnew, [&](long i) { nm2id[NM.idx[i].arr] = G.n - nnew + i; });
    NM = NewMembers();
    {
        char c[64];
        snprintf(c, sizeof c, "\"new_graphs\": %ld", nnew);
        stage_hook("register", c);
    }
    // records: per non-residue fibre in request order, its slots -> (graph id, |Aut(F, DT)|), a block of fibres at a time
    // (GR-8d: the rows read back in order; a new member's arrival index mapped to its id)
    if (ss.cnt.size() != (size_t)NF || ss.kind.size() != (size_t)NF) { fprintf(stderr, "refusal: the slot store holds %zu fibres of %ld\n", ss.cnt.size(), NF); exit(3); }
    bool streamed = A->gid.size() + NS > (size_t)ctl().solve_stream_terms;   // GR-8d: the records stay in the stream
    if (streamed) st.stream_p0 = SR->bytes; else A->reserve_more(NF, NS);
    std::vector<SlotRow> rb;
    std::vector<long> sg;
    std::vector<int> sa;
    long t = 0;
    Requests Rb;                                          // GR-8d: the block's requests (the set may have spilled)
    for (long f0 = 0; f0 < NF;) {
        long f1 = f0, nb = 0;
        while (f1 < NF && nb < (1L << 22)) { nb += ss.cnt[f1]; f1++; }
        ss.next(nb, rb);
        R.load(f0, f1, Rb);
        sg.resize(nb); sa.resize(nb);
        hfor(nb, [&](long q) {
            uint64_t r = rb[q].ref;
            sg[q] = (r & SLOT_NEW) ? nm2id[(long)(r & ~SLOT_NEW)] : (long)r;
            sa[q] = rb[q].a; });
        long u = 0;
        for (long f = f0; f < f1; f++) {
            long u0 = u;
            u += ss.cnt[f];
            if (ss.kind[f] == 2 || ss.kind[f] == 9) continue;         // residue: no equation (counted)
            long r = f - f0;
            long p = SR->append((int32_t)(u - u0), Rb.rhsV[r], Rb.sym[r], Rb.k1[r], Rb.k2[r], barrier, &sg[u0], &sa[u0]);
            if (streamed) st.stream_records++;
            else A->push(p, Rb.rhsV[r], Rb.sym[r], Rb.k1[r], Rb.k2[r], &sg[u0], &sa[u0], (int)(u - u0));
        }
        t += nb;
        f0 = f1;
    }
    if (t != NS) { fprintf(stderr, "refusal: %ld slot rows read back of %ld\n", t, NS); exit(3); }
    SR->sync();
    {
        char c[128];
        snprintf(c, sizeof c, "\"records\": %ld, \"active_records\": %ld, \"active_terms\": %zu", NF, A->n(), A->gid.size());
        stage_hook("records", c);
    }
    kill_hook("stream");
    return st;
}

// ---------------------------------------------------------------- solve: the substitution fixpoint over the active set
struct SolveStats { long valued = 0, new_nz = 0, unbalanced = 0, conflicts = 0, guards = 0, blocked = 0; };

// GR-8d (GR8D_PREREG.md §3): the solve of a barrier whose records stay in the record stream. Blocks of records -- the
// active set's parked records first, then this barrier's from the stream in order -- each solved by the in-memory
// fixpoint over its own members (gathered from G, written back to G at once), in passes until a pass values nothing;
// then one more pass counts the unbalanced records and rebuilds the active set in the in-memory solve's order. The
// substitution closure is unique, so the values, the counts and the parked set are the in-memory solve's. Fail-closed:
// a guard or an overflow (none at L <= 12) refuses, as the per-block hand-off would not see the whole system.
struct RecBlock {
    std::vector<long> off{0}, pos, gid;
    std::vector<int> a, rden;
    std::vector<int64_t> rhsV;
    std::vector<uint64_t> k1, k2;
    long n() const { return pos.size(); }
    void clear() { off.assign(1, 0); pos.clear(); gid.clear(); a.clear(); rden.clear(); rhsV.clear(); k1.clear(); k2.clear(); }
};

// read stream records from byte `p` until `end` or until the block's estimated solve memory reaches `max_bytes`
// (~112 B per record: the block, the equation arrays, the fixpoint's per-equation temporaries; ~72 B per term: the
// block, the local members, the fixpoint's per-term temporaries, a member's state); returns the next position
inline long read_rec_block(FILE *f, long p, long end, size_t max_bytes, RecBlock &B)
{
    B.clear();
    if (fseek(f, p, SEEK_SET)) { fprintf(stderr, "refusal: the stream cannot be read at %ld\n", p); exit(3); }
    std::vector<uint8_t> t;
    while (p < end && B.pos.size() * 112 + B.gid.size() * 72 < max_bytes) {
        uint8_t h[36];
        if (fread(h, 1, 36, f) != 36) { fprintf(stderr, "refusal: a stream record unreadable at %ld\n", p); exit(3); }
        int32_t nt, rden; int64_t rhsV; uint64_t k1, k2;
        memcpy(&nt, h, 4); memcpy(&rhsV, h + 4, 8); memcpy(&rden, h + 12, 4); memcpy(&k1, h + 16, 8); memcpy(&k2, h + 24, 8);
        t.resize((size_t)nt * 12);
        if (nt && fread(t.data(), 12, nt, f) != (size_t)nt) { fprintf(stderr, "refusal: a stream record truncated at %ld\n", p); exit(3); }
        B.pos.push_back(p); B.rhsV.push_back(rhsV); B.rden.push_back(rden); B.k1.push_back(k1); B.k2.push_back(k2);
        for (int q = 0; q < nt; q++) { int64_t g; int32_t w; memcpy(&g, &t[(size_t)q * 12], 8); memcpy(&w, &t[(size_t)q * 12 + 8], 4); B.gid.push_back(g); B.a.push_back(w); }
        B.off.push_back(B.gid.size());
        p += 36 + 12L * nt;
    }
    return p;
}

// one block through the fixpoint; newly known members written to G. `last`: count the unbalanced and the parked ones.
inline long solve_block(const long *off, long ne, const long *gid, const int *a, const int64_t *rhsV, const int *rden,
                        HGraphs &G, int barrier, SolveStats &st, bool last, std::vector<uint8_t> *nu)
{
    if (ne == 0) return 0;
    long NT = off[ne];
    long NW = (G.n + 63) / 64;
    std::vector<uint64_t> bits(NW, 0);
    hfor(NT, [&](long t) { long g = gid[t]; __atomic_fetch_or(&bits[g >> 6], 1ULL << (g & 63), __ATOMIC_RELAXED); });
    std::vector<long> rank(NW + 1, 0);
    for (long w = 0; w < NW; w++) rank[w + 1] = rank[w] + __builtin_popcountll(bits[w]);
    long NL = rank[NW];
    std::vector<long> mem(NL);
    hfor(NW, [&](long w) { uint64_t b = bits[w]; long r = rank[w]; while (b) { mem[r++] = w * 64 + __builtin_ctzll(b); b &= b - 1; } });
    std::vector<int> tl(NT);
    hfor(NT, [&](long t) { long g = gid[t]; tl[t] = (int)(rank[g >> 6] + __builtin_popcountll(bits[g >> 6] & ((1ULL << (g & 63)) - 1))); });
    std::vector<uint8_t> k0(NL); std::vector<int32_t> v0(NL);
    hfor(NL, [&](long m) { k0[m] = G.known[mem[m]]; v0[m] = G.val[mem[m]]; });
    EqSys E;
    E.ne = ne;
    E.off = device_vector<long>(off, off + ne + 1);
    E.mem = device_vector<int>(tl.begin(), tl.end());
    E.den = device_vector<int>(a, a + NT);
    E.rhsV = device_vector<int64_t>(rhsV, rhsV + ne);
    E.rden = device_vector<int>(rden, rden + ne);
    E.skip.assign(ne, 0);
    device_vector<uint8_t> known(k0.begin(), k0.end()), detr(NL, 0);
    device_vector<int32_t> val(v0.begin(), v0.end());
    FixStats fx = fixpoint(E, NL, known, val, detr, 1 << 20);
    dev_sample();
    if (fx.pass_limit) { fprintf(stderr, "refusal: the fixpoint hit its pass limit\n"); exit(3); }
    if (fx.guard_equations || fx.overflow_equations || fx.exact_side_members) {
        fprintf(stderr, "refusal: a guard (%ld) or an overflow (%ld) in the streamed solve: solve this barrier in memory "
                        "(--solve-stream=<more terms>)\n", (long)fx.guard_equations, (long)fx.overflow_equations);
        exit(3);
    }
    if (fx.proposal_conflict) st.conflicts = 1;
    std::vector<uint8_t> k1 = to_host(known); std::vector<int32_t> v1 = to_host(val);
    long added = 0;
    for (long m = 0; m < NL; m++) {
        if (k0[m] || !k1[m]) continue;
        long g = mem[m];
        G.known[g] = 1; G.val[g] = v1[m]; G.valued[g] = barrier;
        st.valued++; added++;
        if (v1[m] != 0 && !G.dropped[g]) st.new_nz++;
    }
    if (last) {
        st.unbalanced += fx.unbalanced + fx.host_unbalanced;
        nu->assign(ne, 0);
        hfor(ne, [&](long e) {
            std::vector<long> u;
            for (long q = off[e]; q < off[e + 1]; q++) if (!G.known[gid[q]]) u.push_back(gid[q]);
            std::sort(u.begin(), u.end());
            (*nu)[e] = (uint8_t)std::min<long>(2, std::unique(u.begin(), u.end()) - u.begin()); });
    }
    return added;
}

inline SolveStats solve_streamed(Active &A, HGraphs &G, int barrier, Stream &SR, long p0, long nrec)
{
    SolveStats st;
    SR.sync();
    FILE *f = open_or_die(SR.path, "rb");
    long end = SR.bytes;
    size_t blk = ctl().solve_block_bytes ? ctl().solve_block_bytes : clog().budget;
    RecBlock B;
    std::vector<uint8_t> nu;
    Active out;
    // passes until one values nothing, then the counting pass
    long valued_total = 0;
    for (int final = 0; final < 2;) {
        bool last = final == 1;
        long added = 0;
        SolveStats ps;
        added += solve_block(A.off.data(), A.n(), A.gid.data(), A.a.data(), A.rhsV.data(), A.rden.data(), G, barrier, ps, last, &nu);
        if (last) {
            for (long e = 0; e < A.n(); e++) {
                if (nu[e] >= 2) st.blocked++;
                if (nu[e] >= 1) out.push(A.pos[e], A.rhsV[e], A.rden[e], A.k1[e], A.k2[e], &A.gid[A.off[e]], &A.a[A.off[e]], (int)(A.off[e + 1] - A.off[e]));
            }
        }
        long seen = 0;
        for (long p = p0; p < end;) {
            p = read_rec_block(f, p, end, blk, B);
            seen += B.n();
            added += solve_block(B.off.data(), B.n(), B.gid.data(), B.a.data(), B.rhsV.data(), B.rden.data(), G, barrier, ps, last, &nu);
            if (last)
                for (long e = 0; e < B.n(); e++) {
                    if (nu[e] >= 2) st.blocked++;
                    if (nu[e] >= 1) out.push(B.pos[e], B.rhsV[e], B.rden[e], B.k1[e], B.k2[e], &B.gid[B.off[e]], &B.a[B.off[e]], (int)(B.off[e + 1] - B.off[e]));
                }
        }
        if (seen != nrec) { fprintf(stderr, "refusal: the streamed solve read %ld records of %ld\n", seen, nrec); exit(3); }
        valued_total += ps.valued; st.new_nz += ps.new_nz;
        if (ps.conflicts) st.conflicts = 1;
        if (last) st.unbalanced = ps.unbalanced;
        if (last) break;
        if (added == 0) final = 1;
    }
    st.valued = valued_total;
    fclose(f);
    A = std::move(out);
    return st;
}

inline SolveStats solve_active(Active &A, HGraphs &G, int barrier)
{
    SolveStats st;
    long NE = A.n(), NT = A.gid.size();
    if (NE == 0) return st;
    // GR-8d (GR8D_PREREG.md §3): the distinct members through a bitmap over the graphs and each term's local index by a
    // rank in it (no sorted copy of the terms); the fixpoint's arrays built once and the active set's terms released;
    // the next active set rebuilt from them. The members are in id order, as the sorted unique list was.
    long NW = (G.n + 63) / 64;
    std::vector<uint64_t> bits(NW, 0);
    hfor(NT, [&](long t) { long g = A.gid[t]; __atomic_fetch_or(&bits[g >> 6], 1ULL << (g & 63), __ATOMIC_RELAXED); });
    std::vector<long> rank(NW + 1, 0);
    for (long w = 0; w < NW; w++) rank[w + 1] = rank[w] + __builtin_popcountll(bits[w]);
    long NL = rank[NW];
    std::vector<long> mem(NL);
    hfor(NW, [&](long w) { uint64_t b = bits[w]; long r = rank[w]; while (b) { mem[r++] = w * 64 + __builtin_ctzll(b); b &= b - 1; } });
    auto local = [&](long g) { return (int)(rank[g >> 6] + __builtin_popcountll(bits[g >> 6] & ((1ULL << (g & 63)) - 1))); };
    std::vector<uint8_t> k0(NL); std::vector<int32_t> v0(NL);
    hfor(NL, [&](long m) { k0[m] = G.known[mem[m]]; v0[m] = G.val[mem[m]]; });
    EqSys E;
    E.ne = NE;
    E.off = device_vector<long>(A.off.begin(), A.off.end());
    E.mem = device_vector<int>(NT);
    E.den = device_vector<int>(A.a.begin(), A.a.end());
#ifdef __CUDACC__
    {
        std::vector<int> tl(NT);
        hfor(NT, [&](long t) { tl[t] = local(A.gid[t]); });
        thrust::copy(tl.begin(), tl.end(), E.mem.begin());
    }
#else
    { int *tm = RAW(E.mem); hfor(NT, [&](long t) { tm[t] = local(A.gid[t]); }); }
#endif
    std::vector<long>().swap(A.gid); std::vector<int>().swap(A.a);
    std::vector<uint64_t>().swap(bits); std::vector<long>().swap(rank);
    E.rhsV = device_vector<int64_t>(A.rhsV.begin(), A.rhsV.end());
    E.rden = device_vector<int>(A.rden.begin(), A.rden.end());
    E.skip.assign(NE, 0);
    device_vector<uint8_t> known(k0.begin(), k0.end()), detr(NL, 0);
    device_vector<int32_t> val(v0.begin(), v0.end());
    FixStats fx = fixpoint(E, NL, known, val, detr, 1 << 20);
    dev_sample();
    if (fx.pass_limit) { fprintf(stderr, "refusal: the fixpoint hit its pass limit\n"); exit(3); }
    st.unbalanced = fx.unbalanced + fx.host_unbalanced; st.conflicts = fx.proposal_conflict; st.guards = fx.guard_equations + fx.overflow_equations;
    if (fx.exact_side_members) { fprintf(stderr, "a non-dyadic value (exact side table) -- not supported past GR-0's hand-off\n"); exit(3); }
    std::vector<uint8_t> k1 = to_host(known); std::vector<int32_t> v1 = to_host(val);
    for (long m = 0; m < NL; m++) {
        if (k0[m] || !k1[m]) continue;
        long g = mem[m];
        G.known[g] = 1; G.val[g] = v1[m]; G.valued[g] = barrier;
        st.valued++;
        if (v1[m] != 0 && !G.dropped[g]) st.new_nz++;
    }
    // the active set keeps the records with an unvalued member; blocked: >= 2 distinct unvalued members
#ifdef __CUDACC__
    std::vector<int> hm = to_host(E.mem), hd = to_host(E.den);
    const int *tm = hm.data(), *td = hd.data();
#else
    const int *tm = RAW(E.mem), *td = RAW(E.den);
#endif
    std::vector<int> nu(NE);
    hfor(NE, [&](long e) {
        std::vector<long> u;
        for (long q = A.off[e]; q < A.off[e + 1]; q++) if (!G.known[mem[tm[q]]]) u.push_back(mem[tm[q]]);
        std::sort(u.begin(), u.end());
        nu[e] = (int)(std::unique(u.begin(), u.end()) - u.begin()); });
    Active B;
    std::vector<long> gb;
    for (long e = 0; e < NE; e++) {
        if (nu[e] >= 2) st.blocked++;
        if (nu[e] >= 1) {
            long q0 = A.off[e], q1 = A.off[e + 1];
            gb.resize(q1 - q0);
            for (long q = q0; q < q1; q++) gb[q - q0] = mem[tm[q]];
            B.push(A.pos[e], A.rhsV[e], A.rden[e], A.k1[e], A.k2[e], gb.data(), &td[q0], (int)(q1 - q0));
        }
    }
    A = std::move(B);
    return st;
}
