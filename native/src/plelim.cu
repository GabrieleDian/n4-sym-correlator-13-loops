// gpu_rewrite GR-8i (GR8I_PREREG.md §2): the elimination off line, read-only on its input (every file opened O_RDONLY
// and mapped PROT_READ; nothing is written beside it, no lock is taken or touched).
//   plelim ckpt <run dir> <out> [--ref]
//       the active records of <run dir>/ckpt/ckpt.bin, the values and the identities from the checkpoint and graphs.seg
//   plelim hide <run dir> <k> <seed> <out> [--ref]
//       a finished run's whole stream (its checkpoint at the outputs): a seeded search hides k valued graphs -- it starts
//       at a random record and adds the members of a random record holding a hidden graph until k are hidden; the rows
//       are the records with a hidden member (the elimination keeps those with >= 2), the rest substituted
// Writes <out>.json (the counters, the routes, the walls) and <out>.pub (int64 graph id, int32 V, by id); with --ref also
// eliminate_ref's result (<out>.ref.pub) and the comparison; in hide mode every published value against the truth.
#include "ckpt.h"
#include <random>
#include <sys/stat.h>

struct RoMap { const uint8_t *p = nullptr; size_t n = 0; };
static RoMap map_ro(const std::string &path)
{
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { perror(path.c_str()); exit(2); }
    struct stat sb;
    if (fstat(fd, &sb)) { perror(path.c_str()); exit(2); }
    void *p = nullptr;
    if (sb.st_size) {
        p = mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { perror("mmap"); exit(2); }
    }
    close(fd);
    return {(const uint8_t *)p, (size_t)sb.st_size};
}
template <class T> static T rd(const uint8_t *p) { T x; memcpy(&x, p, sizeof x); return x; }

static void write_pub(const std::string &path, const std::vector<std::pair<long, int32_t>> &pub)
{
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) { perror(path.c_str()); exit(2); }
    for (auto &x : pub) { int64_t g = x.first; fwrite(&g, 8, 1, f); fwrite(&x.second, 4, 1, f); }
    fclose(f);
}
static std::string stats_json(const ElimOut &o)
{
    char b[1024];
    snprintf(b, sizeof b, "{\"rows\": %ld, \"pivots\": %ld, \"published\": %ld, \"empty\": %ld, \"inconsistent\": %ld, "
                          "\"unknowns\": %ld, \"components\": %ld, \"parameters\": %ld, \"route_c\": [%ld, %ld], "
                          "\"route_c1\": [%ld, %ld], \"route_d\": [%ld, %ld], \"refusal_kind\": \"%s\", \"refusal\": \"%s\", "
                          "\"wall_s\": %.3f}",
             o.st.rows, o.st.pivots, o.st.published, o.st.empty, o.st.inconsistent, o.unknowns, o.comps, o.params,
             o.route[0], o.route_unk[0], o.route[1], o.route_unk[1], o.route[2], o.route_unk[2], o.kind.c_str(),
             o.refusal.c_str(), o.wall);
    return b;
}
static bool same(const ElimOut &x, const ElimOut &y) { return elim_same(x, y); }

struct Ckpt {
    RoMap ck, gs;
    CkptHead h;
    long n = 0, H = sizeof(CkptHead);
    bool known(long g) const { return ck.p[H + g] != 0; }
    int32_t val(long g) const { return rd<int32_t>(ck.p + H + n + 4 * g); }
    uint64_t h1(long g) const { return rd<uint64_t>(gs.p + (size_t)g * GSEG_ROW); }
    uint64_t h2(long g) const { return rd<uint64_t>(gs.p + (size_t)g * GSEG_ROW + 8); }
};
static void open_ckpt(const std::string &dir, Ckpt &C)
{
    C.ck = map_ro(dir + "/ckpt/ckpt.bin");
    if (C.ck.n < sizeof(CkptHead) + 16) { fprintf(stderr, "plelim: ckpt.bin too short\n"); exit(2); }
    uint8_t tr[16];
    res::blake2b(C.ck.p, C.ck.n - 16, tr, 16);
    if (memcmp(tr, C.ck.p + C.ck.n - 16, 16)) { fprintf(stderr, "plelim: ckpt.bin fails its integrity check\n"); exit(2); }
    memcpy(&C.h, C.ck.p, sizeof C.h);
    if (memcmp(C.h.magic, CKPT_MAGIC, 8)) { fprintf(stderr, "plelim: ckpt.bin has another format\n"); exit(2); }
    C.n = C.h.n_graphs;
    size_t need = sizeof(CkptHead) + (size_t)C.n * 8 + (C.h.t_n + 7) / 8 + (size_t)C.h.n_active * 8 + 16;
    if (C.ck.n != need) { fprintf(stderr, "plelim: ckpt.bin has %zu bytes, its header implies %zu\n", C.ck.n, need); exit(2); }
    C.gs = map_ro(dir + "/ckpt/graphs.seg");
    if (C.gs.n < (size_t)C.n * GSEG_ROW) { fprintf(stderr, "plelim: graphs.seg shorter than the checkpoint's graphs\n"); exit(2); }
}
// the records at `pos` of the stream, into A (parallel; A's order = pos's)
static void load_records(const RoMap &st, const std::vector<long> &pos, Active &A)
{
    long na = pos.size();
    std::vector<int32_t> nt(na);
    hfor(na, [&](long e) { nt[e] = rd<int32_t>(st.p + pos[e]); });
    A.off.assign(na + 1, 0);
    for (long e = 0; e < na; e++) A.off[e + 1] = A.off[e] + nt[e];
    A.pos = pos; A.rhsV.resize(na); A.rden.resize(na); A.k1.resize(na); A.k2.resize(na);
    A.gid.resize(A.off[na]); A.a.resize(A.off[na]);
    hfor(na, [&](long e) {
        const uint8_t *p = st.p + pos[e];
        A.rhsV[e] = rd<int64_t>(p + 4); A.rden[e] = rd<int32_t>(p + 12); A.k1[e] = rd<uint64_t>(p + 16); A.k2[e] = rd<uint64_t>(p + 24);
        for (int t = 0; t < nt[e]; t++) { A.gid[A.off[e] + t] = rd<int64_t>(p + 36 + 12 * t); A.a[A.off[e] + t] = rd<int32_t>(p + 36 + 12 * t + 8); }
    });
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: plelim ckpt <run dir> <out> [--ref] | plelim hide <run dir> <k> <seed> <out> [--ref]\n");
        return 2;
    }
    std::string mode = argv[1], dir = argv[2];
    bool ref = std::string(argv[argc - 1]) == "--ref";
    double t0 = pl_now();
    Ckpt C;
    open_ckpt(dir, C);
    RoMap st = map_ro(dir + "/ckpt/records.seg");
    if (st.n < (size_t)C.h.rec_bytes) { fprintf(stderr, "plelim: records.seg shorter than recorded\n"); return 2; }
    Active A;
    std::vector<char> hid;
    long k = 0, hidden = 0;
    uint64_t seed = 0;
    std::string out;
    if (mode == "ckpt") {
        out = argv[3];
        long na = C.h.n_active;
        std::vector<long> pos(na);
        memcpy(pos.data(), C.ck.p + sizeof(CkptHead) + (size_t)C.n * 8 + (C.h.t_n + 7) / 8, (size_t)na * 8);
        load_records(st, pos, A);
    } else if (mode == "hide" && argc >= 6) {
        k = atol(argv[3]); seed = strtoull(argv[4], nullptr, 10); out = argv[5];
        // the stream's records in order
        std::vector<long> pos;
        for (long p = 0; p < C.h.rec_bytes;) { pos.push_back(p); p += 36 + 12L * rd<int32_t>(st.p + p); }
        if ((long)pos.size() != C.h.n_records) { fprintf(stderr, "plelim: %zu records in the stream, %ld recorded\n", pos.size(), (long)C.h.n_records); return 2; }
        Active S;
        load_records(st, pos, S);
        // member -> records
        std::vector<long> moff(C.n + 1, 0);
        for (long t = 0; t < (long)S.gid.size(); t++) moff[S.gid[t] + 1]++;
        for (long g = 0; g < C.n; g++) moff[g + 1] += moff[g];
        std::vector<long> mrec(moff[C.n]);
        { std::vector<long> f(moff.begin(), moff.end() - 1);
          for (long e = 0; e < S.n(); e++) for (long t = S.off[e]; t < S.off[e + 1]; t++) mrec[f[S.gid[t]]++] = e; }
        std::mt19937_64 gen(seed);
        hid.assign(C.n, 0);
        std::vector<long> H;
        auto take = [&](long e) {
            for (long t = S.off[e]; t < S.off[e + 1] && (long)H.size() < k; t++) {
                long g = S.gid[t];
                if (!hid[g] && C.known(g)) { hid[g] = 1; H.push_back(g); }
            }
        };
        auto random_record = [&]() { for (;;) { long e = gen() % S.n(); if (S.off[e + 1] - S.off[e] >= 2) return e; } };
        take(random_record());
        for (long tries = 0; (long)H.size() < k; tries++) {
            if (tries % 64 == 63) { take(random_record()); continue; }   // (a closed cluster: a new start)
            long g = H[gen() % H.size()];
            long m = moff[g + 1] - moff[g];
            if (m) take(mrec[moff[g] + gen() % m]);
        }
        hidden = H.size();
        std::vector<char> inA(S.n(), 0);
        for (long g : H) for (long j = moff[g]; j < moff[g + 1]; j++) inA[mrec[j]] = 1;
        std::vector<long> keep;
        for (long e = 0; e < S.n(); e++) if (inA[e]) keep.push_back(pos[e]);
        load_records(st, keep, A);
    } else {
        fprintf(stderr, "plelim: unknown mode %s\n", mode.c_str());
        return 2;
    }
    double t_load = pl_now() - t0;
    auto known = [&](long g) { return C.known(g) && !(hidden && hid[g]); };
    auto vof = [&](long g) { return C.val(g); };
    auto less_id = [&](long x, long y) {
        uint64_t ax = C.h1(x), ay = C.h1(y);
        if (ax != ay) return ax < ay;
        uint64_t bx = C.h2(x), by = C.h2(y);
        return bx != by ? bx < by : x < y;
    };
    printf("plelim %s: %ld graphs, %ld records loaded (%zu terms) | %.1f s\n", mode.c_str(), C.n, A.n(), A.gid.size(), t_load);
    fflush(stdout);
    ElimOut o = eliminate_comp(A, known, vof, less_id);
    printf("  new: rows %ld, pivots %ld, published %ld, empty %ld, inconsistent %ld; %ld unknowns in %ld components, %ld "
           "parameters; routes c %ld (%ld), c' %ld (%ld), d %ld (%ld)%s%s | %.1f s\n", o.st.rows, o.st.pivots, o.st.published,
           o.st.empty, o.st.inconsistent, o.unknowns, o.comps, o.params, o.route[0], o.route_unk[0], o.route[1],
           o.route_unk[1], o.route[2], o.route_unk[2], o.refusal.empty() ? "" : "; REFUSAL ", o.refusal.c_str(), o.wall);
    fflush(stdout);
    write_pub(out + ".pub", o.pub);
    long truth_bad = 0;
    if (hidden) for (auto &x : o.pub) truth_bad += x.second != C.val(x.first);
    std::string j = "{\"programme\": \"gpu_rewrite GR-8i plelim\", \"mode\": \"" + mode + "\", \"dir\": \"" + dir + "\", " +
                    "\"n_graphs\": " + std::to_string(C.n) + ", \"records\": " + std::to_string(A.n()) +
                    ", \"build\": \"" + PL_SOURCE_ID + "\", \"ckpt_build\": \"" + std::string(C.h.build, strnlen(C.h.build, sizeof C.h.build)) +
                    "\", \"load_s\": " + std::to_string(t_load) + ", \"new\": " + stats_json(o);
    if (mode == "hide")
        j += ", \"k\": " + std::to_string(k) + ", \"seed\": " + std::to_string(seed) + ", \"hidden\": " + std::to_string(hidden) +
             ", \"truth_mismatch\": " + std::to_string(truth_bad);
    if (ref) {
        double t1 = pl_now();
        ElimOut r = eliminate_ref(A, known, vof, less_id);
        r.wall = pl_now() - t1;
        write_pub(out + ".ref.pub", r.pub);
        bool eq = same(o, r);
        printf("  ref: rows %ld, pivots %ld, published %ld, empty %ld, inconsistent %ld%s%s | %.1f s -> %s\n", r.st.rows,
               r.st.pivots, r.st.published, r.st.empty, r.st.inconsistent, r.refusal.empty() ? "" : "; REFUSAL ",
               r.refusal.c_str(), r.wall, eq ? "EQUAL" : "DIFFERENT");
        j += ", \"ref\": " + stats_json(r) + ", \"equal_to_ref\": " + (eq ? "true" : "false");
    }
    j += ", \"total_s\": " + std::to_string(pl_now() - t0) + "}\n";
    FILE *f = fopen((out + ".json").c_str(), "w");
    if (!f) { perror(out.c_str()); return 2; }
    fputs(j.c_str(), f);
    fclose(f);
    return 0;
}
