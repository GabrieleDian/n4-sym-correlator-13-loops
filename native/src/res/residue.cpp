// gpu_rewrite GR-3b: the five modes of harness/residue.py natively (residue.h), behind res_api.h.
#include "residue.h"
#include "res_api.h"
#include "sha256.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace res {

static void put_u32(std::vector<uint8_t> &o, uint32_t x) { for (int k = 0; k < 4; k++) o.push_back((uint8_t)(x >> (8 * k))); }

// loop_<L>.idx (scripts/packed_input.build_index): PKIDX001 | u64 loop | u64 n | sha256 (32) | n sorted digests | n
// u64 rows; mapped read-only, binary-searched
struct Idx {
    int loop = -1; long n = 0; const uint8_t *dig = nullptr, *rows = nullptr; size_t len = 0; void *map = nullptr;
};
static Idx g_idx;

static void open_idx(const Ctx &c, int L)
{
    if (g_idx.loop == L) return;
    std::string p = c.packed_dir + "/loop_" + std::to_string(L) + ".idx";
    int fd = open(p.c_str(), O_RDONLY);
    if (fd < 0) throw ResError("cannot open " + p);
    struct stat st;
    fstat(fd, &st);
    void *m = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) throw ResError("cannot map " + p);
    const uint8_t *b = (const uint8_t *)m;
    uint64_t loop, n;
    if (st.st_size < 56 || memcmp(b, "PKIDX001", 8)) throw ResError("not a PKIDX001 file: " + p);
    memcpy(&loop, b + 8, 8); memcpy(&n, b + 16, 8);
    if ((int)loop != L || (size_t)st.st_size != 56 + 24 * n) throw ResError("a malformed index " + p);
    // GR-7 (GR7_PREREG.md §2d, the GR-3b review's finding 7): the digests strictly increasing, and the header's sha256
    // = the sha256 of the digest region of the packed file beside it (PKLOOP02 or PKLNZ001), as PackedIndex checks
    for (uint64_t i = 1; i < n; i++)
        if (memcmp(b + 56 + 16 * (i - 1), b + 56 + 16 * i, 16) >= 0)
            throw ResError(p + ": the digests are not strictly increasing at row " + std::to_string(i));
    {
        std::string pk = c.packed_dir + "/loop_" + std::to_string(L) + ".pkl0";
        int pf = open(pk.c_str(), O_RDONLY);
        if (pf < 0) throw ResError("cannot open " + pk + " (the packed file " + p + " is bound to)");
        struct stat ps;
        fstat(pf, &ps);
        void *pm = mmap(nullptr, ps.st_size, PROT_READ, MAP_PRIVATE, pf, 0);
        close(pf);
        if (pm == MAP_FAILED) throw ResError("cannot map " + pk);
        const uint8_t *q = (const uint8_t *)pm;
        uint64_t ql = 0, qn = 0, sz[6] = {0, 0, 0, 0, 0, 0}, tot = 72;
        bool ok = ps.st_size >= 72 && (!memcmp(q, "PKLOOP02", 8) || !memcmp(q, "PKLNZ001", 8));
        if (ok) {
            memcpy(&ql, q + 8, 8); memcpy(&qn, q + 16, 8); memcpy(sz, q + 24, 48);
            for (int k = 0; k < 6; k++) tot += sz[k];
            ok = (int)ql == L && qn == n && tot == (uint64_t)ps.st_size && sz[3] == 16 * n;
        }
        uint8_t dsha[32];
        if (ok) sha256(q + 72 + sz[0] + sz[1] + sz[2], sz[3], dsha);
        munmap(pm, ps.st_size);
        if (!ok) throw ResError(pk + ": not a packed loop-" + std::to_string(L) + " file of " + std::to_string(n) + " rows");
        if (memcmp(dsha, b + 24, 32)) throw ResError(p + " is not bound to " + pk + " (the digest region's sha256 differs)");
    }
    if (g_idx.map) munmap(g_idx.map, g_idx.len);
    g_idx = {L, (long)n, b + 56, b + 56 + 16 * n, (size_t)st.st_size, m};
}

static int64_t idx_find(const uint8_t *d)
{
    long lo = 0, hi = g_idx.n;
    while (lo < hi) {
        long mid = (lo + hi) / 2;
        int c = memcmp(g_idx.dig + 16 * mid, d, 16);
        if (c == 0) { int64_t r; memcpy(&r, g_idx.rows + 8 * mid, 8); return r; }
        if (c < 0) lo = mid + 1; else hi = mid;
    }
    return -1;
}

std::vector<uint8_t> run_mode(const std::string &mode, int L, const std::vector<uint8_t> &in, Ctx &c)
{
    std::vector<uint8_t> out;
    if (mode == "pairs") {
        if (in.size() % 196) throw ResError("a residue-pairs input of " + std::to_string(in.size()) + " bytes");
        for (size_t o = 0; o < in.size(); o += 196) {
            const uint8_t *r = &in[o];
            if (is_nonmap_rec(r)) throw ResError("residue pairs come from map graphs only; a non-map driver goes through survey_mode");
            MG F = rec_to_fg(r);
            int kind;
            std::vector<uint8_t> x = resolve(F, r[192] + 1, r[193] + 1, r[194] + 1, r[195] + 1, L, c, &kind);
            if (kind == 1) throw ResError("a residue pair whose image is sideways with a 3-connected H0: the GPU keys it");
            out.insert(out.end(), x.begin(), x.end());
        }
    } else if (mode == "walk") {
        if (in.size() % 196) throw ResError("a walk input of " + std::to_string(in.size()) + " bytes");
        for (size_t o = 0; o < in.size(); o += 196) {
            const uint8_t *r = &in[o];
            MG F = is_nonmap_rec(r) ? nonmap_fg(r) : rec_to_fg(r);
            std::vector<uint8_t> x = walk_payload(F, r[192] + 1, r[193] + 1, r[194] + 1, r[195] + 1, L, c);
            out.insert(out.end(), x.begin(), x.end());
        }
    } else if (mode == "survey") {
        if (in.size() % REC) throw ResError("a survey input of " + std::to_string(in.size()) + " bytes");
        for (size_t o = 0; o < in.size(); o += REC) {
            MG F = nonmap_fg(&in[o]);
            std::vector<Orbit> orbs = dt_orbits(F);
            put_u32(out, (uint32_t)orbs.size());
            for (auto &ob : orbs) {
                out.push_back((uint8_t)(ob.u - 1)); out.push_back((uint8_t)(ob.v - 1));
                out.push_back((uint8_t)(ob.w1 - 1)); out.push_back((uint8_t)(ob.w2 - 1));
                if (ob.sym > 65535) throw ResError("a symmetry factor beyond u16");
                out.push_back((uint8_t)ob.sym); out.push_back((uint8_t)(ob.sym >> 8));
                std::vector<uint8_t> x = resolve(F, ob.u, ob.v, ob.w1, ob.w2, L, c);
                out.insert(out.end(), x.begin(), x.end());
            }
        }
    } else if (mode == "index") {
        if (in.size() % 16) throw ResError("an index input of " + std::to_string(in.size()) + " bytes");
        if (!in.empty()) open_idx(c, L);
        for (size_t o = 0; o < in.size(); o += 16) {
            int64_t r = idx_find(&in[o]);
            for (int k = 0; k < 8; k++) out.push_back((uint8_t)((uint64_t)r >> (8 * k)));
        }
    } else if (mode == "oracle") {
        if (in.size() % REC) throw ResError("an oracle input of " + std::to_string(in.size()) + " bytes");
        for (size_t o = 0; o < in.size(); o += REC) {
            auto st = oracle_of(rec_to_fg(&in[o]), L, c);
            int32_t V = st.first == 255 ? 0 : st.second;
            out.push_back((uint8_t)st.first);
            for (int k = 0; k < 4; k++) out.push_back((uint8_t)((uint32_t)V >> (8 * k)));
        }
    } else throw ResError("unknown residue mode " + mode);
    return out;
}

}  // namespace res

static res::Ctx g_ctx;

void res_configure(const std::string &nzprev_path, const std::string &packed_dir)
{
    g_ctx.nzprev_path = nzprev_path;
    if (!packed_dir.empty()) g_ctx.packed_dir = packed_dir;
    g_ctx.nz_loop = -1;
}

bool res_native(const char *mode, int L, const std::vector<uint8_t> &in, std::vector<uint8_t> &out, std::string &err)
{
    try {
        out = res::run_mode(mode ? mode : "pairs", L, in, g_ctx);
        return true;
    } catch (std::exception &e) {
        err = e.what();
        return false;
    }
}
