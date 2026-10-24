// gpu_rewrite GR-9 (scientific_log/gpu_rewrite/GR9_PREREG.md): the triangle rule natively and its certification.
// Every triangle orbit of every nonzero loop-L graph and every edge orbit of every nonzero loop-(L-1) graph
// (src/tri.h: production's orbits, shrink / collapse, weights and plain digest), aggregated exactly per site (the image's
// digest):
//   known = sum aut / sym * v over the loop-L pre-images     rhs = sum 2 aut / sym * c over the loop-(L-1) pre-images
//   and over the free families' members (l13 mode): B_L, B_S = sum aut / sym * n, X0 = sum aut / sym * x0
//   A = known + X0 - rhs; a site HOLDS (B = 0, A = 0), is a VIOLATION (B = 0, A != 0) or SEES a parameter (B != 0)
//
//   pltri pub <g3 dir> <out> [--override=<digest hex>:<value>] [--passes=P | --budget-gib=B] [--table] [--terms]
//       loop L from cur.rec / cur.val, loop L-1 from prev.rec / prev.val (GR-3's g3 directories, zero values skipped);
//       --override replaces the value of the one nonzero loop-L graph with that production digest (Amendment 1);
//       --terms writes the terms of every violated equation to the json (violation_terms), one per orbit:
//         side (0: loop L, 1: loop L-1), the record in cur.rec / prev.rec, the pre-image's production digest, aut, sym
//         and its value (the override's for the overridden graph); a loop-L term enters as aut / sym * value, a
//         loop-(L-1) term as 2 aut / sym * value
//   pltri l13 <export dir> <recs.seg> <family.bin> <prev g3 dir> <out> [--passes=P | --budget-gib=B] [--table]
//       loop L from the run's export (nz.bin: h1 h2 V slot; each nonzero graph's record at `slot` in recs.seg; nz.bin
//       and unknown.bin bound by export.json's BLAKE2b-256), the families from family.bin (harness/gr9_prep.py: slot
//       u32, family u8, x0 num / den, n num / den int64, 37 bytes; its slots must be unknown.bin's), loop L-1 from the
//       g3 directory's prev.*
// The key space (the digest's first 32 bits) is cut into P passes, each into S sub-ranges: a pass recomputes every
// image and keeps the contributions of its range (24 bytes each: digest, pre-image, aut, sym; per-thread buffers in
// anonymous memory), each sub-range is sorted and reduced on its own (the values read there), and emitted in order, so the site table is sorted by digest as Python's
// sorted(bytes) sorts it. Lines (sha256 over all of them; --table writes <out>.tsv):
//   pub  digest known rhs nL nLm1                          (harness/gr9_ref.py's table, byte for byte)
//   l13  digest known rhs nL nLm1 B_L B_S X0 nF
// and in l13 mode the family sites (nF > 0) in GR-8l's format, always written to <out>.fam.tsv with their own sha256:
//   digest B_L B_S X0 known rhs nF
// nL, nLm1, nF count the contributing orbits; the json's f1_images_L / f1_images_Lm1 count the ORBITS whose image is F1
// (GR-8j's `kept`), not the distinct F1 images. Rationals as Python's Fraction prints them. <out>.json: the counts, the
// classes, the violations and seeing sites (up to 10^4 each, with their terms), the walls. Exact throughout (Rat,
// __int128): an overflow, a malformed record or a broken binding refuses (exit 3).
#include "tri.h"
#include "res/blake2b.h"
#include "res/sha256.h"
#include "exact.h"
#include <omp.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

[[noreturn]] void refuse(const std::string &s)
{
    fprintf(stderr, "refusal: %s\n", s.c_str());
    fflush(stdout);
    exit(3);
}

struct Map { const uint8_t *p = nullptr; size_t n = 0; };
Map map_ro(const std::string &path)
{
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) refuse("cannot open " + path);
    struct stat sb;
    if (fstat(fd, &sb)) refuse("cannot stat " + path);
    void *p = nullptr;
    if (sb.st_size) {
        p = mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) refuse("cannot map " + path);
    }
    close(fd);
    return {(const uint8_t *)p, (size_t)sb.st_size};
}
template <class T> T rd(const uint8_t *p) { T x; memcpy(&x, p, sizeof x); return x; }

std::string hexs(const uint8_t *b, int n)
{
    std::string s(2 * n, '0');
    static const char *H = "0123456789abcdef";
    for (int i = 0; i < n; i++) { s[2 * i] = H[b[i] >> 4]; s[2 * i + 1] = H[b[i] & 15]; }
    return s;
}

std::string b2_hex(const uint8_t *p, size_t n, int outlen)
{
    res::Blake2b s(outlen);
    const size_t B = 1 << 26;
    for (size_t o = 0; o < n; o += B) s.update(p + o, std::min(B, n - o));
    uint8_t h[64];
    s.final(h);
    return hexs(h, outlen);
}

std::string b2_256(const Map &m) { return b2_hex(m.p, m.n, 32); }

// export.json's "<file>": {"bytes": N, "blake2b256": "<hex>"
std::string json_field(const std::string &js, const std::string &file, const std::string &key)
{
    size_t a = js.find("\"" + file + "\"");
    if (a == std::string::npos) refuse("export.json names no " + file);
    size_t k = js.find("\"" + key + "\":", a);
    if (k == std::string::npos) refuse("export.json: no " + key + " for " + file);
    k += key.size() + 3;
    while (js[k] == ' ' || js[k] == '"') k++;
    size_t e = k;
    while (e < js.size() && js[e] != '"' && js[e] != ',' && js[e] != '}') e++;
    return js.substr(k, e - k);
}

// export.json's top-level "<key>": <number> or "<string>"
std::string json_top(const std::string &js, const std::string &key)
{
    size_t k = js.find("\"" + key + "\":");
    if (k == std::string::npos) refuse("export.json: no " + key);
    k += key.size() + 3;
    while (js[k] == ' ' || js[k] == '"') k++;
    size_t e = k;
    while (e < js.size() && js[e] != '"' && js[e] != ',' && js[e] != '}' && js[e] != '\n') e++;
    return js.substr(k, e - k);
}

enum Side : uint8_t { CUR = 0, PREV = 1, X0 = 2, BL = 3, BS = 4 };

struct Contrib {                                // 24 bytes: one orbit at one site -- its pre-image (an index into the
    res::Digest d;                              // loop-L list, then the loop-(L-1) list) and the weight aut / sym; the
    uint32_t idx;                               // value is read at the reduction
    uint16_t aut, sym;
};
static_assert(sizeof(Contrib) == 24, "Contrib is 24 bytes");

inline bool less_c(const Contrib &x, const Contrib &y)
{
    int c = memcmp(x.d.b, y.d.b, 16);
    return c < 0 || (c == 0 && x.idx < y.idx);
}

// a contribution buffer in anonymous memory: growth by mremap moves page tables and never copies, munmap returns it all
struct Buf {
    Contrib *p = nullptr;
    size_t n = 0, cap = 0;
    void push(const Contrib &c)
    {
        if (n == cap) {
            size_t nc = cap ? 2 * cap : (size_t)1 << 16;
            void *q = p ? mremap(p, cap * sizeof(Contrib), nc * sizeof(Contrib), MREMAP_MAYMOVE)
                        : mmap(nullptr, nc * sizeof(Contrib), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (q == MAP_FAILED) throw res::ResError("out of memory: a contribution buffer");
            p = (Contrib *)q;
            cap = nc;
        }
        p[n++] = c;
    }
    void release() { if (p) munmap(p, cap * sizeof(Contrib)); p = nullptr; n = cap = 0; }
};

// the global sub-range of a digest among P * S (monotone in the digest's leading 32 bits)
inline uint64_t gsub(const res::Digest &d, uint64_t PS)
{
    uint32_t x = ((uint32_t)d.b[0] << 24) | ((uint32_t)d.b[1] << 16) | ((uint32_t)d.b[2] << 8) | d.b[3];
    return ((uint64_t)x * PS) >> 32;
}

struct In { const uint8_t *rec; int32_t V; int32_t fi; };   // a pre-image: its record, its value V / 65536 or a family row
struct Fam { uint8_t fam; Rat x0, n; };

Contrib make(const res::Digest &d, long idx, long aut, long sym)
{
    if (aut < 1 || aut > 65535 || sym < 1 || sym > 65535) throw res::ResError("an |Aut| or sym outside 1..65535");
    Contrib k;
    k.d = d; k.idx = (uint32_t)idx; k.aut = (uint16_t)aut; k.sym = (uint16_t)sym;
    return k;
}

struct Site {                                   // one reduced site
    res::Digest d;
    Rat s[5];
    long cnt[5];
};

struct SubOut {                                 // one sub-range's results, emitted in order
    std::string lines, famlines;
    long sites = 0, holds = 0, viol = 0, seeing = 0, nontriv = 0, fam_sites = 0;
    std::vector<std::string> viols, seeings;    // JSON entries
    std::vector<std::string> vterms;            // --terms: one per entry of viols
};

}  // namespace

int main(int argc, char **argv)
{
    double t0 = now();
    if (argc < 4) {
        fprintf(stderr, "usage: pltri pub <g3 dir> <out> [--override=<hex>:<value>] [--passes=P | --budget-gib=B] [--table] [--terms]\n"
                        "       pltri l13 <export dir> <recs.seg> <family.bin> <prev g3 dir> <out> [--passes=P | --budget-gib=B] [--table]\n");
        return 2;
    }
    std::string mode = argv[1], override;
    int P = 1;
    long S = 65536;
    long budget = 0;
    bool table = false, terms = false;
    std::vector<std::string> pos;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--passes=", 0) == 0) P = atoi(a.c_str() + 9);
        else if (a.rfind("--budget-gib=", 0) == 0) budget = atol(a.c_str() + 13);
        else if (a.rfind("--subranges=", 0) == 0) S = atol(a.c_str() + 12);
        else if (a == "--table") table = true;
        else if (a == "--terms") terms = true;
        else if (a.rfind("--override=", 0) == 0) override = a.substr(11);
        else if (a.rfind("--", 0) == 0) refuse("unknown flag " + a);
        else pos.push_back(a);
    }
    if (P < 1 || P > 1024 || S < 1 || S > (1L << 20)) refuse("--passes in 1..1024, --subranges in 1..2^20");
    if (!((mode == "pub" && pos.size() == 2) || (mode == "l13" && pos.size() == 5))) refuse("bad arguments for mode " + mode);
    if (mode == "l13" && !override.empty()) refuse("--override is for the pub mode");
    if (mode == "l13" && terms) refuse("--terms is for the pub mode");
    const bool l13 = mode == "l13";
    const std::string out = pos.back();
    std::vector<In> cur, prev;
    std::vector<Fam> fams;
    long nfam[2] = {0, 0};
    auto load_side = [&](const std::string &dir, const char *side, std::vector<In> &dst) {
        Map r = map_ro(dir + "/" + side + ".rec"), v = map_ro(dir + "/" + side + ".val");
        if (v.n % 4 || r.n != v.n / 4 * res::REC) refuse(dir + "/" + side + ".rec / .val disagree");
        for (size_t i = 0; i < v.n / 4; i++) {
            int32_t V = rd<int32_t>(v.p + 4 * i);
            if (V) dst.push_back({r.p + i * res::REC, V, -1});
        }
        return r.p;
    };
    std::string binding;
    const uint8_t *cur_base = nullptr, *prev_base = nullptr;
    if (!l13) {
        cur_base = load_side(pos[0], "cur", cur);
        prev_base = load_side(pos[0], "prev", prev);
    } else {
        Map ej = map_ro(pos[0] + "/export.json");
        std::string js((const char *)ej.p, ej.n);
        Map nz = map_ro(pos[0] + "/nz.bin"), un = map_ro(pos[0] + "/unknown.bin"), rs = map_ro(pos[1]), fm = map_ro(pos[2]);
        for (auto &f : {std::make_pair(std::string("nz.bin"), &nz), std::make_pair(std::string("unknown.bin"), &un)}) {
            if (std::to_string(f.second->n) != json_field(js, f.first, "bytes")) refuse(f.first + "'s size differs from export.json");
            if (b2_256(*f.second) != json_field(js, f.first, "blake2b256")) refuse(f.first + "'s BLAKE2b-256 differs from export.json");
        }
        long rows = atol(json_field(js, "recs_seg", "rows").c_str());
        if (rows <= 0 || atol(json_field(js, "recs_seg", "bytes").c_str()) != rows * (long)res::REC)
            refuse("export.json's recs_seg: bytes are not rows x the record size");
        if (rs.n < (size_t)rows * res::REC) refuse("recs.seg is shorter than export.json's prefix");
        if (b2_hex(rs.p, (size_t)rows * res::REC, 16) != json_field(js, "recs_seg", "blake2b128"))
            refuse("recs.seg's first " + std::to_string(rows) + " records are not the exported prefix (BLAKE2b-128)");
        binding = "nz.bin, unknown.bin = export.json's BLAKE2b-256; recs.seg's prefix of " + std::to_string(rows) +
                  " records = export.json's BLAKE2b-128";
        if (nz.n % 24 || un.n % 20 || fm.n % 37) refuse("nz.bin / unknown.bin / family.bin: a partial row");
        for (size_t i = 0; i < nz.n / 24; i++) {
            int32_t V = rd<int32_t>(nz.p + 24 * i + 16);
            uint32_t slot = rd<uint32_t>(nz.p + 24 * i + 20);
            if ((long)slot >= rows) refuse("an nz.bin slot past the bound prefix");
            if (!V) refuse("a zero value in nz.bin");
            cur.push_back({rs.p + (size_t)slot * res::REC, V, -1});
        }
        std::vector<uint32_t> us(un.n / 20), fs(fm.n / 37);
        for (size_t i = 0; i < us.size(); i++) us[i] = rd<uint32_t>(un.p + 20 * i + 16);
        for (size_t i = 0; i < fs.size(); i++) {
            const uint8_t *q = fm.p + 37 * i;
            fs[i] = rd<uint32_t>(q);
            if ((long)fs[i] >= rows) refuse("a family.bin slot past the bound prefix");
            if (q[4] > 1) refuse("a family.bin row with family > 1");
            Rat x0((i128)rd<int64_t>(q + 5), (i128)rd<int64_t>(q + 13)), n((i128)rd<int64_t>(q + 21), (i128)rd<int64_t>(q + 29));
            fams.push_back({q[4], x0, n});
            nfam[q[4]]++;
            cur.push_back({rs.p + (size_t)fs[i] * res::REC, 0, (int32_t)i});
        }
        std::sort(us.begin(), us.end());
        std::sort(fs.begin(), fs.end());
        if (us != fs) refuse("family.bin's slots are not unknown.bin's");
        load_side(pos[3], "prev", prev);
        {   // the loop-(L-1) input is the one the run consumed: plrun's input fingerprint (ckpt.h), BLAKE2b-128 of
            // prev.rec, prev.val and L
            Map pr = map_ro(pos[3] + "/prev.rec"), pv = map_ro(pos[3] + "/prev.val");
            int32_t Lx = atoi(json_top(js, "L").c_str());
            res::Blake2b h(16);
            const size_t B = 1 << 26;
            for (size_t o = 0; o < pr.n; o += B) h.update(pr.p + o, std::min(B, pr.n - o));
            for (size_t o = 0; o < pv.n; o += B) h.update(pv.p + o, std::min(B, pv.n - o));
            h.update((const uint8_t *)&Lx, 4);
            uint8_t fp[16];
            h.final(fp);
            if (hexs(fp, 16) != json_top(js, "input_fingerprint"))
                refuse(pos[3] + "/prev.rec, prev.val are not the run's input (export.json's input_fingerprint)");
        }
        binding += "; prev.rec, prev.val = export.json's input_fingerprint";
    }
    // --override: the one nonzero loop-L graph whose production digest is <hex>
    std::string ov_note;
    long ov = -1;
    Rat ov_val;
    if (!override.empty()) {
        size_t c = override.find(':');
        if (c == std::string::npos) refuse("--override=<digest hex>:<value>");
        std::string h = override.substr(0, c), v = override.substr(c + 1);
        size_t sl = v.find('/');
        ov_val = Rat((i128)atoll(v.substr(0, sl).c_str()), sl == std::string::npos ? (i128)1 : (i128)atoll(v.substr(sl + 1).c_str()));
        if (rat_str(ov_val) != v) refuse("--override's value " + v + " is not a reduced fraction");
        std::vector<long> hit;
        std::string err;
#pragma omp parallel for schedule(dynamic, 4096)
        for (long i = 0; i < (long)cur.size(); i++) {
            try {
                res::Digest d = res::plain_digest(tri::rec_graph(cur[i].rec));
                if (hexs(d.b, 16) == h) {
#pragma omp critical
                    hit.push_back(i);
                }
            } catch (std::exception &x) {
#pragma omp critical
                err = x.what();
            }
        }
        if (!err.empty()) refuse("override: " + err);
        if (hit.size() != 1) refuse(std::to_string(hit.size()) + " nonzero loop-L graphs with digest " + h);
        ov = hit[0];
        ov_note = h + " (cur.rec record " + std::to_string((cur[ov].rec - cur_base) / res::REC) + "): " + rat_str(Rat(cur[ov].V, 65536)) +
                  " -> " + rat_str(ov_val);
        printf("override: %s\n", ov_note.c_str());
    }
    const int nt = omp_get_max_threads();
    if (cur.size() + prev.size() >= ((size_t)1 << 32)) refuse("more than 2^32 pre-images");
    // --budget-gib: P from the contributions (one per orbit, 24 bytes) estimated on every 997th pre-image of each side
    // (20 % margin)
    std::string est_note;
    if (budget > 0) {
        unsigned __int128 est = 0;                  // integers only (resource planning, still no floats)
        for (int side = 0; side < 2; side++) {
            const std::vector<In> &v = side ? prev : cur;
            long cnt = 0, smp = 0;
            std::string err;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : cnt, smp)
            for (long i = 0; i < (long)v.size(); i += 997) {
                try {
                    res::MG F = tri::rec_graph(v[i].rec);
                    res::KeyAuts base = res::graph_key_auts(F);
                    long o = side ? (long)tri::edge_orbits(F, base).size() : (long)tri::triangle_orbits(F, base).size();
                    cnt += o;
                    smp++;
                } catch (std::exception &x) {
#pragma omp critical
                    err = x.what();
                }
            }
            if (!err.empty()) refuse("the estimate: " + err);
            if (smp) est += (unsigned __int128)cnt * v.size() / smp;
        }
        unsigned __int128 bytes = est * sizeof(Contrib) * 6 / 5, cap = (unsigned __int128)budget << 30;
        unsigned __int128 np = (bytes + cap - 1) / cap;
        if (np > 1024) refuse("the budget needs more than 1024 passes");
        P = std::max(1, (int)np);
        char b[256];
        snprintf(b, sizeof b, "%llu contributions estimated (%llu GiB) -> %d passes under %ld GiB", (unsigned long long)est,
                 (unsigned long long)(est * sizeof(Contrib) >> 30), P, budget);
        est_note = b;
        printf("budget: %s\n", b);
    }
    const uint64_t PS = (uint64_t)P * S;
    const long ncur = (long)cur.size();
    printf("pltri %s: %zu loop-L graphs (%zu family members: %ld large, %ld small), %zu loop-(L-1) graphs; %d passes x %ld "
           "sub-ranges, %d threads | %.1f s\n", mode.c_str(), cur.size(), fams.size(), nfam[0], nfam[1], prev.size(), P, S, nt, now() - t0);
    if (!binding.empty()) printf("  %s\n", binding.c_str());
    fflush(stdout);
    // ---- the passes
    long orb[2] = {0, 0}, f1[2] = {0, 0}, contribs = 0, max_pass = 0;
    SubOut tot;
    res::Sha256 h_all, h_fam;
    FILE *tf = table ? fopen((out + ".tsv").c_str(), "w") : nullptr;
    FILE *ff = l13 ? fopen((out + ".fam.tsv").c_str(), "w") : nullptr;
    if ((table && !tf) || (l13 && !ff)) refuse("cannot write the tables beside " + out);
    std::string walls;
    for (int p = 0; p < P; p++) {
        double tp = now();
        std::vector<Buf> buf(nt);
        long oc[2] = {0, 0}, fc[2] = {0, 0};
        std::string err;
#pragma omp parallel num_threads(nt) reduction(+ : oc[:2], fc[:2])
        {
            Buf &b = buf[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 64) nowait
            for (long i = 0; i < (long)(cur.size() + prev.size()); i++) {
                try {
                    const bool isc = i < (long)cur.size();
                    const In &g = isc ? cur[i] : prev[i - cur.size()];
                    if (g.rec[0] == 0 && g.rec[1] != 0xFE) throw res::ResError("a pre-image without a record");
                    res::MG F = tri::rec_graph(g.rec);
                    res::KeyAuts base = res::graph_key_auts(F);
                    auto take = [&](const tri::Image &im, long sym) {
                        tri::ImageKey k = tri::image_key(im);
                        oc[!isc]++;
                        fc[!isc] += k.f1;
                        if (gsub(k.d, PS) / S != (uint64_t)p) return;
                        b.push(make(k.d, i, k.aut, sym));
                    };
                    if (isc) for (auto &o : tri::triangle_orbits(F, base)) take(tri::shrink_triangle(F, o.u, o.v, o.w), o.sym);
                    else for (auto &o : tri::edge_orbits(F, base)) take(tri::collapse_edge(F, o.a, o.b), o.sym);
                } catch (std::exception &x) {
#pragma omp critical
                    if (err.empty()) err = (i < (long)cur.size() ? "loop-L pre-image " + std::to_string(i) : "loop-(L-1) pre-image " +
                                            std::to_string(i - cur.size())) + ": " + x.what();
                }
            }
            if (b.n) std::sort(b.p, b.p + b.n, less_c);
        }
        if (!err.empty()) refuse(err);
        if (p == 0) { orb[0] = oc[0]; orb[1] = oc[1]; f1[0] = fc[0]; f1[1] = fc[1]; }
        else if (oc[0] != orb[0] || oc[1] != orb[1]) refuse("a pass enumerated a different number of orbits");
        double tc = now();
        long npass = 0;
        for (auto &b : buf) npass += b.n;
        contribs += npass;
        max_pass = std::max(max_pass, npass);
        // each run's sub-range boundaries
        std::vector<std::vector<size_t>> bd(nt, std::vector<size_t>(S + 1));
#pragma omp parallel for schedule(dynamic, 1)
        for (int t = 0; t < nt; t++) {
            const Buf &b = buf[t];
            for (long s = 0; s <= S; s++) {
                uint64_t g = (uint64_t)p * S + s;
                bd[t][s] = std::partition_point(b.p, b.p + b.n, [&](const Contrib &c) { return gsub(c.d, PS) < g; }) - b.p;
            }
        }
        // the sub-ranges in waves: sort and reduce in parallel, emit in order
        const long W = 4L * nt;
        double t_emit = 0;
        for (long s0 = 0; s0 < S; s0 += W) {
            long s1 = std::min(S, s0 + W);
            std::vector<SubOut> so(s1 - s0);
            std::string werr;
#pragma omp parallel for schedule(dynamic, 1)
            for (long s = s0; s < s1; s++) {
                try {
                    std::vector<Contrib> v;
                    size_t m = 0;
                    for (int t = 0; t < nt; t++) m += bd[t][s + 1] - bd[t][s];
                    v.reserve(m);
                    for (int t = 0; t < nt; t++) v.insert(v.end(), buf[t].p + bd[t][s], buf[t].p + bd[t][s + 1]);
                    std::sort(v.begin(), v.end(), less_c);
                    SubOut &o = so[s - s0];
                    for (size_t a = 0; a < v.size();) {
                        const size_t a0 = a;
                        Site st;
                        st.d = v[a].d;
                        for (int k = 0; k < 5; k++) st.cnt[k] = 0;
                        size_t e = a;
                        for (; e < v.size() && v[e].d == st.d; e++) {
                            const long i = v[e].idx;
                            const Rat w((i128)v[e].aut, (i128)v[e].sym);
                            if (i >= ncur) {
                                st.s[PREV] = st.s[PREV] + Rat(2) * w * Rat(prev[i - ncur].V, 65536);
                                st.cnt[PREV]++;
                            } else if (cur[i].fi < 0) {
                                st.s[CUR] = st.s[CUR] + w * (i == ov ? ov_val : Rat(cur[i].V, 65536));
                                st.cnt[CUR]++;
                            } else {
                                const Fam &f = fams[cur[i].fi];
                                st.s[X0] = st.s[X0] + w * f.x0;
                                st.cnt[X0]++;
                                const int side = f.fam == 0 ? BL : BS;
                                st.s[side] = st.s[side] + w * f.n;
                                st.cnt[side]++;
                            }
                        }
                        a = e;
                        o.sites++;
                        const std::string dh = hexs(st.d.b, 16);
                        Rat A = st.s[CUR] + st.s[X0] - st.s[PREV];
                        bool see = !st.s[BL].zero() || !st.s[BS].zero();
                        if (see) {
                            o.seeing++;
                            o.seeings.push_back("[\"" + dh + "\", \"" + rat_str(st.s[BL]) + "\", \"" + rat_str(st.s[BS]) + "\", \"" +
                                                rat_str(A) + "\"]");
                        } else if (!A.zero()) {
                            o.viol++;
                            o.viols.push_back("[\"" + dh + "\", \"" + rat_str(A) + "\", \"" + rat_str(st.s[CUR]) + "\", \"" +
                                              rat_str(st.s[X0]) + "\", \"" + rat_str(st.s[PREV]) + "\", " + std::to_string(st.cnt[CUR]) +
                                              ", " + std::to_string(st.cnt[X0]) + ", " + std::to_string(st.cnt[PREV]) + "]");
                            if (terms) {
                                std::string t = "[\"" + dh + "\", [";
                                for (size_t q = a0; q < a; q++) {
                                    const long i = v[q].idx;
                                    const bool isc = i < ncur;
                                    const uint8_t *r = isc ? cur[i].rec : prev[i - ncur].rec;
                                    const long rec = (long)((r - (isc ? cur_base : prev_base)) / res::REC);
                                    const Rat val = isc && i == ov ? ov_val : Rat(isc ? cur[i].V : prev[i - ncur].V, 65536);
                                    const res::Digest pd = res::plain_digest(tri::rec_graph(r));
                                    t += std::string(q > a0 ? ", " : "") + "[" + (isc ? "0" : "1") + ", " + std::to_string(rec) +
                                         ", \"" + hexs(pd.b, 16) + "\", " + std::to_string(v[q].aut) + ", " +
                                         std::to_string(v[q].sym) + ", \"" + rat_str(val) + "\"]";
                                }
                                o.vterms.push_back(t + "]]");
                            }
                        } else {
                            o.holds++;
                            if (!st.s[CUR].zero() || !st.s[X0].zero() || !st.s[PREV].zero()) o.nontriv++;
                        }
                        o.lines += dh + "\t" + rat_str(st.s[CUR]) + "\t" + rat_str(st.s[PREV]) + "\t" + std::to_string(st.cnt[CUR]) + "\t" +
                                   std::to_string(st.cnt[PREV]);
                        if (l13)
                            o.lines += "\t" + rat_str(st.s[BL]) + "\t" + rat_str(st.s[BS]) + "\t" + rat_str(st.s[X0]) + "\t" +
                                       std::to_string(st.cnt[X0]);
                        o.lines += "\n";
                        if (st.cnt[X0]) {
                            o.fam_sites++;
                            o.famlines += dh + "\t" + rat_str(st.s[BL]) + "\t" + rat_str(st.s[BS]) + "\t" + rat_str(st.s[X0]) + "\t" +
                                          rat_str(st.s[CUR]) + "\t" + rat_str(st.s[PREV]) + "\t" + std::to_string(st.cnt[X0]) + "\n";
                        }
                    }
                } catch (std::exception &x) {
#pragma omp critical
                    werr = x.what();
                }
            }
            if (!werr.empty()) refuse("reduce: " + werr);
            double te = now();
            for (auto &o : so) {
                h_all.update((const uint8_t *)o.lines.data(), o.lines.size());
                if (tf) fwrite(o.lines.data(), 1, o.lines.size(), tf);
                h_fam.update((const uint8_t *)o.famlines.data(), o.famlines.size());
                if (ff) fwrite(o.famlines.data(), 1, o.famlines.size(), ff);
                tot.sites += o.sites; tot.holds += o.holds; tot.viol += o.viol; tot.seeing += o.seeing;
                tot.nontriv += o.nontriv; tot.fam_sites += o.fam_sites;
                for (size_t k = 0; k < o.viols.size() && tot.viols.size() < 10000; k++) {
                    tot.viols.push_back(o.viols[k]);
                    if (terms) tot.vterms.push_back(o.vterms[k]);
                }
                for (auto &x : o.seeings) if (tot.seeings.size() < 10000) tot.seeings.push_back(x);
            }
            t_emit += now() - te;
        }
        for (auto &b : buf) b.release();
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        char w[256];
        snprintf(w, sizeof w, "%s{\"pass\": %d, \"contributions\": %ld, \"images_s\": %.1f, \"reduce_s\": %.1f, \"emit_s\": %.1f, "
                 "\"maxrss_gib\": %.2f}", p ? ", " : "", p, npass, tc - tp, now() - tc - t_emit, t_emit, ru.ru_maxrss / 1048576.0);
        walls += w;
        printf("  pass %d/%d: %ld contributions | images %.1f s, reduce %.1f s, emit %.1f s; %ld sites so far (holds %ld, "
               "violations %ld, seeing %ld); max RSS %.2f GiB\n", p + 1, P, npass, tc - tp, now() - tc - t_emit, t_emit, tot.sites,
               tot.holds, tot.viol, tot.seeing, ru.ru_maxrss / 1048576.0);
        fflush(stdout);
    }
    if (tf) fclose(tf);
    if (ff) fclose(ff);
    uint8_t ha[32], hf[32];
    h_all.final(ha);
    h_fam.final(hf);
    std::string j = "{\"programme\": \"gpu_rewrite GR-9 pltri\", \"mode\": \"" + mode + "\", \"inputs\": [";
    for (size_t i = 0; i < pos.size() - 1; i++) j += (i ? ", \"" : "\"") + pos[i] + "\"";
    j += "], \"binding\": \"" + binding + "\", \"override\": \"" + ov_note + "\", \"budget\": \"" + est_note + "\", \"loop_L_graphs\": " + std::to_string(cur.size() - fams.size()) +
         ", \"family_members\": [" + std::to_string(nfam[0]) + ", " + std::to_string(nfam[1]) + "], \"loop_Lm1_graphs\": " +
         std::to_string(prev.size()) + ", \"passes\": " + std::to_string(P) + ", \"subranges\": " + std::to_string(S) +
         ", \"threads\": " + std::to_string(nt) + ", \"orbits_L\": " + std::to_string(orb[0]) + ", \"orbits_Lm1\": " +
         std::to_string(orb[1]) + ", \"f1_images_L\": " + std::to_string(f1[0]) + ", \"f1_images_Lm1\": " + std::to_string(f1[1]) +
         ", \"contributions\": " + std::to_string(contribs) + ", \"max_pass_contributions\": " + std::to_string(max_pass) +
         ", \"sites\": " + std::to_string(tot.sites) + ", \"holds\": " + std::to_string(tot.holds) + ", \"nontrivial\": " +
         std::to_string(tot.nontriv) + ", \"violations\": " + std::to_string(tot.viol) + ", \"seeing\": " + std::to_string(tot.seeing) +
         ", \"family_sites\": " + std::to_string(tot.fam_sites) + ", \"table_sha256\": \"" + hexs(ha, 32) + "\"" +
         ", \"family_table_sha256\": \"" + (l13 ? hexs(hf, 32) : std::string()) + "\", \"table_columns\": \"" +
         (l13 ? "digest known rhs nL nLm1 B_L B_S X0 nF" : "digest known rhs nL nLm1") +
         "\",\n \"violation_list_columns\": \"digest A known X0 rhs nL nF nLm1\", \"violation_list\": [";
    for (size_t i = 0; i < tot.viols.size(); i++) j += (i ? ",\n  " : "\n  ") + tot.viols[i];
    j += "],\n \"seeing_list_columns\": \"digest B_L B_S A\", \"seeing_list\": [";
    for (size_t i = 0; i < tot.seeings.size(); i++) j += (i ? ",\n  " : "\n  ") + tot.seeings[i];
    if (terms) {
        j += "],\n \"violation_terms_columns\": \"digest [side record pre-image aut sym value]\", \"violation_terms\": [";
        for (size_t i = 0; i < tot.vterms.size(); i++) j += (i ? ",\n  " : "\n  ") + tot.vterms[i];
    }
    char tail[64];
    snprintf(tail, sizeof tail, "], \"wall_s\": %.1f}\n", now() - t0);
    j += "],\n \"walls\": [" + walls + tail;
    FILE *jf = fopen((out + ".json").c_str(), "w");
    if (!jf) refuse("cannot write " + out + ".json");
    fputs(j.c_str(), jf);
    fclose(jf);
    printf("pltri %s: %ld sites: holds %ld (non-trivial %ld), violations %ld, seeing %ld; family sites %ld; table sha256 %s | %.1f s\n",
           mode.c_str(), tot.sites, tot.holds, tot.nontriv, tot.viol, tot.seeing, tot.fam_sites, hexs(ha, 32).c_str(), now() - t0);
    return 0;
}
