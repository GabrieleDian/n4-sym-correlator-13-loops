// gpu_rewrite GR-3b: the native residue pass with harness/residue.py's argv, for the corpus and the wider population:
//   rescall [oracle|survey|index|walk] <L> <in.bin> <out.bin>
//   rescall --each <pairs|oracle|survey|index|walk> <L> <in.bin> <out.each>   input block by input block, in
//     harness/gr3b_ref.py's container: status u8 (0 ok, 1 refused), u32 length, the block's output
// Env: PL_NZPREV (the nonzero loop-(L-1) table), PL_PACKED_DIR (loop_<L>.idx; default data/packed_loops_c1).
// Exit 3 with production's refusal on stderr where production raises; the wall on stderr.
#include "res_api.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static std::vector<uint8_t> slurp(const char *p)
{
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(2); }
    std::vector<uint8_t> b;
    uint8_t buf[1 << 16];
    size_t k;
    while ((k = fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + k);
    fclose(f);
    return b;
}

static int each(const char *mode, int L, const char *inp, const char *outp)
{
    std::string m = mode;
    size_t b = m == "pairs" || m == "walk" ? 196 : m == "index" ? 16 : 192;
    std::vector<uint8_t> in = slurp(inp), all, blk, out;
    if (in.size() % b) { fprintf(stderr, "%s: not a multiple of %zu bytes\n", inp, b); return 2; }
    long refused = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t o = 0; o < in.size(); o += b) {
        blk.assign(in.begin() + o, in.begin() + o + b);
        std::string err;
        bool ok = res_native(m == "pairs" ? nullptr : mode, L, blk, out, err);
        uint32_t len = ok ? (uint32_t)out.size() : 0;
        all.push_back(ok ? 0 : 1);
        for (int k = 0; k < 4; k++) all.push_back((uint8_t)(len >> (8 * k)));
        if (ok) all.insert(all.end(), out.begin(), out.end()); else refused++;
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    FILE *f = fopen(outp, "wb");
    if (!f || fwrite(all.data(), 1, all.size(), f) != all.size()) { fprintf(stderr, "cannot write %s\n", outp); return 2; }
    fclose(f);
    fprintf(stderr, "rescall --each %s L=%d: %zu blocks, %ld refused, %.3f s\n", mode, L, in.size() / b, refused, s);
    return 0;
}

int main(int argc, char **argv)
{
    const char *nz0 = getenv("PL_NZPREV"), *pd0 = getenv("PL_PACKED_DIR");
    if (argc == 6 && !strcmp(argv[1], "--each")) {
        res_configure(nz0 ? nz0 : "", pd0 ? pd0 : "");
        return each(argv[2], atoi(argv[3]), argv[4], argv[5]);
    }
    const char *mode = nullptr;
    int a = 1;
    if (argc == 5) mode = argv[a++];
    else if (argc != 4) { fprintf(stderr, "usage: rescall [oracle|survey|index|walk] <L> <in> <out>\n"); return 2; }
    int L = atoi(argv[a]);
    const char *nz = getenv("PL_NZPREV"), *pd = getenv("PL_PACKED_DIR");
    res_configure(nz ? nz : "", pd ? pd : "");
    std::vector<uint8_t> in = slurp(argv[a + 1]), out;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    bool ok = res_native(mode, L, in, out, err);
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) { fprintf(stderr, "refusal: %s\n", err.c_str()); return 3; }
    FILE *f = fopen(argv[a + 2], "wb");
    if (!f || fwrite(out.data(), 1, out.size(), f) != out.size()) { fprintf(stderr, "cannot write %s\n", argv[a + 2]); return 2; }
    fclose(f);
    fprintf(stderr, "rescall %s L=%d: %zu -> %zu bytes, %.4f s\n", mode ? mode : "pairs", L, in.size(), out.size(), s);
    return 0;
}
