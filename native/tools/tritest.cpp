// gpu_rewrite GR-9 gate G9-a: the triangle rule's images natively, orbit by orbit, for comparison with production.
//   tritest tri  <rec file> <start> <count> [stride]    every triangle orbit of records start + k stride, k < count
//   tritest edge <rec file> <start> <count> [stride]    every edge orbit
// One line per orbit: record index, image digest (hex), |Aut| of the image, sym, F1 (1 / 0). Empty records skipped.
#include "tri.h"
#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char **argv)
{
    if (argc != 5 && argc != 6) { fprintf(stderr, "usage: tritest tri|edge <rec file> <start> <count> [stride]\n"); return 2; }
    std::string kind = argv[1];
    FILE *f = fopen(argv[2], "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f) / res::REC, s = atol(argv[3]), c = atol(argv[4]), st = argc == 6 ? atol(argv[5]) : 1;
    if (st < 1) { fprintf(stderr, "stride >= 1\n"); return 2; }
    std::vector<uint8_t> r(res::REC);
    try {
        for (long k = 0, i = s; k < c && i < n; k++, i += st) {
            fseek(f, i * res::REC, SEEK_SET);
            if (fread(r.data(), 1, res::REC, f) != (size_t)res::REC) { fprintf(stderr, "short read\n"); return 2; }
            if (r[0] == 0 && r[1] != 0xFE) continue;
            res::MG F = tri::rec_graph(r.data());
            res::KeyAuts base = res::graph_key_auts(F);
            auto emit = [&](const tri::Image &im, long sym) {
                tri::ImageKey k = tri::image_key(im);
                char hx[33];
                for (int b = 0; b < 16; b++) snprintf(hx + 2 * b, 3, "%02x", k.d.b[b]);
                printf("%ld\t%s\t%ld\t%ld\t%d\n", i, hx, k.aut, sym, k.f1 ? 1 : 0);
            };
            if (kind == "tri") for (auto &o : tri::triangle_orbits(F, base)) emit(tri::shrink_triangle(F, o.u, o.v, o.w), o.sym);
            else for (auto &o : tri::edge_orbits(F, base)) emit(tri::collapse_edge(F, o.a, o.b), o.sym);
        }
    } catch (std::exception &x) {
        fprintf(stderr, "refusal: %s\n", x.what());
        return 3;
    }
    return 0;
}
