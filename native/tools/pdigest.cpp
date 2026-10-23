// gpu_rewrite GR-3b gate R-a: production's digest natively against the recorded one.
//   pdigest map <loop_L.rec> <loop_L.dig> [start end]   G-1's bound records (192-byte rotation systems) and digests
//   pdigest graphs <file>                               256-byte graph slots (harness/gr3b_prep.py nonmap): the
//                                                       dataset digest (16 B), n, m, m x (a, b, mult int8) 1-based
// Prints one json line: checked, mismatches, the first mismatching index (-1 if none), skipped (empty records).
#include "res/residue.h"
#include <cstdio>
#include <cstdlib>

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: pdigest map <rec> <dig> [start end] | pdigest graphs <file>\n"); return 2; }
    std::string kind = argv[1];
    long checked = 0, bad = 0, first = -1, skipped = 0;
    try {
        if (kind == "map") {
            if (argc != 4 && argc != 6) return 2;
            FILE *fr = fopen(argv[2], "rb"), *fd = fopen(argv[3], "rb");
            if (!fr || !fd) { fprintf(stderr, "cannot open the inputs\n"); return 2; }
            fseek(fr, 0, SEEK_END); long n = ftell(fr) / res::REC;
            long s = argc == 6 ? atol(argv[4]) : 0, e = argc == 6 ? std::min(atol(argv[5]), n) : n;
            fseek(fr, s * res::REC, SEEK_SET); fseek(fd, s * 16, SEEK_SET);
            std::vector<uint8_t> r(res::REC);
            uint8_t d[16];
            for (long i = s; i < e; i++) {
                if (fread(r.data(), 1, res::REC, fr) != (size_t)res::REC || fread(d, 1, 16, fd) != 16) { fprintf(stderr, "short read at %ld\n", i); return 2; }
                if (r[0] == 0) { skipped++; continue; }
                res::Digest x = res::plain_digest(res::rec_to_fg(r.data()));
                checked++;
                if (memcmp(x.b, d, 16)) { bad++; if (first < 0) first = i; }
            }
        } else if (kind == "graphs") {
            std::vector<uint8_t> b = res::slurp_file(argv[2]);
            for (size_t o = 0; o + 256 <= b.size(); o += 256) {
                int n = b[o + 16], m = b[o + 17];
                if (n > 20 || m > 79) throw res::ResError("a malformed graph slot");
                res::MG g(n);
                for (int k = 0; k < m; k++) g.set(b[o + 18 + 3 * k], b[o + 19 + 3 * k], (int8_t)b[o + 20 + 3 * k]);
                res::Digest x = res::plain_digest(g);
                checked++;
                if (memcmp(x.b, &b[o], 16)) { bad++; if (first < 0) first = (long)(o / 256); }
            }
        } else return 2;
    } catch (std::exception &e) {
        fprintf(stderr, "refusal: %s\n", e.what());
        return 3;
    }
    printf("{\"kind\": \"%s\", \"checked\": %ld, \"mismatches\": %ld, \"first_mismatch\": %ld, \"skipped\": %ld}\n",
           kind.c_str(), checked, bad, first, skipped);
    return 0;
}
