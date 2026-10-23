// gpu_rewrite GR-0 unit tests (GR0_PREREG.md G0-a). One source, two builds: the kernels run through thrust::for_each,
// so the GPU build exercises them on the device and the CPU build on OpenMP threads.
//   test_core hash <rec> <n> <out.bin>         codes + MurmurHash3 of the first n records, and of 0..64-byte prefixes
//                                              (tests/test_hash.py compares with the reference mmh3)
//   test_core kappa <rec>...                   kappa3_map / kappa3_any / kappa3 against the bitset predicate on every
//                                              record and its copies with 1..3 pseudo-random solid edges deleted
//   test_core canon <rec> <real|nomirror|nodashed|oneroot>   E1 (distinct codes) and E2 (relabelling / mirror
//                                              invariance); the mutant builds (PL_MUTANT_*) must FAIL where expected
//   test_core face <real|cofacial_false>       G-2's synthetic planar k = 2 witness and its x-y twin
//   test_core bounds                           the builders refuse out-of-bound inputs (F2)
// Exit 0 = the expectation holds.
#include "bulk.h"
#include "oracle_flat.h"

// a deterministic integer generator (no floats): splitmix64
HD inline uint64_t sm64(uint64_t &s) { uint64_t z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                                       z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }

HD inline void fix_inv(FG &h)
{
    for (int x = 0; x < h.n; x++)
        for (int i = h.off[x]; i < h.off[x + 1]; i++) {
            int w = h.nbr[i], j = h.off[w];
            while (j < h.off[w + 1] && h.nbr[j] != x) j++;
            h.inv[i] = j;
        }
}

// relabel by perm (old -> new) and, if mirror, reverse every rotation
HD inline void relabel_fg(const FG &g, const uint8_t *perm, int mirror, FG &h)
{
    uint8_t inv[MAXN];
    for (int v = 0; v < g.n; v++) inv[perm[v]] = v;
    h.n = g.n; h.nd = g.nd;
    int o = 0;
    for (int w = 0; w < g.n; w++) {
        int v = inv[w];
        h.off[w] = o; h.deg[w] = g.deg[v];
        for (int k = 0; k < g.deg[v]; k++) h.nbr[o++] = perm[g.nbr[mirror ? g.off[v] + g.deg[v] - 1 - k : g.off[v] + k]];
    }
    h.off[g.n] = o; h.ne = o;
    for (int k = 0; k < g.nd; k++) { int a = perm[g.du[k]], b = perm[g.dv[k]]; h.du[k] = a < b ? a : b; h.dv[k] = a < b ? b : a; }
    fix_inv(h);
}

static int t_hash(const char *path, long n, const char *outp)
{
    std::vector<uint8_t> h = slurp(path);
    long N = h.size() / REC;
    if (n > N) n = N;
    device_vector<uint8_t> rec(h.begin(), h.begin() + n * REC);
    device_vector<ull> cnt(NERR, 0);
    Canonical c;
    canon_records(rec, n, HASH_MURMUR3, false, c, cnt, E_PREV_REC, E_PREV_AUT);
    // the tail paths: the first 0..64 bytes of a fixed pattern
    device_vector<uint64_t> t1(65), t2(65);
    { uint64_t *a = RAW(t1), *b = RAW(t2);
      thrust::for_each(counting_iterator<int>(0), counting_iterator<int>(65), [=] HD (int len) {
          uint8_t buf[64]; for (int k = 0; k < 64; k++) buf[k] = (uint8_t)(k * 37 + 11);
          murmur3_128(buf, len, 0, a[len], b[len]); }); }
    thrust::host_vector<uint8_t> code = c.code; thrust::host_vector<uint64_t> a = c.h1, b = c.h2, x = t1, y = t2;
    FILE *f = fopen(outp, "wb");
    fwrite(&n, 8, 1, f);
    for (long i = 0; i < n; i++) { fwrite(&code[i * CODE], 1, CODE, f); fwrite(&a[i], 8, 1, f); fwrite(&b[i], 8, 1, f); }
    for (int l = 0; l <= 64; l++) { fwrite(&x[l], 8, 1, f); fwrite(&y[l], 8, 1, f); }
    fclose(f);
    printf("hash: %ld codes + 65 prefixes written to %s\n", n, outp);
    return 0;
}

static int t_kappa(int argc, char **argv)
{
    long tot = 0, bad_any = 0, bad_lp = 0, non3 = 0, fb = 0;
    for (int a = 2; a < argc; a++) {
        std::vector<uint8_t> h = slurp(argv[a]);
        long N = h.size() / REC;
        device_vector<uint8_t> rec(h.begin(), h.end());
        device_vector<ull> c(5, 0);
        const uint8_t *r = RAW(rec); ull *cc = RAW(c);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(N * 4), [=] HD (long q) {
            long i = q / 4; int t = (int)(q % 4);
            FG g; if (fg_from_rec(r + i * REC, g)) return;
            uint64_t s = (uint64_t)q * 0x2545F4914F6CDD1Dull + 7;
            for (int k = 0; k < t; k++) {
                if (g.ne == 0) break;
                int d = (int)(sm64(s) % (uint64_t)g.ne);
                int x = dart_tail(g, d), y = g.nbr[d];
                FG h2; remove_edge(g, x, y, h2); g = h2;
            }
            int A0 = kappa3_map(g), A = A0 < 0 ? kappa3(g) : A0, Bm = kappa3_bitset(g), Cl = kappa3(g);
            bump(cc, 0);
            if (A != Bm) bump(cc, 1);
            if (Cl != Bm) bump(cc, 2);
            if (!Bm) bump(cc, 3);
            if (A0 < 0) bump(cc, 4);
        });
        thrust::host_vector<ull> hc = c;
        tot += hc[0]; bad_any += hc[1]; bad_lp += hc[2]; non3 += hc[3]; fb += hc[4];
        printf("kappa %s: %llu graphs, %llu disagreements (map/any), %llu (lowpoint), %llu not 3-connected, %llu map fallbacks\n",
               argv[a], hc[0], hc[1], hc[2], hc[3], hc[4]);
    }
    int ok = bad_any == 0 && bad_lp == 0 && non3 > 0;
    printf("kappa: %ld graphs, %ld + %ld disagreements, %ld not 3-connected -> %s\n", tot, bad_any, bad_lp, non3, ok ? "PASS" : "FAIL");
    return !ok;
}

static int t_canon(const char *path, const std::string &expect)
{
    std::vector<uint8_t> h = slurp(path);
    long N = h.size() / REC;
    device_vector<uint8_t> rec(h.begin(), h.end());
    device_vector<ull> c(4, 0);
    const uint8_t *r = RAW(rec); ull *cc = RAW(c);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(N), [=] HD (long i) {
        FG g; if (fg_from_rec(r + i * REC, g)) { bump(cc, 3); return; }
        uint8_t perm[MAXN];
        for (int v = 0; v < g.n; v++) perm[v] = v;
        uint64_t s = (uint64_t)i * 0x9E3779B97F4A7C15ull + 12345;
        for (int v = g.n - 1; v > 0; v--) { int j = (int)(sm64(s) % (uint64_t)(v + 1)); uint8_t t = perm[v]; perm[v] = perm[j]; perm[j] = t; }
        uint8_t id[MAXN]; for (int v = 0; v < g.n; v++) id[v] = v;
        Canon c0, c1;
        canon(g, c0);
        FG h2;
        relabel_fg(g, perm, 0, h2); canon(h2, c1);
        for (int k = 0; k < CODE; k++) if (c0.code[k] != c1.code[k]) { bump(cc, 0); break; }
        relabel_fg(g, id, 1, h2); canon(h2, c1);
        for (int k = 0; k < CODE; k++) if (c0.code[k] != c1.code[k]) { bump(cc, 1); break; }
        relabel_fg(g, perm, 1, h2); canon(h2, c1);
        for (int k = 0; k < CODE; k++) if (c0.code[k] != c1.code[k]) { bump(cc, 2); break; }
    });
    // E1: distinct full codes
    device_vector<ull> cnt(NERR, 0);
    Canonical cn;
    canon_records(rec, N, HASH_MURMUR3, false, cn, cnt, E_PREV_REC, E_PREV_AUT);
    device_vector<long> perm(N);
    lexsort(perm, {&cn.h1, &cn.h2});
    device_vector<ull> dup(1, 0);
    { const long *p = RAW(perm); const uint8_t *cd = RAW(cn.code); ull *d = RAW(dup);
      thrust::for_each(counting_iterator<long>(1), counting_iterator<long>(N), [=] HD (long i) {
          long x = p[i], y = p[i - 1];
          int same = 1; for (int k = 0; k < CODE && same; k++) same = cd[x * CODE + k] == cd[y * CODE + k];
          if (same) bump(d, 0); });
      // equal codes need not be hash-adjacent only if hashes differ, impossible: equal codes have equal hashes
    }
    thrust::host_vector<ull> hc = c, hd = dup;
    long distinct = N - (long)hd[0];
    printf("canon (%s build) %s: %ld records | E2 changed: relabel %llu, mirror %llu, both %llu | E1 distinct codes %ld | refused %llu\n",
           expect.c_str(), path, N, hc[0], hc[1], hc[2], distinct, hc[3]);
    bool ok;
    if (expect == "real") ok = hc[0] == 0 && hc[1] == 0 && hc[2] == 0 && distinct == N && hc[3] == 0;
    else if (expect == "nomirror") ok = hc[1] > 0;          // the chiral graphs change under the mirror
    else if (expect == "nodashed") ok = distinct < N;        // f-graphs on one denominator merge
    else if (expect == "oneroot") ok = hc[0] > 0;            // the code depends on the labelling
    else { fprintf(stderr, "unknown expectation\n"); return 2; }
    printf("canon %s: %s\n", expect.c_str(), ok ? (expect == "real" ? "PASS" : "PASS (the mutant is caught)") : "FAIL");
    return !ok;
}

// G-2's synthetic witness (g2_residue._witness; rotations computed there once and written here as integers):
// z = 0, square u1..u4 = 1..4, x = 5 on u1 u2 u4, y = 6 on u3 u2 u4; the twin adds x-y round the right-hand side.
static void witness(int with_xy, uint8_t *rec)
{
    static const int R0[7][5] = {{4, 1, 2, 3, -1}, {5, 2, 0, 4, -1}, {0, 1, 5, 6, 3}, {4, 0, 2, 6, -1}, {5, 1, 0, 3, 6},
                                 {2, 1, 4, -1, -1}, {4, 3, 2, -1, -1}};
    static const int R1[7][5] = {{4, 1, 2, 3, -1}, {5, 2, 0, 4, -1}, {0, 1, 5, 6, 3}, {4, 0, 2, 6, -1}, {5, 1, 0, 3, 6},
                                 {6, 2, 1, 4, -1}, {4, 3, 2, 5, -1}};
    const int (*R)[5] = with_xy ? R1 : R0;
    for (int k = 0; k < REC; k++) rec[k] = 0;
    rec[0] = 7; rec[1] = 0;
    int o = 0;
    for (int v = 0; v < 7; v++) { int d = 0; for (int t = 0; t < 5; t++) if (R[v][t] >= 0) { rec[24 + o++] = R[v][t]; d++; } rec[4 + v] = d; }
}

static int t_face(const std::string &expect)
{
    device_vector<uint8_t> rec(2 * REC);
    { thrust::host_vector<uint8_t> h(2 * REC); witness(0, &h[0]); witness(1, &h[REC]); rec = h; }
    device_vector<int> res(6, -9);
    const uint8_t *r = RAW(rec); int *rs = RAW(res);
    thrust::for_each(counting_iterator<int>(0), counting_iterator<int>(2), [=] HD (int w) {
        FG F; if (fg_from_rec(r + w * REC, F)) { rs[w] = -8; return; }
        rs[2 + w] = euler_ok(F);
        uint8_t u[4] = {1, 2, 3, 4};
        FG I;
        rs[w] = square_rule(F, 0, u, I);
        if (w == 0 && rs[w] == 1) rs[4] = euler_ok(I);
    });
    thrust::host_vector<int> h = res;
    // the truths (G-2's selftest: production is_solid_planar on the image): the witness planar, the twin non-planar
    printf("face (%s build): witness rotation Euler %d, twin Euler %d | square_rule: witness %d (truth 1), twin %d (truth 0)"
           " | the witness image's rotation Euler %d\n", expect.c_str(), h[2], h[3], h[0], h[1], h[4]);
    bool ok;
    if (expect == "real") ok = h[2] == 1 && h[3] == 1 && h[0] == 1 && h[1] == 0 && h[4] == 1;
    else if (expect == "cofacial_false") ok = h[0] != 1;      // the mutant decides the planar witness wrongly
    else return 2;
    printf("face %s: %s\n", expect.c_str(), ok ? (expect == "real" ? "PASS" : "PASS (the mutant is caught)") : "FAIL");
    return !ok;
}

static int t_bounds()
{
    device_vector<int> res(8, -9);
    int *rs = RAW(res);
    thrust::for_each(counting_iterator<int>(0), counting_iterator<int>(1), [=] HD (int) {
        uint8_t r[REC];
        FG g;
        // (0) nd = MAXD + 1
        for (int k = 0; k < REC; k++) r[k] = 0;
        r[0] = 4; r[1] = MAXD + 1;
        rs[0] = fg_from_rec(r, g);
        // (1) n = MAXN + 1
        r[0] = MAXN + 1; r[1] = 0;
        rs[1] = fg_from_rec(r, g);
        // (2) darts > MAXE: n = 20, degree 6 each = 120 darts
        r[0] = 20; for (int v = 0; v < 20; v++) r[4 + v] = 6;
        rs[2] = fg_from_rec(r, g);
        // (3) a label >= n
        for (int k = 0; k < REC; k++) r[k] = 0;
        r[0] = 2; r[4] = 1; r[5] = 1; r[24] = 1; r[25] = 7;
        rs[3] = fg_from_rec(r, g);
        // (4) split_build with n + 1 > MAXN
        FG big; big.n = MAXN; big.nd = 0; big.ne = 0;
        for (int v = 0; v <= MAXN; v++) big.off[v] = 0;
        Split s; s.v = 0; s.v1 = 1; s.v2 = 2; s.npu = 0; s.npl = 0; s.ng = 0; s.k = 0; s.chord_adj = 0;
        uint8_t c[2 * MAXN], dt[4]; FG F;
        rs[4] = split_build(big, s, c, F, dt);
        // (5) insert_cofacial with ne + 2 > MAXE
        FG full; full.n = 2; full.nd = 0; full.ne = MAXE - 1; full.off[0] = 0; full.off[1] = 0; full.off[2] = MAXE - 1;
        FG h; rs[5] = insert_cofacial(full, 0, 1, h);
        // (6) a valid record is accepted (the control)
        for (int k = 0; k < REC; k++) r[k] = 0;
        r[0] = 2; r[4] = 1; r[5] = 1; r[24] = 1; r[25] = 0;
        rs[6] = fg_from_rec(r, g);
    });
    thrust::host_vector<int> h = res;
    printf("bounds: nd>MAXD -> %d, n>MAXN -> %d, darts>MAXE -> %d, label>=n -> %d, split_build n+1>MAXN -> %d, "
           "insert_cofacial ne+2>MAXE -> %d, a valid record -> %d\n", h[0], h[1], h[2], h[3], h[4], h[5], h[6]);
    bool ok = h[0] == 3 && h[1] == 3 && h[2] == 3 && h[3] == 3 && h[4] == 3 && h[5] == -1 && h[6] == 0;
    printf("bounds: %s\n", ok ? "PASS" : "FAIL");
    return !ok;
}

// GR-2b G2b-a: canon_lean (G-1's kernel) = canon() on every record, code bytes and |Aut|
static int t_canonlean(int argc, char **argv)
{
    long tot = 0, bad = 0, fail = 0;
    for (int a = 2; a < argc; a++) {
        std::vector<uint8_t> h = slurp(argv[a]);
        long N = h.size() / REC;
        device_vector<uint8_t> rec(h.begin(), h.end());
        device_vector<ull> c(2, 0);
        const uint8_t *r = RAW(rec); ull *cc = RAW(c);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(N), [=] HD (long i) {
            FG g; if (fg_from_rec(r + i * REC, g)) { bump(cc, 1); return; }
            Canon k; canon(g, k);
            uint8_t code[CODE];
            int na = canon_lean(g.n, g.deg, g.nbr, g.nd, g.du, g.dv, code);
            if (na < 0) { bump(cc, 1); return; }
            int same = na == k.naut;
            for (int t = 0; t < CODE && same; t++) same = code[t] == k.code[t];
            if (!same) bump(cc, 0); });
        thrust::host_vector<ull> hc = c;
        printf("canon_lean %s: %ld records, %llu differ from canon(), %llu refused\n", argv[a], N, hc[0], hc[1]);
        tot += N; bad += hc[0]; fail += hc[1];
    }
    printf("canon_lean: %ld records, %ld differ, %ld refused -> %s\n", tot, bad, fail, bad || fail ? "FAIL" : "PASS");
    return bad || fail;
}

// GR-2b G2b-b: reduce_outcomes against a literal transcription of core.h oracle()'s accumulation, on every sequence of
// up to 4 instance outcomes over 8 tokens: double pole, non-planar, value 0, value 5, value 7, fallback, bound, value 5
// with an Aut overflow
static void ref_reduce(const int *tok, int n, int *status, int *value, int *flags)
{
    int known_set = 0, zero = 0, f = 0, known = 0;
    for (int i = 0; i < n; i++) {
        int t = tok[i];
        if (t == 0) continue;                                   // double pole: skipped
        if (t == 5) { f |= 4; continue; }                       // face-rule fallback
        if (t == 6) { f |= 16; continue; }                      // a bound
        if (t == 1) { zero = 1; continue; }                     // non-planar image
        int v = t == 2 ? 0 : (t == 4 ? 7 : 5);
        if (t == 7) f |= 8;                                     // Aut storage overflow (planar 3-connected image)
        if (known_set && known != v) f |= 1;
        known = v; known_set = 1;
    }
    if (known_set) { if (zero && known != 0) f |= 2; *status = known == 0 ? 2 : 3; *value = known; }
    else { *value = 0; *status = zero ? 1 : 0; }
    *flags = f;
}

static int t_reduce(const std::string &expect)
{
    const int NT = 8;
    long nseq = 0;
    for (int k = 0, p = 1; k <= 4; k++, p *= NT) nseq += p;
    std::vector<int> tok(nseq * 4, 0), len(nseq, 0);
    long q = 0;
    for (int k = 0, p = 1; k <= 4; k++, p *= NT)
        for (int c = 0; c < p; c++, q++) { len[q] = k; for (int t = 0, x = c; t < k; t++, x /= NT) tok[q * 4 + t] = x % NT; }
    device_vector<int> dt(tok.begin(), tok.end()), dl(len.begin(), len.end());
    device_vector<int> got(nseq * 3);
    const int *a = RAW(dt), *l = RAW(dl); int *g = RAW(got);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(nseq), [=] HD (long s) {
        const uint8_t OT[8] = {OI_SKIP, OI_ZERO, OI_VALUE, OI_VALUE, OI_VALUE, OI_FALLBACK, OI_BOUND, OI_VALUE | OI_AUTOVF};
        const int32_t IV[8] = {0, 0, 0, 5, 7, 0, 0, 5};
        uint8_t ot[4]; int32_t iv[4];
        for (int t = 0; t < l[s]; t++) { ot[t] = OT[a[s * 4 + t]]; iv[t] = IV[a[s * 4 + t]]; }
        uint8_t st; int32_t v; int f;
        reduce_outcomes(ot, iv, l[s], &st, &v, &f);
        g[s * 3] = st; g[s * 3 + 1] = v; g[s * 3 + 2] = f; });
    thrust::host_vector<int> hg = got;
    long bad = 0, flagpaths[5] = {0, 0, 0, 0, 0};
    for (long s = 0; s < nseq; s++) {
        int st, v, f;
        ref_reduce(&tok[s * 4], len[s], &st, &v, &f);
        for (int b = 0; b < 5; b++) flagpaths[b] += (f >> b) & 1;
        bad += hg[s * 3] != st || hg[s * 3 + 1] != v || hg[s * 3 + 2] != f;
    }
    printf("reduce (%s build): %ld sequences, %ld differ from the transcription of oracle(); flags exercised 1:%ld 2:%ld 4:%ld 8:%ld 16:%ld\n",
           expect.c_str(), nseq, bad, flagpaths[0], flagpaths[1], flagpaths[2], flagpaths[3], flagpaths[4]);
    bool ok = expect == "real" ? bad == 0 : bad > 0;
    printf("reduce %s: %s\n", expect.c_str(), ok ? (expect == "real" ? "PASS" : "PASS (the mutant is caught)") : "FAIL");
    return !ok;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: see the header\n"); return 2; }
    std::string m = argv[1];
    if (m == "hash" && argc == 5) return t_hash(argv[2], atol(argv[3]), argv[4]);
    if (m == "kappa" && argc >= 3) return t_kappa(argc, argv);
    if (m == "canon" && argc == 4) return t_canon(argv[2], argv[3]);
    if (m == "face" && argc == 3) return t_face(argv[2]);
    if (m == "bounds") return t_bounds();
    if (m == "canonlean" && argc >= 3) return t_canonlean(argc, argv);
    if (m == "reduce" && argc == 3) return t_reduce(argv[2]);
    fprintf(stderr, "bad arguments\n");
    return 2;
}
